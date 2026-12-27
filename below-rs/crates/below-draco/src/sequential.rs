//! `MESH_SEQUENTIAL_ENCODING` (method = 0) connectivity and sequential attribute codecs.

use crate::buffer::{signed_to_symbol, symbol_to_signed, DecoderBuffer, EncoderBuffer};
use crate::prediction::{
    decode_difference_prediction, encode_difference_prediction, PredictionTransform,
    PREDICTION_DIFFERENCE, PREDICTION_NONE,
};
use crate::quantization::{OctahedronParams, QuantizationParams};
use crate::rans::{decode_symbols, encode_symbols};
use crate::{AttributeData, AttributeType, DataType, DracoAttribute, DracoError, EncodeOptions};

pub const SEQUENTIAL_COMPRESSED_INDICES: u8 = 0;
pub const SEQUENTIAL_UNCOMPRESSED_INDICES: u8 = 1;

pub const SEQ_ATTR_GENERIC: u8 = 0;
pub const SEQ_ATTR_INTEGER: u8 = 1;
pub const SEQ_ATTR_QUANTIZATION: u8 = 2;
pub const SEQ_ATTR_NORMALS: u8 = 3;

/// Metadata for a single attribute decoded in a sequential attribute decoder.
#[derive(Debug, Clone)]
pub struct SeqAttrHeader {
    pub attribute_type: AttributeType,
    pub data_type: DataType,
    pub num_components: u8,
    pub normalized: bool,
    pub unique_id: u32,
    pub decoder_type: u8,
}

/// Decoded portable payload for an attribute before portable transforms are applied.
#[derive(Debug)]
pub enum PortableAttrData {
    RawBytes(Vec<u8>),
    Integers {
        values: Vec<i32>,
        num_components: usize,
    },
}

// ============================================================================
// Sequential Connectivity (Indices)
// ============================================================================

pub fn encode_sequential_connectivity(
    num_points: u32,
    indices: &[u32],
    compress_indices: bool,
    out: &mut EncoderBuffer,
) -> Result<(), DracoError> {
    if indices.len() % 3 != 0 {
        return Err(DracoError::InvalidInput(
            "indices length must be a multiple of 3",
        ));
    }
    let num_faces = (indices.len() / 3) as u32;
    out.write_varint_u32(num_faces);
    out.write_varint_u32(num_points);

    // Only compress indices if requested and mesh is large enough for rANS to win over u8.
    let use_compressed = compress_indices && num_points >= 256 && num_faces >= 32;
    if use_compressed {
        out.write_u8(SEQUENTIAL_COMPRESSED_INDICES);
        // Draco CompressAndEncodeIndices:
        // delta = val - last_val; encoded = (abs(delta) << 1) | (delta < 0)
        let mut symbols = Vec::with_capacity(indices.len());
        let mut last: i64 = 0;
        for &idx in indices {
            let v = i64::from(idx);
            let diff = v - last;
            let sym = if diff < 0 {
                (((-diff) as u32) << 1) | 1
            } else {
                (diff as u32) << 1
            };
            symbols.push(sym);
            last = v;
        }
        encode_symbols(&symbols, 1, out);
    } else {
        out.write_u8(SEQUENTIAL_UNCOMPRESSED_INDICES);
        if num_points < 256 {
            for &idx in indices {
                out.write_u8(idx as u8);
            }
        } else if num_points < (1 << 16) {
            for &idx in indices {
                out.write_u16(idx as u16);
            }
        } else if num_points < (1 << 21) {
            for &idx in indices {
                out.write_varint_u32(idx);
            }
        } else {
            for &idx in indices {
                out.write_u32(idx);
            }
        }
    }
    Ok(())
}

pub fn decode_sequential_connectivity(
    input: &mut DecoderBuffer<'_>,
) -> Result<(u32, Vec<u32>), DracoError> {
    let num_faces = input.read_varint_u32()? as usize;
    let num_points = input.read_varint_u32()?;
    let method = input.read_u8()?;

    let num_indices = num_faces
        .checked_mul(3)
        .ok_or(DracoError::InvalidBitstream("num_faces overflow"))?;

    let mut indices = Vec::with_capacity(num_indices);

    match method {
        SEQUENTIAL_COMPRESSED_INDICES => {
            let symbols = decode_symbols(num_indices, 1, input)?;
            let mut last: i32 = 0;
            for sym in symbols {
                let mut diff = (sym >> 1) as i32;
                if (sym & 1) != 0 {
                    diff = -diff;
                }
                let val = last.wrapping_add(diff);
                if val < 0 || (val as u32) >= num_points {
                    return Err(DracoError::InvalidBitstream(
                        "compressed sequential index out of range",
                    ));
                }
                indices.push(val as u32);
                last = val;
            }
        }
        SEQUENTIAL_UNCOMPRESSED_INDICES => {
            if num_points < 256 {
                let raw = input.read_bytes(num_indices)?;
                for &b in raw {
                    indices.push(u32::from(b));
                }
            } else if num_points < (1 << 16) {
                let raw = input.read_bytes(num_indices * 2)?;
                for chunk in raw.chunks_exact(2) {
                    indices.push(u32::from(u16::from_le_bytes([chunk[0], chunk[1]])));
                }
            } else if num_points < (1 << 21) {
                for _ in 0..num_indices {
                    indices.push(input.read_varint_u32()?);
                }
            } else {
                let raw = input.read_bytes(num_indices * 4)?;
                for chunk in raw.chunks_exact(4) {
                    indices.push(u32::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3],
                    ]));
                }
            }
        }
        _ => {
            return Err(DracoError::InvalidBitstream(
                "unknown sequential connectivity method",
            ));
        }
    }

    Ok((num_points, indices))
}

// ============================================================================
// Sequential Attribute Encoding
// ============================================================================

/// Prepared portable data for one attribute during encoding.
pub enum PreparedAttr {
    Generic {
        raw: Vec<u8>,
    },
    Quantized {
        params: QuantizationParams,
        values: Vec<i32>,
        num_components: usize,
    },
    Integer {
        values: Vec<i32>,
        num_components: usize,
    },
}

impl PreparedAttr {
    pub fn decoder_type(&self) -> u8 {
        match self {
            Self::Generic { .. } => SEQ_ATTR_GENERIC,
            Self::Integer { .. } => SEQ_ATTR_INTEGER,
            Self::Quantized { .. } => SEQ_ATTR_QUANTIZATION,
        }
    }
}

pub fn prepare_attribute(
    attr: &DracoAttribute,
    options: &EncodeOptions,
) -> Result<PreparedAttr, DracoError> {
    let nc = usize::from(attr.num_components);
    let qbits = options.quantization_bits_for(attr.attribute_type);
    match &attr.data {
        AttributeData::F32(floats) => {
            if qbits > 0 {
                let (params, values) = match options.position_box {
                    Some((min, range)) if attr.attribute_type == AttributeType::Position && nc == 3 => {
                        QuantizationParams::quantize_f32_in(floats, min.to_vec(), range, qbits)
                    }
                    _ => QuantizationParams::quantize_f32(floats, nc, qbits),
                };
                Ok(PreparedAttr::Quantized {
                    params,
                    values,
                    num_components: nc,
                })
            } else {
                let mut raw = Vec::with_capacity(floats.len() * 4);
                for &f in floats {
                    raw.extend_from_slice(&f.to_le_bytes());
                }
                Ok(PreparedAttr::Generic { raw })
            }
        }
        AttributeData::U8(v) => Ok(PreparedAttr::Integer {
            values: v.iter().map(|&x| i32::from(x)).collect(),
            num_components: nc,
        }),
        AttributeData::I8(v) => Ok(PreparedAttr::Integer {
            values: v.iter().map(|&x| i32::from(x)).collect(),
            num_components: nc,
        }),
        AttributeData::U16(v) => Ok(PreparedAttr::Integer {
            values: v.iter().map(|&x| i32::from(x)).collect(),
            num_components: nc,
        }),
        AttributeData::I16(v) => Ok(PreparedAttr::Integer {
            values: v.iter().map(|&x| i32::from(x)).collect(),
            num_components: nc,
        }),
        AttributeData::I32(v) => Ok(PreparedAttr::Integer {
            values: v.clone(),
            num_components: nc,
        }),
        AttributeData::U32(v) => {
            let mut raw = Vec::with_capacity(v.len() * 4);
            for &x in v {
                raw.extend_from_slice(&x.to_le_bytes());
            }
            Ok(PreparedAttr::Generic { raw })
        }
    }
}

pub fn encode_sequential_attribute_portable(
    prepared: &PreparedAttr,
    out: &mut EncoderBuffer,
) {
    match prepared {
        PreparedAttr::Generic { raw } => {
            // SequentialAttributeEncoder::EncodePortableAttribute writes raw bytes directly.
            out.write_bytes(raw);
        }
        PreparedAttr::Quantized {
            values,
            num_components,
            ..
        }
        | PreparedAttr::Integer {
            values,
            num_components,
        } => {
            if values.is_empty() {
                out.write_i8(PREDICTION_NONE);
                out.write_u8(1); // compressed
                return;
            }
            let transform = PredictionTransform::wrap_for_values(values);
            let corrections = encode_difference_prediction(values, *num_components, &transform);

            out.write_i8(PREDICTION_DIFFERENCE);
            out.write_i8(transform.transform_type());
            out.write_u8(1); // compressed = true

            // Convert signed corrections to unsigned symbols
            let mut symbols = Vec::with_capacity(corrections.len());
            for &c in &corrections {
                symbols.push(signed_to_symbol(c));
            }
            encode_symbols(&symbols, *num_components, out);

            // Prediction transform data (min_value, max_value for WRAP)
            transform.write_transform_data(out);
        }
    }
}

pub fn encode_sequential_attribute_transform(
    prepared: &PreparedAttr,
    out: &mut EncoderBuffer,
) {
    if let PreparedAttr::Quantized { params, .. } = prepared {
        params.write(out);
    }
}

// ============================================================================
// Sequential Attribute Decoding
// ============================================================================

pub fn read_seq_attr_headers(
    input: &mut DecoderBuffer<'_>,
) -> Result<Vec<SeqAttrHeader>, DracoError> {
    let num_attributes = input.read_varint_u32()? as usize;
    let mut headers = Vec::with_capacity(num_attributes);
    for _ in 0..num_attributes {
        let att_type = AttributeType::from_u8(input.read_u8()?)?;
        let data_type = DataType::from_u8(input.read_u8()?)?;
        let num_components = input.read_u8()?;
        let normalized = input.read_u8()? != 0;
        let unique_id = input.read_varint_u32()?;
        headers.push(SeqAttrHeader {
            attribute_type: att_type,
            data_type,
            num_components,
            normalized,
            unique_id,
            decoder_type: 0,
        });
    }
    for h in &mut headers {
        h.decoder_type = input.read_u8()?;
    }
    Ok(headers)
}

pub fn decode_integer_values(
    num_values: usize,
    num_components: usize,
    input: &mut DecoderBuffer<'_>,
) -> Result<Vec<u32>, DracoError> {
    if num_values == 0 {
        return Ok(Vec::new());
    }
    let compressed = input.read_u8()?;
    if compressed > 0 {
        decode_symbols(num_values, num_components, input)
    } else {
        let sym_size = input.read_u8()?;
        let mut out = Vec::with_capacity(num_values);
        match sym_size {
            1 => {
                let raw = input.read_bytes(num_values)?;
                for &b in raw {
                    out.push(u32::from(b));
                }
            }
            2 => {
                let raw = input.read_bytes(num_values * 2)?;
                for c in raw.chunks_exact(2) {
                    out.push(u32::from(u16::from_le_bytes([c[0], c[1]])));
                }
            }
            4 => {
                let raw = input.read_bytes(num_values * 4)?;
                for c in raw.chunks_exact(4) {
                    out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
            }
            _ => {
                return Err(DracoError::InvalidBitstream(
                    "invalid uncompressed integer symbol size",
                ));
            }
        }
        Ok(out)
    }
}

pub fn decode_sequential_attribute_portable(
    header: &SeqAttrHeader,
    num_entries: usize,
    input: &mut DecoderBuffer<'_>,
) -> Result<PortableAttrData, DracoError> {
    match header.decoder_type {
        SEQ_ATTR_GENERIC => {
            let elem_size = header.data_type.byte_size();
            let total_bytes = num_entries
                .checked_mul(usize::from(header.num_components))
                .and_then(|v| v.checked_mul(elem_size))
                .ok_or(DracoError::InvalidBitstream("attribute size overflow"))?;
            let raw = input.read_bytes(total_bytes)?.to_vec();
            Ok(PortableAttrData::RawBytes(raw))
        }
        SEQ_ATTR_INTEGER | SEQ_ATTR_QUANTIZATION | SEQ_ATTR_NORMALS => {
            let portable_nc = if header.decoder_type == SEQ_ATTR_NORMALS {
                2usize
            } else {
                usize::from(header.num_components)
            };
            let num_values = num_entries
                .checked_mul(portable_nc)
                .ok_or(DracoError::InvalidBitstream("attribute value count overflow"))?;

            let pred_scheme = input.read_i8()?;
            let transform_type = if pred_scheme != PREDICTION_NONE {
                Some(input.read_i8()?)
            } else {
                None
            };

            let raw_symbols = decode_integer_values(num_values, portable_nc, input)?;

            let mut values = vec![0i32; num_values];
            if pred_scheme == PREDICTION_NONE {
                // If unsigned integer data type, keep raw values; else convert signed symbols
                let is_unsigned = matches!(
                    header.data_type,
                    DataType::UInt8 | DataType::UInt16 | DataType::UInt32
                ) && header.decoder_type == SEQ_ATTR_INTEGER;
                if is_unsigned {
                    for (dst, src) in values.iter_mut().zip(raw_symbols) {
                        *dst = src as i32;
                    }
                } else {
                    for (dst, src) in values.iter_mut().zip(raw_symbols) {
                        *dst = symbol_to_signed(src);
                    }
                }
            } else {
                let tt = transform_type.unwrap();
                let transform = PredictionTransform::read_transform_data(tt, input)?;
                // NormalOctahedronCanonicalized uses positive (unsigned) corrections directly!
                let corrections_positive = matches!(
                    transform,
                    PredictionTransform::NormalOctahedronCanonicalized { .. }
                );
                if corrections_positive {
                    for (dst, src) in values.iter_mut().zip(raw_symbols) {
                        *dst = src as i32;
                    }
                } else {
                    for (dst, src) in values.iter_mut().zip(raw_symbols) {
                        *dst = symbol_to_signed(src);
                    }
                }
                match pred_scheme {
                    PREDICTION_DIFFERENCE => {
                        decode_difference_prediction(&mut values, portable_nc, &transform);
                    }
                    _ => {
                        return Err(DracoError::UnsupportedFeature(
                            "unsupported prediction scheme in sequential decoder",
                        ));
                    }
                }
            }

            Ok(PortableAttrData::Integers {
                values,
                num_components: portable_nc,
            })
        }
        _ => Err(DracoError::UnsupportedFeature(
            "unknown sequential attribute decoder type",
        )),
    }
}

pub fn decode_and_apply_portable_transform(
    header: &SeqAttrHeader,
    portable: PortableAttrData,
    input: &mut DecoderBuffer<'_>,
) -> Result<DracoAttribute, DracoError> {
    let data = match header.decoder_type {
        SEQ_ATTR_GENERIC => {
            let PortableAttrData::RawBytes(raw) = portable else {
                return Err(DracoError::InvalidBitstream("expected raw bytes"));
            };
            AttributeData::from_le_bytes(header.data_type, &raw)?
        }
        SEQ_ATTR_QUANTIZATION => {
            let PortableAttrData::Integers { values, .. } = portable else {
                return Err(DracoError::InvalidBitstream("expected integer values"));
            };
            let params = QuantizationParams::read(input, usize::from(header.num_components))?;
            AttributeData::F32(params.dequantize_to_f32(&values))
        }
        SEQ_ATTR_NORMALS => {
            let PortableAttrData::Integers { values, .. } = portable else {
                return Err(DracoError::InvalidBitstream("expected integer values"));
            };
            let params = OctahedronParams::read(input)?;
            AttributeData::F32(params.decode_normals(&values))
        }
        SEQ_ATTR_INTEGER => {
            let PortableAttrData::Integers { values, .. } = portable else {
                return Err(DracoError::InvalidBitstream("expected integer values"));
            };
            match header.data_type {
                DataType::UInt8 => AttributeData::U8(values.into_iter().map(|v| v as u8).collect()),
                DataType::Int8 => AttributeData::I8(values.into_iter().map(|v| v as i8).collect()),
                DataType::UInt16 => {
                    AttributeData::U16(values.into_iter().map(|v| v as u16).collect())
                }
                DataType::Int16 => {
                    AttributeData::I16(values.into_iter().map(|v| v as i16).collect())
                }
                DataType::UInt32 => {
                    AttributeData::U32(values.into_iter().map(|v| v as u32).collect())
                }
                DataType::Int32 => AttributeData::I32(values),
                DataType::Float32 => {
                    AttributeData::F32(values.into_iter().map(|v| v as f32).collect())
                }
            }
        }
        _ => {
            return Err(DracoError::UnsupportedFeature(
                "unknown sequential attribute decoder type",
            ));
        }
    };

    Ok(DracoAttribute {
        attribute_type: header.attribute_type,
        num_components: header.num_components,
        normalized: header.normalized,
        unique_id: header.unique_id,
        data,
    })
}
