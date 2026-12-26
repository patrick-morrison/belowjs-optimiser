//! Top-level Draco 2.2 bitstream decoder.

use crate::buffer::DecoderBuffer;
use crate::edgebreaker::decode_edgebreaker;
use crate::encoder::{DRACO_MAGIC, GEOMETRY_TRIANGULAR_MESH};
use crate::sequential::{
    decode_and_apply_portable_transform, decode_sequential_attribute_portable,
    decode_sequential_connectivity, read_seq_attr_headers,
};
use crate::{DracoError, DracoMesh, EncodingMethod};

const METADATA_FLAG_MASK: u16 = 0x8000;

pub fn decode_mesh_impl(bytes: &[u8]) -> Result<DracoMesh, DracoError> {
    let mut input = DecoderBuffer::new(bytes);

    let magic = input.read_bytes(5)?;
    if magic != DRACO_MAGIC {
        return Err(DracoError::InvalidHeader("missing DRACO magic"));
    }
    let version_major = input.read_u8()?;
    let _version_minor = input.read_u8()?;
    if version_major != 2 {
        return Err(DracoError::UnsupportedFeature(
            "only Draco bitstream version 2.x is supported",
        ));
    }
    let encoder_type = input.read_u8()?;
    if encoder_type != GEOMETRY_TRIANGULAR_MESH {
        return Err(DracoError::UnsupportedFeature(
            "only TRIANGULAR_MESH geometry type is supported",
        ));
    }
    let encoder_method = input.read_u8()?;
    let flags = input.read_u16()?;

    if (flags & METADATA_FLAG_MASK) != 0 {
        skip_geometry_metadata(&mut input)?;
    }

    match encoder_method {
        x if x == EncodingMethod::Sequential as u8 => decode_sequential(&mut input),
        x if x == EncodingMethod::Edgebreaker as u8 => decode_edgebreaker(&mut input),
        _ => Err(DracoError::InvalidHeader("unknown encoder method")),
    }
}

fn skip_metadata_recursive(input: &mut DecoderBuffer<'_>) -> Result<(), DracoError> {
    let num_entries = input.read_varint_u32()?;
    for _ in 0..num_entries {
        let key_len = input.read_u8()? as usize;
        input.advance(key_len)?;
        let val_len = input.read_u8()? as usize;
        input.advance(val_len)?;
    }
    let num_sub = input.read_varint_u32()?;
    for _ in 0..num_sub {
        let name_len = input.read_u8()? as usize;
        input.advance(name_len)?;
        skip_metadata_recursive(input)?;
    }
    Ok(())
}

fn skip_geometry_metadata(input: &mut DecoderBuffer<'_>) -> Result<(), DracoError> {
    let num_att_meta = input.read_varint_u32()?;
    for _ in 0..num_att_meta {
        let _att_unique_id = input.read_varint_u32()?;
        skip_metadata_recursive(input)?;
    }
    skip_metadata_recursive(input)?;
    Ok(())
}

fn decode_sequential(input: &mut DecoderBuffer<'_>) -> Result<DracoMesh, DracoError> {
    let (num_points, indices) = decode_sequential_connectivity(input)?;

    let num_decoders = input.read_u8()? as usize;
    let mut decoder_headers = Vec::with_capacity(num_decoders);
    for _ in 0..num_decoders {
        decoder_headers.push(read_seq_attr_headers(input)?);
    }

    // Phase 2: Decode portable attributes across all decoders
    let mut portables = Vec::with_capacity(num_decoders);
    for headers in &decoder_headers {
        let mut dec_portables = Vec::with_capacity(headers.len());
        for h in headers {
            dec_portables.push(decode_sequential_attribute_portable(
                h,
                num_points as usize,
                input,
            )?);
        }
        portables.push(dec_portables);
    }

    // Phase 3: Decode portable transform data and reconstruct final attributes
    let mut attributes = Vec::new();
    for (headers, dec_portables) in decoder_headers.iter().zip(portables.into_iter()) {
        for (h, p) in headers.iter().zip(dec_portables.into_iter()) {
            attributes.push(decode_and_apply_portable_transform(h, p, input)?);
        }
    }

    Ok(DracoMesh {
        num_points,
        indices,
        attributes,
    })
}
