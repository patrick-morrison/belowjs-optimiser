//! `below-draco`: 100% pure-Rust, zero-dependency `KHR_draco_mesh_compression` encoder & decoder
//! bit-compatible with Google's official `draco3dgltf@1.5.7` and Three.js `DRACOLoader`.

pub mod buffer;
pub mod corner_table;
pub mod decoder;
pub mod edgebreaker;
pub mod encoder;
pub mod prediction;
pub mod quantization;
pub mod rans;
pub mod sequential;

use core::fmt;

/// Errors returned by `encode_mesh` and `decode_mesh`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DracoError {
    InvalidHeader(&'static str),
    InvalidBitstream(&'static str),
    InvalidInput(&'static str),
    UnsupportedFeature(&'static str),
    UnexpectedEof,
}

impl fmt::Display for DracoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHeader(m) => write!(f, "invalid Draco header: {m}"),
            Self::InvalidBitstream(m) => write!(f, "invalid Draco bitstream: {m}"),
            Self::InvalidInput(m) => write!(f, "invalid input mesh: {m}"),
            Self::UnsupportedFeature(m) => write!(f, "unsupported Draco feature: {m}"),
            Self::UnexpectedEof => write!(f, "unexpected end of Draco buffer"),
        }
    }
}

impl std::error::Error for DracoError {}

/// Draco `GeometryAttribute::Type` values matching `draco3dgltf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AttributeType {
    Position = 0,
    Normal = 1,
    Color = 2,
    TexCoord = 3,
    Generic = 4,
}

impl AttributeType {
    pub fn from_u8(v: u8) -> Result<Self, DracoError> {
        match v {
            0 => Ok(Self::Position),
            1 => Ok(Self::Normal),
            2 => Ok(Self::Color),
            3 => Ok(Self::TexCoord),
            4 => Ok(Self::Generic),
            _ => Err(DracoError::InvalidBitstream("unknown attribute_type")),
        }
    }
}

/// Draco `DataType` values matching `draco3dgltf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DataType {
    Int8 = 1,
    UInt8 = 2,
    Int16 = 3,
    UInt16 = 4,
    Int32 = 5,
    UInt32 = 6,
    Float32 = 9,
}

impl DataType {
    pub fn from_u8(v: u8) -> Result<Self, DracoError> {
        match v {
            1 => Ok(Self::Int8),
            2 => Ok(Self::UInt8),
            3 => Ok(Self::Int16),
            4 => Ok(Self::UInt16),
            5 => Ok(Self::Int32),
            6 => Ok(Self::UInt32),
            9 => Ok(Self::Float32),
            _ => Err(DracoError::UnsupportedFeature("unsupported attribute data_type")),
        }
    }

    #[inline]
    pub fn byte_size(self) -> usize {
        match self {
            Self::Int8 | Self::UInt8 => 1,
            Self::Int16 | Self::UInt16 => 2,
            Self::Int32 | Self::UInt32 | Self::Float32 => 4,
        }
    }
}

/// Typed vertex attribute payload.
#[derive(Debug, Clone, PartialEq)]
pub enum AttributeData {
    F32(Vec<f32>),
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
}

impl AttributeData {
    pub fn data_type(&self) -> DataType {
        match self {
            Self::F32(_) => DataType::Float32,
            Self::U8(_) => DataType::UInt8,
            Self::I8(_) => DataType::Int8,
            Self::U16(_) => DataType::UInt16,
            Self::I16(_) => DataType::Int16,
            Self::U32(_) => DataType::UInt32,
            Self::I32(_) => DataType::Int32,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::U8(v) => v.len(),
            Self::I8(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::I16(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::I32(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn from_le_bytes(data_type: DataType, raw: &[u8]) -> Result<Self, DracoError> {
        match data_type {
            DataType::UInt8 => Ok(Self::U8(raw.to_vec())),
            DataType::Int8 => Ok(Self::I8(raw.iter().map(|&b| b as i8).collect())),
            DataType::UInt16 => Ok(Self::U16(
                raw.chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect(),
            )),
            DataType::Int16 => Ok(Self::I16(
                raw.chunks_exact(2)
                    .map(|c| i16::from_le_bytes([c[0], c[1]]))
                    .collect(),
            )),
            DataType::UInt32 => Ok(Self::U32(
                raw.chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            )),
            DataType::Int32 => Ok(Self::I32(
                raw.chunks_exact(4)
                    .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            )),
            DataType::Float32 => Ok(Self::F32(
                raw.chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            )),
        }
    }
}

/// A single mesh vertex attribute in a Draco mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct DracoAttribute {
    pub attribute_type: AttributeType,
    pub num_components: u8,
    pub normalized: bool,
    pub unique_id: u32,
    pub data: AttributeData,
}

impl DracoAttribute {
    pub fn position(data: Vec<f32>, unique_id: u32) -> Self {
        Self {
            attribute_type: AttributeType::Position,
            num_components: 3,
            normalized: false,
            unique_id,
            data: AttributeData::F32(data),
        }
    }

    pub fn normal(data: Vec<f32>, unique_id: u32) -> Self {
        Self {
            attribute_type: AttributeType::Normal,
            num_components: 3,
            normalized: false,
            unique_id,
            data: AttributeData::F32(data),
        }
    }

    pub fn texcoord(data: Vec<f32>, unique_id: u32) -> Self {
        Self {
            attribute_type: AttributeType::TexCoord,
            num_components: 2,
            normalized: false,
            unique_id,
            data: AttributeData::F32(data),
        }
    }

    pub fn color(data: Vec<f32>, num_components: u8, unique_id: u32) -> Self {
        Self {
            attribute_type: AttributeType::Color,
            num_components,
            normalized: false,
            unique_id,
            data: AttributeData::F32(data),
        }
    }

    pub fn as_f32(&self) -> Option<&[f32]> {
        match &self.data {
            AttributeData::F32(v) => Some(v),
            _ => None,
        }
    }
}

/// Triangle mesh representation for Draco encoding & decoding.
#[derive(Debug, Clone, PartialEq)]
pub struct DracoMesh {
    pub num_points: u32,
    /// Triangle vertex indices (`3 * num_faces`).
    pub indices: Vec<u32>,
    pub attributes: Vec<DracoAttribute>,
}

impl DracoMesh {
    #[inline]
    pub fn num_faces(&self) -> usize {
        self.indices.len() / 3
    }

    pub fn attribute_by_unique_id(&self, unique_id: u32) -> Option<&DracoAttribute> {
        self.attributes.iter().find(|a| a.unique_id == unique_id)
    }

    pub fn attribute_by_type(&self, attribute_type: AttributeType) -> Option<&DracoAttribute> {
        self.attributes
            .iter()
            .find(|a| a.attribute_type == attribute_type)
    }
}

/// Draco mesh encoding method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum EncodingMethod {
    Sequential = 0,
    Edgebreaker = 1,
}

/// Configuration for `encode_mesh`.
#[derive(Debug, Clone)]
pub struct EncodeOptions {
    pub method: EncodingMethod,
    pub quantize_position: u8,
    pub quantize_normal: u8,
    pub quantize_texcoord: u8,
    pub quantize_color: u8,
    pub quantize_generic: u8,
    /// Box to quantize positions over: lowest corner and longest side. `None` uses the mesh's own.
    /// Meshes that touch need the same box, or their shared edge decodes to two different places.
    pub position_box: Option<([f32; 3], f32)>,
    /// If true, uses `SEQUENTIAL_COMPRESSED_INDICES` (delta + rANS) when `method == Sequential`.
    pub compress_sequential_indices: bool,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self::edgebreaker(14, 10, 12, 8)
    }
}

impl EncodeOptions {
    /// Sequential encoding with uniform quantization bits (e.g. 14, 16, or 20).
    pub fn sequential(quant_bits: u8) -> Self {
        Self {
            method: EncodingMethod::Sequential,
            quantize_position: quant_bits,
            quantize_normal: quant_bits,
            quantize_texcoord: quant_bits,
            quantize_color: quant_bits,
            quantize_generic: quant_bits,
            position_box: None,
            compress_sequential_indices: true,
        }
    }

    /// BelowVR exact 20-bit sequential contract.
    pub fn exact_20bit_sequential() -> Self {
        Self::sequential(20)
    }

    /// Edgebreaker encoding with per-attribute quantization bits.
    pub fn edgebreaker(pos: u8, norm: u8, texcoord: u8, color: u8) -> Self {
        Self {
            method: EncodingMethod::Edgebreaker,
            quantize_position: pos,
            quantize_normal: norm,
            quantize_texcoord: texcoord,
            quantize_color: color,
            quantize_generic: 12,
            position_box: None,
            compress_sequential_indices: true,
        }
    }

    /// BelowVR exact 20-bit Edgebreaker preset.
    pub fn exact_20bit_edgebreaker() -> Self {
        Self::edgebreaker(20, 20, 20, 20)
    }

    pub fn quantization_bits_for(&self, ty: AttributeType) -> u8 {
        match ty {
            AttributeType::Position => self.quantize_position,
            AttributeType::Normal => self.quantize_normal,
            AttributeType::TexCoord => self.quantize_texcoord,
            AttributeType::Color => self.quantize_color,
            AttributeType::Generic => self.quantize_generic,
        }
    }
}

/// Encode a `DracoMesh` to a Draco 2.2 bitstream compatible with `draco3dgltf@1.5.7`.
pub fn encode_mesh(mesh: &DracoMesh, options: &EncodeOptions) -> Result<Vec<u8>, DracoError> {
    encoder::encode_mesh_impl(mesh, options)
}

/// Decode a Draco 2.2 bitstream into a `DracoMesh`.
pub fn decode_mesh(bytes: &[u8]) -> Result<DracoMesh, DracoError> {
    decoder::decode_mesh_impl(bytes)
}
