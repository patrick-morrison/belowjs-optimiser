//! Top-level Draco 2.2 bitstream encoder.

use crate::buffer::EncoderBuffer;
use crate::edgebreaker::encode_edgebreaker;
use crate::sequential::{
    encode_sequential_attribute_portable, encode_sequential_attribute_transform,
    encode_sequential_connectivity, prepare_attribute,
};
use crate::{DracoError, DracoMesh, EncodeOptions, EncodingMethod};

pub const DRACO_MAGIC: &[u8; 5] = b"DRACO";
pub const DRACO_VERSION_MAJOR: u8 = 2;
pub const DRACO_VERSION_MINOR: u8 = 2;
pub const GEOMETRY_TRIANGULAR_MESH: u8 = 1;

pub fn encode_mesh_impl(mesh: &DracoMesh, options: &EncodeOptions) -> Result<Vec<u8>, DracoError> {
    if mesh.indices.len() % 3 != 0 {
        return Err(DracoError::InvalidInput(
            "indices length must be a multiple of 3",
        ));
    }
    let num_points = mesh.num_points as usize;
    for &idx in &mesh.indices {
        if idx as usize >= num_points {
            return Err(DracoError::InvalidInput("triangle index >= num_points"));
        }
    }
    for attr in &mesh.attributes {
        let expected_len = num_points * usize::from(attr.num_components);
        if attr.data.len() != expected_len {
            return Err(DracoError::InvalidInput(
                "attribute length != num_points * num_components",
            ));
        }
    }

    match options.method {
        EncodingMethod::Sequential => encode_sequential(mesh, options),
        EncodingMethod::Edgebreaker => {
            let mut out = EncoderBuffer::with_capacity(mesh.indices.len() + 256);
            write_header(EncodingMethod::Edgebreaker, &mut out);
            encode_edgebreaker(mesh, options, &mut out)?;
            Ok(out.into_vec())
        }
    }
}

fn write_header(method: EncodingMethod, out: &mut EncoderBuffer) {
    out.write_bytes(DRACO_MAGIC);
    out.write_u8(DRACO_VERSION_MAJOR);
    out.write_u8(DRACO_VERSION_MINOR);
    out.write_u8(GEOMETRY_TRIANGULAR_MESH);
    out.write_u8(method as u8);
    out.write_u16(0); // flags = 0 (no metadata)
}

fn encode_sequential(mesh: &DracoMesh, options: &EncodeOptions) -> Result<Vec<u8>, DracoError> {
    let mut out = EncoderBuffer::with_capacity(mesh.indices.len() * 2 + 256);
    write_header(EncodingMethod::Sequential, &mut out);

    // 1. Connectivity
    encode_sequential_connectivity(
        mesh.num_points,
        &mesh.indices,
        options.compress_sequential_indices,
        &mut out,
    )?;

    // 2. Prepare all attributes
    let mut prepared = Vec::with_capacity(mesh.attributes.len());
    for attr in &mesh.attributes {
        prepared.push(prepare_attribute(attr, options)?);
    }

    // 3. Attributes decoder data (1 sequential controller holding all attributes)
    out.write_u8(1); // num_attributes_decoders = 1
    out.write_varint_u32(mesh.attributes.len() as u32);
    for attr in &mesh.attributes {
        out.write_u8(attr.attribute_type as u8);
        out.write_u8(attr.data.data_type() as u8);
        out.write_u8(attr.num_components);
        out.write_u8(u8::from(attr.normalized));
        out.write_varint_u32(attr.unique_id);
    }
    for p in &prepared {
        out.write_u8(p.decoder_type());
    }

    // 4. Portable attributes
    for p in &prepared {
        encode_sequential_attribute_portable(p, &mut out);
    }

    // 5. Portable transform data
    for p in &prepared {
        encode_sequential_attribute_transform(p, &mut out);
    }

    Ok(out.into_vec())
}
