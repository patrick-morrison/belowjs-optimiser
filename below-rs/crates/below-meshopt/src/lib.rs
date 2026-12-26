//! `below-meshopt`: 100% pure-Rust `KHR_mesh_quantization` and `EXT_meshopt_compression`
//! encoder, decoder, filters, and vertex-cache/fetch optimizer.
//!
//! Zero external crates.io dependencies. Compiles to native ARM64/x86_64 and `wasm32-simd128`.

pub mod filters;
pub mod index;
pub mod optimize;
pub mod quantize;
pub mod vertex;

use std::fmt;

pub use filters::{
    apply_decode_filter, decode_filter_color, decode_filter_exp, decode_filter_oct,
    decode_filter_quat, decode_oct_i8, encode_filter_exp, encode_filter_oct,
    encode_filter_oct_vec3, encode_filter_quat, encode_oct_i8, ExpMode, Filter,
};
pub use index::{
    decode_index_buffer, decode_index_buffer_bytes, decode_index_sequence,
    decode_index_sequence_bytes, encode_index_buffer, encode_index_sequence,
};
pub use optimize::{optimize_mesh, optimize_vertex_cache, optimize_vertex_fetch};
pub use quantize::{
    read_glb, read_glb_file, write_glb_quantized, write_glb_quantized_file,
    write_glb_quantized_to_writer, QuantizeMode, QuantizeOptions, QuantizeTransform,
};
pub use vertex::{decode_vertex_buffer, encode_vertex_buffer, encode_vertex_buffer_version};

#[derive(Debug, Clone)]
pub enum MeshoptError {
    InvalidInput(String),
    InvalidStream(String),
    BufferTooSmall,
}

impl fmt::Display for MeshoptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MeshoptError::InvalidInput(s) => write!(f, "meshopt invalid input: {}", s),
            MeshoptError::InvalidStream(s) => write!(f, "meshopt invalid stream: {}", s),
            MeshoptError::BufferTooSmall => write!(f, "meshopt buffer too small"),
        }
    }
}

impl std::error::Error for MeshoptError {}

#[cfg(test)]
mod tests {
    use super::*;
    use below_glb::{Material, MeshPrim, Scene};

    #[test]
    fn test_official_vertex_decode_v0_and_v1() {
        // Official meshopt_decoder.test.js decodeVertexBuffer (v0)
        let encoded_v0: [u8; 85] = [
            0xa0, 0x01, 0x3f, 0x00, 0x00, 0x00, 0x58, 0x57, 0x58, 0x01, 0x26, 0x00, 0x00, 0x00,
            0x01, 0x0c, 0x00, 0x00, 0x00, 0x58, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x01, 0x3f, 0x00, 0x00, 0x00, 0x17, 0x18, 0x17, 0x01, 0x26, 0x00, 0x00, 0x00,
            0x01, 0x0c, 0x00, 0x00, 0x00, 0x17, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00,
        ];
        let expected: [u8; 48] = [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 44, 1, 0, 0, 0, 0, 0, 0, 244, 1, 0, 0, 0, 0, 44, 1,
            0, 0, 0, 0, 0, 0, 244, 1, 44, 1, 44, 1, 0, 0, 0, 0, 244, 1, 244, 1,
        ];
        let dec = decode_vertex_buffer(&encoded_v0, 4, 12, Filter::None).unwrap();
        assert_eq!(dec, expected);

        // Official decodeVertexBufferV1
        let encoded_v1: [u8; 44] = [
            0xa1, 0xee, 0xaa, 0xee, 0x00, 0x4b, 0x4b, 0x4b, 0x00, 0x00, 0x4b, 0x00, 0x00, 0x7d,
            0x7d, 0x7d, 0x00, 0x00, 0x7d, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x62,
            0x00, 0x62,
        ];
        let dec1 = decode_vertex_buffer(&encoded_v1, 4, 12, Filter::None).unwrap();
        assert_eq!(dec1, expected);

        // Roundtrip with our own v0 and v1 encoders
        let re_v0 = encode_vertex_buffer_version(&expected, 4, 12, 0).unwrap();
        assert_eq!(decode_vertex_buffer(&re_v0, 4, 12, Filter::None).unwrap(), expected);
        let re_v1 = encode_vertex_buffer_version(&expected, 4, 12, 1).unwrap();
        assert_eq!(decode_vertex_buffer(&re_v1, 4, 12, Filter::None).unwrap(), expected);
    }

    #[test]
    fn test_official_index_and_sequence_vectors() {
        // Official decodeIndexBufferV1_3Edges
        let encoded_3edges: [u8; 21] = [
            0xe1, 0xf0, 0x20, 0x30, 0x40, 0x00, 0x76, 0x87, 0x56, 0x67, 0x78, 0xa9, 0x86, 0x65,
            0x89, 0x68, 0x98, 0x01, 0x69, 0x00, 0x00,
        ];
        let expected = vec![0u32, 1, 2, 1, 0, 3, 2, 1, 4, 0, 2, 5];
        assert_eq!(decode_index_buffer(&encoded_3edges, 12).unwrap(), expected);

        let re_enc = encode_index_buffer(&expected).unwrap();
        assert_eq!(re_enc, encoded_3edges); // Exact bit-for-bit match!

        // Official decodeIndexSequence
        let seq_enc: [u8; 13] = [
            0xd1, 0x00, 0x04, 0xcd, 0x01, 0x04, 0x07, 0x98, 0x1f, 0x00, 0x00, 0x00, 0x00,
        ];
        let seq_exp = vec![0u32, 1, 51, 2, 49, 1000];
        assert_eq!(decode_index_sequence(&seq_enc, 6).unwrap(), seq_exp);
        let re_seq = encode_index_sequence(&seq_exp);
        assert_eq!(decode_index_sequence(&re_seq, 6).unwrap(), seq_exp);
    }

    #[test]
    fn test_official_oct_and_quat_filters() {
        // Official encodeFilterOct8
        let data = [
            [1.0f32, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.7071068, 0.0, 0.707168, 1.0],
            [-0.7071068, 0.0, -0.707168, 1.0],
        ];
        let expected_oct8: [u8; 16] = [
            0x7f, 0, 0x7f, 0, 0, 0x81, 0x7f, 0, 0x3f, 0, 0x7f, 0x7f, 0x81, 0x40, 0x7f, 0x7f,
        ];
        assert_eq!(encode_filter_oct(&data, 4, 8).unwrap(), expected_oct8);

        // Official encodeFilterOct12
        let expected_oct12: [u16; 16] = [
            0x7ff, 0, 0x7ff, 0, 0, 0xf801, 0x7ff, 0, 0x3ff, 0, 0x7ff, 0x7fff, 0xf801, 0x400, 0x7ff,
            0x7fff,
        ];
        let mut expected_oct12_bytes = Vec::new();
        for w in expected_oct12 {
            expected_oct12_bytes.extend_from_slice(&w.to_le_bytes());
        }
        assert_eq!(encode_filter_oct(&data, 8, 12).unwrap(), expected_oct12_bytes);

        // Official encodeFilterQuat12
        let qdata = [
            [1.0f32, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.7071068, 0.0, 0.0, 0.707168],
            [-0.7071068, 0.0, 0.0, -0.707168],
        ];
        let expected_q12: [u16; 16] = [
            0, 0, 0, 0x7fc, 0, 0, 0, 0x7fd, 0x7ff, 0, 0, 0x7ff, 0x7ff, 0, 0, 0x7ff,
        ];
        let mut exp_q_bytes = Vec::new();
        for w in expected_q12 {
            exp_q_bytes.extend_from_slice(&w.to_le_bytes());
        }
        assert_eq!(encode_filter_quat(&qdata, 12).unwrap(), exp_q_bytes);
    }

    #[test]
    fn test_quantized_raw_and_meshopt_glb_roundtrip() {
        let mut scene = Scene::default();
        scene.materials.push(Material::default());
        scene.primitives.push(MeshPrim {
            positions: vec![
                [10.0, 20.0, 30.0],
                [15.0, 20.0, 30.0],
                [15.0, 25.0, 30.0],
                [10.0, 25.0, 32.0],
            ],
            normals: Some(vec![
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.7071068, 0.0, 0.7071068],
                [0.0, 1.0, 0.0],
            ]),
            uvs: Some(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
            colors: Some(vec![[1.0, 0.5, 0.25, 1.0]; 4]),
            indices: vec![0, 1, 2, 0, 2, 3],
            material_idx: 0,
        });

        for opts in [
            QuantizeOptions::quantized_raw(),
            QuantizeOptions::meshopt(),
            QuantizeOptions {
                position_signed: true,
                ..QuantizeOptions::quantized_raw()
            },
            QuantizeOptions {
                position_signed: true,
                meshopt_version: 0,
                ..QuantizeOptions::meshopt()
            },
        ] {
            let glb = write_glb_quantized(&scene, &opts).unwrap();
            let decoded = read_glb(&glb).unwrap();
            assert_eq!(decoded.primitives.len(), 1);
            assert_eq!(decoded.primitives[0].indices.len(), 6);
            assert_eq!(decoded.primitives[0].positions.len(), 4);
            // Verify sub-mm position accuracy
            for (orig, dec) in scene.primitives[0]
                .positions
                .iter()
                .zip(decoded.primitives[0].positions.iter())
            {
                let dx = (orig[0] - dec[0]).abs();
                let dy = (orig[1] - dec[1]).abs();
                let dz = (orig[2] - dec[2]).abs();
                assert!(dx < 5e-4 && dy < 5e-4 && dz < 5e-4, "orig={orig:?} dec={dec:?}");
            }
        }
    }

    #[test]
    fn test_official_exp_and_color_filters() {
        // Official decodeFilterExp
        let enc_exp: [u8; 49] = [
            0xa0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0xff, 0xf7,
            0xff, 0xff, 0x02, 0xff, 0xff, 0x7f, 0xfe,
        ];
        let dec = decode_vertex_buffer(&enc_exp, 1, 16, Filter::Exponential).unwrap();
        let expected_words: [u32; 4] = [0, 0x3fc00000, 0xc2100000, 0x49fffffe];
        let mut expected_bytes = Vec::new();
        for w in expected_words {
            expected_bytes.extend_from_slice(&w.to_le_bytes());
        }
        assert_eq!(dec, expected_bytes);

        // Official encodeFilterExp roundtrip
        let fdata = [1.0f32, -23.4, -0.1];
        let mut enc_raw = encode_filter_exp(&fdata, 1, 12, 15, ExpMode::SharedVector).unwrap();
        let exp_enc_words: [u32; 3] = [0xf7000200, 0xf7ffd133, 0xf7ffffcd];
        let mut exp_enc_bytes = Vec::new();
        for w in exp_enc_words {
            exp_enc_bytes.extend_from_slice(&w.to_le_bytes());
        }
        assert_eq!(enc_raw, exp_enc_bytes);
        decode_filter_exp(&mut enc_raw, 1, 12).unwrap();
        for (i, &orig) in fdata.iter().enumerate() {
            let f = f32::from_le_bytes(enc_raw[i * 4..i * 4 + 4].try_into().unwrap());
            assert!((f - orig).abs() < 0.002, "orig={orig} dec={f}");
        }

        // Official decodeFilterColor8
        let enc_col: [u8; 65] = [
            0xa0, 0x01, 0x3f, 0x00, 0x00, 0x00, 0x7e, 0x7d, 0x4c, 0x01, 0x3f, 0x00, 0x00, 0x00,
            0xfd, 0xfd, 0xfe, 0x01, 0x3f, 0x00, 0x00, 0x00, 0x83, 0x82, 0x80, 0x01, 0x3f, 0x00,
            0x00, 0x00, 0x7d, 0x3f, 0x7e, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x7f, 0xc1, 0xff,
        ];
        let dec_col = decode_vertex_buffer(&enc_col, 4, 4, Filter::Color).unwrap();
        assert_eq!(
            dec_col,
            [254, 1, 0, 255, 0, 254, 0, 128, 1, 0, 255, 64, 102, 102, 102, 191]
        );
    }
}
