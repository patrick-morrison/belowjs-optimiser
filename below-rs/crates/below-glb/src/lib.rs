//! `below-glb`: Zero-dependency pure-Rust GLB 2.0 parser, streaming writer, and fast geometry ops.
//!
//! Compiles to native ARM64/x86_64 (with `std::thread::scope` parallelism) and `wasm32-unknown-unknown`.

pub mod json;
pub mod math;
pub mod ops;
pub mod reader;
pub mod types;
pub mod writer;

pub use json::{parse_json, JsonError, JsonValue};
pub use math::Mat4;
pub use ops::{
    compact_prim, join_by_material, join_primitives_by_material, weld_exact,
    weld_positions_tolerance, weld_tolerance,
};
pub use reader::{
    parse_glb_chunks, read_glb, read_glb_file, read_glb_with_hooks, DracoPrimitiveInfo, GlbChunks,
    MeshoptBufferViewInfo, ReadHooks,
};
pub use types::{
    sniff_image_mime, AlphaMode, GlbError, ImageData, Material, MeshPrim, NormalTextureInfo,
    OcclusionTextureInfo, PbrMetallicRoughness, Sampler, Scene, Texture, TextureInfo,
    TextureTransform,
};
pub use writer::{
    collect_scene_extensions, pad4, write_extensions_list, write_glb, write_glb_file,
    write_glb_raw, write_glb_to_writer, write_scene_assets_json,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_json_roundtrip_and_escapes() {
        let src = br#"{"a":123,"b":-4.5e2,"c":"hello\n\"world\"\u0041","d":[true,false,null]}"#;
        let v = parse_json(src).unwrap();
        assert_eq!(v.get_u32("a"), Some(123));
        assert_eq!(v.get_f64("b"), Some(-450.0));
        assert_eq!(v.get_str("c"), Some("hello\n\"world\"A"));
        let s = v.to_json_string();
        let v2 = parse_json(s.as_bytes()).unwrap();
        assert_eq!(v, v2);
    }

    #[test]
    fn test_mime_sniffing_fixes_mislabeled() {
        let png = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0];
        let jpg = [0xFF, 0xD8, 0xFF, 0xE0, 0, 0];
        let ktx2 = [
            0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
        ];
        assert_eq!(sniff_image_mime(&png, Some("image/ktx2")), "image/png");
        assert_eq!(sniff_image_mime(&jpg, Some("image/ktx2")), "image/jpeg");
        assert_eq!(sniff_image_mime(&ktx2, Some("image/png")), "image/ktx2");
    }

    #[test]
    fn test_glb_roundtrip_and_ops() {
        let mut scene = Scene::default();
        scene.materials.push(Material {
            name: Some("mat0".into()),
            unlit: true,
            ..Default::default()
        });
        // Two primitives sharing mat0 with duplicate seam vertices
        let p1 = MeshPrim {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: Some(vec![[0.0, 0.0, 1.0]; 3]),
            uvs: Some(vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            colors: None,
            indices: vec![0, 1, 2],
            material_idx: 0,
        };
        let p2 = MeshPrim {
            positions: vec![[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [-0.0, 1.0, 0.0]],
            normals: Some(vec![[0.0, 0.0, 1.0]; 3]),
            uvs: Some(vec![[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
            colors: None,
            indices: vec![0, 1, 2],
            material_idx: 0,
        };
        scene.primitives.push(p1);
        scene.primitives.push(p2);

        scene.join_by_material();
        assert_eq!(scene.primitives.len(), 1);
        assert_eq!(scene.primitives[0].positions.len(), 6);

        let removed = scene.weld_exact();
        assert_eq!(removed, 2);
        assert_eq!(scene.primitives[0].positions.len(), 4);
        assert_eq!(scene.primitives[0].indices.len(), 6);

        let bytes = write_glb(&scene).unwrap();
        let decoded = read_glb(&bytes).unwrap();
        assert_eq!(decoded.primitives.len(), 1);
        assert_eq!(decoded.primitives[0].positions.len(), 4);
        assert_eq!(decoded.primitives[0].indices, vec![0, 1, 2, 1, 3, 2]);
        assert!(decoded.materials[0].unlit);
    }

    #[test]
    fn test_weld_tolerance_seams() {
        let mut prim = MeshPrim {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                // Slightly perturbed seam copies (Draco quantization drift ~1e-4)
                [1.00005, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.00004, 0.0],
            ],
            normals: None,
            uvs: Some(vec![
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [0.0, 1.0],
            ]),
            colors: None,
            indices: vec![0, 1, 2, 3, 4, 5],
            material_idx: 0,
        };
        let removed = weld_tolerance(&mut prim, 1e-3);
        assert_eq!(removed, 2);
        assert_eq!(prim.positions.len(), 4);
        assert_eq!(prim.indices, vec![0, 1, 2, 1, 3, 2]);
    }

    #[test]
    fn test_compact_prim() {
        let mut prim = MeshPrim {
            positions: vec![
                [9.0, 9.0, 9.0], // unused
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [8.0, 8.0, 8.0], // unused
                [0.0, 1.0, 0.0],
            ],
            normals: None,
            uvs: None,
            colors: None,
            indices: vec![1, 2, 4, 2, 2, 4], // second tri degenerate
            material_idx: 0,
        };
        let removed = compact_prim(&mut prim);
        assert_eq!(removed, 2);
        assert_eq!(prim.positions.len(), 3);
        assert_eq!(prim.indices, vec![0, 1, 2]);
    }
}
