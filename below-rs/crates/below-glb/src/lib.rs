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
    close_part_gaps, compact_prim, ensure_normals, join_by_material, join_primitives_by_material, weld_exact,
    weld_positions_tolerance, weld_tolerance, ADDED_NORMAL_BITS,
};
pub use reader::{
    parse_glb_chunks, read_glb, read_glb_file, read_glb_with_hooks, DracoPrimitiveInfo, GlbChunks,
    MeshoptBufferViewInfo, ReadHooks,
};
pub use types::{
    sniff_image_mime, AlphaMode, GlbError, ImageData, Material, MeshPrim, NormalTextureInfo,
    OcclusionTextureInfo, PbrMetallicRoughness, PositionGrid, Sampler, Scene, Texture, TextureInfo,
    TextureTransform,
};
pub use writer::{
    collect_scene_extensions, pad4, write_extensions_list, write_glb, write_glb_file,
    write_asset_json, write_glb_raw, write_glb_to_writer, write_scene_assets_json,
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

    #[test]
    fn test_close_part_gaps_only_joins_hairline_gaps_between_parts() {
        let strip = |dy: f32, material_idx| MeshPrim {
            positions: vec![[0.0, dy, 0.0], [10.0, dy, 0.0], [0.0, dy + 5.0, 0.0], [10.0, dy + 5.0, 0.0]],
            normals: None,
            uvs: None,
            colors: None,
            indices: vec![0, 1, 2, 2, 1, 3],
            material_idx,
        };
        let mut scene = Scene::default();
        scene.primitives = vec![strip(0.0, 0), strip(5.00001, 1), strip(10.01, 2)];
        assert_eq!(scene.close_part_gaps(), 2);
        assert_eq!(scene.primitives[1].positions[0], scene.primitives[0].positions[2]);
        assert_eq!(scene.primitives[1].positions[1], scene.primitives[0].positions[3]);
        // A gap of 10 mm is part of the model.
        assert_eq!(scene.primitives[2].positions, strip(10.01, 2).positions);
        assert_eq!(scene.close_part_gaps(), 0);
    }

    #[test]
    fn test_close_part_gaps_pairs_exact_copies_first_and_never_folds() {
        // The second part has a point 0.6 mm from a corner of the first, listed before that corner's
        // exact copy. Moving it there would fold the triangle.
        let part = |positions: Vec<[f32; 3]>, material_idx| MeshPrim {
            positions,
            normals: None,
            uvs: None,
            colors: None,
            indices: vec![0, 1, 2],
            material_idx,
        };
        let first = vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 5.0, 0.0]];
        let second = vec![[10.0006, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, -5.0, 0.0]];
        let mut scene = Scene::default();
        scene.primitives = vec![part(first.clone(), 0), part(second.clone(), 1)];
        assert_eq!(scene.close_part_gaps(), 0);
        assert_eq!(scene.primitives[0].positions, first);
        assert_eq!(scene.primitives[1].positions, second);
    }

    #[test]
    fn test_ensure_normals_shared_edge_and_neg_zero() {
        // Two primitives sharing edge (0,0,0) -> (0,0,1), tilted at different angles & areas:
        // Prim 0: horizontal right triangle in XZ plane (y=0), normal (0, 1, 0), 2*area = 1.0
        // Prim 1: vertical right triangle in YZ plane (x=0), normal (1, 0, 0), 2*area = 2.0
        // Shared edge vertices use -0.0 in Prim 1 to verify -0.0 == +0.0 matching.
        let mut scene = Scene::default();
        scene.materials.push(Material::default());
        scene.materials.push(Material::default());

        let p0 = MeshPrim {
            positions: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
            normals: None,
            uvs: None,
            colors: None,
            indices: vec![0, 1, 2],
            material_idx: 0,
        };
        let p1 = MeshPrim {
            positions: vec![[-0.0, -0.0, -0.0], [-0.0, 2.0, -0.0], [-0.0, -0.0, 1.0]],
            normals: None,
            uvs: None,
            colors: None,
            indices: vec![0, 1, 2],
            material_idx: 1,
        };
        scene.primitives.push(p0);
        scene.primitives.push(p1);

        scene.ensure_normals();

        let n0 = scene.primitives[0].normals.as_ref().expect("prim 0 normals");
        let n1 = scene.primitives[1].normals.as_ref().expect("prim 1 normals");
        assert_eq!(n0.len(), 3);
        assert_eq!(n1.len(), 3);

        // Shared edge vertices: p0[0] == p1[0] == (0,0,0) and p0[1] == p1[2] == (0,0,1).
        // Area-weighted sum = (0, 1, 0) + (2, 0, 0) = (2, 1, 0) -> unit (2/sqrt(5), 1/sqrt(5), 0).
        let inv = 1.0f32 / 5.0f32.sqrt();
        let expected_shared = [2.0 * inv, 1.0 * inv, 0.0];
        assert_eq!(n0[0], n1[0], "shared vertex (0,0,0) must have identical normal across prims");
        assert_eq!(n0[1], n1[2], "shared vertex (0,0,1) must have identical normal across prims");
        for c in 0..3 {
            assert!((n0[0][c] - expected_shared[c]).abs() < 1e-6);
            assert!((n0[1][c] - expected_shared[c]).abs() < 1e-6);
        }
        // Unshared vertices keep pure face normals.
        assert_eq!(n0[2], [0.0, 1.0, 0.0]);
        assert_eq!(n1[1], [1.0, 0.0, 0.0]);
    }

    #[test]
    fn test_ensure_normals_preserves_existing_and_zero_fallback() {
        let mut scene = Scene::default();
        scene.materials.push(Material::default());
        scene.materials.push(Material::default());

        // Prim 0 already has explicit source normals (intentionally unusual values to prove untouched).
        let custom = vec![[0.25, -0.5, 0.75], [-0.1, 0.2, -0.3], [0.6, 0.8, 0.0]];
        let p0 = MeshPrim {
            positions: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
            normals: Some(custom.clone()),
            uvs: None,
            colors: None,
            indices: vec![0, 1, 2],
            material_idx: 0,
        };
        // Prim 1 has no normals: shares edge with Prim 0 AND contains a degenerate zero-area triangle.
        let p1 = MeshPrim {
            positions: vec![
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                // Degenerate collinear triangle
                [5.0, 5.0, 5.0],
                [6.0, 5.0, 5.0],
                [7.0, 5.0, 5.0],
            ],
            normals: None,
            uvs: None,
            colors: None,
            indices: vec![0, 1, 2, 3, 4, 5],
            material_idx: 1,
        };
        scene.primitives.push(p0);
        scene.primitives.push(p1);

        scene.ensure_normals();

        // Source normals on Prim 0 must be completely unchanged.
        assert_eq!(scene.primitives[0].normals.as_ref().unwrap(), &custom);

        // Prim 1 shared vertices got smooth normals blending Prim 0 (0,1,0) + Prim 1 (1,0,0) = (1,1,0)/sqrt(2).
        let n1 = scene.primitives[1].normals.as_ref().expect("prim 1 normals");
        let s = std::f32::consts::FRAC_1_SQRT_2;
        assert!((n1[0][0] - s).abs() < 1e-6 && (n1[0][1] - s).abs() < 1e-6 && n1[0][2].abs() < 1e-6);
        assert!((n1[2][0] - s).abs() < 1e-6 && (n1[2][1] - s).abs() < 1e-6 && n1[2][2].abs() < 1e-6);

        // Zero-area triangle falls back cleanly to [0, 1, 0] with zero NaNs.
        for i in 3..6 {
            assert_eq!(n1[i], [0.0, 1.0, 0.0]);
            assert!(n1[i].iter().all(|v| v.is_finite()));
        }
    }

    fn glb(json: &str) -> Vec<u8> {
        let mut json = json.as_bytes().to_vec();
        json.resize(json.len().next_multiple_of(4), b' ');
        let mut out = b"glTF".to_vec();
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(20 + json.len() as u32).to_le_bytes());
        out.extend_from_slice(&(json.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&json);
        out
    }

    #[test]
    fn credits_survive_reading_and_writing() {
        let source = glb(
            r#"{"asset":{"version":"2.0","copyright":"2023 A. Diver","extras":{"author":"Åsa \"Deep\" Berg","license":"CC-BY-4.0","year":2023,"tags":["wreck",true,null]}}}"#,
        );
        let scene = read_glb(&source).unwrap();
        let again = read_glb(&write_glb(&scene).unwrap()).unwrap();
        assert_eq!(again.asset_copyright.as_deref(), Some("2023 A. Diver"));
        assert_eq!(again.asset_extras, scene.asset_extras);
        let extras = again.asset_extras.as_ref().unwrap();
        assert_eq!(extras.get_str("author"), Some("Åsa \"Deep\" Berg"));
        assert_eq!(extras.get_f64("year"), Some(2023.0));

        let credits = parse_json(again.credits_json().unwrap().as_bytes()).unwrap();
        assert_eq!(credits.get_str("license"), Some("CC-BY-4.0"));
        assert_eq!(credits.get_str("copyright"), Some("2023 A. Diver"));
    }

    #[test]
    fn webp_textures_are_kept_and_unknown_kinds_refused() {
        let file = |ext: &str| {
            glb(&format!(
                r#"{{"asset":{{"version":"2.0"}},"images":[{{"uri":"a.webp","mimeType":"image/webp"}}],"textures":[{{"extensions":{{"{ext}":{{"source":0}}}}}}]}}"#
            ))
        };
        let scene = read_glb(&file("EXT_texture_webp")).unwrap();
        assert_eq!(scene.textures[0].source, Some(0));
        let written = write_glb(&scene).unwrap();
        assert_eq!(read_glb(&written).unwrap().textures[0].source, Some(0));
        let text = String::from_utf8_lossy(&written);
        assert!(text.contains(r#""extensionsRequired":["EXT_texture_webp"]"#));

        let error = read_glb(&file("EXT_texture_avif")).unwrap_err().to_string();
        assert!(error.contains("EXT_texture_avif"), "{error}");
    }

    #[test]
    fn specular_glossiness_materials_keep_their_texture() {
        let scene = read_glb(&glb(
            r#"{"asset":{"version":"2.0"},"images":[{"uri":"a.png"}],"textures":[{"source":0}],"materials":[{"extensions":{"KHR_materials_pbrSpecularGlossiness":{"diffuseFactor":[0.5,1,1,1],"diffuseTexture":{"index":0},"glossinessFactor":0.25}}}]}"#,
        ))
        .unwrap();
        let pbr = &scene.materials[0].pbr;
        assert_eq!(pbr.base_color_texture.as_ref().map(|t| t.index), Some(0));
        assert_eq!(pbr.base_color_factor, [0.5, 1.0, 1.0, 1.0]);
        assert_eq!((pbr.metallic_factor, pbr.roughness_factor), (0.0, 0.75));
    }

    #[test]
    fn the_centre_viewers_use_is_recorded_once() {
        // A 2 x 2 x 6 part turned 45 degrees about y, and one that is not turned. The turned one's
        // box reaches (2 + 6) / 2 * sin 45 = 2.828 either side of x = 10.
        let source = glb(
            r#"{"asset":{"version":"2.0","extras":{"author":"A"}},"scene":0,"scenes":[{"nodes":[0,1]}],
            "nodes":[{"mesh":0,"translation":[10,0,0],"rotation":[0,0.3826834323650898,0,0.9238795325112867]},{"mesh":0}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
            "accessors":[{"componentType":5126,"type":"VEC3","count":0,"min":[-1,-1,-3],"max":[1,1,3]}]}"#,
        );
        let mut scene = read_glb(&source).unwrap();
        scene.record_centre(2.0);
        let at = |s: &Scene| -> Vec<f64> {
            let extras = s.asset_extras.as_ref().unwrap();
            assert_eq!(extras.get_str("author"), Some("A"));
            extras.get_array("belowCentre").unwrap().iter().filter_map(|n| n.as_f64()).collect()
        };
        let x = (-1.0 + 10.0 + 8.0 / 2.0 * std::f64::consts::FRAC_1_SQRT_2) / 2.0 * 2.0;
        assert!((at(&scene)[0] - x).abs() < 1e-9 && at(&scene)[1].abs() < 1e-9 && at(&scene)[2].abs() < 1e-9);
        // Packing the output again keeps the first source's centre.
        scene.viewer_centre = Some([1.0, 2.0, 3.0]);
        let before = at(&scene);
        scene.record_centre(1.0);
        assert_eq!(at(&scene), before);
    }
}
