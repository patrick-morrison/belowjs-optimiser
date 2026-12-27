//! Core execution pipelines for `below` CLI (`info`, `pack`, `tile`, `untile`).

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::time::Instant;

use below_3tz::{
    ArchiveWriteOptions, Bounds3, DecodedTilePrim, EncodedTile, HlodOptions, PrimSlice,
    SelectOptions, SelectedTile, SimplifiedTile, SourcePrim, SourceTexture, TextureMode,
    TileCodec, TileProcessor, TileTextureRef, Tileset, TilesetSource, build_hlod_tiles,
    compact_slice, compute_slices_bounds, md5, md5_hex, normalize_3tz_path, resolve_tile_uri,
    untile_parallel, write_hlod_to_3tz,
};
use below_draco::{
    AttributeData, AttributeType, DracoAttribute, DracoMesh, EncodeOptions as DracoEncodeOptions,
    EncodingMethod as DracoEncodingMethod, decode_mesh as draco_decode_mesh,
    encode_mesh as draco_encode_mesh,
};
use below_glb::{
    ADDED_NORMAL_BITS, AlphaMode, DracoPrimitiveInfo, GlbError, ImageData, Material, MeshPrim, MeshoptBufferViewInfo,
    NormalTextureInfo, OcclusionTextureInfo, PbrMetallicRoughness, PositionGrid, ReadHooks, Sampler, Scene,
    Texture, TextureInfo, collect_scene_extensions, pad4, parse_glb_chunks, parse_json,
    read_glb_with_hooks, sniff_image_mime, write_extensions_list, write_glb_file, write_glb_raw,
    write_glb_to_writer, write_asset_json, write_scene_assets_json,
};
use below_meshopt::{
    Filter, QuantizeOptions, decode_index_buffer_bytes, decode_index_sequence_bytes,
    decode_vertex_buffer, write_glb_quantized, write_glb_quantized_file,
};
use below_simplify::{SimplifyOptions, simplify_escalating};

use crate::args::DracoPreset;
use crate::image_dec::detect_mime;
use crate::ktx_enc::{KtxEncodeConfig, TextureEncodeInput, encode_textures_parallel, is_encodable};

pub fn format_bytes(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{:.2} MB", bytes as f64 / (1024.0 * 1024.0))
    }
}

pub fn format_num(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

fn mime_to_ext(mime: &str) -> &'static str {
    match mime {
        "image/ktx2" => "ktx2",
        "image/png" => "png",
        "image/jpeg" => "jpg",
        "image/webp" => "webp",
        _ => "bin",
    }
}

fn attr_to_vec3(attr: &DracoAttribute, count: usize) -> Result<Vec<[f32; 3]>, GlbError> {
    let nc = attr.num_components as usize;
    if nc < 3 {
        return Err(GlbError::InvalidGltf(format!(
            "Draco VEC3 attribute has only {nc} components"
        )));
    }
    let mut out = Vec::with_capacity(count);
    match &attr.data {
        AttributeData::F32(v) => {
            for i in 0..count {
                let o = i * nc;
                out.push([v[o], v[o + 1], v[o + 2]]);
            }
        }
        AttributeData::I8(v) => {
            let scale = if attr.normalized { 1.0 / 127.0 } else { 1.0 };
            for i in 0..count {
                let o = i * nc;
                out.push([
                    (v[o] as f32 * scale).max(-1.0),
                    (v[o + 1] as f32 * scale).max(-1.0),
                    (v[o + 2] as f32 * scale).max(-1.0),
                ]);
            }
        }
        AttributeData::U8(v) => {
            let scale = if attr.normalized { 1.0 / 255.0 } else { 1.0 };
            for i in 0..count {
                let o = i * nc;
                out.push([v[o] as f32 * scale, v[o + 1] as f32 * scale, v[o + 2] as f32 * scale]);
            }
        }
        AttributeData::I16(v) => {
            let scale = if attr.normalized { 1.0 / 32767.0 } else { 1.0 };
            for i in 0..count {
                let o = i * nc;
                out.push([
                    (v[o] as f32 * scale).max(-1.0),
                    (v[o + 1] as f32 * scale).max(-1.0),
                    (v[o + 2] as f32 * scale).max(-1.0),
                ]);
            }
        }
        AttributeData::U16(v) => {
            let scale = if attr.normalized { 1.0 / 65535.0 } else { 1.0 };
            for i in 0..count {
                let o = i * nc;
                out.push([v[o] as f32 * scale, v[o + 1] as f32 * scale, v[o + 2] as f32 * scale]);
            }
        }
        _ => {
            return Err(GlbError::InvalidGltf(
                "Unsupported Draco VEC3 attribute data type".into(),
            ));
        }
    }
    Ok(out)
}

fn attr_to_vec2(attr: &DracoAttribute, count: usize) -> Result<Vec<[f32; 2]>, GlbError> {
    let nc = attr.num_components as usize;
    if nc < 2 {
        return Err(GlbError::InvalidGltf(format!(
            "Draco VEC2 attribute has only {nc} components"
        )));
    }
    let mut out = Vec::with_capacity(count);
    match &attr.data {
        AttributeData::F32(v) => {
            for i in 0..count {
                let o = i * nc;
                out.push([v[o], v[o + 1]]);
            }
        }
        AttributeData::U16(v) => {
            let scale = if attr.normalized { 1.0 / 65535.0 } else { 1.0 };
            for i in 0..count {
                let o = i * nc;
                out.push([v[o] as f32 * scale, v[o + 1] as f32 * scale]);
            }
        }
        AttributeData::U8(v) => {
            let scale = if attr.normalized { 1.0 / 255.0 } else { 1.0 };
            for i in 0..count {
                let o = i * nc;
                out.push([v[o] as f32 * scale, v[o + 1] as f32 * scale]);
            }
        }
        _ => {
            return Err(GlbError::InvalidGltf(
                "Unsupported Draco VEC2 attribute data type".into(),
            ));
        }
    }
    Ok(out)
}

fn attr_to_vec4(attr: &DracoAttribute, count: usize) -> Result<Vec<[f32; 4]>, GlbError> {
    let nc = attr.num_components as usize;
    if nc < 3 {
        return Err(GlbError::InvalidGltf(format!(
            "Draco COLOR attribute has only {nc} components"
        )));
    }
    let mut out = Vec::with_capacity(count);
    match &attr.data {
        AttributeData::F32(v) => {
            for i in 0..count {
                let o = i * nc;
                let a = if nc >= 4 { v[o + 3] } else { 1.0 };
                out.push([v[o], v[o + 1], v[o + 2], a]);
            }
        }
        AttributeData::U8(v) => {
            let scale = 1.0 / 255.0;
            for i in 0..count {
                let o = i * nc;
                let a = if nc >= 4 { v[o + 3] as f32 * scale } else { 1.0 };
                out.push([
                    v[o] as f32 * scale,
                    v[o + 1] as f32 * scale,
                    v[o + 2] as f32 * scale,
                    a,
                ]);
            }
        }
        AttributeData::U16(v) => {
            let scale = 1.0 / 65535.0;
            for i in 0..count {
                let o = i * nc;
                let a = if nc >= 4 { v[o + 3] as f32 * scale } else { 1.0 };
                out.push([
                    v[o] as f32 * scale,
                    v[o + 1] as f32 * scale,
                    v[o + 2] as f32 * scale,
                    a,
                ]);
            }
        }
        _ => {
            return Err(GlbError::InvalidGltf(
                "Unsupported Draco COLOR attribute data type".into(),
            ));
        }
    }
    Ok(out)
}

fn preset_to_draco_options(preset: DracoPreset) -> DracoEncodeOptions {
    DracoEncodeOptions {
        method: if preset.is_edgebreaker() {
            DracoEncodingMethod::Edgebreaker
        } else {
            DracoEncodingMethod::Sequential
        },
        quantize_position: preset.pos_bits(),
        quantize_normal: preset.normal_bits(),
        quantize_texcoord: preset.uv_bits(),
        quantize_color: preset.color_bits(),
        quantize_generic: 10,
        position_box: None,
        compress_sequential_indices: true,
    }
}

fn flatten_vec3(src: &[[f32; 3]]) -> Vec<f32> {
    let mut out = Vec::with_capacity(src.len() * 3);
    for v in src {
        out.extend_from_slice(v);
    }
    out
}

fn flatten_vec2(src: &[[f32; 2]]) -> Vec<f32> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for v in src {
        out.extend_from_slice(v);
    }
    out
}

fn flatten_vec4(src: &[[f32; 4]]) -> Vec<f32> {
    let mut out = Vec::with_capacity(src.len() * 4);
    for v in src {
        out.extend_from_slice(v);
    }
    out
}

struct EncodedDracoPrim {
    bytes: Vec<u8>,
    num_verts: usize,
    num_indices: usize,
    pos_min: [f32; 3],
    pos_max: [f32; 3],
    attrs: Vec<(&'static str, u32)>,
    material_idx: usize,
}

fn encode_prim_draco(prim: &MeshPrim, opts: &DracoEncodeOptions) -> Result<EncodedDracoPrim, String> {
    let (pos_min, pos_max) = prim.bounds().unwrap_or(([0.0; 3], [0.0; 3]));
    let mut attrs_vec = Vec::with_capacity(4);
    let mut attr_map: Vec<(&'static str, u32)> = Vec::with_capacity(4);

    attrs_vec.push(DracoAttribute::position(flatten_vec3(&prim.positions), 0));
    attr_map.push(("POSITION", 0));

    if let Some(ref norms) = prim.normals {
        attrs_vec.push(DracoAttribute::normal(flatten_vec3(norms), 1));
        attr_map.push(("NORMAL", 1));
    }
    if let Some(ref uvs) = prim.uvs {
        attrs_vec.push(DracoAttribute::texcoord(flatten_vec2(uvs), 2));
        attr_map.push(("TEXCOORD_0", 2));
    }
    if let Some(ref cols) = prim.colors {
        attrs_vec.push(DracoAttribute::color(flatten_vec4(cols), 4, 3));
        attr_map.push(("COLOR_0", 3));
    }

    let dmesh = DracoMesh {
        num_points: prim.positions.len() as u32,
        indices: prim.indices.clone(),
        attributes: attrs_vec,
    };
    let bytes = draco_encode_mesh(&dmesh, opts).map_err(|e| e.to_string())?;
    Ok(EncodedDracoPrim {
        bytes,
        num_verts: prim.positions.len(),
        num_indices: prim.indices.len(),
        pos_min,
        pos_max,
        attrs: attr_map,
        material_idx: prim.material_idx,
    })
}

/// Write a `Scene` as a single-pass GLB 2.0 using 100% pure-Rust `KHR_draco_mesh_compression`.
/// Supports BOTH external shared image URIs (for `.3tz` tiles) and embedded KTX2/PNG/JPEG images.
pub fn write_glb_draco_to_writer<W: std::io::Write>(
    scene: &Scene,
    mut enc_opts: DracoEncodeOptions,
    grid: PositionGrid,
    parallel_prims: bool,
    writer: &mut W,
) -> Result<(), String> {
    use std::fmt::Write as FmtWrite;

    enc_opts.position_box = Some((grid.origin, grid.size));
    let encoded_prims: Vec<EncodedDracoPrim> = if parallel_prims && scene.primitives.len() > 1 {
        let mut results: Vec<Result<EncodedDracoPrim, String>> = std::thread::scope(|s| {
            let handles: Vec<_> = scene
                .primitives
                .iter()
                .map(|p| s.spawn(|| encode_prim_draco(p, &enc_opts)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut out = Vec::with_capacity(results.len());
        for r in results.drain(..) {
            out.push(r?);
        }
        out
    } else {
        let mut out = Vec::with_capacity(scene.primitives.len());
        for p in &scene.primitives {
            out.push(encode_prim_draco(p, &enc_opts)?);
        }
        out
    };

    let mut bin: Vec<u8> = Vec::new();
    let mut bvs: Vec<(usize, usize)> = Vec::new(); // (byte_offset, byte_length)
    let mut prim_bvs: Vec<usize> = Vec::with_capacity(encoded_prims.len());

    for ep in &encoded_prims {
        let pad = pad4(bin.len()) - bin.len();
        bin.resize(bin.len() + pad, 0);
        let off = bin.len();
        bin.extend_from_slice(&ep.bytes);
        prim_bvs.push(bvs.len());
        bvs.push((off, ep.bytes.len()));
    }

    let mut image_bvs: Vec<Option<usize>> = Vec::with_capacity(scene.images.len());
    for img in &scene.images {
        if img.uri.is_none() && !img.data.is_empty() {
            let pad = pad4(bin.len()) - bin.len();
            bin.resize(bin.len() + pad, 0);
            let off = bin.len();
            bin.extend_from_slice(&img.data);
            image_bvs.push(Some(bvs.len()));
            bvs.push((off, img.data.len()));
        } else {
            image_bvs.push(None);
        }
    }
    let tail_pad = pad4(bin.len()) - bin.len();
    bin.resize(bin.len() + tail_pad, 0);

    let (ext_used, ext_req) = collect_scene_extensions(
        scene,
        &["KHR_draco_mesh_compression"],
        &["KHR_draco_mesh_compression"],
    );

    let mut json = String::with_capacity(4096);
    json.push('{');
    write_asset_json(scene, "below-rs/below-draco", &mut json);
    write_extensions_list(&mut json, &ext_used, &ext_req);
    json.push_str(r#","scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"primitives":["#);

    let mut accessors_json = String::with_capacity(2048);
    let mut acc_count = 0usize;

    for (pi, ep) in encoded_prims.iter().enumerate() {
        if pi > 0 {
            json.push(',');
        }
        json.push_str(r#"{"mode":4,"attributes":{"#);
        for (ai, &(name, _uid)) in ep.attrs.iter().enumerate() {
            if ai > 0 {
                json.push(',');
            }
            let acc_idx = acc_count;
            acc_count += 1;
            let _ = write!(&mut json, r#""{name}":{acc_idx}"#);

            if acc_idx > 0 {
                accessors_json.push(',');
            }
            match name {
                "POSITION" => {
                    let _ = write!(
                        &mut accessors_json,
                        r#"{{"componentType":5126,"count":{},"type":"VEC3","min":[{},{},{}],"max":[{},{},{}]}}"#,
                        ep.num_verts,
                        ep.pos_min[0],
                        ep.pos_min[1],
                        ep.pos_min[2],
                        ep.pos_max[0],
                        ep.pos_max[1],
                        ep.pos_max[2],
                    );
                }
                "NORMAL" => {
                    let _ = write!(
                        &mut accessors_json,
                        r#"{{"componentType":5126,"count":{},"type":"VEC3"}}"#,
                        ep.num_verts
                    );
                }
                "TEXCOORD_0" => {
                    let _ = write!(
                        &mut accessors_json,
                        r#"{{"componentType":5126,"count":{},"type":"VEC2"}}"#,
                        ep.num_verts
                    );
                }
                "COLOR_0" => {
                    let _ = write!(
                        &mut accessors_json,
                        r#"{{"componentType":5126,"count":{},"type":"VEC4"}}"#,
                        ep.num_verts
                    );
                }
                _ => {}
            }
        }
        let idx_acc = acc_count;
        acc_count += 1;
        if idx_acc > 0 {
            accessors_json.push(',');
        }
        let idx_ct = if ep.num_verts <= 65535 { 5123 } else { 5125 };
        let _ = write!(
            &mut accessors_json,
            r#"{{"componentType":{idx_ct},"count":{},"type":"SCALAR"}}"#,
            ep.num_indices
        );

        let _ = write!(&mut json, r#"}},"indices":{idx_acc}"#);
        if ep.material_idx < scene.materials.len() {
            let _ = write!(&mut json, r#","material":{}"#, ep.material_idx);
        }
        let _ = write!(
            &mut json,
            r#","extensions":{{"KHR_draco_mesh_compression":{{"bufferView":{},"attributes":{{"#,
            prim_bvs[pi]
        );
        for (ai, &(name, uid)) in ep.attrs.iter().enumerate() {
            if ai > 0 {
                json.push(',');
            }
            let _ = write!(&mut json, r#""{name}":{uid}"#);
        }
        json.push_str("}}}}");
    }

    json.push_str(r#"]}],"accessors":["#);
    json.push_str(&accessors_json);
    json.push_str(r#"],"bufferViews":["#);
    for (i, &(off, len)) in bvs.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        let _ = write!(&mut json, r#"{{"buffer":0,"byteOffset":{off},"byteLength":{len}}}"#);
    }
    let _ = write!(&mut json, r#"],"buffers":[{{"byteLength":{}}}]"#, bin.len());
    write_scene_assets_json(scene, &image_bvs, &mut json);
    json.push('}');

    write_glb_raw(&json, &bin, writer).map_err(|e| e.to_string())
}

/// Unified GLB reader supporting raw, `KHR_mesh_quantization`, `EXT_meshopt_compression`,
/// AND `KHR_draco_mesh_compression` (100% pure Rust)!
pub fn decode_glb_bytes(bytes: &[u8]) -> Result<Scene, String> {
    let meshopt_hook = |info: &MeshoptBufferViewInfo, src: &[u8]| -> Result<Vec<u8>, GlbError> {
        let filter = Filter::from_gltf_str(info.filter.as_deref())
            .map_err(|e| GlbError::InvalidGltf(e.to_string()))?;
        match info.mode.as_str() {
            "ATTRIBUTES" => decode_vertex_buffer(src, info.count, info.byte_stride, filter)
                .map_err(|e| GlbError::InvalidGltf(e.to_string())),
            "TRIANGLES" => decode_index_buffer_bytes(src, info.count, info.byte_stride)
                .map_err(|e| GlbError::InvalidGltf(e.to_string())),
            "INDICES" => decode_index_sequence_bytes(src, info.count, info.byte_stride)
                .map_err(|e| GlbError::InvalidGltf(e.to_string())),
            other => Err(GlbError::InvalidGltf(format!(
                "unknown EXT_meshopt_compression mode '{other}'"
            ))),
        }
    };
    let draco_hook = |info: &DracoPrimitiveInfo, src: &[u8]| -> Result<MeshPrim, GlbError> {
        let dmesh = draco_decode_mesh(src).map_err(|e| GlbError::InvalidGltf(e.to_string()))?;
        let count = dmesh.num_points as usize;

        let find_attr = |semantic: &str, fallback_ty: AttributeType| -> Option<&DracoAttribute> {
            info.attributes
                .iter()
                .find(|(name, _)| name == semantic)
                .and_then(|(_, uid)| dmesh.attribute_by_unique_id(*uid))
                .or_else(|| dmesh.attribute_by_type(fallback_ty))
        };

        let pos_attr = find_attr("POSITION", AttributeType::Position)
            .ok_or_else(|| GlbError::InvalidGltf("Draco mesh missing POSITION attribute".into()))?;
        let positions = attr_to_vec3(pos_attr, count)?;

        let normals = match find_attr("NORMAL", AttributeType::Normal) {
            Some(a) => Some(attr_to_vec3(a, count)?),
            None => None,
        };
        let uvs = match find_attr("TEXCOORD_0", AttributeType::TexCoord) {
            Some(a) => Some(attr_to_vec2(a, count)?),
            None => None,
        };
        let colors = match find_attr("COLOR_0", AttributeType::Color) {
            Some(a) => Some(attr_to_vec4(a, count)?),
            None => None,
        };

        Ok(MeshPrim {
            positions,
            normals,
            uvs,
            colors,
            indices: dmesh.indices,
            material_idx: info.material_idx,
        })
    };
    let hooks = ReadHooks {
        decode_meshopt: Some(&meshopt_hook),
        decode_draco: Some(&draco_hook),
    };
    read_glb_with_hooks(bytes, &hooks).map_err(|e| e.to_string())
}

pub fn read_glb_any(path: &Path) -> Result<(Scene, u64), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Failed reading {}: {e}", path.display()))?;
    let size = bytes.len() as u64;
    let scene = decode_glb_bytes(&bytes)?;
    Ok((scene, size))
}

/// Determine whether each image index in `scene.images` is sRGB (albedo/emissive) or linear (normal/MR/occlusion).
fn image_srgb_flags(scene: &Scene) -> Vec<bool> {
    let mut is_srgb = vec![false; scene.images.len()];
    let mut is_linear = vec![false; scene.images.len()];

    let mut mark = |tex_idx: usize, srgb: bool| {
        if let Some(tex) = scene.textures.get(tex_idx) {
            if let Some(img_idx) = tex.source {
                if img_idx < scene.images.len() {
                    if srgb {
                        is_srgb[img_idx] = true;
                    } else {
                        is_linear[img_idx] = true;
                    }
                }
            }
        }
    };

    for m in &scene.materials {
        if let Some(ref t) = m.pbr.base_color_texture {
            mark(t.index, true);
        }
        if let Some(ref t) = m.emissive_texture {
            mark(t.index, true);
        }
        if let Some(ref t) = m.normal_texture {
            mark(t.index, false);
        }
        if let Some(ref t) = m.pbr.metallic_roughness_texture {
            mark(t.index, false);
        }
        if let Some(ref t) = m.occlusion_texture {
            mark(t.index, false);
        }
    }

    (0..scene.images.len())
        .map(|i| is_srgb[i] || !is_linear[i])
        .collect()
}

/// Joint multi-primitive QEM simplification on a `below_glb::Scene` (zero cross-page cracks!).
fn simplify_scene_joint(scene: &mut Scene, target_tris: usize, error_limit: f32, threads: usize) -> f32 {
    let initial_tris = scene.total_triangles();
    if initial_tris <= target_tris || scene.primitives.is_empty() {
        return 0.0;
    }

    let limits: &[f32] = if error_limit > 0.02 {
        &[0.01, 0.02, error_limit]
    } else {
        &[error_limit]
    };

    let opts = SimplifyOptions {
        lock_border: true,
        permissive: true,
        uv_weight: 0.0, // seams are kept by topology; weighing UVs as well only costs shape
        page_weight: 100.0,
        strict_page_preservation: true,
        error_absolute: false,
        vertex_lock: None,
        threads,
    };

    if scene.primitives.len() == 1 {
        let p = &mut scene.primitives[0];
        let (new_idx, rel_err) =
            simplify_escalating(&p.positions, p.uvs.as_deref(), None, &p.indices, target_tris, limits, &opts);
        if !new_idx.is_empty() {
            p.indices = new_idx;
            below_glb::compact_prim(p);
        }
        return rel_err;
    }

    // Multi-primitive joint simplification (strict page preservation -> crossPage == 0).
    let total_v: usize = scene.primitives.iter().map(|p| p.positions.len()).sum();
    let total_i: usize = scene.primitives.iter().map(|p| p.indices.len()).sum();
    let mut positions = Vec::with_capacity(total_v);
    let mut uvs = Vec::with_capacity(total_v);
    let mut page_ids = Vec::with_capacity(total_v);
    let mut indices = Vec::with_capacity(total_i);
    let mut base_vertex = Vec::with_capacity(scene.primitives.len());

    for (k, p) in scene.primitives.iter().enumerate() {
        let base = positions.len() as u32;
        base_vertex.push(base);
        positions.extend_from_slice(&p.positions);
        if let Some(ref p_uvs) = p.uvs {
            uvs.extend_from_slice(p_uvs);
        } else {
            uvs.resize(uvs.len() + p.positions.len(), [0.0, 0.0]);
        }
        page_ids.resize(page_ids.len() + p.positions.len(), k as u32);
        for &idx in &p.indices {
            indices.push(idx + base);
        }
    }

    let (result_idx, rel_err) = simplify_escalating(
        &positions,
        Some(&uvs),
        Some(&page_ids),
        &indices,
        target_tris,
        limits,
        &opts,
    );

    let mut per_prim: Vec<Vec<u32>> = vec![Vec::new(); scene.primitives.len()];
    for tri in result_idx.chunks_exact(3) {
        let k = page_ids[tri[0] as usize] as usize;
        if page_ids[tri[1] as usize] as usize == k && page_ids[tri[2] as usize] as usize == k {
            let base = base_vertex[k];
            let dst = &mut per_prim[k];
            dst.push(tri[0] - base);
            dst.push(tri[1] - base);
            dst.push(tri[2] - base);
        }
    }

    let mut kept_prims = Vec::with_capacity(scene.primitives.len());
    for (mut p, new_idx) in scene.primitives.drain(..).zip(per_prim.into_iter()) {
        if new_idx.is_empty() {
            continue;
        }
        p.indices = new_idx;
        below_glb::compact_prim(&mut p);
        kept_prims.push(p);
    }
    scene.primitives = kept_prims;
    rel_err
}

/// Write a `Scene` with the requested codec (`None`, `Quantized`, `Meshopt`, `Draco`).
fn write_scene_with_codec(
    scene: &Scene,
    codec: TileCodec,
    preset: DracoPreset,
    added_normals: bool,
    output: &Path,
) -> Result<u64, String> {
    match codec {
        TileCodec::None => {
            write_glb_file(scene, output).map_err(|e| e.to_string())?;
        }
        TileCodec::Quantized => {
            let opts = QuantizeOptions::quantized_raw();
            write_glb_quantized_file(scene, &opts, output).map_err(|e| e.to_string())?;
        }
        TileCodec::Meshopt => {
            let opts = QuantizeOptions::meshopt();
            write_glb_quantized_file(scene, &opts, output).map_err(|e| e.to_string())?;
        }
        TileCodec::Draco => {
            let file = File::create(output).map_err(|e| e.to_string())?;
            let mut writer = BufWriter::with_capacity(1024 * 1024, file);
            let mut opts = preset_to_draco_options(preset);
            if added_normals {
                opts.quantize_normal = opts.quantize_normal.min(ADDED_NORMAL_BITS);
            }
            write_glb_draco_to_writer(scene, opts, PositionGrid::around(scene), true, &mut writer)?;
            use std::io::Write as _;
            writer.flush().map_err(|e| e.to_string())?;
        }
    }
    let meta = std::fs::metadata(output).map_err(|e| e.to_string())?;
    Ok(meta.len())
}

// ===========================================================================
// `below info`
// ===========================================================================

pub fn cmd_info(input: &Path) -> Result<(), String> {
    let t0 = Instant::now();
    let bytes = std::fs::read(input).map_err(|e| format!("Failed reading {}: {e}", input.display()))?;
    let file_size = bytes.len() as u64;
    let chunks = parse_glb_chunks(&bytes).map_err(|e| e.to_string())?;
    let root_json = parse_json(chunks.json).map_err(|e| e.to_string())?;
    let exts: Vec<String> = root_json
        .get("extensionsUsed")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();

    let scene = decode_glb_bytes(&bytes)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let name = input
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.glb");
    println!("\n{name} ({elapsed_ms:.1}ms)");
    println!("  Triangles:  {}", format_num(scene.total_triangles()));
    println!("  Vertices:   {}", format_num(scene.total_vertices()));
    println!("  Primitives: {}", scene.primitives.len());
    println!("  Materials:  {}", scene.materials.len());
    println!("  Textures:   {} ({} images)", scene.textures.len(), scene.images.len());
    for (i, img) in scene.images.iter().enumerate() {
        let actual = sniff_image_mime(&img.data, Some(&img.mime_type));
        println!(
            "    [{}] {} ({})",
            i,
            actual,
            format_bytes(img.data.len() as u64)
        );
    }
    if !exts.is_empty() {
        println!("  Extensions: {}", exts.join(", "));
    }
    if let Some((min, max)) = scene.bounds() {
        println!(
            "  Bounds:     [{:.3}, {:.3}, {:.3}] .. [{:.3}, {:.3}, {:.3}]",
            min[0], min[1], min[2], max[0], max[1], max[2]
        );
    }
    println!("  Size:       {}\n", format_bytes(file_size));
    Ok(())
}

// ===========================================================================
// `below pack`
// ===========================================================================

#[allow(clippy::too_many_arguments)]
pub fn cmd_pack(
    input: &Path,
    output: Option<PathBuf>,
    suffix: &str,
    simplify: bool,
    target_polygons: usize,
    scale: f32,
    codec: TileCodec,
    preset: DracoPreset,
    encode_ktx2: bool,
    ktx2_quality: u32,
    max_texture: u32,
    threads: usize,
) -> Result<(), String> {
    let t0 = Instant::now();
    let out_path = output.unwrap_or_else(|| {
        let stem = input
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model");
        input
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(format!("{stem}{suffix}.glb"))
    });

    let t_read0 = Instant::now();
    let (mut scene, input_size) = read_glb_any(input)?;
    let read_ms = t_read0.elapsed().as_secs_f64() * 1000.0;

    scene.record_centre(scale as f64);
    let adds_normals = scene.primitives.iter().all(|p| p.normals.is_none());

    let tris_before = scene.total_triangles();

    if (scale - 1.0).abs() > 1e-7 {
        for prim in &mut scene.primitives {
            for p in &mut prim.positions {
                p[0] *= scale;
                p[1] *= scale;
                p[2] *= scale;
            }
        }
    }

    // Overlap KTX2 texture encoding with geometry (join + weld + QEM simplify) across CPU cores!
    let srgb_flags = image_srgb_flags(&scene);
    let src_images = std::mem::take(&mut scene.images);
    let tex_inputs: Vec<TextureEncodeInput<'_>> = src_images
        .iter()
        .enumerate()
        .map(|(i, img)| TextureEncodeInput {
            bytes: &img.data,
            mime_type: &img.mime_type,
            is_srgb: srgb_flags[i],
        })
        .collect();

    let total_cores = if threads > 0 {
        threads
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    };
    let needs_ktx_work = tex_inputs.iter().any(|t| {
        let m = detect_mime(t.bytes).unwrap_or(t.mime_type);
        encode_ktx2 && is_encodable(m)
    });
    let geom_threads = if needs_ktx_work && total_cores >= 4 {
        (total_cores - tex_inputs.len().min(total_cores / 2)).max(2)
    } else {
        total_cores
    };

    let (welded, ops_ms, simp_ms, encoded_tex, ktx_ms) =
        std::thread::scope(|s| -> Result<_, String> {
            let encode = || {
                let tk0 = Instant::now();
                let res = encode_textures_parallel(
                    &tex_inputs,
                    KtxEncodeConfig {
                        enabled: encode_ktx2,
                        quality: ktx2_quality,
                        max_size: max_texture,
                        threads: total_cores,
                    },
                );
                (res, tk0.elapsed().as_secs_f64() * 1000.0)
            };
            // With one worker, textures come first: the two together only need more memory.
            let (ktx_handle, ktx_done) = if total_cores == 1 {
                (None, Some(encode()))
            } else {
                (Some(s.spawn(encode)), None)
            };

            let t_ops0 = Instant::now();
            scene.close_part_gaps();
            scene.join_by_material();
            let welded = scene.weld_exact();
            let ops_ms = t_ops0.elapsed().as_secs_f64() * 1000.0;

            let t_simp0 = Instant::now();
            if simplify && scene.total_triangles() > target_polygons {
                simplify_scene_joint(&mut scene, target_polygons, 0.05, geom_threads);
            }
            // From the simplified shape: normals picked from the full-detail one come out blotchy.
            scene.ensure_normals();
            let simp_ms = t_simp0.elapsed().as_secs_f64() * 1000.0;

            let (ktx_res, ktx_ms) = ktx_done
                .or_else(|| ktx_handle.map(|h| h.join().unwrap()))
                .unwrap();
            Ok((welded, ops_ms, simp_ms, ktx_res?, ktx_ms))
        })?;

    let mut ktx_enc = 0usize;
    let mut ktx_pass = 0usize;
    let mut final_images = src_images;
    for (img, res) in final_images.iter_mut().zip(encoded_tex.into_iter()) {
        if res.was_encoded {
            ktx_enc += 1;
        }
        if res.was_passthrough {
            ktx_pass += 1;
        }
        img.data = res.bytes;
        img.mime_type = res.mime_type;
    }
    scene.images = final_images;

    let t_write0 = Instant::now();
    scene.asset_generator = Some("below-rs/pack".to_string());
    let output_size = write_scene_with_codec(&scene, codec, preset, adds_normals, &out_path)?;
    let write_ms = t_write0.elapsed().as_secs_f64() * 1000.0;
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let tris_after = scene.total_triangles();
    let pct = if input_size > 0 {
        (1.0 - (output_size as f64 / input_size as f64)) * 100.0
    } else {
        0.0
    };
    println!(
        "✓ {} ({}, {:.1}% smaller) in {:.2}s",
        out_path.display(),
        format_bytes(output_size),
        pct,
        total_ms / 1000.0
    );
    println!(
        "  Tris: {} → {} | Welded: {} | KTX2: {} enc, {} pass | Codec: {:?}",
        format_num(tris_before),
        format_num(tris_after),
        format_num(welded),
        ktx_enc,
        ktx_pass,
        codec
    );
    println!(
        "  Timings: read={read_ms:.1}ms join+weld={ops_ms:.1}ms simp={simp_ms:.1}ms ktx2={ktx_ms:.1}ms write={write_ms:.1}ms"
    );
    Ok(())
}

// ===========================================================================
// `below tile`
// ===========================================================================

struct TileSceneMeta {
    materials: Vec<Material>,
    samplers: Vec<Sampler>,
    /// Unique deduplicated textures referenced by materials.
    textures: Vec<Texture>,
    /// Deduped unique images: `(uri, mime_type, bytes_for_embedded_mode)`.
    images: Vec<TileImageMeta>,
}

struct TileImageMeta {
    name: Option<String>,
    uri: String,
    mime_type: String,
    /// Only populated for `TextureMode::Embedded` (empty in `External` mode!).
    embedded_bytes: Vec<u8>,
}

struct BelowTileProcessor<'a> {
    meta: &'a TileSceneMeta,
    preset: DracoPreset,
    optimize_meshopt: bool,
}

impl<'a> BelowTileProcessor<'a> {
    fn build_tile_scene(
        &self,
        slices: &[PrimSlice],
        texture_mode: TextureMode,
    ) -> (Scene, Vec<usize>, Bounds3) {
        let mut tile_scene = Scene {
            asset_generator: Some("below-rs/below-3tz".to_string()),
            ..Default::default()
        };
        let mut mat_map: HashMap<usize, usize> = HashMap::new();
        let mut tex_map: HashMap<usize, usize> = HashMap::new();
        let mut img_map: HashMap<usize, usize> = HashMap::new();
        let mut sampler_map: HashMap<usize, usize> = HashMap::new();
        let mut used_img_ids: Vec<usize> = Vec::new();

        let mut map_sampler = |s_idx: usize, tile_scene: &mut Scene| -> usize {
            if let Some(&mapped) = sampler_map.get(&s_idx) {
                return mapped;
            }
            let mapped = tile_scene.samplers.len();
            if let Some(s) = self.meta.samplers.get(s_idx) {
                tile_scene.samplers.push(*s);
            } else {
                tile_scene.samplers.push(Sampler::default());
            }
            sampler_map.insert(s_idx, mapped);
            mapped
        };

        let mut map_tex = |t_idx: usize, tile_scene: &mut Scene| -> usize {
            if let Some(&mapped) = tex_map.get(&t_idx) {
                return mapped;
            }
            let src_tex = &self.meta.textures[t_idx];
            let mapped_sampler = src_tex.sampler.map(|si| map_sampler(si, tile_scene));
            let mapped_source = src_tex.source.map(|img_id| {
                if let Some(&mi) = img_map.get(&img_id) {
                    mi
                } else {
                    let mi = tile_scene.images.len();
                    let src_img = &self.meta.images[img_id];
                    let img_data = match texture_mode {
                        TextureMode::External => ImageData {
                            name: src_img.name.clone(),
                            mime_type: src_img.mime_type.clone(),
                            data: Vec::new(),
                            uri: Some(src_img.uri.clone()),
                        },
                        TextureMode::Embedded => ImageData {
                            name: src_img.name.clone(),
                            mime_type: src_img.mime_type.clone(),
                            data: src_img.embedded_bytes.clone(),
                            uri: None,
                        },
                    };
                    tile_scene.images.push(img_data);
                    img_map.insert(img_id, mi);
                    used_img_ids.push(img_id);
                    mi
                }
            });
            let mapped = tile_scene.textures.len();
            tile_scene.textures.push(Texture {
                name: src_tex.name.clone(),
                sampler: mapped_sampler,
                source: mapped_source,
            });
            tex_map.insert(t_idx, mapped);
            mapped
        };

        let mut map_mat = |m_idx: usize, tile_scene: &mut Scene| -> usize {
            if let Some(&mapped) = mat_map.get(&m_idx) {
                return mapped;
            }
            let mut m = self
                .meta
                .materials
                .get(m_idx)
                .cloned()
                .unwrap_or_default();
            if let Some(ref mut t) = m.pbr.base_color_texture {
                t.index = map_tex(t.index, tile_scene);
            }
            if let Some(ref mut t) = m.pbr.metallic_roughness_texture {
                t.index = map_tex(t.index, tile_scene);
            }
            if let Some(ref mut t) = m.normal_texture {
                t.index = map_tex(t.index, tile_scene);
            }
            if let Some(ref mut t) = m.occlusion_texture {
                t.index = map_tex(t.index, tile_scene);
            }
            if let Some(ref mut t) = m.emissive_texture {
                t.index = map_tex(t.index, tile_scene);
            }
            let mapped = tile_scene.materials.len();
            tile_scene.materials.push(m);
            mat_map.insert(m_idx, mapped);
            mapped
        };

        let mut bounds = Bounds3::EMPTY;
        for s in slices {
            for &p in &s.positions {
                bounds.expand_point(p);
            }
            let mat_idx = match s.material_id {
                Some(mid) => map_mat(mid, &mut tile_scene),
                None => {
                    if tile_scene.materials.is_empty() {
                        tile_scene.materials.push(Material::default());
                    }
                    0
                }
            };
            tile_scene.primitives.push(MeshPrim {
                positions: s.positions.clone(),
                normals: s.normals.clone(),
                uvs: s.uv0.clone(),
                colors: s.colors.clone(),
                indices: s.indices.clone(),
                material_idx: mat_idx,
            });
        }

        (tile_scene, used_img_ids, bounds)
    }
}

impl<'a> TileProcessor for BelowTileProcessor<'a> {
    fn simplify(
        &self,
        slices: Vec<PrimSlice>,
        target_tris: usize,
        error_limit: f32,
    ) -> Result<SimplifiedTile, String> {
        let total: usize = slices.iter().map(|s| s.tri_count()).sum();
        if total <= target_tris || slices.is_empty() {
            return Ok(SimplifiedTile {
                slices,
                world_error: 0.0,
            });
        }
        let bounds = compute_slices_bounds(&slices);
        let extent = bounds.max_extent().max(1e-12);
        let limits: &[f32] = if error_limit > 0.02 {
            &[0.01, 0.02, error_limit]
        } else {
            &[error_limit]
        };
        // Single-threaded inside each tile because the HLOD DAG already saturates all CPU cores!
        let opts = SimplifyOptions {
            lock_border: true,
            permissive: true,
            uv_weight: 0.0, // seams are kept by topology; weighing UVs as well only costs shape
            page_weight: 100.0,
            strict_page_preservation: true,
            error_absolute: false,
            vertex_lock: None,
            threads: 1,
        };

        if slices.len() == 1 {
            let s = &slices[0];
            let (new_idx, rel_err) =
                simplify_escalating(&s.positions, s.uv0.as_deref(), None, &s.indices, target_tris, limits, &opts);
            let out = if !new_idx.is_empty() {
                vec![compact_slice(s, &new_idx)]
            } else {
                slices
            };
            return Ok(SimplifiedTile {
                slices: out,
                world_error: (rel_err as f64) * extent,
            });
        }

        // Multi-primitive joint simplification (crossPage == 0, crack-free seams!).
        let total_v: usize = slices.iter().map(|s| s.positions.len()).sum();
        let total_i: usize = slices.iter().map(|s| s.indices.len()).sum();
        let mut positions = Vec::with_capacity(total_v);
        let mut uvs = Vec::with_capacity(total_v);
        let mut page_ids = Vec::with_capacity(total_v);
        let mut indices = Vec::with_capacity(total_i);
        let mut base_vertex = Vec::with_capacity(slices.len());

        for (k, s) in slices.iter().enumerate() {
            let base = positions.len() as u32;
            base_vertex.push(base);
            positions.extend_from_slice(&s.positions);
            if let Some(ref u) = s.uv0 {
                uvs.extend_from_slice(u);
            } else {
                uvs.resize(uvs.len() + s.positions.len(), [0.0, 0.0]);
            }
            page_ids.resize(page_ids.len() + s.positions.len(), k as u32);
            for &idx in &s.indices {
                indices.push(idx + base);
            }
        }

        let (result_idx, rel_err) = simplify_escalating(
            &positions,
            Some(&uvs),
            Some(&page_ids),
            &indices,
            target_tris,
            limits,
            &opts,
        );

        let mut per_slice: Vec<Vec<u32>> = vec![Vec::new(); slices.len()];
        for tri in result_idx.chunks_exact(3) {
            let k = page_ids[tri[0] as usize] as usize;
            if page_ids[tri[1] as usize] as usize == k && page_ids[tri[2] as usize] as usize == k {
                let base = base_vertex[k];
                let dst = &mut per_slice[k];
                dst.push(tri[0] - base);
                dst.push(tri[1] - base);
                dst.push(tri[2] - base);
            }
        }

        let mut out = Vec::with_capacity(slices.len());
        for (s, new_idx) in slices.iter().zip(per_slice.iter()) {
            if new_idx.is_empty() {
                continue;
            }
            out.push(compact_slice(s, new_idx));
        }
        if out.is_empty() {
            return Ok(SimplifiedTile {
                slices,
                world_error: 0.0,
            });
        }
        Ok(SimplifiedTile {
            slices: out,
            world_error: (rel_err as f64) * extent,
        })
    }

    fn encode_tile(
        &self,
        slices: &[PrimSlice],
        codec: TileCodec,
        texture_mode: TextureMode,
    ) -> Result<EncodedTile, String> {
        let (tile_scene, used_texture_ids, bounds) = self.build_tile_scene(slices, texture_mode);
        let glb_bytes = match codec {
            TileCodec::None => {
                let mut out = Vec::new();
                write_glb_to_writer(&tile_scene, &mut out).map_err(|e| e.to_string())?;
                out
            }
            TileCodec::Quantized => {
                let opts = QuantizeOptions { tile: true, ..QuantizeOptions::quantized_raw() };
                write_glb_quantized(&tile_scene, &opts).map_err(|e| e.to_string())?
            }
            TileCodec::Meshopt => {
                let opts = QuantizeOptions {
                    optimize_mesh: self.optimize_meshopt,
                    tile: true,
                    ..QuantizeOptions::meshopt()
                };
                write_glb_quantized(&tile_scene, &opts).map_err(|e| e.to_string())?
            }
            TileCodec::Draco => {
                let mut out = Vec::new();
                let grid = PositionGrid::aligned(&tile_scene, self.preset.pos_bits() as u32);
                let opts = preset_to_draco_options(self.preset);
                write_glb_draco_to_writer(&tile_scene, opts, grid, false, &mut out)?;
                out
            }
        };
        Ok(EncodedTile {
            glb_bytes,
            used_texture_ids,
            bounds,
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cmd_tile(
    input: &Path,
    output: Option<PathBuf>,
    codec: TileCodec,
    preset: DracoPreset,
    max_leaf_tris: usize,
    branch_factor: usize,
    texture_mode: TextureMode,
    encode_ktx2: bool,
    ktx2_quality: u32,
    threads: usize,
) -> Result<(), String> {
    let t0 = Instant::now();
    let out_path = output.unwrap_or_else(|| {
        let stem = input
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model");
        input
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(format!("{stem}.3tz"))
    });

    let t_read0 = Instant::now();
    let (mut scene, input_size) = read_glb_any(input)?;
    let read_ms = t_read0.elapsed().as_secs_f64() * 1000.0;

    scene.record_centre(1.0);

    scene.close_part_gaps();

    // Compute smooth area-weighted normals across the whole scene before spatial BVH splitting
    // so tile exports never show lighting seams along tile boundaries.
    scene.ensure_normals();

    let srgb_flags = image_srgb_flags(&scene);

    // Deduplicate source images by MD5 in parallel before encoding (zero duplicate KTX2 encodes or files!).
    let img_digests: Vec<[u8; 16]> = if scene.images.len() >= 2 {
        std::thread::scope(|s| {
            let handles: Vec<_> = scene
                .images
                .iter()
                .map(|img| s.spawn(move || md5(&img.data)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    } else {
        scene.images.iter().map(|img| md5(&img.data)).collect()
    };

    let mut unique_src_idx: Vec<usize> = Vec::new();
    let mut img_remap: Vec<usize> = vec![0; scene.images.len()];
    let mut by_md5: HashMap<[u8; 16], usize> = HashMap::new();
    for (i, &digest) in img_digests.iter().enumerate() {
        if let Some(&uid) = by_md5.get(&digest) {
            img_remap[i] = uid;
        } else {
            let uid = unique_src_idx.len();
            by_md5.insert(digest, uid);
            unique_src_idx.push(i);
            img_remap[i] = uid;
        }
    }

    // Remap textures to deduplicated unique image indices.
    let mut dedup_textures = scene.textures.clone();
    for tex in &mut dedup_textures {
        if let Some(src_i) = tex.source {
            if src_i < img_remap.len() {
                tex.source = Some(img_remap[src_i]);
            }
        }
    }

    // Determine predicted output MIME types & external URIs immediately so in `External` mode
    // KTX2 texture encoding runs COMPLETELY IN PARALLEL with LBVH + HLOD tile building!
    let tex_inputs: Vec<TextureEncodeInput<'_>> = unique_src_idx
        .iter()
        .map(|&si| TextureEncodeInput {
            bytes: &scene.images[si].data,
            mime_type: &scene.images[si].mime_type,
            is_srgb: srgb_flags[si],
        })
        .collect();

    let mut tile_images_meta: Vec<TileImageMeta> = Vec::with_capacity(unique_src_idx.len());
    for (uid, &si) in unique_src_idx.iter().enumerate() {
        let img = &scene.images[si];
        let actual_mime = detect_mime(&img.data).unwrap_or(&img.mime_type);
        let will_encode = encode_ktx2 && is_encodable(actual_mime);
        let final_mime = if will_encode || actual_mime == "image/ktx2" {
            "image/ktx2"
        } else {
            actual_mime
        };
        let ext = mime_to_ext(final_mime);
        tile_images_meta.push(TileImageMeta {
            name: img.name.clone().or_else(|| Some(format!("tex_{uid}"))),
            uri: format!("textures/tex_{uid}.{ext}"),
            mime_type: final_mime.to_string(),
            embedded_bytes: Vec::new(),
        });
    }

    let source_prims: Vec<SourcePrim<'_>> = scene
        .primitives
        .iter()
        .map(|p| SourcePrim {
            material_id: Some(p.material_idx),
            positions: &p.positions,
            normals: p.normals.as_deref(),
            uv0: p.uvs.as_deref(),
            uv1: None,
            colors: p.colors.as_deref(),
            indices: &p.indices,
        })
        .collect();

    let pos_bits = match codec {
        TileCodec::Draco => preset.pos_bits() as u32,
        TileCodec::Quantized | TileCodec::Meshopt => 16,
        TileCodec::None => 24,
    };
    let box_pad_factor = (1.5 / ((1u32 << pos_bits.clamp(8, 24)) as f64)).max(2e-6);

    let total_cores = if threads > 0 {
        threads
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    };

    let ktx_cfg = KtxEncodeConfig {
        enabled: encode_ktx2,
        quality: ktx2_quality,
        threads: total_cores,
        ..Default::default()
    };

    let (encoded_textures, ktx_ms, hlod) = if texture_mode == TextureMode::External {
        // Overlap KTX2 encoding with HLOD tiling!
        // Skip copying already-KTX2 payloads completely (0 ms / 0 MB copy for pass-through!).
        let meta = TileSceneMeta {
            materials: scene.materials.clone(),
            samplers: scene.samplers.clone(),
            textures: dedup_textures,
            images: tile_images_meta,
        };
        let needs_ktx_work = tex_inputs.iter().any(|t| {
            let m = detect_mime(t.bytes).unwrap_or(t.mime_type);
            encode_ktx2 && is_encodable(m)
        });
        let tile_threads = if needs_ktx_work && total_cores >= 4 {
            (total_cores - tex_inputs.len().min(total_cores / 2)).max(2)
        } else {
            total_cores
        };

        let hlod_opts = HlodOptions {
            max_leaf_triangles: max_leaf_tris,
            max_parent_triangles: max_leaf_tris,
            branch_factor,
            codec,
            texture_mode,
            box_pad_factor,
            threads: tile_threads,
            asset_extras: scene.credits_json(),
            ..Default::default()
        };
        let processor = BelowTileProcessor {
            meta: &meta,
            preset,
            optimize_meshopt: true,
        };

        if !needs_ktx_work {
            // Zero-copy KTX2 pass-through: skip encode_textures_parallel completely!
            let hlod = build_hlod_tiles(&source_prims, &processor, &hlod_opts)?;
            (None, 0.0f64, hlod)
        } else {
            std::thread::scope(|s| -> Result<_, String> {
                let ktx_handle = s.spawn(|| {
                    let tk0 = Instant::now();
                    let res = encode_textures_parallel(&tex_inputs, ktx_cfg);
                    (res, tk0.elapsed().as_secs_f64() * 1000.0)
                });
                let hlod_res = build_hlod_tiles(&source_prims, &processor, &hlod_opts);
                let (ktx_res, ktx_ms) = ktx_handle.join().unwrap();
                Ok((Some(ktx_res?), ktx_ms, hlod_res?))
            })?
        }
    } else {
        // Embedded mode needs KTX2 payloads inside every tile GLB before tiling starts.
        let tk0 = Instant::now();
        let encoded = encode_textures_parallel(&tex_inputs, ktx_cfg)?;
        let ktx_ms = tk0.elapsed().as_secs_f64() * 1000.0;
        for (meta_img, enc) in tile_images_meta.iter_mut().zip(encoded.iter()) {
            meta_img.embedded_bytes = enc.bytes.clone();
            meta_img.mime_type = enc.mime_type.clone();
        }
        let meta = TileSceneMeta {
            materials: scene.materials.clone(),
            samplers: scene.samplers.clone(),
            textures: dedup_textures,
            images: tile_images_meta,
        };
        let hlod_opts = HlodOptions {
            max_leaf_triangles: max_leaf_tris,
            max_parent_triangles: max_leaf_tris,
            branch_factor,
            codec,
            texture_mode,
            box_pad_factor,
            threads: total_cores,
            asset_extras: scene.credits_json(),
            ..Default::default()
        };
        let processor = BelowTileProcessor {
            meta: &meta,
            preset,
            optimize_meshopt: true,
        };
        let hlod = build_hlod_tiles(&source_prims, &processor, &hlod_opts)?;
        (Some(encoded), ktx_ms, hlod)
    };

    let (ktx_encoded, ktx_pass, source_textures): (usize, usize, Vec<SourceTexture<'_>>) =
        match encoded_textures.as_ref() {
            Some(enc_vec) => {
                let enc_n = enc_vec.iter().filter(|t| t.was_encoded).count();
                let pass_n = enc_vec.iter().filter(|t| t.was_passthrough).count();
                let list = enc_vec
                    .iter()
                    .enumerate()
                    .map(|(uid, enc)| {
                        let ext = mime_to_ext(&enc.mime_type);
                        SourceTexture {
                            uri: format!("textures/tex_{uid}.{ext}"),
                            bytes: &enc.bytes,
                        }
                    })
                    .collect();
                (enc_n, pass_n, list)
            }
            None => {
                // Zero-copy borrow directly from `scene.images`!
                let mut pass_n = 0usize;
                let list = unique_src_idx
                    .iter()
                    .enumerate()
                    .map(|(uid, &si)| {
                        let img = &scene.images[si];
                        let mime = detect_mime(&img.data).unwrap_or(&img.mime_type);
                        if mime == "image/ktx2" {
                            pass_n += 1;
                        }
                        let ext = mime_to_ext(mime);
                        SourceTexture {
                            uri: format!("textures/tex_{uid}.{ext}"),
                            bytes: &img.data,
                        }
                    })
                    .collect();
                (0, pass_n, list)
            }
        };

    let t_write0 = Instant::now();
    let file = File::create(&out_path)
        .map_err(|e| format!("Failed creating {}: {e}", out_path.display()))?;
    let mut writer = BufWriter::with_capacity(2 * 1024 * 1024, file);
    let astats = write_hlod_to_3tz(
        &hlod,
        &source_textures,
        texture_mode,
        &mut writer,
        ArchiveWriteOptions {
            require_tileset_json: true,
            force_zip64: false,
            threads: total_cores,
        },
    )
    .map_err(|e| format!("Failed writing .3tz: {e}"))?;
    use std::io::Write as _;
    writer.flush().map_err(|e| e.to_string())?;
    let write_ms = t_write0.elapsed().as_secs_f64() * 1000.0;
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let tile_bytes: usize = hlod.tile_glbs.iter().map(|(_, b)| b.len()).sum();
    let tex_bytes: usize = hlod
        .used_texture_ids
        .iter()
        .filter_map(|&id| source_textures.get(id))
        .map(|t| t.bytes.len())
        .sum();

    println!(
        "✓ {} ({}, {} tiles [L={} I={} d={}], {:?}) in {:.2}s",
        out_path.display(),
        format_bytes(astats.total_bytes),
        hlod.tile_glbs.len(),
        hlod.leaf_count,
        hlod.internal_count,
        hlod.max_depth,
        codec,
        total_ms / 1000.0
    );
    println!(
        "  Input: {} ({} tris) | Tiles: {} | Textures: {} ({} enc, {} pass)",
        format_bytes(input_size),
        format_num(hlod.source_triangles),
        format_bytes(tile_bytes as u64),
        format_bytes(tex_bytes as u64),
        ktx_encoded,
        ktx_pass
    );
    println!(
        "  Timings: read={read_ms:.1}ms ktx2={ktx_ms:.1}ms part={:.1}ms tiles={:.1}ms write+crc={write_ms:.1}ms",
        hlod.partition_ms, hlod.tiles_ms
    );
    Ok(())
}

// ===========================================================================
// `below untile`
// ===========================================================================

/// Carry full material metadata through `untile_parallel` via a thread-safe registry.
struct MaterialRegistry {
    list: std::sync::Mutex<(HashMap<String, usize>, Vec<Material>)>,
}

impl MaterialRegistry {
    fn new() -> Self {
        Self {
            list: std::sync::Mutex::new((HashMap::new(), Vec::new())),
        }
    }

    fn register(&self, key: &str, mat: Material) -> usize {
        let mut g = self.list.lock().unwrap();
        if let Some(&id) = g.0.get(key) {
            return id;
        }
        let id = g.1.len();
        g.0.insert(key.to_string(), id);
        g.1.push(mat);
        id
    }

    fn into_vec(self) -> Vec<Material> {
        self.list.into_inner().unwrap().1
    }
}

fn material_scalar_key(m: &Material) -> String {
    format!(
        "{:?}|{:.4},{:.4},{:.4},{:.4}|{:.4}|{:.4}|{:?}|{:.4}|{}|{}",
        m.name.as_deref().unwrap_or(""),
        m.pbr.base_color_factor[0],
        m.pbr.base_color_factor[1],
        m.pbr.base_color_factor[2],
        m.pbr.base_color_factor[3],
        m.pbr.metallic_factor,
        m.pbr.roughness_factor,
        m.alpha_mode,
        m.alpha_cutoff,
        m.double_sided as u8,
        m.unlit as u8
    )
}

fn extract_tex_ref(scene: &Scene, tex_idx: usize, tile_uri: &str) -> Option<TileTextureRef> {
    let tex = scene.textures.get(tex_idx)?;
    let img = scene.images.get(tex.source?)?;
    if let Some(ref uri) = img.uri {
        let resolved = resolve_tile_uri(tile_uri, uri);
        Some(TileTextureRef::External {
            uri: resolved,
            mime_type: img.mime_type.clone(),
        })
    } else if !img.data.is_empty() {
        let mime = sniff_image_mime(&img.data, Some(&img.mime_type));
        Some(TileTextureRef::Embedded {
            bytes: img.data.clone(),
            mime_type: mime,
        })
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cmd_untile(
    input: &Path,
    output: Option<PathBuf>,
    max_depth: Option<usize>,
    max_error: Option<f64>,
    weld: bool,
    weld_tolerance: Option<f32>,
    target_polygons: Option<usize>,
    codec: TileCodec,
    preset: DracoPreset,
    threads: usize,
) -> Result<(), String> {
    let t0 = Instant::now();
    let out_path = output.unwrap_or_else(|| {
        let stem = input
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("tileset");
        input
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(format!("{stem}-merged.glb"))
    });

    let (source, tileset_name) =
        TilesetSource::open(input).map_err(|e| format!("Failed opening {}: {e}", input.display()))?;
    let ts_bytes = source
        .read_entry(&tileset_name)
        .map_err(|e| format!("Failed reading {tileset_name}: {e}"))?;
    let tileset = Tileset::from_json_bytes(&ts_bytes)?;

    let mat_registry = MaterialRegistry::new();

    let untiled = untile_parallel(
        &tileset,
        SelectOptions {
            max_depth,
            max_error,
        },
        threads,
        |rel| source.read_entry(rel).map_err(|e| format!("Read {rel}: {e}")),
        |tile: &SelectedTile, glb_bytes: &[u8]| {
            let mut scene = decode_glb_bytes(glb_bytes)?;
            let src_prims = std::mem::take(&mut scene.primitives);
            let mut prims = Vec::with_capacity(src_prims.len());
            for p in src_prims {
                let mat = scene
                    .materials
                    .get(p.material_idx)
                    .cloned()
                    .unwrap_or_default();
                let mut textures = Vec::new();
                if let Some(ref ti) = mat.pbr.base_color_texture {
                    if let Some(tr) = extract_tex_ref(&scene, ti.index, &tile.uri) {
                        textures.push(("baseColor".to_string(), tr));
                    }
                }
                if let Some(ref ti) = mat.normal_texture {
                    if let Some(tr) = extract_tex_ref(&scene, ti.index, &tile.uri) {
                        textures.push(("normal".to_string(), tr));
                    }
                }
                if let Some(ref ti) = mat.pbr.metallic_roughness_texture {
                    if let Some(tr) = extract_tex_ref(&scene, ti.index, &tile.uri) {
                        textures.push(("metallicRoughness".to_string(), tr));
                    }
                }
                if let Some(ref ti) = mat.occlusion_texture {
                    if let Some(tr) = extract_tex_ref(&scene, ti.index, &tile.uri) {
                        textures.push(("occlusion".to_string(), tr));
                    }
                }
                if let Some(ref ti) = mat.emissive_texture {
                    if let Some(tr) = extract_tex_ref(&scene, ti.index, &tile.uri) {
                        textures.push(("emissive".to_string(), tr));
                    }
                }
                let mkey = material_scalar_key(&mat);
                let tag = mat_registry.register(&mkey, mat);
                prims.push(DecodedTilePrim {
                    material_key: mkey,
                    material_tag: tag,
                    textures,
                    positions: p.positions,
                    normals: p.normals,
                    uv0: p.uvs,
                    uv1: None,
                    colors: p.colors,
                    indices: p.indices,
                });
            }
            Ok(prims)
        },
    )?;

    let saved_mats = mat_registry.into_vec();

    let credits = below_glb::parse_json(&ts_bytes)
        .ok()
        .and_then(|root| root.get("asset")?.get("extras").cloned());

    // Build merged `below_glb::Scene`.
    let mut out_scene = Scene {
        asset_generator: Some("below-rs/untile".to_string()),
        asset_copyright: credits
            .as_ref()
            .and_then(|c| c.get_str("copyright"))
            .map(|s| s.to_owned()),
        asset_extras: credits,
        ..Default::default()
    };

    for (i, tex) in untiled.textures.into_iter().enumerate() {
        let actual_mime = sniff_image_mime(&tex.bytes, Some(&tex.mime_type));
        out_scene.images.push(ImageData {
            name: Some(format!("tex_{i}")),
            mime_type: actual_mime,
            data: tex.bytes,
            uri: None,
        });
        out_scene.textures.push(Texture {
            name: Some(format!("tex_{i}")),
            sampler: None,
            source: Some(i),
        });
    }

    for g in untiled.groups {
        let mut mat = saved_mats
            .get(g.material_tag)
            .cloned()
            .unwrap_or_default();
        mat.pbr.base_color_texture = None;
        mat.pbr.metallic_roughness_texture = None;
        mat.normal_texture = None;
        mat.occlusion_texture = None;
        mat.emissive_texture = None;
        for (slot, tid) in g.texture_slots {
            match slot.as_str() {
                "baseColor" => {
                    mat.pbr.base_color_texture = Some(TextureInfo {
                        index: tid,
                        tex_coord: 0,
                        transform: None,
                    });
                }
                "normal" => {
                    mat.normal_texture = Some(NormalTextureInfo {
                        index: tid,
                        tex_coord: 0,
                        scale: 1.0,
                        transform: None,
                    });
                }
                "metallicRoughness" => {
                    mat.pbr.metallic_roughness_texture = Some(TextureInfo {
                        index: tid,
                        tex_coord: 0,
                        transform: None,
                    });
                }
                "occlusion" => {
                    mat.occlusion_texture = Some(OcclusionTextureInfo {
                        index: tid,
                        tex_coord: 0,
                        strength: 1.0,
                        transform: None,
                    });
                }
                "emissive" => {
                    mat.emissive_texture = Some(TextureInfo {
                        index: tid,
                        tex_coord: 0,
                        transform: None,
                    });
                }
                _ => {}
            }
        }
        let mat_idx = out_scene.materials.len();
        out_scene.materials.push(mat);
        out_scene.primitives.push(MeshPrim {
            positions: g.positions,
            normals: g.normals,
            uvs: g.uv0,
            colors: g.colors,
            indices: g.indices,
            material_idx: mat_idx,
        });
    }

    let t_weld0 = Instant::now();
    let welded = if let Some(eps) = weld_tolerance {
        out_scene.weld_tolerance(eps)
    } else if weld {
        out_scene.weld_exact()
    } else {
        0
    };
    let weld_ms = t_weld0.elapsed().as_secs_f64() * 1000.0;

    let t_simp0 = Instant::now();
    if let Some(target) = target_polygons {
        if out_scene.total_triangles() > target {
            simplify_scene_joint(&mut out_scene, target, 0.05, threads);
        }
    }
    let simp_ms = t_simp0.elapsed().as_secs_f64() * 1000.0;

    let t_write0 = Instant::now();
    let out_size = write_scene_with_codec(&out_scene, codec, preset, false, &out_path)?;
    let write_ms = t_write0.elapsed().as_secs_f64() * 1000.0;
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let _ = (BTreeMap::<usize, usize>::new(), md5_hex, normalize_3tz_path, AlphaMode::Opaque, PbrMetallicRoughness::default());

    println!(
        "✓ {} ({}, {} tris, {} tiles, {} tex) in {:.2}s",
        out_path.display(),
        format_bytes(out_size),
        format_num(out_scene.total_triangles()),
        untiled.tile_count,
        out_scene.images.len(),
        total_ms / 1000.0
    );
    println!(
        "  Welded: {} | Codec: {:?} | Timings: decode={:.1}ms merge={:.1}ms weld={weld_ms:.1}ms simp={simp_ms:.1}ms write={write_ms:.1}ms",
        format_num(welded),
        codec,
        untiled.decode_ms,
        untiled.merge_ms
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use below_3tz::FileArchiveReader;
    use below_glb::{parse_glb_chunks, parse_json, write_glb};

    #[test]
    fn test_cmd_tile_generates_normals_for_all_codecs_leaves_and_parents() {
        let mut scene = Scene::default();
        scene.materials.push(Material { name: Some("m0".into()), ..Default::default() });
        scene.materials.push(Material { name: Some("m1".into()), ..Default::default() });
        let n = 16usize;
        let half = 8usize;
        for p in 0..2usize {
            let x0 = p * half;
            let x1 = x0 + half;
            let w = half + 1;
            let mut positions = Vec::new();
            let mut indices = Vec::new();
            for z in 0..=n {
                for x in x0..=x1 {
                    let xf = x as f32;
                    let zf = z as f32;
                    let yf = (xf * 0.25).sin() * 1.5 + (zf * 0.25).cos() * 0.8;
                    positions.push([xf, yf, zf]);
                }
            }
            for z in 0..n {
                for x in 0..half {
                    let a = (z * w + x) as u32;
                    let b = a + 1;
                    let c = a + w as u32;
                    let d = c + 1;
                    indices.extend_from_slice(&[a, c, b, b, c, d]);
                }
            }
            scene.primitives.push(MeshPrim {
                positions,
                normals: None,
                uvs: None,
                colors: None,
                indices,
                material_idx: p,
            });
        }

        let dir = std::env::temp_dir().join(format!("below-cli-normals-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let in_glb = dir.join("no_normals.glb");
        std::fs::write(&in_glb, write_glb(&scene).unwrap()).unwrap();

        for &(codec, label) in &[
            (TileCodec::Meshopt, "meshopt"),
            (TileCodec::Quantized, "quantized"),
            (TileCodec::Draco, "draco"),
        ] {
            let out_3tz = dir.join(format!("out_{label}.3tz"));
            cmd_tile(
                &in_glb,
                Some(out_3tz.clone()),
                codec,
                DracoPreset::Balanced,
                100,
                4,
                TextureMode::External,
                false,
                64,
                2,
            )
            .unwrap_or_else(|e| panic!("cmd_tile {label} failed: {e}"));

            let reader = FileArchiveReader::open(&out_3tz).unwrap();
            let mut glb_names: Vec<String> = reader
                .dir
                .entries
                .keys()
                .filter(|p| p.ends_with(".glb"))
                .cloned()
                .collect();
            glb_names.sort();
            assert!(glb_names.len() >= 5, "{label}: expected parent + leaf tiles, got {}", glb_names.len());
            assert!(glb_names.iter().any(|n| n == "r.glb"), "{label}: missing root parent tile");

            for name in &glb_names {
                let bytes = reader.read_entry(name).unwrap();
                let chunks = parse_glb_chunks(&bytes).unwrap();
                let root = parse_json(chunks.json).unwrap();
                let meshes = root.get("meshes").and_then(|v| v.as_array()).unwrap();
                for m in meshes {
                    for prim in m.get("primitives").and_then(|v| v.as_array()).unwrap() {
                        let attrs = prim.get("attributes").and_then(|v| v.as_object()).unwrap();
                        assert!(
                            attrs.iter().any(|(k, _)| k == "NORMAL"),
                            "{label}: tile {name} missing NORMAL"
                        );
                    }
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Two strips of different sizes that share a wavy edge, `gap` apart, in separate materials.
    fn two_part_scene(gap: f32) -> Scene {
        let mut scene = Scene::default();
        let edge = |i: usize| {
            let t = i as f32 * 0.137;
            [t, (t * 3.1).sin() * 0.21, (t * 1.7).cos() * 0.33]
        };
        for (part, reach, dy) in [(0usize, 7.3f32, 0.0f32), (1, -1.9, gap)] {
            let (mut positions, mut indices) = (Vec::new(), Vec::new());
            for i in 0..60 {
                let [x, y, z] = edge(i);
                positions.push([x, y + dy, z]);
                positions.push([x, y + 0.1, z + reach]);
            }
            for i in 0..59u32 {
                let (a, b, c, d) = (i * 2, i * 2 + 1, i * 2 + 2, i * 2 + 3);
                indices.extend(if part == 0 { [a, b, c, c, b, d] } else { [a, c, b, c, d, b] });
            }
            scene.materials.push(Material::default());
            scene.primitives.push(MeshPrim {
                positions, normals: None, uvs: None, colors: None, indices, material_idx: part,
            });
        }
        scene
    }

    /// Every edge point of the first part must be, bit for bit, a point of the second.
    fn assert_edge_meets(a: &MeshPrim, b: &MeshPrim, label: &str) {
        let near = |p: &[f32; 3], q: &[f32; 3]| (0..3).all(|k| (p[k] - q[k]).abs() < 0.01);
        let mut pairs = 0;
        for (i, p) in a.positions.iter().enumerate() {
            for (j, q) in b.positions.iter().enumerate().filter(|(_, q)| near(p, q)) {
                assert_eq!(p, q, "{label}: a pinhole is left");
                if let (Some(na), Some(nb)) = (&a.normals, &b.normals) {
                    assert!((0..3).all(|k| (na[i][k] - nb[j][k]).abs() < 0.02), "{label}: a shading seam");
                }
                pairs += 1;
            }
        }
        assert_eq!(pairs, 60, "{label}");
    }

    #[test]
    fn packed_parts_meet_and_have_normals() {
        let dir = std::env::temp_dir().join(format!("below-cli-parts-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for gap in [0.0, 1.2e-5] {
            let input = dir.join("parts.glb");
            std::fs::write(&input, write_glb(&two_part_scene(gap)).unwrap()).unwrap();
            for codec in [TileCodec::None, TileCodec::Quantized, TileCodec::Meshopt, TileCodec::Draco] {
                for preset in [DracoPreset::Sequential, DracoPreset::Balanced] {
                    let out = dir.join("out.glb");
                    cmd_pack(&input, Some(out.clone()), "", true, 1000, 1.0, codec, preset, false, 64, 4096, 2)
                        .unwrap();
                    let (scene, _) = read_glb_any(&out).unwrap();
                    let label = format!("{codec:?} {preset:?} gap {gap}");
                    assert_eq!(scene.primitives.len(), 2, "{label}");
                    assert!(scene.primitives.iter().all(|p| p.normals.is_some()), "{label}: no normals");
                    assert_edge_meets(&scene.primitives[0], &scene.primitives[1], &label);
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn neighbouring_tiles_meet() {
        let mut parts = two_part_scene(0.0).primitives.into_iter().map(|p| {
            let scene = Scene { primitives: vec![p], ..Scene::default() };
            let grid = PositionGrid::aligned(&scene, 16);
            let mut glb = Vec::new();
            let opts = preset_to_draco_options(DracoPreset::Balanced);
            write_glb_draco_to_writer(&scene, opts, grid, false, &mut glb).unwrap();
            decode_glb_bytes(&glb).unwrap().primitives.remove(0)
        });
        let (a, b) = (parts.next().unwrap(), parts.next().unwrap());
        assert_edge_meets(&a, &b, "tiles");
    }
}
