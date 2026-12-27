//! Unified GLB codec layer for `below-wasm`:
//! - Auto-decoding reader (raw + `KHR_mesh_quantization` + `EXT_meshopt_compression` + `KHR_draco_mesh_compression`)
//! - Streaming zero-duplicate-BIN Draco GLB 2.0 writer
//! - QuantizedRaw, Meshopt, Draco (Seq20 / Eb16_12_14 / Eb14_10_14 / Eb20), and RawFloat32 writers
//! - Magic-byte MIME sniffing, `KHR_texture_basisu` enforcement, and sRGB slot classification

use std::fmt::Write as FmtWrite;
use std::io::Write as IoWrite;

use below_draco::{
    decode_mesh as draco_decode_mesh, encode_mesh as draco_encode_mesh, AttributeData,
    AttributeType, DracoAttribute, DracoMesh, EncodeOptions as DracoEncodeOptions,
};
use below_glb::json::write_json_f32;
use below_glb::{
    collect_scene_extensions, pad4, parse_glb_chunks, parse_json, read_glb_with_hooks,
    sniff_image_mime, write_extensions_list, write_glb_to_writer, write_asset_json, write_scene_assets_json,
    DracoPrimitiveInfo, GlbError, MeshPrim, MeshoptBufferViewInfo, PositionGrid, ReadHooks, Scene,
    ADDED_NORMAL_BITS,
};
use below_meshopt::{
    decode_index_buffer_bytes, decode_index_sequence_bytes, decode_vertex_buffer,
    write_glb_quantized_to_writer, Filter, QuantizeOptions,
};

const GLB_MAGIC: u32 = 0x4654_6C67;
const GLB_VERSION: u32 = 2;
const CHUNK_JSON: u32 = 0x4E4F_534A;
const CHUNK_BIN: u32 = 0x004E_4942;

/// Unified geometry codec selector across single-GLB export and 3D Tiles 1.1 (`.3tz`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum BelowCodec {
    /// `KHR_draco_mesh_compression` Sequential 20-bit all attributes (default single-GLB contract).
    DracoSeq20 = 0,
    /// `KHR_mesh_quantization` + `EXT_meshopt_compression` (Quest <1ms decode, recommended for 3D Tiles).
    Meshopt = 1,
    /// `KHR_mesh_quantization` raw (0ms GPU decode).
    QuantizedRaw = 2,
    /// `KHR_draco_mesh_compression` Edgebreaker (pos=16, norm=12, uv=14, color=8) — Balanced.
    DracoEb16_12_14 = 3,
    /// `KHR_draco_mesh_compression` Edgebreaker (pos=14, norm=10, uv=14, color=8) — Compact.
    DracoEb14_10_14 = 4,
    /// `KHR_draco_mesh_compression` Edgebreaker 20-bit all attributes — Exact.
    DracoEb20 = 5,
    /// Uncompressed raw Float32 GLB.
    RawFloat32 = 6,
}

impl BelowCodec {
    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(Self::DracoSeq20),
            1 => Ok(Self::Meshopt),
            2 => Ok(Self::QuantizedRaw),
            3 => Ok(Self::DracoEb16_12_14),
            4 => Ok(Self::DracoEb14_10_14),
            5 => Ok(Self::DracoEb20),
            6 => Ok(Self::RawFloat32),
            _ => Err(format!("unknown codec code: {v}")),
        }
    }

    pub fn draco_options(self) -> Option<DracoEncodeOptions> {
        match self {
            Self::DracoSeq20 => Some(DracoEncodeOptions::exact_20bit_sequential()),
            Self::DracoEb16_12_14 => Some(DracoEncodeOptions::edgebreaker(16, 12, 14, 8)),
            Self::DracoEb14_10_14 => Some(DracoEncodeOptions::edgebreaker(14, 10, 14, 8)),
            Self::DracoEb20 => Some(DracoEncodeOptions::exact_20bit_edgebreaker()),
            _ => None,
        }
    }

    pub fn tile_codec(self) -> below_3tz::TileCodec {
        match self {
            Self::RawFloat32 => below_3tz::TileCodec::None,
            Self::QuantizedRaw => below_3tz::TileCodec::Quantized,
            Self::Meshopt => below_3tz::TileCodec::Meshopt,
            Self::DracoSeq20
            | Self::DracoEb16_12_14
            | Self::DracoEb14_10_14
            | Self::DracoEb20 => below_3tz::TileCodec::Draco,
        }
    }

    pub fn pos_bits(self) -> u32 {
        match self {
            Self::DracoSeq20 | Self::DracoEb20 => 20,
            Self::Meshopt | Self::QuantizedRaw | Self::DracoEb16_12_14 => 16,
            Self::DracoEb14_10_14 => 14,
            Self::RawFloat32 => 24,
        }
    }

    pub fn box_pad_factor(self) -> f64 {
        (1.5 / ((1u32 << self.pos_bits().clamp(8, 24)) as f64)).max(2e-6)
    }
}

/// Numeric MIME codes for the WASM ABI.
pub const MIME_UNKNOWN: u32 = 0;
pub const MIME_PNG: u32 = 1;
pub const MIME_JPEG: u32 = 2;
pub const MIME_WEBP: u32 = 3;
pub const MIME_KTX2: u32 = 4;

pub fn mime_str_to_code(mime: &str) -> u32 {
    match mime {
        "image/png" => MIME_PNG,
        "image/jpeg" | "image/jpg" => MIME_JPEG,
        "image/webp" => MIME_WEBP,
        "image/ktx2" => MIME_KTX2,
        _ => MIME_UNKNOWN,
    }
}

pub fn mime_code_to_str(code: u32) -> &'static str {
    match code {
        MIME_PNG => "image/png",
        MIME_JPEG => "image/jpeg",
        MIME_WEBP => "image/webp",
        MIME_KTX2 => "image/ktx2",
        _ => "application/octet-stream",
    }
}

pub fn mime_to_ext(mime: &str) -> &'static str {
    match mime {
        "image/ktx2" => "ktx2",
        "image/png" => "png",
        "image/jpeg" | "image/jpg" => "jpg",
        "image/webp" => "webp",
        _ => "bin",
    }
}

/// Detect known image MIME from magic bytes only (returns `None` if unknown).
pub fn sniff_known_magic(bytes: &[u8]) -> Option<&'static str> {
    const KTX2_MAGIC: [u8; 12] = [
        0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
    ];
    const PNG_MAGIC: [u8; 8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];

    if bytes.len() >= 12 && bytes[..12] == KTX2_MAGIC {
        return Some("image/ktx2");
    }
    if bytes.len() >= 8 && bytes[..8] == PNG_MAGIC {
        return Some("image/png");
    }
    if bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF {
        return Some("image/jpeg");
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Some("image/webp");
    }
    None
}

/// Extract declared `images[i].mimeType` from a GLB's JSON chunk (tiny, <1ms)
/// so we can report accurate `fixed_mime_count` after magic-byte normalization.
pub fn extract_declared_image_mimes(glb_bytes: &[u8]) -> Vec<Option<String>> {
    let Ok(chunks) = parse_glb_chunks(glb_bytes) else {
        return Vec::new();
    };
    let Ok(root) = parse_json(chunks.json) else {
        return Vec::new();
    };
    let Some(arr) = root.get_array("images") else {
        return Vec::new();
    };
    arr.iter()
        .map(|img| img.get_str("mimeType").map(|s| s.to_owned()))
        .collect()
}

/// Determine whether each image index in `scene.images` is sRGB (albedo/emissive) or linear.
pub fn image_srgb_flags(scene: &Scene) -> Vec<bool> {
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

/// Normalize every image's `mime_type` against its actual payload bytes so `KHR_texture_basisu`
/// is set iff actual KTX2 magic bytes (or `.ktx2` external URI) are present.
pub fn normalize_scene_image_mimes(scene: &mut Scene) {
    for img in &mut scene.images {
        if !img.data.is_empty() {
            img.mime_type = sniff_image_mime(&img.data, Some(&img.mime_type));
        }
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
                out.push([
                    v[o] as f32 * scale,
                    v[o + 1] as f32 * scale,
                    v[o + 2] as f32 * scale,
                ]);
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
                out.push([
                    v[o] as f32 * scale,
                    v[o + 1] as f32 * scale,
                    v[o + 2] as f32 * scale,
                ]);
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

/// Unified GLB reader supporting raw, `KHR_mesh_quantization`, `EXT_meshopt_compression`,
/// and `KHR_draco_mesh_compression`.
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

/// Memory-frugal streaming Draco GLB 2.0 writer: streams Draco prims and image payloads directly
/// into `out` with ZERO intermediate full-BIN copy!
pub fn write_glb_draco_streaming(
    scene: &Scene,
    enc_opts: &DracoEncodeOptions,
    grid: PositionGrid,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let enc_opts = &DracoEncodeOptions {
        position_box: Some((grid.origin, grid.size)),
        ..enc_opts.clone()
    };
    let mut encoded_prims = Vec::with_capacity(scene.primitives.len());
    for p in &scene.primitives {
        encoded_prims.push(encode_prim_draco(p, enc_opts)?);
    }

    // Plan exact BIN layout without allocating a separate BIN buffer!
    let mut bvs: Vec<(usize, usize)> = Vec::with_capacity(encoded_prims.len() + scene.images.len());
    let mut prim_bvs: Vec<usize> = Vec::with_capacity(encoded_prims.len());
    let mut bin_offset = 0usize;

    for ep in &encoded_prims {
        bin_offset = pad4(bin_offset);
        prim_bvs.push(bvs.len());
        bvs.push((bin_offset, ep.bytes.len()));
        bin_offset += ep.bytes.len();
    }

    let mut image_bvs: Vec<Option<usize>> = Vec::with_capacity(scene.images.len());
    for img in &scene.images {
        if img.uri.is_none() && !img.data.is_empty() {
            bin_offset = pad4(bin_offset);
            image_bvs.push(Some(bvs.len()));
            bvs.push((bin_offset, img.data.len()));
            bin_offset += img.data.len();
        } else {
            image_bvs.push(None);
        }
    }
    let bin_padded = pad4(bin_offset);

    let (ext_used, ext_req) = collect_scene_extensions(
        scene,
        &["KHR_draco_mesh_compression"],
        &["KHR_draco_mesh_compression"],
    );

    let mut json = String::with_capacity(4096);
    json.push('{');
    write_asset_json(scene, "below-rs/below-wasm", &mut json);
    write_extensions_list(&mut json, &ext_used, &ext_req);

    let mut accessors_json = String::with_capacity(2048);
    let mut acc_count = 0usize;

    if !encoded_prims.is_empty() {
        json.push_str(
            r#","scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"primitives":["#,
        );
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
                            r#"{{"componentType":5126,"count":{},"type":"VEC3","min":["#,
                            ep.num_verts
                        );
                        write_json_f32(ep.pos_min[0], &mut accessors_json);
                        accessors_json.push(',');
                        write_json_f32(ep.pos_min[1], &mut accessors_json);
                        accessors_json.push(',');
                        write_json_f32(ep.pos_min[2], &mut accessors_json);
                        accessors_json.push_str(r#"],"max":["#);
                        write_json_f32(ep.pos_max[0], &mut accessors_json);
                        accessors_json.push(',');
                        write_json_f32(ep.pos_max[1], &mut accessors_json);
                        accessors_json.push(',');
                        write_json_f32(ep.pos_max[2], &mut accessors_json);
                        accessors_json.push_str("]}");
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
        json.push(']');
    } else {
        json.push_str(r#","scene":0,"scenes":[{}]"#);
    }

    if !bvs.is_empty() {
        json.push_str(r#","bufferViews":["#);
        for (i, &(off, len)) in bvs.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            let _ = write!(
                &mut json,
                r#"{{"buffer":0,"byteOffset":{off},"byteLength":{len}}}"#
            );
        }
        json.push(']');
    }
    if bin_padded > 0 {
        let _ = write!(&mut json, r#","buffers":[{{"byteLength":{bin_padded}}}]"#);
    }
    write_scene_assets_json(scene, &image_bvs, &mut json);
    json.push('}');

    // Stream directly into `out` with exact pre-allocation!
    let json_bytes = json.as_bytes();
    let json_padded = pad4(json_bytes.len());
    let total_len = 12 + 8 + json_padded + if bin_padded > 0 { 8 + bin_padded } else { 0 };

    out.clear();
    out.reserve_exact(total_len);
    let zeros = [0u8; 4];

    let _ = out.write_all(&GLB_MAGIC.to_le_bytes());
    let _ = out.write_all(&GLB_VERSION.to_le_bytes());
    let _ = out.write_all(&(total_len as u32).to_le_bytes());

    let _ = out.write_all(&(json_padded as u32).to_le_bytes());
    let _ = out.write_all(&CHUNK_JSON.to_le_bytes());
    let _ = out.write_all(json_bytes);
    let jpad = json_padded - json_bytes.len();
    if jpad > 0 {
        let _ = out.write_all(&[b' '; 3][..jpad]);
    }

    if bin_padded > 0 {
        let _ = out.write_all(&(bin_padded as u32).to_le_bytes());
        let _ = out.write_all(&CHUNK_BIN.to_le_bytes());

        let mut written = 0usize;
        for ep in &encoded_prims {
            let p = pad4(written) - written;
            if p > 0 {
                let _ = out.write_all(&zeros[..p]);
                written += p;
            }
            let _ = out.write_all(&ep.bytes);
            written += ep.bytes.len();
        }
        for img in &scene.images {
            if img.uri.is_none() && !img.data.is_empty() {
                let p = pad4(written) - written;
                if p > 0 {
                    let _ = out.write_all(&zeros[..p]);
                    written += p;
                }
                let _ = out.write_all(&img.data);
                written += img.data.len();
            }
        }
        let tail = bin_padded - written;
        if tail > 0 {
            let _ = out.write_all(&zeros[..tail]);
        }
    }

    Ok(())
}

/// Write a `Scene` directly into `out` using any supported `BelowCodec`.
/// `tile` lines its grid up with the tiles beside it; `added_normals` stores normals the source
/// did not have at a lower precision.
pub fn write_scene_glb(
    scene: &Scene,
    codec: BelowCodec,
    tile: bool,
    added_normals: bool,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    out.clear();
    match codec {
        BelowCodec::RawFloat32 => {
            write_glb_to_writer(scene, out).map_err(|e| e.to_string())
        }
        BelowCodec::QuantizedRaw => {
            let opts = QuantizeOptions { tile, ..QuantizeOptions::quantized_raw() };
            write_glb_quantized_to_writer(scene, &opts, out).map_err(|e| e.to_string())
        }
        BelowCodec::Meshopt => {
            let opts = QuantizeOptions { tile, ..QuantizeOptions::meshopt() };
            write_glb_quantized_to_writer(scene, &opts, out).map_err(|e| e.to_string())
        }
        BelowCodec::DracoSeq20
        | BelowCodec::DracoEb16_12_14
        | BelowCodec::DracoEb14_10_14
        | BelowCodec::DracoEb20 => {
            let mut enc_opts = codec.draco_options().unwrap();
            if added_normals {
                enc_opts.quantize_normal = enc_opts.quantize_normal.min(ADDED_NORMAL_BITS);
            }
            let grid = if tile {
                PositionGrid::aligned(scene, codec.pos_bits())
            } else {
                PositionGrid::around(scene)
            };
            write_glb_draco_streaming(scene, &enc_opts, grid, out)
        }
    }
}
