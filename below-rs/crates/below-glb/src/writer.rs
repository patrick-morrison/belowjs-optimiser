//! Streaming GLB 2.0 writer with exact POSITION min/max, 4-byte alignment, and full glTF 2.0 material/texture support.

use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::json::{write_json_f32, write_json_str};
use crate::reader::{CHUNK_BIN, CHUNK_JSON, GLB_MAGIC, GLB_VERSION};
use crate::types::{
    AlphaMode, GlbError, Material, Scene, TextureInfo, TextureTransform,
};

#[inline]
pub fn pad4(n: usize) -> usize {
    (n + 3) & !3
}

/// Write a `Scene` as a standard uncompressed GLB 2.0 into a `Vec<u8>`.
pub fn write_glb(scene: &Scene) -> Result<Vec<u8>, GlbError> {
    let est_bin: usize = scene
        .primitives
        .iter()
        .map(|p| {
            p.positions.len() * 12
                + p.normals.as_ref().map_or(0, |n| n.len() * 12)
                + p.uvs.as_ref().map_or(0, |u| u.len() * 8)
                + p.colors.as_ref().map_or(0, |c| c.len() * 16)
                + p.indices.len() * 4
        })
        .sum::<usize>()
        + scene.images.iter().map(|i| i.data.len()).sum::<usize>();
    let mut out = Vec::with_capacity(est_bin + 8192);
    write_glb_to_writer(scene, &mut out)?;
    Ok(out)
}

/// Write a `Scene` as a GLB 2.0 file directly to disk using buffered streaming I/O.
pub fn write_glb_file(scene: &Scene, path: &Path) -> Result<(), GlbError> {
    let file = File::create(path)?;
    let mut writer = BufWriter::with_capacity(1024 * 1024, file);
    write_glb_to_writer(scene, &mut writer)?;
    writer.flush()?;
    Ok(())
}

/// Stream a `Scene` directly to any `std::io::Write` without duplicating geometry into an intermediate BIN buffer!
pub fn write_glb_to_writer<W: Write>(scene: &Scene, writer: &mut W) -> Result<(), GlbError> {
    struct BvEntry {
        byte_offset: usize,
        byte_length: usize,
        target: Option<u32>,
    }
    struct AccEntry {
        bv: usize,
        component_type: u32,
        count: usize,
        acc_type: &'static str,
        min: Option<[f32; 3]>,
        max: Option<[f32; 3]>,
    }
    struct PrimRefs {
        pos_acc: usize,
        norm_acc: Option<usize>,
        uv_acc: Option<usize>,
        col_acc: Option<usize>,
        idx_acc: usize,
        idx_u16: bool,
        material_idx: usize,
    }

    let mut bvs: Vec<BvEntry> = Vec::new();
    let mut accs: Vec<AccEntry> = Vec::new();
    let mut prim_refs: Vec<PrimRefs> = Vec::with_capacity(scene.primitives.len());
    let mut bin_offset = 0usize;

    // Plan BIN layout (exact offsets & sizes) before writing a single byte!
    for prim in &scene.primitives {
        let vcount = prim.positions.len();
        let (min, max) = prim.bounds().unwrap_or(([0.0; 3], [0.0; 3]));

        // POSITION
        let pos_len = vcount * 12;
        let pos_bv = bvs.len();
        bvs.push(BvEntry {
            byte_offset: bin_offset,
            byte_length: pos_len,
            target: Some(34962),
        });
        bin_offset += pad4(pos_len);
        let pos_acc = accs.len();
        accs.push(AccEntry {
            bv: pos_bv,
            component_type: 5126,
            count: vcount,
            acc_type: "VEC3",
            min: Some(min),
            max: Some(max),
        });

        // NORMAL
        let norm_acc = if let Some(ref norms) = prim.normals {
            let len = norms.len() * 12;
            let bv = bvs.len();
            bvs.push(BvEntry {
                byte_offset: bin_offset,
                byte_length: len,
                target: Some(34962),
            });
            bin_offset += pad4(len);
            let a = accs.len();
            accs.push(AccEntry {
                bv,
                component_type: 5126,
                count: norms.len(),
                acc_type: "VEC3",
                min: None,
                max: None,
            });
            Some(a)
        } else {
            None
        };

        // TEXCOORD_0
        let uv_acc = if let Some(ref uvs) = prim.uvs {
            let len = uvs.len() * 8;
            let bv = bvs.len();
            bvs.push(BvEntry {
                byte_offset: bin_offset,
                byte_length: len,
                target: Some(34962),
            });
            bin_offset += pad4(len);
            let a = accs.len();
            accs.push(AccEntry {
                bv,
                component_type: 5126,
                count: uvs.len(),
                acc_type: "VEC2",
                min: None,
                max: None,
            });
            Some(a)
        } else {
            None
        };

        // COLOR_0
        let col_acc = if let Some(ref cols) = prim.colors {
            let len = cols.len() * 16;
            let bv = bvs.len();
            bvs.push(BvEntry {
                byte_offset: bin_offset,
                byte_length: len,
                target: Some(34962),
            });
            bin_offset += pad4(len);
            let a = accs.len();
            accs.push(AccEntry {
                bv,
                component_type: 5126,
                count: cols.len(),
                acc_type: "VEC4",
                min: None,
                max: None,
            });
            Some(a)
        } else {
            None
        };

        // INDICES (u16 when vcount <= 65535, u32 otherwise)
        let idx_u16 = vcount <= 65535;
        let idx_len = prim.indices.len() * if idx_u16 { 2 } else { 4 };
        let idx_bv = bvs.len();
        bvs.push(BvEntry {
            byte_offset: bin_offset,
            byte_length: idx_len,
            target: Some(34963),
        });
        bin_offset += pad4(idx_len);
        let idx_acc = accs.len();
        accs.push(AccEntry {
            bv: idx_bv,
            component_type: if idx_u16 { 5123 } else { 5125 },
            count: prim.indices.len(),
            acc_type: "SCALAR",
            min: None,
            max: None,
        });

        prim_refs.push(PrimRefs {
            pos_acc,
            norm_acc,
            uv_acc,
            col_acc,
            idx_acc,
            idx_u16,
            material_idx: prim.material_idx,
        });
    }

    // Images in BIN chunk
    let mut img_bvs: Vec<Option<usize>> = Vec::with_capacity(scene.images.len());
    for img in &scene.images {
        if !img.data.is_empty() {
            let bv = bvs.len();
            bvs.push(BvEntry {
                byte_offset: bin_offset,
                byte_length: img.data.len(),
                target: None,
            });
            bin_offset += pad4(img.data.len());
            img_bvs.push(Some(bv));
        } else {
            img_bvs.push(None);
        }
    }

    // Detect extensions used/required
    let (ext_used, ext_req) = collect_scene_extensions(scene, &[], &[]);

    // Build JSON string
    let mut json = String::with_capacity(4096);
    json.push('{');
    write_asset_json(scene, "below-glb", &mut json);

    write_extensions_list(&mut json, &ext_used, &ext_req);

    // Scene + single root node + single mesh with all primitives
    if !prim_refs.is_empty() {
        json.push_str(r#","scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"primitives":["#);
        for (i, pr) in prim_refs.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            let _ = write!(json, r#"{{"attributes":{{"POSITION":{}"#, pr.pos_acc);
            if let Some(n) = pr.norm_acc {
                let _ = write!(json, r#","NORMAL":{}"#, n);
            }
            if let Some(u) = pr.uv_acc {
                let _ = write!(json, r#","TEXCOORD_0":{}"#, u);
            }
            if let Some(c) = pr.col_acc {
                let _ = write!(json, r#","COLOR_0":{}"#, c);
            }
            let _ = write!(json, r#"}},"indices":{}"#, pr.idx_acc);
            if pr.material_idx < scene.materials.len() {
                let _ = write!(json, r#","material":{}"#, pr.material_idx);
            }
            json.push('}');
        }
        json.push_str("]}]");
    } else {
        json.push_str(r#","scene":0,"scenes":[{}]"#);
    }

    // Accessors
    if !accs.is_empty() {
        json.push_str(r#","accessors":["#);
        for (i, a) in accs.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            let _ = write!(
                json,
                r#"{{"bufferView":{},"componentType":{},"count":{},"type":"{}""#,
                a.bv, a.component_type, a.count, a.acc_type
            );
            if let Some(min) = a.min {
                json.push_str(r#","min":["#);
                write_json_f32(min[0], &mut json);
                json.push(',');
                write_json_f32(min[1], &mut json);
                json.push(',');
                write_json_f32(min[2], &mut json);
                json.push(']');
            }
            if let Some(max) = a.max {
                json.push_str(r#","max":["#);
                write_json_f32(max[0], &mut json);
                json.push(',');
                write_json_f32(max[1], &mut json);
                json.push(',');
                write_json_f32(max[2], &mut json);
                json.push(']');
            }
            json.push('}');
        }
        json.push(']');
    }

    // BufferViews
    if !bvs.is_empty() {
        json.push_str(r#","bufferViews":["#);
        for (i, bv) in bvs.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            let _ = write!(
                json,
                r#"{{"buffer":0,"byteOffset":{},"byteLength":{}"#,
                bv.byte_offset, bv.byte_length
            );
            if let Some(t) = bv.target {
                let _ = write!(json, r#","target":{}"#, t);
            }
            json.push('}');
        }
        json.push(']');
    }

    // Buffers
    if bin_offset > 0 {
        let _ = write!(json, r#","buffers":[{{"byteLength":{}}}]"#, bin_offset);
    }

    // Materials, textures, images, samplers
    write_scene_assets_json(scene, &img_bvs, &mut json);

    json.push('}');

    // Write GLB header + JSON chunk + BIN chunk directly to writer
    let json_bytes = json.as_bytes();
    let json_padded = pad4(json_bytes.len());
    let bin_padded = pad4(bin_offset);
    let total_len = 12 + 8 + json_padded + if bin_padded > 0 { 8 + bin_padded } else { 0 };

    writer.write_all(&GLB_MAGIC.to_le_bytes())?;
    writer.write_all(&GLB_VERSION.to_le_bytes())?;
    writer.write_all(&(total_len as u32).to_le_bytes())?;

    writer.write_all(&(json_padded as u32).to_le_bytes())?;
    writer.write_all(&CHUNK_JSON.to_le_bytes())?;
    writer.write_all(json_bytes)?;
    let json_pad_count = json_padded - json_bytes.len();
    if json_pad_count > 0 {
        writer.write_all(&[b' '; 3][..json_pad_count])?;
    }

    if bin_padded > 0 {
        writer.write_all(&(bin_padded as u32).to_le_bytes())?;
        writer.write_all(&CHUNK_BIN.to_le_bytes())?;

        // Stream geometry directly (zero extra full-scene BIN copy!)
        let zeros = [0u8; 4];
        let mut scratch: Vec<u8> = Vec::with_capacity(65536);
        for (prim, pr) in scene.primitives.iter().zip(prim_refs.iter()) {
            write_f32_3_slice(writer, &prim.positions, &mut scratch)?;
            if let Some(ref norms) = prim.normals {
                write_f32_3_slice(writer, norms, &mut scratch)?;
            }
            if let Some(ref uvs) = prim.uvs {
                write_f32_2_slice(writer, uvs, &mut scratch)?;
            }
            if let Some(ref cols) = prim.colors {
                write_f32_4_slice(writer, cols, &mut scratch)?;
            }
            if pr.idx_u16 {
                write_u16_from_u32_slice(writer, &prim.indices, &mut scratch)?;
                let rem = (prim.indices.len() * 2) & 3;
                if rem != 0 {
                    writer.write_all(&zeros[..4 - rem])?;
                }
            } else {
                write_u32_slice(writer, &prim.indices, &mut scratch)?;
            }
        }
        for img in &scene.images {
            if !img.data.is_empty() {
                writer.write_all(&img.data)?;
                let rem = img.data.len() & 3;
                if rem != 0 {
                    writer.write_all(&zeros[..4 - rem])?;
                }
            }
        }
    }

    Ok(())
}

/// Write raw GLB container given pre-built JSON string and BIN byte slice.
pub fn write_glb_raw<W: Write>(
    json: &str,
    bin: &[u8],
    writer: &mut W,
) -> Result<(), GlbError> {
    let json_bytes = json.as_bytes();
    let json_padded = pad4(json_bytes.len());
    let bin_padded = pad4(bin.len());
    let total_len = 12 + 8 + json_padded + if bin_padded > 0 { 8 + bin_padded } else { 0 };

    writer.write_all(&GLB_MAGIC.to_le_bytes())?;
    writer.write_all(&GLB_VERSION.to_le_bytes())?;
    writer.write_all(&(total_len as u32).to_le_bytes())?;

    writer.write_all(&(json_padded as u32).to_le_bytes())?;
    writer.write_all(&CHUNK_JSON.to_le_bytes())?;
    writer.write_all(json_bytes)?;
    let jpad = json_padded - json_bytes.len();
    if jpad > 0 {
        writer.write_all(&[b' '; 3][..jpad])?;
    }

    if bin_padded > 0 {
        writer.write_all(&(bin_padded as u32).to_le_bytes())?;
        writer.write_all(&CHUNK_BIN.to_le_bytes())?;
        writer.write_all(bin)?;
        let bpad = bin_padded - bin.len();
        if bpad > 0 {
            writer.write_all(&[0u8; 3][..bpad])?;
        }
    }
    Ok(())
}

/// Collect `extensionsUsed` and `extensionsRequired` for a `Scene` plus any extra extensions.
pub fn collect_scene_extensions(
    scene: &Scene,
    extra_used: &[&str],
    extra_required: &[&str],
) -> (Vec<String>, Vec<String>) {
    let mut used: Vec<String> = Vec::new();
    let mut req: Vec<String> = Vec::new();
    let push_unique = |list: &mut Vec<String>, s: &str| {
        if !list.iter().any(|x| x == s) {
            list.push(s.to_owned());
        }
    };

    for &e in extra_used {
        push_unique(&mut used, e);
    }
    for &e in extra_required {
        push_unique(&mut used, e);
        push_unique(&mut req, e);
    }

    let has_ktx2 = scene.images.iter().any(|i| i.is_ktx2());
    if has_ktx2 {
        push_unique(&mut used, "KHR_texture_basisu");
        push_unique(&mut req, "KHR_texture_basisu");
    }
    if scene.images.iter().any(|i| i.mime_type == "image/webp") {
        push_unique(&mut used, "EXT_texture_webp");
        push_unique(&mut req, "EXT_texture_webp");
    }
    if scene.materials.iter().any(|m| m.unlit) {
        push_unique(&mut used, "KHR_materials_unlit");
    }
    let has_tex_transform = scene.materials.iter().any(|m| {
        m.pbr
            .base_color_texture
            .as_ref()
            .and_then(|t| t.transform.as_ref())
            .is_some()
            || m.pbr
                .metallic_roughness_texture
                .as_ref()
                .and_then(|t| t.transform.as_ref())
                .is_some()
            || m.normal_texture
                .as_ref()
                .and_then(|t| t.transform.as_ref())
                .is_some()
            || m.occlusion_texture
                .as_ref()
                .and_then(|t| t.transform.as_ref())
                .is_some()
            || m.emissive_texture
                .as_ref()
                .and_then(|t| t.transform.as_ref())
                .is_some()
    });
    if has_tex_transform {
        push_unique(&mut used, "KHR_texture_transform");
        push_unique(&mut req, "KHR_texture_transform");
    }

    (used, req)
}

/// Write the glTF `asset` object, keeping the source model's credits.
pub fn write_asset_json(scene: &Scene, default_generator: &str, json: &mut String) {
    json.push_str(r#""asset":{"version":"2.0","generator":"#);
    write_json_str(scene.asset_generator.as_deref().unwrap_or(default_generator), json);
    if let Some(ref copyright) = scene.asset_copyright {
        json.push_str(r#","copyright":"#);
        write_json_str(copyright, json);
    }
    if let Some(ref extras) = scene.asset_extras {
        json.push_str(r#","extras":"#);
        json.push_str(&extras.to_json_string());
    }
    json.push('}');
}

pub fn write_extensions_list(json: &mut String, used: &[String], req: &[String]) {
    if !used.is_empty() {
        json.push_str(r#","extensionsUsed":["#);
        for (i, e) in used.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            write_json_str(e, json);
        }
        json.push(']');
    }
    if !req.is_empty() {
        json.push_str(r#","extensionsRequired":["#);
        for (i, e) in req.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            write_json_str(e, json);
        }
        json.push(']');
    }
}

/// Serialize `materials`, `textures`, `images`, `samplers` sections into glTF JSON.
/// Shared by `below-glb` and `below-meshopt` writers.
pub fn write_scene_assets_json(
    scene: &Scene,
    image_buffer_views: &[Option<usize>],
    json: &mut String,
) {
    if !scene.materials.is_empty() {
        json.push_str(r#","materials":["#);
        for (i, m) in scene.materials.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            write_material_json(m, json);
        }
        json.push(']');
    }

    if !scene.textures.is_empty() {
        json.push_str(r#","textures":["#);
        for (i, t) in scene.textures.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            json.push('{');
            let mut first = true;
            if let Some(ref name) = t.name {
                json.push_str(r#""name":"#);
                write_json_str(name, json);
                first = false;
            }
            if let Some(samp) = t.sampler {
                if !first { json.push(','); }
                let _ = write!(json, r#""sampler":{}"#, samp);
                first = false;
            }
            if let Some(src) = t.source {
                let is_ktx2 = scene.images.get(src).map_or(false, |im| im.is_ktx2());
                if !first { json.push(','); }
                if is_ktx2 {
                    let _ = write!(
                        json,
                        r#""extensions":{{"KHR_texture_basisu":{{"source":{}}}}}"#,
                        src
                    );
                } else if scene.images.get(src).is_some_and(|im| im.mime_type == "image/webp") {
                    let _ = write!(json, r#""extensions":{{"EXT_texture_webp":{{"source":{}}}}}"#, src);
                } else {
                    let _ = write!(json, r#""source":{}"#, src);
                }
            }
            json.push('}');
        }
        json.push(']');
    }

    if !scene.images.is_empty() {
        json.push_str(r#","images":["#);
        for (i, img) in scene.images.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            json.push('{');
            let mut first = true;
            if let Some(ref name) = img.name {
                json.push_str(r#""name":"#);
                write_json_str(name, json);
                first = false;
            }
            if let Some(bv) = image_buffer_views.get(i).and_then(|&x| x) {
                if !first { json.push(','); }
                let _ = write!(json, r#""bufferView":{},"mimeType":"#, bv);
                write_json_str(&img.mime_type, json);
            } else if let Some(ref uri) = img.uri {
                if !first { json.push(','); }
                json.push_str(r#""uri":"#);
                write_json_str(uri, json);
                json.push_str(r#","mimeType":"#);
                write_json_str(&img.mime_type, json);
            }
            json.push('}');
        }
        json.push(']');
    }

    if !scene.samplers.is_empty() {
        json.push_str(r#","samplers":["#);
        for (i, s) in scene.samplers.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            json.push('{');
            let mut first = true;
            if let Some(v) = s.mag_filter {
                let _ = write!(json, r#""magFilter":{}"#, v);
                first = false;
            }
            if let Some(v) = s.min_filter {
                if !first { json.push(','); }
                let _ = write!(json, r#""minFilter":{}"#, v);
                first = false;
            }
            if let Some(v) = s.wrap_s {
                if !first { json.push(','); }
                let _ = write!(json, r#""wrapS":{}"#, v);
                first = false;
            }
            if let Some(v) = s.wrap_t {
                if !first { json.push(','); }
                let _ = write!(json, r#""wrapT":{}"#, v);
            }
            json.push('}');
        }
        json.push(']');
    }
}

fn write_tex_transform_json(tr: &TextureTransform, json: &mut String) {
    json.push_str(r#","extensions":{"KHR_texture_transform":{"offset":["#);
    write_json_f32(tr.offset[0], json);
    json.push(',');
    write_json_f32(tr.offset[1], json);
    json.push_str(r#"],"scale":["#);
    write_json_f32(tr.scale[0], json);
    json.push(',');
    write_json_f32(tr.scale[1], json);
    json.push(']');
    if tr.rotation != 0.0 {
        json.push_str(r#","rotation":"#);
        write_json_f32(tr.rotation, json);
    }
    if let Some(tc) = tr.tex_coord {
        let _ = write!(json, r#","texCoord":{}"#, tc);
    }
    json.push_str("}}");
}

fn write_tex_info_json(ti: &TextureInfo, json: &mut String) {
    let _ = write!(json, r#"{{"index":{}"#, ti.index);
    if ti.tex_coord != 0 {
        let _ = write!(json, r#","texCoord":{}"#, ti.tex_coord);
    }
    if let Some(ref tr) = ti.transform {
        write_tex_transform_json(tr, json);
    }
    json.push('}');
}

fn write_material_json(m: &Material, json: &mut String) {
    json.push('{');
    let mut first = true;
    if let Some(ref name) = m.name {
        json.push_str(r#""name":"#);
        write_json_str(name, json);
        first = false;
    }

    // pbrMetallicRoughness
    if !first { json.push(','); }
    json.push_str(r#""pbrMetallicRoughness":{"#);
    let mut pfirst = true;
    if m.pbr.base_color_factor != [1.0, 1.0, 1.0, 1.0] {
        json.push_str(r#""baseColorFactor":["#);
        for (k, &v) in m.pbr.base_color_factor.iter().enumerate() {
            if k > 0 { json.push(','); }
            write_json_f32(v, json);
        }
        json.push(']');
        pfirst = false;
    }
    if let Some(ref bct) = m.pbr.base_color_texture {
        if !pfirst { json.push(','); }
        json.push_str(r#""baseColorTexture":"#);
        write_tex_info_json(bct, json);
        pfirst = false;
    }
    if (m.pbr.metallic_factor - 1.0).abs() > 1e-6 {
        if !pfirst { json.push(','); }
        json.push_str(r#""metallicFactor":"#);
        write_json_f32(m.pbr.metallic_factor, json);
        pfirst = false;
    }
    if (m.pbr.roughness_factor - 1.0).abs() > 1e-6 {
        if !pfirst { json.push(','); }
        json.push_str(r#""roughnessFactor":"#);
        write_json_f32(m.pbr.roughness_factor, json);
        pfirst = false;
    }
    if let Some(ref mrt) = m.pbr.metallic_roughness_texture {
        if !pfirst { json.push(','); }
        json.push_str(r#""metallicRoughnessTexture":"#);
        write_tex_info_json(mrt, json);
    }
    json.push('}');

    if let Some(ref nt) = m.normal_texture {
        let _ = write!(json, r#","normalTexture":{{"index":{}"#, nt.index);
        if nt.tex_coord != 0 {
            let _ = write!(json, r#","texCoord":{}"#, nt.tex_coord);
        }
        if (nt.scale - 1.0).abs() > 1e-6 {
            json.push_str(r#","scale":"#);
            write_json_f32(nt.scale, json);
        }
        if let Some(ref tr) = nt.transform {
            write_tex_transform_json(tr, json);
        }
        json.push('}');
    }
    if let Some(ref ot) = m.occlusion_texture {
        let _ = write!(json, r#","occlusionTexture":{{"index":{}"#, ot.index);
        if ot.tex_coord != 0 {
            let _ = write!(json, r#","texCoord":{}"#, ot.tex_coord);
        }
        if (ot.strength - 1.0).abs() > 1e-6 {
            json.push_str(r#","strength":"#);
            write_json_f32(ot.strength, json);
        }
        if let Some(ref tr) = ot.transform {
            write_tex_transform_json(tr, json);
        }
        json.push('}');
    }
    if let Some(ref et) = m.emissive_texture {
        json.push_str(r#","emissiveTexture":"#);
        write_tex_info_json(et, json);
    }
    if m.emissive_factor != [0.0, 0.0, 0.0] {
        json.push_str(r#","emissiveFactor":["#);
        write_json_f32(m.emissive_factor[0], json);
        json.push(',');
        write_json_f32(m.emissive_factor[1], json);
        json.push(',');
        write_json_f32(m.emissive_factor[2], json);
        json.push(']');
    }
    if m.alpha_mode != AlphaMode::Opaque {
        json.push_str(r#","alphaMode":"#);
        write_json_str(m.alpha_mode.as_str(), json);
        if m.alpha_mode == AlphaMode::Mask && (m.alpha_cutoff - 0.5).abs() > 1e-6 {
            json.push_str(r#","alphaCutoff":"#);
            write_json_f32(m.alpha_cutoff, json);
        }
    }
    if m.double_sided {
        json.push_str(r#","doubleSided":true"#);
    }
    if m.unlit {
        json.push_str(r#","extensions":{"KHR_materials_unlit":{}}"#);
    }
    json.push('}');
}

fn write_f32_3_slice<W: Write>(
    w: &mut W,
    data: &[[f32; 3]],
    scratch: &mut Vec<u8>,
) -> Result<(), GlbError> {
    #[cfg(target_endian = "little")]
    {
        let _ = scratch;
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 12)
        };
        w.write_all(bytes)?;
        Ok(())
    }
    #[cfg(not(target_endian = "little"))]
    {
        scratch.clear();
        for v in data {
            scratch.extend_from_slice(&v[0].to_le_bytes());
            scratch.extend_from_slice(&v[1].to_le_bytes());
            scratch.extend_from_slice(&v[2].to_le_bytes());
            if scratch.len() >= 65520 {
                w.write_all(scratch)?;
                scratch.clear();
            }
        }
        if !scratch.is_empty() {
            w.write_all(scratch)?;
        }
        Ok(())
    }
}

fn write_f32_2_slice<W: Write>(
    w: &mut W,
    data: &[[f32; 2]],
    scratch: &mut Vec<u8>,
) -> Result<(), GlbError> {
    #[cfg(target_endian = "little")]
    {
        let _ = scratch;
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 8)
        };
        w.write_all(bytes)?;
        Ok(())
    }
    #[cfg(not(target_endian = "little"))]
    {
        scratch.clear();
        for v in data {
            scratch.extend_from_slice(&v[0].to_le_bytes());
            scratch.extend_from_slice(&v[1].to_le_bytes());
            if scratch.len() >= 65528 {
                w.write_all(scratch)?;
                scratch.clear();
            }
        }
        if !scratch.is_empty() {
            w.write_all(scratch)?;
        }
        Ok(())
    }
}

fn write_f32_4_slice<W: Write>(
    w: &mut W,
    data: &[[f32; 4]],
    scratch: &mut Vec<u8>,
) -> Result<(), GlbError> {
    #[cfg(target_endian = "little")]
    {
        let _ = scratch;
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 16)
        };
        w.write_all(bytes)?;
        Ok(())
    }
    #[cfg(not(target_endian = "little"))]
    {
        scratch.clear();
        for v in data {
            for &c in v {
                scratch.extend_from_slice(&c.to_le_bytes());
            }
            if scratch.len() >= 65520 {
                w.write_all(scratch)?;
                scratch.clear();
            }
        }
        if !scratch.is_empty() {
            w.write_all(scratch)?;
        }
        Ok(())
    }
}

fn write_u32_slice<W: Write>(
    w: &mut W,
    data: &[u32],
    scratch: &mut Vec<u8>,
) -> Result<(), GlbError> {
    #[cfg(target_endian = "little")]
    {
        let _ = scratch;
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
        };
        w.write_all(bytes)?;
        Ok(())
    }
    #[cfg(not(target_endian = "little"))]
    {
        scratch.clear();
        for &v in data {
            scratch.extend_from_slice(&v.to_le_bytes());
            if scratch.len() >= 65532 {
                w.write_all(scratch)?;
                scratch.clear();
            }
        }
        if !scratch.is_empty() {
            w.write_all(scratch)?;
        }
        Ok(())
    }
}

fn write_u16_from_u32_slice<W: Write>(
    w: &mut W,
    data: &[u32],
    scratch: &mut Vec<u8>,
) -> Result<(), GlbError> {
    scratch.clear();
    for &v in data {
        scratch.extend_from_slice(&(v as u16).to_le_bytes());
        if scratch.len() >= 65534 {
            w.write_all(scratch)?;
            scratch.clear();
        }
    }
    if !scratch.is_empty() {
        w.write_all(scratch)?;
    }
    Ok(())
}
