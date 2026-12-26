//! Spec-exact `KHR_mesh_quantization` quantizer and GLB writer supporting BOTH:
//! - `QuantizeMode::QuantizedRaw` (zero-decode-CPU instant GPU upload, 12-16 bytes/vert)
//! - `QuantizeMode::MeshoptCompressed` (`KHR_mesh_quantization` + `EXT_meshopt_compression`)
//!
//! Also provides `read_glb` / `read_glb_file` with pure-Rust `EXT_meshopt_compression` decoding.

use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use below_glb::json::write_json_str;
use below_glb::{
    collect_scene_extensions, pad4, read_glb_with_hooks, write_extensions_list, write_glb_raw,
    write_scene_assets_json, GlbError, MeshPrim, MeshoptBufferViewInfo, ReadHooks, Scene,
};

use crate::filters::{encode_filter_oct_vec3, Filter};
use crate::index::{decode_index_buffer_bytes, decode_index_sequence_bytes, encode_index_buffer};
use crate::optimize::optimize_mesh;
use crate::vertex::{decode_vertex_buffer, encode_vertex_buffer_version};

/// Output encoding mode for quantized GLBs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizeMode {
    /// `KHR_mesh_quantization` only (no meshopt compression).
    /// Zero CPU decode time on Quest / WebGPU; interleaved 12-16 bytes/vert.
    QuantizedRaw,
    /// `KHR_mesh_quantization` + `EXT_meshopt_compression`.
    /// Smallest payload with sub-millisecond decode in `MeshoptDecoder` / Three.js.
    MeshoptCompressed,
}

/// Configuration for quantizing and writing a `Scene` to GLB.
#[derive(Debug, Clone, Copy)]
pub struct QuantizeOptions {
    pub mode: QuantizeMode,
    /// `false` = `UNSIGNED_SHORT` [0..65535] (default); `true` = `SHORT` [-32767..32767].
    pub position_signed: bool,
    /// Run Tipsify vertex-cache + vertex-fetch optimization before encoding.
    /// Defaults to `true` for `MeshoptCompressed`, `false` for `QuantizedRaw`.
    pub optimize_mesh: bool,
    /// `EXT_meshopt_compression` vertex codec version (`1` = v1 `0xa1` default, `0` = v0 `0xa0`).
    pub meshopt_version: u8,
    /// Use `OCTAHEDRAL` filter for normals in `MeshoptCompressed` mode (2 active bytes/vert).
    pub octahedral_normals: bool,
}

impl QuantizeOptions {
    pub fn quantized_raw() -> Self {
        Self {
            mode: QuantizeMode::QuantizedRaw,
            position_signed: false,
            optimize_mesh: false,
            meshopt_version: 1,
            octahedral_normals: false,
        }
    }

    pub fn meshopt() -> Self {
        Self {
            mode: QuantizeMode::MeshoptCompressed,
            position_signed: false,
            optimize_mesh: true,
            meshopt_version: 1,
            octahedral_normals: true,
        }
    }
}

impl Default for QuantizeOptions {
    fn default() -> Self {
        Self::meshopt()
    }
}

/// Local-box quantization transform for one primitive (placed on its glTF node).
#[derive(Debug, Clone, Copy)]
pub struct QuantizeTransform {
    pub translation: [f64; 3],
    pub scale: [f64; 3],
}

/// Quantize a `Scene` and write it as a GLB 2.0 byte buffer.
pub fn write_glb_quantized(
    scene: &Scene,
    opts: &QuantizeOptions,
) -> Result<Vec<u8>, GlbError> {
    let mut out = Vec::new();
    write_glb_quantized_to_writer(scene, opts, &mut out)?;
    Ok(out)
}

/// Quantize a `Scene` and write it to a `.glb` file on disk.
pub fn write_glb_quantized_file(
    scene: &Scene,
    opts: &QuantizeOptions,
    path: &Path,
) -> Result<(), GlbError> {
    let file = File::create(path)?;
    let mut writer = BufWriter::with_capacity(1024 * 1024, file);
    write_glb_quantized_to_writer(scene, opts, &mut writer)?;
    writer.flush()?;
    Ok(())
}

/// Quantize a `Scene` and write it to any `std::io::Write`.
pub fn write_glb_quantized_to_writer<W: Write>(
    scene: &Scene,
    opts: &QuantizeOptions,
    writer: &mut W,
) -> Result<(), GlbError> {
    match opts.mode {
        QuantizeMode::QuantizedRaw => write_quantized_raw(scene, opts, writer),
        QuantizeMode::MeshoptCompressed => write_meshopt_compressed(scene, opts, writer),
    }
}

/// Read a GLB (supporting uncompressed, `KHR_mesh_quantization`, AND `EXT_meshopt_compression`!)
/// using our 100% pure-Rust decoder.
pub fn read_glb(bytes: &[u8]) -> Result<Scene, GlbError> {
    let hook = |info: &MeshoptBufferViewInfo, src: &[u8]| -> Result<Vec<u8>, GlbError> {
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
                "unknown EXT_meshopt_compression mode '{}'",
                other
            ))),
        }
    };
    let hooks = ReadHooks {
        decode_meshopt: Some(&hook),
        decode_draco: None,
    };
    read_glb_with_hooks(bytes, &hooks)
}

/// Read a GLB file from disk (supporting `EXT_meshopt_compression` and `KHR_mesh_quantization`).
pub fn read_glb_file(path: &Path) -> Result<Scene, GlbError> {
    let bytes = std::fs::read(path)?;
    read_glb(&bytes)
}

fn uvs_in_unit_range(uvs: &[[f32; 2]]) -> bool {
    uvs.iter()
        .all(|uv| uv[0] >= -1e-6 && uv[0] <= 1.0 + 1e-6 && uv[1] >= -1e-6 && uv[1] <= 1.0 + 1e-6)
}

#[inline]
fn quantize_norm_i8(v: f32) -> i8 {
    (v.clamp(-1.0, 1.0) * 127.0).round().clamp(-127.0, 127.0) as i8
}

#[inline]
fn quantize_unorm_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round().clamp(0.0, 255.0) as u8
}

#[inline]
fn quantize_unorm_u16(v: f32) -> u16 {
    (v.clamp(0.0, 1.0) * 65535.0).round().clamp(0.0, 65535.0) as u16
}

fn compute_pos_transform(prim: &MeshPrim, signed: bool) -> QuantizeTransform {
    let (min, max) = prim.bounds().unwrap_or(([0.0; 3], [0.0; 3]));
    if signed {
        let cx = (min[0] as f64 + max[0] as f64) * 0.5;
        let cy = (min[1] as f64 + max[1] as f64) * 0.5;
        let cz = (min[2] as f64 + max[2] as f64) * 0.5;
        let half = ((max[0] as f64 - min[0] as f64)
            .max(max[1] as f64 - min[1] as f64)
            .max(max[2] as f64 - min[2] as f64)
            * 0.5)
            .max(1e-6);
        QuantizeTransform {
            translation: [cx, cy, cz],
            scale: [half, half, half],
        }
    } else {
        let extent = (max[0] as f64 - min[0] as f64)
            .max(max[1] as f64 - min[1] as f64)
            .max(max[2] as f64 - min[2] as f64)
            .max(1e-6);
        QuantizeTransform {
            translation: [min[0] as f64, min[1] as f64, min[2] as f64],
            scale: [extent, extent, extent],
        }
    }
}

/// Encoded per-primitive payload for `QuantizedRaw`.
struct RawQuantizedPrim {
    vertex_bytes: Vec<u8>,
    vertex_stride: usize,
    vertex_count: usize,
    pos_comp_type: u32,
    pos_min: [i32; 3],
    pos_max: [i32; 3],
    uv_info: Option<(usize, u32, bool)>, // (byte_offset, comp_type, normalized)
    norm_offset: Option<usize>,
    col_offset: Option<usize>,
    index_bytes: Vec<u8>,
    index_count: usize,
    index_u16: bool,
    transform: QuantizeTransform,
    material_idx: usize,
}

fn encode_one_raw_prim(prim: &MeshPrim, opts: &QuantizeOptions) -> RawQuantizedPrim {
    let mut owned;
    let p: &MeshPrim = if opts.optimize_mesh {
        owned = prim.clone();
        optimize_mesh(&mut owned);
        &owned
    } else {
        prim
    };

    let vcount = p.positions.len();
    let transform = compute_pos_transform(p, opts.position_signed);
    let inv_scale = 1.0 / transform.scale[0];

    let has_uv = p.uvs.is_some();
    let uv_u16 = p.uvs.as_deref().map_or(false, uvs_in_unit_range);
    let has_norm = p.normals.is_some();
    let has_col = p.colors.is_some();

    // Pack interleaved vertex layout cleanly into 12-16 bytes/vert respecting glTF alignment!
    let mut off = 6usize; // POSITION VEC3 u16/i16 at offset 0 (6 bytes)
    let mut uv_info = None;
    let mut norm_offset = None;
    let mut col_offset = None;

    if has_uv {
        if uv_u16 {
            // u16 VEC2 at offset 6 (2-byte aligned, 4 bytes -> 10 bytes)
            uv_info = Some((off, 5123, true));
            off += 4;
        } else {
            // f32 VEC2 must be 4-byte aligned
            off = pad4(off);
            uv_info = Some((off, 5126, false));
            off += 8;
        }
    }
    if has_norm {
        // i8 VEC3 (1-byte aligned, 3 bytes)
        norm_offset = Some(off);
        off += 3;
    }
    if has_col {
        // u8 VEC4 (1-byte aligned, 4 bytes)
        col_offset = Some(off);
        off += 4;
    }
    let stride = pad4(off).max(4);

    let mut vertex_bytes = vec![0u8; vcount * stride];
    let pos_comp_type = if opts.position_signed { 5122 } else { 5123 };

    let pack_range = |start: usize, end: usize, dst: &mut [u8]| -> ([i32; 3], [i32; 3]) {
        let mut pmin = [i32::MAX; 3];
        let mut pmax = [i32::MIN; 3];
        let uvs = p.uvs.as_deref();
        let norms = p.normals.as_deref();
        let cols = p.colors.as_deref();

        for (local_i, i) in (start..end).enumerate() {
            let base = local_i * stride;
            let pos = p.positions[i];
            let nx = (pos[0] as f64 - transform.translation[0]) * inv_scale;
            let ny = (pos[1] as f64 - transform.translation[1]) * inv_scale;
            let nz = (pos[2] as f64 - transform.translation[2]) * inv_scale;

            if opts.position_signed {
                let qx = (nx * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
                let qy = (ny * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
                let qz = (nz * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
                let q = [qx as i32, qy as i32, qz as i32];
                for k in 0..3 {
                    if q[k] < pmin[k] { pmin[k] = q[k]; }
                    if q[k] > pmax[k] { pmax[k] = q[k]; }
                }
                dst[base..base + 2].copy_from_slice(&qx.to_le_bytes());
                dst[base + 2..base + 4].copy_from_slice(&qy.to_le_bytes());
                dst[base + 4..base + 6].copy_from_slice(&qz.to_le_bytes());
            } else {
                let qx = (nx * 65535.0).round().clamp(0.0, 65535.0) as u16;
                let qy = (ny * 65535.0).round().clamp(0.0, 65535.0) as u16;
                let qz = (nz * 65535.0).round().clamp(0.0, 65535.0) as u16;
                let q = [qx as i32, qy as i32, qz as i32];
                for k in 0..3 {
                    if q[k] < pmin[k] { pmin[k] = q[k]; }
                    if q[k] > pmax[k] { pmax[k] = q[k]; }
                }
                dst[base..base + 2].copy_from_slice(&qx.to_le_bytes());
                dst[base + 2..base + 4].copy_from_slice(&qy.to_le_bytes());
                dst[base + 4..base + 6].copy_from_slice(&qz.to_le_bytes());
            }

            if let Some((uoff, comp, _)) = uv_info {
                let uv = uvs.unwrap()[i];
                if comp == 5123 {
                    let qu = quantize_unorm_u16(uv[0]);
                    let qv = quantize_unorm_u16(uv[1]);
                    dst[base + uoff..base + uoff + 2].copy_from_slice(&qu.to_le_bytes());
                    dst[base + uoff + 2..base + uoff + 4].copy_from_slice(&qv.to_le_bytes());
                } else {
                    dst[base + uoff..base + uoff + 4].copy_from_slice(&uv[0].to_le_bytes());
                    dst[base + uoff + 4..base + uoff + 8].copy_from_slice(&uv[1].to_le_bytes());
                }
            }

            if let Some(noff) = norm_offset {
                let n = norms.unwrap()[i];
                let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                let inv = if len > 1e-12 { 1.0 / len } else { 0.0 };
                dst[base + noff] = quantize_norm_i8(n[0] * inv) as u8;
                dst[base + noff + 1] = quantize_norm_i8(n[1] * inv) as u8;
                dst[base + noff + 2] = quantize_norm_i8(n[2] * inv) as u8;
            }

            if let Some(coff) = col_offset {
                let c = cols.unwrap()[i];
                dst[base + coff] = quantize_unorm_u8(c[0]);
                dst[base + coff + 1] = quantize_unorm_u8(c[1]);
                dst[base + coff + 2] = quantize_unorm_u8(c[2]);
                dst[base + coff + 3] = quantize_unorm_u8(c[3]);
            }
        }
        (pmin, pmax)
    };

    let (pos_min, pos_max) = if vcount == 0 {
        ([0; 3], [0; 3])
    } else {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if vcount >= 65536 {
                let nthreads = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(8);
                let chunk_v = (vcount + nthreads - 1) / nthreads;
                let mut g_min = [i32::MAX; 3];
                let mut g_max = [i32::MIN; 3];
                std::thread::scope(|s| {
                    let mut handles = Vec::new();
                    let mut rest = vertex_bytes.as_mut_slice();
                    let mut start = 0usize;
                    while start < vcount {
                        let end = (start + chunk_v).min(vcount);
                        let (chunk, next_rest) = rest.split_at_mut((end - start) * stride);
                        rest = next_rest;
                        let pr = &pack_range;
                        handles.push(s.spawn(move || pr(start, end, chunk)));
                        start = end;
                    }
                    for h in handles {
                        let (mn, mx) = h.join().unwrap();
                        for k in 0..3 {
                            if mn[k] < g_min[k] { g_min[k] = mn[k]; }
                            if mx[k] > g_max[k] { g_max[k] = mx[k]; }
                        }
                    }
                });
                (g_min, g_max)
            } else {
                pack_range(0, vcount, &mut vertex_bytes)
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            pack_range(0, vcount, &mut vertex_bytes)
        }
    };

    let index_u16 = vcount <= 65535;
    let index_bytes = if index_u16 {
        let mut buf = vec![0u8; p.indices.len() * 2];
        for (dst, &idx) in buf.chunks_exact_mut(2).zip(p.indices.iter()) {
            let b = (idx as u16).to_le_bytes();
            dst[0] = b[0];
            dst[1] = b[1];
        }
        buf
    } else {
        #[cfg(target_endian = "little")]
        {
            let slice = unsafe {
                std::slice::from_raw_parts(p.indices.as_ptr() as *const u8, p.indices.len() * 4)
            };
            slice.to_vec()
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut buf = vec![0u8; p.indices.len() * 4];
            for (dst, &idx) in buf.chunks_exact_mut(4).zip(p.indices.iter()) {
                dst.copy_from_slice(&idx.to_le_bytes());
            }
            buf
        }
    };

    RawQuantizedPrim {
        vertex_bytes,
        vertex_stride: stride,
        vertex_count: vcount,
        pos_comp_type,
        pos_min,
        pos_max,
        uv_info,
        norm_offset,
        col_offset,
        index_bytes,
        index_count: p.indices.len(),
        index_u16,
        transform,
        material_idx: p.material_idx,
    }
}

fn write_quantized_raw<W: Write>(
    scene: &Scene,
    opts: &QuantizeOptions,
    writer: &mut W,
) -> Result<(), GlbError> {
    let encoded: Vec<RawQuantizedPrim> = {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if scene.primitives.len() >= 2 {
                let mut results: Vec<Option<RawQuantizedPrim>> =
                    (0..scene.primitives.len()).map(|_| None).collect();
                std::thread::scope(|s| {
                    let mut handles = Vec::new();
                    for (slot, prim) in results.iter_mut().zip(scene.primitives.iter()) {
                        handles.push(s.spawn(move || {
                            *slot = Some(encode_one_raw_prim(prim, opts));
                        }));
                    }
                    for h in handles {
                        h.join().unwrap();
                    }
                });
                results.into_iter().map(|r| r.unwrap()).collect()
            } else {
                scene
                    .primitives
                    .iter()
                    .map(|p| encode_one_raw_prim(p, opts))
                    .collect()
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            scene
                .primitives
                .iter()
                .map(|p| encode_one_raw_prim(p, opts))
                .collect()
        }
    };

    struct Bv {
        byte_offset: usize,
        byte_length: usize,
        byte_stride: Option<usize>,
        target: Option<u32>,
    }
    struct Acc {
        bv: usize,
        byte_offset: usize,
        comp_type: u32,
        normalized: bool,
        count: usize,
        acc_type: &'static str,
        min: Option<[i32; 3]>,
        max: Option<[i32; 3]>,
    }
    struct PrimRef {
        pos_acc: usize,
        uv_acc: Option<usize>,
        norm_acc: Option<usize>,
        col_acc: Option<usize>,
        idx_acc: usize,
        material_idx: usize,
        transform: QuantizeTransform,
    }

    let mut bvs: Vec<Bv> = Vec::new();
    let mut accs: Vec<Acc> = Vec::new();
    let mut prim_refs: Vec<PrimRef> = Vec::with_capacity(encoded.len());
    let est_bin: usize = encoded
        .iter()
        .map(|ep| pad4(ep.vertex_bytes.len()) + pad4(ep.index_bytes.len()))
        .sum::<usize>()
        + scene
            .images
            .iter()
            .map(|im| pad4(im.data.len()))
            .sum::<usize>();
    let mut bin: Vec<u8> = Vec::with_capacity(est_bin);

    for ep in &encoded {
        let v_bv = bvs.len();
        let v_off = bin.len();
        bin.extend_from_slice(&ep.vertex_bytes);
        let pad = pad4(bin.len()) - bin.len();
        bin.resize(bin.len() + pad, 0);
        bvs.push(Bv {
            byte_offset: v_off,
            byte_length: ep.vertex_bytes.len(),
            byte_stride: Some(ep.vertex_stride),
            target: Some(34962),
        });

        let pos_acc = accs.len();
        accs.push(Acc {
            bv: v_bv,
            byte_offset: 0,
            comp_type: ep.pos_comp_type,
            normalized: true,
            count: ep.vertex_count,
            acc_type: "VEC3",
            min: Some(ep.pos_min),
            max: Some(ep.pos_max),
        });

        let uv_acc = ep.uv_info.map(|(uoff, comp, norm)| {
            let a = accs.len();
            accs.push(Acc {
                bv: v_bv,
                byte_offset: uoff,
                comp_type: comp,
                normalized: norm,
                count: ep.vertex_count,
                acc_type: "VEC2",
                min: None,
                max: None,
            });
            a
        });

        let norm_acc = ep.norm_offset.map(|noff| {
            let a = accs.len();
            accs.push(Acc {
                bv: v_bv,
                byte_offset: noff,
                comp_type: 5120,
                normalized: true,
                count: ep.vertex_count,
                acc_type: "VEC3",
                min: None,
                max: None,
            });
            a
        });

        let col_acc = ep.col_offset.map(|coff| {
            let a = accs.len();
            accs.push(Acc {
                bv: v_bv,
                byte_offset: coff,
                comp_type: 5121,
                normalized: true,
                count: ep.vertex_count,
                acc_type: "VEC4",
                min: None,
                max: None,
            });
            a
        });

        let i_bv = bvs.len();
        let i_off = bin.len();
        bin.extend_from_slice(&ep.index_bytes);
        let ipad = pad4(bin.len()) - bin.len();
        bin.resize(bin.len() + ipad, 0);
        bvs.push(Bv {
            byte_offset: i_off,
            byte_length: ep.index_bytes.len(),
            byte_stride: None,
            target: Some(34963),
        });

        let idx_acc = accs.len();
        accs.push(Acc {
            bv: i_bv,
            byte_offset: 0,
            comp_type: if ep.index_u16 { 5123 } else { 5125 },
            normalized: false,
            count: ep.index_count,
            acc_type: "SCALAR",
            min: None,
            max: None,
        });

        prim_refs.push(PrimRef {
            pos_acc,
            uv_acc,
            norm_acc,
            col_acc,
            idx_acc,
            material_idx: ep.material_idx,
            transform: ep.transform,
        });
    }

    let mut img_bvs: Vec<Option<usize>> = Vec::with_capacity(scene.images.len());
    for img in &scene.images {
        if !img.data.is_empty() {
            let bv = bvs.len();
            let off = bin.len();
            bin.extend_from_slice(&img.data);
            let p = pad4(bin.len()) - bin.len();
            bin.resize(bin.len() + p, 0);
            bvs.push(Bv {
                byte_offset: off,
                byte_length: img.data.len(),
                byte_stride: None,
                target: None,
            });
            img_bvs.push(Some(bv));
        } else {
            img_bvs.push(None);
        }
    }

    let (ext_used, ext_req) = collect_scene_extensions(
        scene,
        &["KHR_mesh_quantization"],
        &["KHR_mesh_quantization"],
    );

    let mut json = String::with_capacity(4096);
    json.push_str(r#"{"asset":{"version":"2.0","generator":"#);
    write_json_str(
        scene.asset_generator.as_deref().unwrap_or("below-meshopt"),
        &mut json,
    );
    json.push('}');
    write_extensions_list(&mut json, &ext_used, &ext_req);

    // One node + one mesh per primitive so each carries its tight local quantization transform
    if !prim_refs.is_empty() {
        json.push_str(r#","scene":0,"scenes":[{"nodes":["#);
        for i in 0..prim_refs.len() {
            if i > 0 { json.push(','); }
            let _ = write!(json, "{}", i);
        }
        json.push_str(r#"]}],"nodes":["#);
        for (i, pr) in prim_refs.iter().enumerate() {
            if i > 0 { json.push(','); }
            let t = pr.transform.translation;
            let s = pr.transform.scale;
            let _ = write!(
                json,
                r#"{{"mesh":{},"translation":[{},{},{}],"scale":[{},{},{}]}}"#,
                i, t[0], t[1], t[2], s[0], s[1], s[2]
            );
        }
        json.push_str(r#"],"meshes":["#);
        for (i, pr) in prim_refs.iter().enumerate() {
            if i > 0 { json.push(','); }
            let _ = write!(json, r#"{{"primitives":[{{"attributes":{{"POSITION":{}"#, pr.pos_acc);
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
            json.push_str("}]}");
        }
        json.push(']');
    } else {
        json.push_str(r#","scene":0,"scenes":[{}]"#);
    }

    // Accessors
    if !accs.is_empty() {
        json.push_str(r#","accessors":["#);
        for (i, a) in accs.iter().enumerate() {
            if i > 0 { json.push(','); }
            let _ = write!(
                json,
                r#"{{"bufferView":{}"#,
                a.bv
            );
            if a.byte_offset != 0 {
                let _ = write!(json, r#","byteOffset":{}"#, a.byte_offset);
            }
            let _ = write!(
                json,
                r#","componentType":{},"count":{},"type":"{}""#,
                a.comp_type, a.count, a.acc_type
            );
            if a.normalized {
                json.push_str(r#","normalized":true"#);
            }
            if let Some(min) = a.min {
                let _ = write!(json, r#","min":[{},{},{}]"#, min[0], min[1], min[2]);
            }
            if let Some(max) = a.max {
                let _ = write!(json, r#","max":[{},{},{}]"#, max[0], max[1], max[2]);
            }
            json.push('}');
        }
        json.push(']');
    }

    // BufferViews
    if !bvs.is_empty() {
        json.push_str(r#","bufferViews":["#);
        for (i, bv) in bvs.iter().enumerate() {
            if i > 0 { json.push(','); }
            let _ = write!(
                json,
                r#"{{"buffer":0,"byteOffset":{},"byteLength":{}"#,
                bv.byte_offset, bv.byte_length
            );
            if let Some(s) = bv.byte_stride {
                let _ = write!(json, r#","byteStride":{}"#, s);
            }
            if let Some(t) = bv.target {
                let _ = write!(json, r#","target":{}"#, t);
            }
            json.push('}');
        }
        json.push(']');
    }

    if !bin.is_empty() {
        let _ = write!(json, r#","buffers":[{{"byteLength":{}}}]"#, bin.len());
    }

    write_scene_assets_json(scene, &img_bvs, &mut json);
    json.push('}');

    write_glb_raw(&json, &bin, writer)
}

/// Compressed attribute/index stream for `EXT_meshopt_compression`.
struct CompressedStream {
    compressed: Vec<u8>,
    uncompressed_len: usize,
    count: usize,
    byte_stride: usize,
    mode: &'static str,
    filter: Filter,
    target: u32,
}

struct MeshoptEncodedPrim {
    pos: CompressedStream,
    pos_comp_type: u32,
    pos_min: [i32; 3],
    pos_max: [i32; 3],
    norm: Option<CompressedStream>,
    uv: Option<(CompressedStream, u32, bool)>,
    col: Option<CompressedStream>,
    idx: CompressedStream,
    idx_u16: bool,
    transform: QuantizeTransform,
    material_idx: usize,
}

fn encode_one_meshopt_prim(
    prim: &MeshPrim,
    opts: &QuantizeOptions,
) -> Result<MeshoptEncodedPrim, GlbError> {
    let mut owned;
    let p: &MeshPrim = if opts.optimize_mesh {
        owned = prim.clone();
        optimize_mesh(&mut owned);
        &owned
    } else {
        prim
    };

    let vcount = p.positions.len();
    let transform = compute_pos_transform(p, opts.position_signed);
    let inv_scale = 1.0 / transform.scale[0];

    let build_pos = || -> Result<(CompressedStream, u32, [i32; 3], [i32; 3]), GlbError> {
        let mut pos_raw = vec![0u8; vcount * 8];
        let mut pos_min = [i32::MAX; 3];
        let mut pos_max = [i32::MIN; 3];
        if vcount == 0 {
            pos_min = [0; 3];
            pos_max = [0; 3];
        }
        let pos_comp_type = if opts.position_signed { 5122 } else { 5123 };

        for i in 0..vcount {
            let pos = p.positions[i];
            let nx = (pos[0] as f64 - transform.translation[0]) * inv_scale;
            let ny = (pos[1] as f64 - transform.translation[1]) * inv_scale;
            let nz = (pos[2] as f64 - transform.translation[2]) * inv_scale;
            let base = i * 8;
            if opts.position_signed {
                let qx = (nx * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
                let qy = (ny * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
                let qz = (nz * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
                let q = [qx as i32, qy as i32, qz as i32];
                for k in 0..3 {
                    if q[k] < pos_min[k] { pos_min[k] = q[k]; }
                    if q[k] > pos_max[k] { pos_max[k] = q[k]; }
                }
                pos_raw[base..base + 2].copy_from_slice(&qx.to_le_bytes());
                pos_raw[base + 2..base + 4].copy_from_slice(&qy.to_le_bytes());
                pos_raw[base + 4..base + 6].copy_from_slice(&qz.to_le_bytes());
            } else {
                let qx = (nx * 65535.0).round().clamp(0.0, 65535.0) as u16;
                let qy = (ny * 65535.0).round().clamp(0.0, 65535.0) as u16;
                let qz = (nz * 65535.0).round().clamp(0.0, 65535.0) as u16;
                let q = [qx as i32, qy as i32, qz as i32];
                for k in 0..3 {
                    if q[k] < pos_min[k] { pos_min[k] = q[k]; }
                    if q[k] > pos_max[k] { pos_max[k] = q[k]; }
                }
                pos_raw[base..base + 2].copy_from_slice(&qx.to_le_bytes());
                pos_raw[base + 2..base + 4].copy_from_slice(&qy.to_le_bytes());
                pos_raw[base + 4..base + 6].copy_from_slice(&qz.to_le_bytes());
            }
        }
        let pos_enc = encode_vertex_buffer_version(&pos_raw, vcount, 8, opts.meshopt_version)
            .map_err(|e| GlbError::InvalidGltf(e.to_string()))?;
        Ok((
            CompressedStream {
                compressed: pos_enc,
                uncompressed_len: vcount * 8,
                count: vcount,
                byte_stride: 8,
                mode: "ATTRIBUTES",
                filter: Filter::None,
                target: 34962,
            },
            pos_comp_type,
            pos_min,
            pos_max,
        ))
    };

    let build_norm = || -> Result<Option<CompressedStream>, GlbError> {
        if let Some(ref norms) = p.normals {
            let (norm_raw, filter) = if opts.octahedral_normals {
                let raw = encode_filter_oct_vec3(norms, 4, 8)
                    .map_err(|e| GlbError::InvalidGltf(e.to_string()))?;
                (raw, Filter::Octahedral)
            } else {
                let mut raw = vec![0u8; norms.len() * 4];
                for (i, n) in norms.iter().enumerate() {
                    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                    let inv = if len > 1e-12 { 1.0 / len } else { 0.0 };
                    raw[i * 4] = quantize_norm_i8(n[0] * inv) as u8;
                    raw[i * 4 + 1] = quantize_norm_i8(n[1] * inv) as u8;
                    raw[i * 4 + 2] = quantize_norm_i8(n[2] * inv) as u8;
                }
                (raw, Filter::None)
            };
            let enc = encode_vertex_buffer_version(&norm_raw, norms.len(), 4, opts.meshopt_version)
                .map_err(|e| GlbError::InvalidGltf(e.to_string()))?;
            Ok(Some(CompressedStream {
                compressed: enc,
                uncompressed_len: norms.len() * 4,
                count: norms.len(),
                byte_stride: 4,
                mode: "ATTRIBUTES",
                filter,
                target: 34962,
            }))
        } else {
            Ok(None)
        }
    };

    let build_uv = || -> Result<Option<(CompressedStream, u32, bool)>, GlbError> {
        if let Some(ref uvs) = p.uvs {
            if uvs_in_unit_range(uvs) {
                let mut raw = vec![0u8; uvs.len() * 4];
                for (i, uv) in uvs.iter().enumerate() {
                    let qu = quantize_unorm_u16(uv[0]);
                    let qv = quantize_unorm_u16(uv[1]);
                    raw[i * 4..i * 4 + 2].copy_from_slice(&qu.to_le_bytes());
                    raw[i * 4 + 2..i * 4 + 4].copy_from_slice(&qv.to_le_bytes());
                }
                let enc = encode_vertex_buffer_version(&raw, uvs.len(), 4, opts.meshopt_version)
                    .map_err(|e| GlbError::InvalidGltf(e.to_string()))?;
                Ok(Some((
                    CompressedStream {
                        compressed: enc,
                        uncompressed_len: uvs.len() * 4,
                        count: uvs.len(),
                        byte_stride: 4,
                        mode: "ATTRIBUTES",
                        filter: Filter::None,
                        target: 34962,
                    },
                    5123u32,
                    true,
                )))
            } else {
                let mut raw = vec![0u8; uvs.len() * 8];
                for (i, uv) in uvs.iter().enumerate() {
                    raw[i * 8..i * 8 + 4].copy_from_slice(&uv[0].to_le_bytes());
                    raw[i * 8 + 4..i * 8 + 8].copy_from_slice(&uv[1].to_le_bytes());
                }
                let enc = encode_vertex_buffer_version(&raw, uvs.len(), 8, opts.meshopt_version)
                    .map_err(|e| GlbError::InvalidGltf(e.to_string()))?;
                Ok(Some((
                    CompressedStream {
                        compressed: enc,
                        uncompressed_len: uvs.len() * 8,
                        count: uvs.len(),
                        byte_stride: 8,
                        mode: "ATTRIBUTES",
                        filter: Filter::None,
                        target: 34962,
                    },
                    5126u32,
                    false,
                )))
            }
        } else {
            Ok(None)
        }
    };

    let build_col = || -> Result<Option<CompressedStream>, GlbError> {
        if let Some(ref cols) = p.colors {
            let mut raw = vec![0u8; cols.len() * 4];
            for (i, c) in cols.iter().enumerate() {
                raw[i * 4] = quantize_unorm_u8(c[0]);
                raw[i * 4 + 1] = quantize_unorm_u8(c[1]);
                raw[i * 4 + 2] = quantize_unorm_u8(c[2]);
                raw[i * 4 + 3] = quantize_unorm_u8(c[3]);
            }
            let enc = encode_vertex_buffer_version(&raw, cols.len(), 4, opts.meshopt_version)
                .map_err(|e| GlbError::InvalidGltf(e.to_string()))?;
            Ok(Some(CompressedStream {
                compressed: enc,
                uncompressed_len: cols.len() * 4,
                count: cols.len(),
                byte_stride: 4,
                mode: "ATTRIBUTES",
                filter: Filter::None,
                target: 34962,
            }))
        } else {
            Ok(None)
        }
    };

    let idx_u16 = vcount <= 65535;
    let build_idx = || -> Result<CompressedStream, GlbError> {
        let idx_stride = if idx_u16 { 2 } else { 4 };
        let idx_enc = encode_index_buffer(&p.indices)
            .map_err(|e| GlbError::InvalidGltf(e.to_string()))?;
        Ok(CompressedStream {
            compressed: idx_enc,
            uncompressed_len: p.indices.len() * idx_stride,
            count: p.indices.len(),
            byte_stride: idx_stride,
            mode: "TRIANGLES",
            filter: Filter::None,
            target: 34963,
        })
    };

    let ((pos_stream, pos_comp_type, pos_min, pos_max), norm_stream, uv_stream, col_stream, idx_stream) = {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if vcount >= 65536 {
                std::thread::scope(|s| {
                    let h_idx = s.spawn(build_idx);
                    let h_pos = s.spawn(build_pos);
                    let h_norm = s.spawn(build_norm);
                    let h_uv = s.spawn(build_uv);
                    let col_res = build_col()?;
                    Ok::<_, GlbError>((
                        h_pos.join().unwrap()?,
                        h_norm.join().unwrap()?,
                        h_uv.join().unwrap()?,
                        col_res,
                        h_idx.join().unwrap()?,
                    ))
                })?
            } else {
                (build_pos()?, build_norm()?, build_uv()?, build_col()?, build_idx()?)
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            (build_pos()?, build_norm()?, build_uv()?, build_col()?, build_idx()?)
        }
    };

    Ok(MeshoptEncodedPrim {
        pos: pos_stream,
        pos_comp_type,
        pos_min,
        pos_max,
        norm: norm_stream,
        uv: uv_stream,
        col: col_stream,
        idx: idx_stream,
        idx_u16,
        transform,
        material_idx: p.material_idx,
    })
}

fn write_meshopt_compressed<W: Write>(
    scene: &Scene,
    opts: &QuantizeOptions,
    writer: &mut W,
) -> Result<(), GlbError> {
    let encoded: Vec<MeshoptEncodedPrim> = {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if scene.primitives.len() >= 2 {
                let mut results: Vec<Option<Result<MeshoptEncodedPrim, GlbError>>> =
                    (0..scene.primitives.len()).map(|_| None).collect();
                std::thread::scope(|s| {
                    let mut handles = Vec::new();
                    for (slot, prim) in results.iter_mut().zip(scene.primitives.iter()) {
                        handles.push(s.spawn(move || {
                            *slot = Some(encode_one_meshopt_prim(prim, opts));
                        }));
                    }
                    for h in handles {
                        h.join().unwrap();
                    }
                });
                let mut out = Vec::with_capacity(scene.primitives.len());
                for r in results {
                    out.push(r.unwrap()?);
                }
                out
            } else {
                scene
                    .primitives
                    .iter()
                    .map(|p| encode_one_meshopt_prim(p, opts))
                    .collect::<Result<Vec<_>, _>>()?
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            scene
                .primitives
                .iter()
                .map(|p| encode_one_meshopt_prim(p, opts))
                .collect::<Result<Vec<_>, _>>()?
        }
    };

    struct BvEntry {
        buffer: usize,
        byte_offset: usize,
        byte_length: usize,
        byte_stride: Option<usize>,
        target: Option<u32>,
        meshopt: Option<MeshoptBvMeta>,
    }
    struct MeshoptBvMeta {
        compressed_offset: usize,
        compressed_length: usize,
        byte_stride: usize,
        count: usize,
        mode: &'static str,
        filter: Filter,
    }
    struct AccEntry {
        bv: usize,
        comp_type: u32,
        normalized: bool,
        count: usize,
        acc_type: &'static str,
        min: Option<[i32; 3]>,
        max: Option<[i32; 3]>,
    }
    struct PrimRef {
        pos_acc: usize,
        norm_acc: Option<usize>,
        uv_acc: Option<usize>,
        col_acc: Option<usize>,
        idx_acc: usize,
        material_idx: usize,
        transform: QuantizeTransform,
    }

    let mut bvs: Vec<BvEntry> = Vec::new();
    let mut accs: Vec<AccEntry> = Vec::new();
    let mut prim_refs: Vec<PrimRef> = Vec::with_capacity(encoded.len());
    let est_bin: usize = encoded
        .iter()
        .map(|ep| {
            pad4(ep.pos.compressed.len())
                + ep.norm.as_ref().map_or(0, |s| pad4(s.compressed.len()))
                + ep.uv.as_ref().map_or(0, |(s, _, _)| pad4(s.compressed.len()))
                + ep.col.as_ref().map_or(0, |s| pad4(s.compressed.len()))
                + pad4(ep.idx.compressed.len())
        })
        .sum::<usize>()
        + scene
            .images
            .iter()
            .map(|im| pad4(im.data.len()))
            .sum::<usize>();
    let mut bin: Vec<u8> = Vec::with_capacity(est_bin);
    let mut fallback_offset = 0usize;

    let mut push_compressed = |stream: &CompressedStream| -> usize {
        let comp_off = bin.len();
        bin.extend_from_slice(&stream.compressed);
        let pad = pad4(bin.len()) - bin.len();
        bin.resize(bin.len() + pad, 0);

        let fb_off = fallback_offset;
        fallback_offset += pad4(stream.uncompressed_len);

        let bv_idx = bvs.len();
        bvs.push(BvEntry {
            buffer: 1, // fallback buffer
            byte_offset: fb_off,
            byte_length: stream.uncompressed_len,
            byte_stride: if stream.target == 34962 {
                Some(stream.byte_stride)
            } else {
                None
            },
            target: Some(stream.target),
            meshopt: Some(MeshoptBvMeta {
                compressed_offset: comp_off,
                compressed_length: stream.compressed.len(),
                byte_stride: stream.byte_stride,
                count: stream.count,
                mode: stream.mode,
                filter: stream.filter,
            }),
        });
        bv_idx
    };

    for ep in &encoded {
        let pos_bv = push_compressed(&ep.pos);
        let pos_acc = accs.len();
        accs.push(AccEntry {
            bv: pos_bv,
            comp_type: ep.pos_comp_type,
            normalized: true,
            count: ep.pos.count,
            acc_type: "VEC3",
            min: Some(ep.pos_min),
            max: Some(ep.pos_max),
        });

        let norm_acc = ep.norm.as_ref().map(|ns| {
            let bv = push_compressed(ns);
            let a = accs.len();
            accs.push(AccEntry {
                bv,
                comp_type: 5120,
                normalized: true,
                count: ns.count,
                acc_type: "VEC3",
                min: None,
                max: None,
            });
            a
        });

        let uv_acc = ep.uv.as_ref().map(|(us, comp, norm)| {
            let bv = push_compressed(us);
            let a = accs.len();
            accs.push(AccEntry {
                bv,
                comp_type: *comp,
                normalized: *norm,
                count: us.count,
                acc_type: "VEC2",
                min: None,
                max: None,
            });
            a
        });

        let col_acc = ep.col.as_ref().map(|cs| {
            let bv = push_compressed(cs);
            let a = accs.len();
            accs.push(AccEntry {
                bv,
                comp_type: 5121,
                normalized: true,
                count: cs.count,
                acc_type: "VEC4",
                min: None,
                max: None,
            });
            a
        });

        let idx_bv = push_compressed(&ep.idx);
        let idx_acc = accs.len();
        accs.push(AccEntry {
            bv: idx_bv,
            comp_type: if ep.idx_u16 { 5123 } else { 5125 },
            normalized: false,
            count: ep.idx.count,
            acc_type: "SCALAR",
            min: None,
            max: None,
        });

        prim_refs.push(PrimRef {
            pos_acc,
            norm_acc,
            uv_acc,
            col_acc,
            idx_acc,
            material_idx: ep.material_idx,
            transform: ep.transform,
        });
    }

    // Images live in buffer 0 (actual GLB BIN chunk)
    let mut img_bvs: Vec<Option<usize>> = Vec::with_capacity(scene.images.len());
    for img in &scene.images {
        if !img.data.is_empty() {
            let bv = bvs.len();
            let off = bin.len();
            bin.extend_from_slice(&img.data);
            let p = pad4(bin.len()) - bin.len();
            bin.resize(bin.len() + p, 0);
            bvs.push(BvEntry {
                buffer: 0,
                byte_offset: off,
                byte_length: img.data.len(),
                byte_stride: None,
                target: None,
                meshopt: None,
            });
            img_bvs.push(Some(bv));
        } else {
            img_bvs.push(None);
        }
    }

    let (ext_used, ext_req) = collect_scene_extensions(
        scene,
        &["KHR_mesh_quantization", "EXT_meshopt_compression"],
        &["KHR_mesh_quantization", "EXT_meshopt_compression"],
    );

    let mut json = String::with_capacity(4096);
    json.push_str(r#"{"asset":{"version":"2.0","generator":"#);
    write_json_str(
        scene.asset_generator.as_deref().unwrap_or("below-meshopt"),
        &mut json,
    );
    json.push('}');
    write_extensions_list(&mut json, &ext_used, &ext_req);

    if !prim_refs.is_empty() {
        json.push_str(r#","scene":0,"scenes":[{"nodes":["#);
        for i in 0..prim_refs.len() {
            if i > 0 { json.push(','); }
            let _ = write!(json, "{}", i);
        }
        json.push_str(r#"]}],"nodes":["#);
        for (i, pr) in prim_refs.iter().enumerate() {
            if i > 0 { json.push(','); }
            let t = pr.transform.translation;
            let s = pr.transform.scale;
            let _ = write!(
                json,
                r#"{{"mesh":{},"translation":[{},{},{}],"scale":[{},{},{}]}}"#,
                i, t[0], t[1], t[2], s[0], s[1], s[2]
            );
        }
        json.push_str(r#"],"meshes":["#);
        for (i, pr) in prim_refs.iter().enumerate() {
            if i > 0 { json.push(','); }
            let _ = write!(json, r#"{{"primitives":[{{"attributes":{{"POSITION":{}"#, pr.pos_acc);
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
            json.push_str("}]}");
        }
        json.push(']');
    } else {
        json.push_str(r#","scene":0,"scenes":[{}]"#);
    }

    // Accessors
    if !accs.is_empty() {
        json.push_str(r#","accessors":["#);
        for (i, a) in accs.iter().enumerate() {
            if i > 0 { json.push(','); }
            let _ = write!(
                json,
                r#"{{"bufferView":{},"componentType":{},"count":{},"type":"{}""#,
                a.bv, a.comp_type, a.count, a.acc_type
            );
            if a.normalized {
                json.push_str(r#","normalized":true"#);
            }
            if let Some(min) = a.min {
                let _ = write!(json, r#","min":[{},{},{}]"#, min[0], min[1], min[2]);
            }
            if let Some(max) = a.max {
                let _ = write!(json, r#","max":[{},{},{}]"#, max[0], max[1], max[2]);
            }
            json.push('}');
        }
        json.push(']');
    }

    // BufferViews
    if !bvs.is_empty() {
        json.push_str(r#","bufferViews":["#);
        for (i, bv) in bvs.iter().enumerate() {
            if i > 0 { json.push(','); }
            let _ = write!(
                json,
                r#"{{"buffer":{},"byteOffset":{},"byteLength":{}"#,
                bv.buffer, bv.byte_offset, bv.byte_length
            );
            if let Some(s) = bv.byte_stride {
                let _ = write!(json, r#","byteStride":{}"#, s);
            }
            if let Some(t) = bv.target {
                let _ = write!(json, r#","target":{}"#, t);
            }
            if let Some(ref m) = bv.meshopt {
                let _ = write!(
                    json,
                    r#","extensions":{{"EXT_meshopt_compression":{{"buffer":0,"byteOffset":{},"byteLength":{},"byteStride":{},"count":{},"mode":"{}""#,
                    m.compressed_offset, m.compressed_length, m.byte_stride, m.count, m.mode
                );
                if let Some(fstr) = m.filter.as_gltf_str() {
                    let _ = write!(json, r#","filter":"{}""#, fstr);
                }
                json.push_str("}}");
            }
            json.push('}');
        }
        json.push(']');
    }

    // Buffers: buffer[0] = GLB BIN chunk, buffer[1] = EXT_meshopt_compression fallback buffer
    let _ = write!(
        json,
        r#","buffers":[{{"byteLength":{}}},{{"byteLength":{},"extensions":{{"EXT_meshopt_compression":{{"fallback":true}}}}}}]"#,
        bin.len(),
        fallback_offset.max(4)
    );

    write_scene_assets_json(scene, &img_bvs, &mut json);
    json.push('}');

    write_glb_raw(&json, &bin, writer)
}
