//! `below-wasm`: 100% pure-Rust, zero-dependency `extern "C"` WASM engine for Below Optimiser.
//!
//! Provides:
//! 1. Zero-copy, memory-frugal single-GLB & dual-LOD (`1.2M` + `500K`) optimization pipeline
//!    (GLB parse w/ auto Draco/Meshopt decode -> magic-byte MIME normalization -> MD5 image dedup ->
//!    join + exact weld -> joint QEM simplify -> Draco/Meshopt/Quantized GLB export).
//! 2. Full 3D Tiles 1.1 (`.3tz`) builder — BOTH single-worker (`bw_scene_build_3tz`) AND
//!    parallel multi-worker slice API (`bw_tile_plan_3tz` + `bw_tile_meta_blob` +
//!    `bw_tile_extract_leaf` + `bw_tile_drop_geom` + `bw_worker_set_meta` + `bw_tile_encode_job` +
//!    `bw_tile_submit_result` + `bw_tile_pack_3tz`).

pub mod codec;
pub mod tile_wire;

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as FmtWrite;

use below_3tz::{
    build_hlod_tiles, build_spatial_bvh, count_slices_triangles, md5, merge_child_slices,
    write_3tz_to_writer, write_hlod_to_3tz, ArchiveEntry, ArchiveWriteOptions, Bounds3,
    BvhOptions, BvhPrimRef, HlodOptions, PrimSlice, Refine, SourcePrim, SourceTexture, SpatialBvh,
    TextureMode, TileNode, Tileset, TILESET_FILENAME,
};
use below_glb::json::write_json_str;
use below_glb::{compact_prim, sniff_image_mime, Scene};
use below_simplify::{cross_page_count, simplify_escalating, SimplifyOptions};

use crate::codec::{
    decode_glb_bytes, extract_declared_image_mimes, image_srgb_flags, mime_code_to_str,
    mime_str_to_code, mime_to_ext, normalize_scene_image_mimes, sniff_known_magic, write_scene_glb,
    BelowCodec,
};
use crate::tile_wire::{
    append_slices_blob, deserialize_concat_slices, deserialize_meta, serialize_meta,
    TileImageMeta, TileSceneMeta, WasmTileProcessor,
};

const NUM_STATS: usize = 16;

struct SrcTexSlot {
    data: Vec<u8>,
    mime_code: u32,
    is_srgb: u32,
    label: Vec<u8>,
}

struct LeafRemapScratch {
    tables: Vec<Vec<(u32, u32)>>,
    gen: u32,
}

impl LeafRemapScratch {
    fn new(num_prims: usize) -> Self {
        Self {
            tables: vec![Vec::new(); num_prims],
            gen: 0,
        }
    }

    fn extract_leaf(&mut self, scene: &Scene, bvh: &SpatialBvh, start: usize, end: usize) -> Vec<PrimSlice> {
        let mut buckets: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
        for &g_tri in &bvh.tri_order[start..end] {
            let (p_idx, local_tri) = bvh.resolve_tri(g_tri);
            buckets.entry(p_idx).or_default().push(local_tri);
        }

        let mut slices = Vec::with_capacity(buckets.len());
        for (p_idx, tris) in buckets {
            let src = &scene.primitives[p_idx];
            self.gen = self.gen.wrapping_add(1);
            if self.gen == 0 {
                for t in &mut self.tables {
                    t.fill((0, 0));
                }
                self.gen = 1;
            }
            let cur_gen = self.gen;
            let table = &mut self.tables[p_idx];
            if table.len() < src.positions.len() {
                table.resize(src.positions.len(), (0, 0));
            }

            let mut used_verts: Vec<u32> = Vec::with_capacity((tris.len() * 3).min(src.positions.len()));
            let mut out_idx: Vec<u32> = Vec::with_capacity(tris.len() * 3);

            for local_t in tris {
                let so = (local_t as usize) * 3;
                for k in 0..3 {
                    let sv = src.indices[so + k];
                    let entry = &mut table[sv as usize];
                    let lv = if entry.0 == cur_gen {
                        entry.1
                    } else {
                        let next_v = used_verts.len() as u32;
                        *entry = (cur_gen, next_v);
                        used_verts.push(sv);
                        next_v
                    };
                    out_idx.push(lv);
                }
            }

            let n = used_verts.len();
            let mut positions = Vec::with_capacity(n);
            let mut normals = src.normals.as_ref().map(|_| Vec::with_capacity(n));
            let mut uv0 = src.uvs.as_ref().map(|_| Vec::with_capacity(n));
            let mut colors = src.colors.as_ref().map(|_| Vec::with_capacity(n));

            for &sv in &used_verts {
                let u = sv as usize;
                positions.push(src.positions[u]);
                if let (Some(dst), Some(sn)) = (normals.as_mut(), src.normals.as_ref()) {
                    dst.push(sn[u]);
                }
                if let (Some(dst), Some(su)) = (uv0.as_mut(), src.uvs.as_ref()) {
                    dst.push(su[u]);
                }
                if let (Some(dst), Some(sc)) = (colors.as_mut(), src.colors.as_ref()) {
                    dst.push(sc[u]);
                }
            }

            slices.push(PrimSlice {
                prim_index: p_idx,
                material_id: Some(src.material_idx),
                positions,
                normals,
                uv0,
                uv1: None,
                colors,
                indices: out_idx,
            });
        }
        slices
    }
}

struct SubmittedTile {
    glb: Vec<u8>,
    #[allow(dead_code)]
    tri_count: u32,
    bounds: Bounds3,
    world_error: f64,
    used_tex_ids: Vec<usize>,
}

struct TilePlanState {
    bvh: SpatialBvh,
    meta: TileSceneMeta,
    scratch: LeafRemapScratch,
    results: Vec<Option<SubmittedTile>>,
    texture_mode: TextureMode,
}

#[derive(Default)]
struct WasmState {
    scene: Option<Scene>,
    src_textures: Vec<SrcTexSlot>,
    out_buf: Vec<u8>,
    err_buf: Vec<u8>,
    stats: [u32; NUM_STATS],
    /// Coordinator-side active `.3tz` parallel plan.
    tile_plan: Option<TilePlanState>,
    /// Stateless tile-worker-side cached scene metadata (`META_BLOB`).
    worker_meta: Option<TileSceneMeta>,
}

thread_local! {
    static STATE: RefCell<WasmState> = RefCell::new(WasmState::default());
}

fn set_error(st: &mut WasmState, msg: impl AsRef<str>) {
    st.err_buf.clear();
    st.err_buf.extend_from_slice(msg.as_ref().as_bytes());
}

fn clear_error(st: &mut WasmState) {
    st.err_buf.clear();
}

/// Take ownership of a buffer previously allocated with `bw_alloc(len)`.
#[inline]
unsafe fn take_owned_buf(ptr: *mut u8, len: usize) -> Vec<u8> {
    if ptr.is_null() || len == 0 {
        Vec::new()
    } else {
        Vec::from_raw_parts(ptr, len, len)
    }
}

/// Reconcile any untouched `src_textures` (e.g. KTX2 passthrough) into `scene.images` before export.
fn reconcile_scene_images(scene: &mut Scene, src_textures: &mut [SrcTexSlot]) {
    for (i, img) in scene.images.iter_mut().enumerate() {
        if img.data.is_empty() && img.uri.is_none() {
            if let Some(slot) = src_textures.get_mut(i) {
                if !slot.data.is_empty() {
                    img.data = std::mem::take(&mut slot.data);
                    img.mime_type = sniff_image_mime(&img.data, Some(mime_code_to_str(slot.mime_code)));
                }
            }
        }
    }
    normalize_scene_image_mimes(scene);
}

fn build_tile_meta_from_scene(
    scene: &Scene,
    src_textures: &[SrcTexSlot],
    texture_mode: TextureMode,
    expect_ktx2: bool,
) -> TileSceneMeta {
    let mut images = Vec::with_capacity(scene.images.len());
    for (uid, img) in scene.images.iter().enumerate() {
        let cur_bytes: &[u8] = if !img.data.is_empty() {
            &img.data
        } else if let Some(slot) = src_textures.get(uid) {
            &slot.data
        } else {
            &[]
        };
        let actual_mime = if !cur_bytes.is_empty() {
            sniff_image_mime(cur_bytes, Some(&img.mime_type))
        } else {
            img.mime_type.clone()
        };
        let will_be_ktx2 = actual_mime == "image/ktx2"
            || (expect_ktx2
                && matches!(
                    actual_mime.as_str(),
                    "image/png" | "image/jpeg" | "image/jpg" | "image/webp"
                ));
        let final_mime = if will_be_ktx2 {
            "image/ktx2".to_string()
        } else {
            actual_mime
        };
        let ext = mime_to_ext(&final_mime);
        let embedded_bytes = if texture_mode == TextureMode::Embedded {
            cur_bytes.to_vec()
        } else {
            Vec::new()
        };
        images.push(TileImageMeta {
            name: img.name.clone().or_else(|| Some(format!("tex_{uid}"))),
            uri: format!("textures/tex_{uid}.{ext}"),
            mime_type: final_mime,
            embedded_bytes,
        });
    }

    TileSceneMeta {
        materials: scene.materials.clone(),
        samplers: scene.samplers.clone(),
        textures: scene.textures.clone(),
        images,
    }
}

/// Deduplicate identical non-empty images in `scene.images` by MD5, remapping `scene.textures[t].source`.
fn dedup_scene_images(scene: &mut Scene) {
    if scene.images.len() <= 1 {
        return;
    }
    let mut by_md5: HashMap<[u8; 16], usize> = HashMap::with_capacity(scene.images.len());
    let mut img_remap: Vec<usize> = vec![0; scene.images.len()];
    let mut unique_images = Vec::with_capacity(scene.images.len());

    for (i, img) in scene.images.drain(..).enumerate() {
        if img.data.is_empty() {
            let uid = unique_images.len();
            unique_images.push(img);
            img_remap[i] = uid;
            continue;
        }
        let digest = md5(&img.data);
        if let Some(&uid) = by_md5.get(&digest) {
            img_remap[i] = uid;
        } else {
            let uid = unique_images.len();
            by_md5.insert(digest, uid);
            unique_images.push(img);
            img_remap[i] = uid;
        }
    }
    scene.images = unique_images;
    for tex in &mut scene.textures {
        if let Some(src_i) = tex.source {
            if src_i < img_remap.len() {
                tex.source = Some(img_remap[src_i]);
            }
        }
    }
}

// ===========================================================================
// 1. Memory, Output, Error & Stats Helpers
// ===========================================================================

/// Allocate `len` bytes in linear WASM memory with alignment 1 (matching `Vec<u8>`).
/// Returns null if `len == 0`.
#[no_mangle]
pub extern "C" fn bw_alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return std::ptr::null_mut();
    }
    let mut v = Vec::<u8>::with_capacity(len);
    let ptr = v.as_mut_ptr();
    std::mem::forget(v);
    ptr
}

/// Free `len` bytes previously allocated with `bw_alloc(len)`.
#[no_mangle]
pub extern "C" fn bw_dealloc(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    unsafe {
        let _ = Vec::from_raw_parts(ptr, 0, len);
    }
}

#[no_mangle]
pub extern "C" fn bw_out_ptr() -> *const u8 {
    STATE.with(|s| s.borrow().out_buf.as_ptr())
}

#[no_mangle]
pub extern "C" fn bw_out_len() -> usize {
    STATE.with(|s| s.borrow().out_buf.len())
}

/// Free the output buffer AND release its backing capacity immediately.
#[no_mangle]
pub extern "C" fn bw_clear_out() {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        st.out_buf = Vec::new();
    });
}

#[no_mangle]
pub extern "C" fn bw_err_ptr() -> *const u8 {
    STATE.with(|s| s.borrow().err_buf.as_ptr())
}

#[no_mangle]
pub extern "C" fn bw_err_len() -> usize {
    STATE.with(|s| s.borrow().err_buf.len())
}

/// Read last operation statistics:
/// - `0`: `polys_initial`
/// - `1`: `polys_current`
/// - `2`: `fixed_mime_count`
/// - `3`: `tex_count`
/// - `4`: `welded_verts`
/// - `5`: `tile_count`
/// - `6`: `max_depth`
/// - `7`: `leaf_count`
/// - `8`: `cross_page`
#[no_mangle]
pub extern "C" fn bw_last_stat(idx: u32) -> u32 {
    STATE.with(|s| {
        let st = s.borrow();
        st.stats.get(idx as usize).copied().unwrap_or(0)
    })
}

// ===========================================================================
// 2. Single-GLB & Dual-LOD (`1.2M` + `500K`) Scene API
// ===========================================================================

/// Load a GLB into WASM state (taking ownership of `glb_ptr` and immediately dropping the raw
/// GLB buffer right after decoding!).
///
/// Runs: auto Draco/Meshopt decode -> magic-byte MIME normalization -> MD5 image dedup ->
/// `join_by_material()` -> `weld_exact()` -> extracts source textures for parallel BelowKTX.
///
/// Returns `0` on success, `-1` on error (details via `bw_err_ptr`/`bw_err_len`).
#[no_mangle]
pub extern "C" fn bw_scene_load(glb_ptr: *mut u8, glb_len: usize) -> i32 {
    // Always take ownership first so the buffer is freed even on early error!
    let glb_bytes = unsafe { take_owned_buf(glb_ptr, glb_len) };

    STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        clear_error(&mut st);
        // Drop any previous scene & plan before decoding so peak RAM stays minimal!
        st.scene = None;
        st.src_textures = Vec::new();
        st.tile_plan = None;
        st.out_buf = Vec::new();
        st.stats = [0; NUM_STATS];

        if glb_bytes.is_empty() {
            set_error(&mut st, "bw_scene_load: empty GLB buffer");
            return -1;
        }

        let declared_mimes = extract_declared_image_mimes(&glb_bytes);
        let decoded = decode_glb_bytes(&glb_bytes);
        // Immediately drop the potentially 535 MB input GLB buffer!
        drop(glb_bytes);

        let mut scene = match decoded {
            Ok(s) => s,
            Err(e) => {
                set_error(&mut st, format!("GLB parse failed: {e}"));
                return -1;
            }
        };
        scene.record_centre(1.0);

        // Count mislabeled MIME types (magic bytes differed from declared mimeType).
        let mut fixed_mime_count = 0u32;
        for (i, img) in scene.images.iter_mut().enumerate() {
            if let Some(actual) = sniff_known_magic(&img.data) {
                let declared = declared_mimes.get(i).and_then(|o| o.as_deref());
                if declared != Some(actual) {
                    fixed_mime_count += 1;
                }
                img.mime_type = actual.to_owned();
            }
        }

        // Deduplicate identical images before extracting to BelowKTX so duplicates are never encoded twice.
        dedup_scene_images(&mut scene);

        let polys_initial = scene.total_triangles() as u32;
        scene.close_part_gaps();
        scene.join_by_material();
        let welded_verts = scene.weld_exact() as u32;
        let polys_current = scene.total_triangles() as u32;

        // Extract raw image payloads out of `scene.images` into `src_textures` (zero duplication!)
        // along with sRGB flags and display labels.
        let srgb_flags = image_srgb_flags(&scene);
        let mut tex_names: Vec<Option<String>> = vec![None; scene.images.len()];
        for t in &scene.textures {
            if let Some(src_i) = t.source {
                if src_i < tex_names.len() && tex_names[src_i].is_none() && t.name.is_some() {
                    tex_names[src_i] = t.name.clone();
                }
            }
        }

        let mut src_textures = Vec::with_capacity(scene.images.len());
        for (i, img) in scene.images.iter_mut().enumerate() {
            let data = std::mem::take(&mut img.data);
            let mime_code = mime_str_to_code(&img.mime_type);
            let is_srgb = u32::from(srgb_flags.get(i).copied().unwrap_or(true));
            let label_str = img
                .name
                .clone()
                .or_else(|| tex_names[i].clone())
                .or_else(|| img.uri.clone())
                .unwrap_or_else(|| format!("texture_{}", i + 1));
            src_textures.push(SrcTexSlot {
                data,
                mime_code,
                is_srgb,
                label: label_str.into_bytes(),
            });
        }

        st.stats[0] = polys_initial;
        st.stats[1] = polys_current;
        st.stats[2] = fixed_mime_count;
        st.stats[3] = src_textures.len() as u32;
        st.stats[4] = welded_verts;

        st.src_textures = src_textures;
        st.scene = Some(scene);
        0
    })
}

#[no_mangle]
pub extern "C" fn bw_scene_tex_count() -> u32 {
    STATE.with(|s| s.borrow().src_textures.len() as u32)
}

/// Write 6 `u32` metadata fields for texture `idx` into `out_ptr[0..6]`:
/// `[src_ptr, src_len, mime_code, is_srgb, label_ptr, label_len]`.
/// Returns `0` on success, `-1` if out of range.
#[no_mangle]
pub extern "C" fn bw_scene_tex_info(idx: u32, out_ptr: *mut u32) -> i32 {
    if out_ptr.is_null() {
        return -1;
    }
    STATE.with(|cell| {
        let st = cell.borrow();
        let Some(slot) = st.src_textures.get(idx as usize) else {
            return -1;
        };
        let out = unsafe { std::slice::from_raw_parts_mut(out_ptr, 6) };
        out[0] = if slot.data.is_empty() {
            0
        } else {
            slot.data.as_ptr() as u32
        };
        out[1] = slot.data.len() as u32;
        out[2] = slot.mime_code;
        out[3] = slot.is_srgb;
        out[4] = if slot.label.is_empty() {
            0
        } else {
            slot.label.as_ptr() as u32
        };
        out[5] = slot.label.len() as u32;
        0
    })
}

/// Free the source image payload for texture `idx` once JS has sliced/transferred it to BelowKTX.
#[no_mangle]
pub extern "C" fn bw_scene_tex_clear_src(idx: u32) {
    STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        if let Some(slot) = st.src_textures.get_mut(idx as usize) {
            slot.data = Vec::new();
        }
    });
}

/// Attach encoded texture bytes (e.g. KTX2 from BelowKTX) to texture `idx`.
/// Takes ownership of `ptr` (allocated via `bw_alloc(len)`).
/// Sniffs magic bytes so `image/ktx2` is set iff real KTX 2.0 magic bytes are present.
#[no_mangle]
pub extern "C" fn bw_scene_tex_set(idx: u32, ptr: *mut u8, len: usize, mime_code: u32) -> i32 {
    let bytes = unsafe { take_owned_buf(ptr, len) };
    STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        clear_error(&mut st);
        let Some(ref mut scene) = st.scene else {
            set_error(&mut st, "bw_scene_tex_set: no scene loaded");
            return -1;
        };
        let Some(img) = scene.images.get_mut(idx as usize) else {
            set_error(&mut st, format!("bw_scene_tex_set: texture index {idx} out of range"));
            return -1;
        };
        let actual_mime = sniff_image_mime(&bytes, Some(mime_code_to_str(mime_code)));
        let new_mime_code = mime_str_to_code(&actual_mime);
        img.mime_type = actual_mime;
        img.data = bytes;
        img.uri = None;
        if let Some(slot) = st.src_textures.get_mut(idx as usize) {
            slot.data = Vec::new();
            slot.mime_code = new_mime_code;
        }
        0
    })
}

/// Simplify the loaded scene in-place down to `target_tris` triangles using `below-simplify`
/// (`lock_border=true`, `permissive=true`, `strict_page_preservation=true`, escalating
/// `[0.01, 0.02, 0.05]`, preserving `NORMAL` / `COLOR_0` / `TEXCOORD_0`) and compact primitives.
///
/// Can be called once for `1_200_000`, exported via `bw_scene_export_glb`, then called again for
/// `500_000` and exported again — reusing exact attached KTX2 textures with ZERO round-trip!
#[no_mangle]
pub extern "C" fn bw_scene_simplify(target_tris: u32) -> i32 {
    STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        clear_error(&mut st);
        let Some(ref mut scene) = st.scene else {
            set_error(&mut st, "bw_scene_simplify: no scene loaded");
            return -1;
        };

        let target = (target_tris as usize).max(1);
        let current_tris = scene.total_triangles();
        if current_tris <= target || scene.primitives.is_empty() {
            st.stats[1] = current_tris as u32;
            st.stats[8] = 0;
            return 0;
        }

        let limits: &[f32] = &[0.01, 0.02, 0.05];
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

        if scene.primitives.len() == 1 {
            let p = &mut scene.primitives[0];
            let (new_idx, _err) =
                simplify_escalating(&p.positions, p.uvs.as_deref(), None, &p.indices, target, limits, &opts);
            if !new_idx.is_empty() {
                p.indices = new_idx;
                compact_prim(p);
            }
            st.stats[1] = scene.total_triangles() as u32;
            st.stats[8] = 0;
            return 0;
        }

        // Multi-primitive joint simplification (strict page preservation -> crossPage == 0).
        // Memory-frugal on 20M-tri models: move `p.positions`, `p.uvs`, and `p.indices` out
        // into the flat joint arrays so peak WASM heap NEVER duplicates 440+ MB of geometry!
        let num_prims = scene.primitives.len();
        let total_v: usize = scene.primitives.iter().map(|p| p.positions.len()).sum();
        let total_i: usize = scene.primitives.iter().map(|p| p.indices.len()).sum();
        let mut positions = Vec::with_capacity(total_v);
        let mut uvs = Vec::with_capacity(total_v);
        let mut page_ids = Vec::with_capacity(total_v);
        let mut indices = Vec::with_capacity(total_i);
        let mut base_vertex = Vec::with_capacity(num_prims);
        let mut prim_vcounts = Vec::with_capacity(num_prims);
        let mut had_uvs = Vec::with_capacity(num_prims);

        for (k, p) in scene.primitives.iter_mut().enumerate() {
            let base = positions.len() as u32;
            let vc = p.positions.len();
            base_vertex.push(base);
            prim_vcounts.push(vc);
            let old_pos = std::mem::take(&mut p.positions);
            positions.extend_from_slice(&old_pos);
            drop(old_pos);
            if let Some(old_uvs) = p.uvs.take() {
                had_uvs.push(true);
                uvs.extend_from_slice(&old_uvs);
            } else {
                had_uvs.push(false);
                uvs.resize(uvs.len() + vc, [0.0, 0.0]);
            }
            page_ids.resize(page_ids.len() + vc, k as u32);
            let old_idx = std::mem::take(&mut p.indices);
            for idx in old_idx {
                indices.push(idx + base);
            }
        }

        let (result_idx, _err) = simplify_escalating(
            &positions,
            Some(&uvs),
            Some(&page_ids),
            &indices,
            target,
            limits,
            &opts,
        );
        drop(indices);

        let cross = cross_page_count(&page_ids, &result_idx) as u32;
        let mut per_prim: Vec<Vec<u32>> = vec![Vec::new(); num_prims];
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
        drop(page_ids);
        drop(result_idx);

        // Compact directly from `positions` / `uvs` slices + remaining per-prim attributes (zero
        // redundant full-size restoration copy!).
        let mut kept_prims = Vec::with_capacity(num_prims);
        for (k, (mut p, new_idx)) in scene.primitives.drain(..).zip(per_prim.into_iter()).enumerate() {
            if new_idx.is_empty() {
                continue;
            }
            let base = base_vertex[k] as usize;
            let vc = prim_vcounts[k];
            let src_pos = &positions[base..base + vc];
            let src_uv = if had_uvs[k] { Some(&uvs[base..base + vc]) } else { None };
            let src_norm = p.normals.take();
            let src_col = p.colors.take();

            let mut remap = vec![u32::MAX; vc];
            let mut order = Vec::with_capacity(new_idx.len().min(vc));
            let mut out_idx = Vec::with_capacity(new_idx.len());
            for tri in new_idx.chunks_exact(3) {
                let (a, b, c) = (tri[0], tri[1], tri[2]);
                if a == b || b == c || c == a {
                    continue;
                }
                if (a as usize) >= vc || (b as usize) >= vc || (c as usize) >= vc {
                    continue;
                }
                for v in [a, b, c] {
                    let slot = &mut remap[v as usize];
                    let lv = if *slot == u32::MAX {
                        let id = order.len() as u32;
                        *slot = id;
                        order.push(v);
                        id
                    } else {
                        *slot
                    };
                    out_idx.push(lv);
                }
            }
            if out_idx.is_empty() {
                continue;
            }
            let n = order.len();
            let mut new_pos = Vec::with_capacity(n);
            let mut new_norm = src_norm.as_ref().map(|_| Vec::with_capacity(n));
            let mut new_uv = src_uv.map(|_| Vec::with_capacity(n));
            let mut new_col = src_col.as_ref().map(|_| Vec::with_capacity(n));
            for &old in &order {
                let u = old as usize;
                new_pos.push(src_pos[u]);
                if let (Some(dst), Some(sn)) = (new_norm.as_mut(), src_norm.as_ref()) {
                    dst.push(sn[u]);
                }
                if let (Some(dst), Some(su)) = (new_uv.as_mut(), src_uv) {
                    dst.push(su[u]);
                }
                if let (Some(dst), Some(sc)) = (new_col.as_mut(), src_col.as_ref()) {
                    dst.push(sc[u]);
                }
            }
            p.positions = new_pos;
            p.normals = new_norm;
            p.uvs = new_uv;
            p.colors = new_col;
            p.indices = out_idx;
            kept_prims.push(p);
        }
        scene.primitives = kept_prims;

        st.stats[1] = scene.total_triangles() as u32;
        st.stats[8] = cross;
        0
    })
}

/// Export the loaded scene as a GLB 2.0 into `OUT_BUF`.
/// `codec`: `0=DracoSeq20` (default), `1=Meshopt`, `2=QuantizedRaw`,
/// `3=DracoEb16_12_14`, `4=DracoEb14_10_14`, `5=DracoEb20`, `6=RawFloat32`.
/// Sets `KHR_texture_basisu` required iff any image has KTX 2.0 magic bytes.
#[no_mangle]
pub extern "C" fn bw_scene_export_glb(codec: u32) -> i32 {
    STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        clear_error(&mut st);
        st.out_buf = Vec::new();

        let codec = match BelowCodec::from_u32(codec) {
            Ok(c) => c,
            Err(e) => {
                set_error(&mut st, e);
                return -1;
            }
        };

        let WasmState {
            ref mut scene,
            ref mut src_textures,
            ref mut out_buf,
            ..
        } = *st;

        let Some(scene) = scene.as_mut() else {
            set_error(&mut st, "bw_scene_export_glb: no scene loaded");
            return -1;
        };

        reconcile_scene_images(scene, src_textures);
        scene.asset_generator = Some("below-rs/below-wasm".to_string());

        // Add missing normals for this export only: the scene may be simplified again after it, and
        // normals have to come from the shape they are shown on.
        let lacks_normals: Vec<bool> = scene.primitives.iter().map(|p| p.normals.is_none()).collect();
        scene.ensure_normals();
        let written = write_scene_glb(scene, codec, false, lacks_normals.iter().all(|&l| l), out_buf);
        for (p, lacks) in scene.primitives.iter_mut().zip(lacks_normals) {
            if lacks {
                p.normals = None;
            }
        }
        if let Err(e) = written {
            out_buf.clear();
            set_error(&mut st, format!("GLB export failed: {e}"));
            return -1;
        }
        0
    })
}

/// Release the entire loaded `Scene`, source textures, tile plan, and `OUT_BUF` so warm idle
/// browser workers hold minimal linear memory.
#[no_mangle]
pub extern "C" fn bw_scene_free() {
    STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        st.scene = None;
        st.src_textures = Vec::new();
        st.tile_plan = None;
        st.out_buf = Vec::new();
        st.err_buf = Vec::new();
        st.stats = [0; NUM_STATS];
    });
}

// ===========================================================================
// 3A. Single-Call 3D Tiles 1.1 (`.3tz`) API
// ===========================================================================

/// Build a complete 3D Tiles 1.1 `.3tz` archive from the loaded scene in a single WASM call,
/// writing the `.3tz` bytes into `OUT_BUF`.
/// - `codec`: `0=DracoSeq20`, `1=Meshopt`, `2=QuantizedRaw`, `3=DracoEb16_12_14`,
///   `4=DracoEb14_10_14`, `5=DracoEb20`, `6=RawFloat32`
/// - `max_leaf_tris`: e.g. `200000` (0 defaults to 200_000)
/// - `branch_factor`: e.g. `4` (0 defaults to 4)
/// - `texture_mode`: `0=External` (shared `textures/tex_<id>.<ext>`), `1=Embedded`
#[no_mangle]
pub extern "C" fn bw_scene_build_3tz(
    codec: u32,
    max_leaf_tris: u32,
    branch_factor: u32,
    texture_mode: u32,
) -> i32 {
    STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        clear_error(&mut st);
        st.out_buf = Vec::new();

        let codec = match BelowCodec::from_u32(codec) {
            Ok(c) => c,
            Err(e) => {
                set_error(&mut st, e);
                return -1;
            }
        };
        let tex_mode = if texture_mode == 1 {
            TextureMode::Embedded
        } else {
            TextureMode::External
        };
        let max_leaf = if max_leaf_tris == 0 {
            200_000
        } else {
            max_leaf_tris as usize
        };
        let branch = if branch_factor == 0 {
            4
        } else {
            (branch_factor as usize).clamp(2, 8)
        };

        let WasmState {
            ref mut scene,
            ref mut src_textures,
            ref mut out_buf,
            ref mut stats,
            ..
        } = *st;

        let Some(scene) = scene.as_mut() else {
            set_error(&mut st, "bw_scene_build_3tz: no scene loaded");
            return -1;
        };

        // Compute smooth area-weighted normals across the full scene before spatial BVH split.
        scene.ensure_normals();

        reconcile_scene_images(scene, src_textures);
        let meta = build_tile_meta_from_scene(scene, src_textures, tex_mode, false);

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

        let hlod_opts = HlodOptions {
            max_leaf_triangles: max_leaf,
            max_parent_triangles: max_leaf,
            branch_factor: branch,
            codec: codec.tile_codec(),
            texture_mode: tex_mode,
            box_pad_factor: codec.box_pad_factor(),
            root_transform: None,
            threads: 1,
            generator: "below-rs/below-wasm".to_string(),
            asset_extras: scene.credits_json(),
            ..Default::default()
        };
        let processor = WasmTileProcessor { meta: &meta, codec };

        let hlod = match build_hlod_tiles(&source_prims, &processor, &hlod_opts) {
            Ok(h) => h,
            Err(e) => {
                set_error(&mut st, format!("3TZ HLOD build failed: {e}"));
                return -1;
            }
        };

        let source_textures: Vec<SourceTexture<'_>> = scene
            .images
            .iter()
            .enumerate()
            .map(|(uid, img)| SourceTexture {
                uri: meta.images[uid].uri.clone(),
                bytes: &img.data,
            })
            .collect();

        stats[5] = hlod.tile_glbs.len() as u32;
        stats[6] = hlod.max_depth as u32;
        stats[7] = hlod.leaf_count as u32;

        let res = write_hlod_to_3tz(
            &hlod,
            &source_textures,
            tex_mode,
            out_buf,
            ArchiveWriteOptions {
                require_tileset_json: true,
                force_zip64: false,
                threads: 1,
            },
        );
        if let Err(e) = res {
            out_buf.clear();
            set_error(&mut st, format!("3TZ archive write failed: {e}"));
            return -1;
        }
        0
    })
}

// ===========================================================================
// 3B. Parallel Multi-Worker 3D Tiles 1.1 (`.3tz`) Slice API
// ===========================================================================

/// Coordinator: Partition the loaded scene into a 30-bit Morton LBVH tree for parallel worker
/// `.3tz` generation.
/// - `max_leaf_tris`: e.g. `200000` (0 defaults to 200_000)
/// - `branch_factor`: e.g. `4` (0 defaults to 4)
/// - `texture_mode`: `0=External`, `1=Embedded`
/// - `expect_ktx2`: `1` if PNG/JPEG/WebP textures will be replaced with KTX2 before packing
///   (allows `External` tile encoding to run in parallel with BelowKTX encoding!)
///
/// Writes compact JSON plan into `OUT_BUF`:
/// `{"rootId":0,"maxDepth":D,"sourceTriangles":T,"leafIds":[...],"nodes":[{"id":0,"name":"r","parent":-1,"childIndex":0,"depth":0,"isLeaf":false,"triCount":N,"children":[...]}]}`
#[no_mangle]
pub extern "C" fn bw_tile_plan_3tz(
    max_leaf_tris: u32,
    branch_factor: u32,
    texture_mode: u32,
    expect_ktx2: u32,
) -> i32 {
    STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        clear_error(&mut st);
        st.out_buf = Vec::new();
        st.tile_plan = None;

        let tex_mode = if texture_mode == 1 {
            TextureMode::Embedded
        } else {
            TextureMode::External
        };
        let max_leaf = if max_leaf_tris == 0 {
            200_000
        } else {
            max_leaf_tris as usize
        };
        let branch = if branch_factor == 0 {
            4
        } else {
            (branch_factor as usize).clamp(2, 8)
        };

        let WasmState {
            ref mut scene,
            ref mut src_textures,
            ref mut out_buf,
            ref mut stats,
            ref mut tile_plan,
            ..
        } = *st;

        let Some(scene) = scene.as_mut() else {
            set_error(&mut st, "bw_tile_plan_3tz: no scene loaded");
            return -1;
        };

        let source_triangles = scene.total_triangles();
        if source_triangles == 0 {
            set_error(&mut st, "bw_tile_plan_3tz: scene has 0 triangles");
            return -1;
        }

        // Compute smooth area-weighted normals across the full scene before spatial BVH split.
        scene.ensure_normals();

        if tex_mode == TextureMode::Embedded {
            reconcile_scene_images(scene, src_textures);
        }
        let meta = build_tile_meta_from_scene(scene, src_textures, tex_mode, expect_ktx2 != 0);

        let bvh_refs: Vec<BvhPrimRef<'_>> = scene
            .primitives
            .iter()
            .map(|p| BvhPrimRef {
                positions: &p.positions,
                indices: &p.indices,
            })
            .collect();
        let bvh = build_spatial_bvh(
            &bvh_refs,
            BvhOptions {
                max_leaf_triangles: max_leaf,
                max_depth: 8,
                min_split_triangles: 64,
                branch_factor: branch,
                threads: 1,
            },
        );

        let node_count = bvh.nodes.len();
        let leaf_count = bvh.leaf_ids.len();
        let max_depth = bvh.max_depth;

        let mut json = String::with_capacity(node_count * 96 + 128);
        let _ = write!(
            &mut json,
            r#"{{"rootId":{},"maxDepth":{},"sourceTriangles":{},"leafIds":["#,
            bvh.root_id, max_depth, source_triangles
        );
        for (i, &lid) in bvh.leaf_ids.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            let _ = write!(&mut json, "{lid}");
        }
        json.push_str(r#"],"nodes":["#);
        for (i, n) in bvh.nodes.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            let parent_i64 = n.parent.map_or(-1i64, |p| p as i64);
            let _ = write!(&mut json, r#"{{"id":{},"name":"#, n.id);
            write_json_str(&n.name, &mut json);
            let _ = write!(
                &mut json,
                r#","parent":{},"childIndex":{},"depth":{},"isLeaf":{},"triCount":{},"children":["#,
                parent_i64,
                n.child_index,
                n.depth,
                if n.is_leaf { "true" } else { "false" },
                n.end - n.start
            );
            for (ci, &cid) in n.children.iter().enumerate() {
                if ci > 0 {
                    json.push(',');
                }
                let _ = write!(&mut json, "{cid}");
            }
            json.push_str("]}");
        }
        json.push_str("]}");

        out_buf.extend_from_slice(json.as_bytes());
        stats[5] = node_count as u32;
        stats[6] = max_depth as u32;
        stats[7] = leaf_count as u32;

        let mut results = Vec::with_capacity(node_count);
        for _ in 0..node_count {
            results.push(None);
        }

        *tile_plan = Some(TilePlanState {
            bvh,
            meta,
            scratch: LeafRemapScratch::new(scene.primitives.len()),
            results,
            texture_mode: tex_mode,
        });
        0
    })
}

/// Coordinator: Serialize the active plan's `TileSceneMeta` (`META_BLOB`) into `OUT_BUF`
/// for broadcasting once to all stateless tile workers (`bw_worker_set_meta`).
#[no_mangle]
pub extern "C" fn bw_tile_meta_blob() -> i32 {
    STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        clear_error(&mut st);
        st.out_buf = Vec::new();
        let WasmState {
            ref tile_plan,
            ref mut out_buf,
            ..
        } = *st;
        let Some(plan) = tile_plan.as_ref() else {
            set_error(&mut st, "bw_tile_meta_blob: no active tile plan");
            return -1;
        };
        serialize_meta(&plan.meta, out_buf);
        0
    })
}

/// Coordinator: Extract a leaf tile's geometry slices (`SLICE_BLOB`) for `node_id` into `OUT_BUF`.
#[no_mangle]
pub extern "C" fn bw_tile_extract_leaf(node_id: u32) -> i32 {
    STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        clear_error(&mut st);
        st.out_buf = Vec::new();

        let WasmState {
            ref scene,
            ref mut tile_plan,
            ref mut out_buf,
            ..
        } = *st;

        let Some(scene) = scene.as_ref() else {
            set_error(&mut st, "bw_tile_extract_leaf: no scene loaded");
            return -1;
        };
        let Some(plan) = tile_plan.as_mut() else {
            set_error(&mut st, "bw_tile_extract_leaf: no active tile plan");
            return -1;
        };
        let Some(node) = plan.bvh.nodes.get(node_id as usize) else {
            set_error(&mut st, format!("bw_tile_extract_leaf: node {node_id} out of range"));
            return -1;
        };
        if !node.is_leaf {
            set_error(&mut st, format!("bw_tile_extract_leaf: node {node_id} is not a leaf"));
            return -1;
        }
        if scene.primitives.is_empty() {
            set_error(&mut st, "bw_tile_extract_leaf: scene geometry already dropped");
            return -1;
        }

        let slices = plan.scratch.extract_leaf(scene, &plan.bvh, node.start, node.end);
        append_slices_blob(&slices, out_buf);
        0
    })
}

/// Coordinator: Optional memory-release hook! Call once all leaves have been extracted via
/// `bw_tile_extract_leaf` to drop `scene.primitives` + `bvh.tri_order` + remap scratch
/// (~600 MB freed on 20M-tri models!) BEFORE accumulating tile GLBs and packing `.3tz`.
#[no_mangle]
pub extern "C" fn bw_tile_drop_geom() {
    STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        if let Some(ref mut scene) = st.scene {
            scene.primitives = Vec::new();
        }
        if let Some(ref mut plan) = st.tile_plan {
            plan.bvh.tri_order = Vec::new();
            plan.scratch.tables = Vec::new();
        }
    });
}

/// Tile Worker: Load `META_BLOB` (from Coordinator's `bw_tile_meta_blob`) into this stateless
/// tile worker. Takes ownership of `ptr`.
#[no_mangle]
pub extern "C" fn bw_worker_set_meta(ptr: *mut u8, len: usize) -> i32 {
    let bytes = unsafe { take_owned_buf(ptr, len) };
    STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        clear_error(&mut st);
        match deserialize_meta(&bytes) {
            Ok(meta) => {
                st.worker_meta = Some(meta);
                0
            }
            Err(e) => {
                set_error(&mut st, format!("bw_worker_set_meta failed: {e}"));
                -1
            }
        }
    })
}

/// Tile Worker: Release cached `META_BLOB` and `OUT_BUF` when a model finishes.
#[no_mangle]
pub extern "C" fn bw_worker_clear_meta() {
    STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        st.worker_meta = None;
        st.out_buf = Vec::new();
        st.err_buf = Vec::new();
    });
}

/// Tile Worker: Process one leaf OR internal parent tile job!
/// - `slices_ptr`, `slices_len`: owned buffer containing 1 `SLICE_BLOB` (leaf) OR 2..8
///   concatenated child `SLICE_BLOB`s (internal parent — merged automatically!).
/// - `target_tris`: `0` for leaf (no simplification), or target triangle count for internal parent.
/// - `codec`: `0=DracoSeq20`, `1=Meshopt`, `2=QuantizedRaw`, `3=DracoEb16_12_14`,
///   `4=DracoEb14_10_14`, `5=DracoEb20`, `6=RawFloat32`.
/// - `texture_mode`: `0=External`, `1=Embedded`.
/// - `need_parent_slice`: `1` if this tile has a parent (serializes simplified/leaf `SLICE_BLOB`
///   at end of `OUT_BUF`), `0` for root tile.
///
/// Output layout in `OUT_BUF` (read header via little-endian `DataView`):
/// - `[0..4]`   `u32`: `glb_len`
/// - `[4..8]`   `u32`: `parent_slice_len`
/// - `[8..12]`  `u32`: `tri_count`
/// - `[12..16]` `u32`: `used_tex_count`
/// - `[16..40]` `6×f32`: `min_x, min_y, min_z, max_x, max_y, max_z`
/// - `[40..48]` `f64`: `world_error`
/// - `[48 .. 48 + 4*used_tex_count]` `u32[]`: `used_tex_ids`
/// - next `glb_len` bytes: encoded tile GLB
/// - next `parent_slice_len` bytes: `SLICE_BLOB` for parent node
#[no_mangle]
pub extern "C" fn bw_tile_encode_job(
    slices_ptr: *mut u8,
    slices_len: usize,
    target_tris: u32,
    codec: u32,
    texture_mode: u32,
    need_parent_slice: u32,
) -> i32 {
    let raw_slices = unsafe { take_owned_buf(slices_ptr, slices_len) };

    STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        clear_error(&mut st);
        st.out_buf = Vec::new();

        let codec = match BelowCodec::from_u32(codec) {
            Ok(c) => c,
            Err(e) => {
                set_error(&mut st, e);
                return -1;
            }
        };
        let tex_mode = if texture_mode == 1 {
            TextureMode::Embedded
        } else {
            TextureMode::External
        };

        let lists = match deserialize_concat_slices(&raw_slices) {
            Ok(l) => l,
            Err(e) => {
                set_error(&mut st, format!("bw_tile_encode_job deserialize failed: {e}"));
                return -1;
            }
        };
        drop(raw_slices);

        let merged = if lists.len() == 1 {
            lists.into_iter().next().unwrap()
        } else {
            merge_child_slices(lists)
        };

        let (slices, world_error) = if target_tris > 0 && count_slices_triangles(&merged) > target_tris as usize {
            match WasmTileProcessor::simplify_slices(merged, target_tris as usize, 0.05) {
                Ok(s) => (s.slices, s.world_error),
                Err(e) => {
                    set_error(&mut st, format!("bw_tile_encode_job simplify failed: {e}"));
                    return -1;
                }
            }
        } else {
            (merged, 0.0)
        };

        let tri_count = count_slices_triangles(&slices) as u32;

        let WasmState {
            ref worker_meta,
            ref tile_plan,
            ref mut out_buf,
            ..
        } = *st;

        // Works both in a dedicated tile worker (`worker_meta`) and in-process (`tile_plan.meta`)!
        let meta = match worker_meta.as_ref().or_else(|| tile_plan.as_ref().map(|p| &p.meta)) {
            Some(m) => m,
            None => {
                set_error(&mut st, "bw_tile_encode_job: worker metadata not set (call bw_worker_set_meta first)");
                return -1;
            }
        };

        let processor = WasmTileProcessor { meta, codec };
        let encoded = match processor.encode_slices_glb(&slices, tex_mode) {
            Ok(e) => e,
            Err(e) => {
                set_error(&mut st, format!("bw_tile_encode_job encode failed: {e}"));
                return -1;
            }
        };

        let parent_slice_len = if need_parent_slice != 0 {
            tile_wire::serialized_slices_byte_len(&slices)
        } else {
            0
        };
        let used_tex_count = encoded.used_texture_ids.len();
        let total_len = 48 + used_tex_count * 4 + encoded.glb_bytes.len() + parent_slice_len;
        out_buf.reserve_exact(total_len);

        out_buf.extend_from_slice(&(encoded.glb_bytes.len() as u32).to_le_bytes());
        out_buf.extend_from_slice(&(parent_slice_len as u32).to_le_bytes());
        out_buf.extend_from_slice(&tri_count.to_le_bytes());
        out_buf.extend_from_slice(&(used_tex_count as u32).to_le_bytes());
        for &v in &encoded.bounds.min {
            out_buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &encoded.bounds.max {
            out_buf.extend_from_slice(&v.to_le_bytes());
        }
        out_buf.extend_from_slice(&world_error.to_le_bytes());
        for &tid in &encoded.used_texture_ids {
            out_buf.extend_from_slice(&(tid as u32).to_le_bytes());
        }
        out_buf.extend_from_slice(&encoded.glb_bytes);
        if need_parent_slice != 0 {
            append_slices_blob(&slices, out_buf);
        }
        0
    })
}

/// Coordinator: Submit a completed tile GLB + bounds + world_error + used texture IDs from a
/// tile worker for `node_id`.
/// - `glb_ptr`, `glb_len`: OWNED by WASM (allocated via `bw_alloc(glb_len)`).
/// - `used_tex_ptr`, `used_tex_count`: BORROWED pointer to `u32` texture IDs (may be null if 0).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn bw_tile_submit_result(
    node_id: u32,
    glb_ptr: *mut u8,
    glb_len: usize,
    tri_count: u32,
    min_x: f32,
    min_y: f32,
    min_z: f32,
    max_x: f32,
    max_y: f32,
    max_z: f32,
    world_error: f64,
    used_tex_ptr: *const u32,
    used_tex_count: u32,
) -> i32 {
    let glb = unsafe { take_owned_buf(glb_ptr, glb_len) };
    let used_tex_ids: Vec<usize> = if !used_tex_ptr.is_null() && used_tex_count > 0 {
        let s = unsafe { std::slice::from_raw_parts(used_tex_ptr, used_tex_count as usize) };
        s.iter().map(|&x| x as usize).collect()
    } else {
        Vec::new()
    };

    STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        clear_error(&mut st);
        let Some(ref mut plan) = st.tile_plan else {
            set_error(&mut st, "bw_tile_submit_result: no active tile plan");
            return -1;
        };
        let Some(slot) = plan.results.get_mut(node_id as usize) else {
            set_error(&mut st, format!("bw_tile_submit_result: node {node_id} out of range"));
            return -1;
        };
        *slot = Some(SubmittedTile {
            glb,
            tri_count,
            bounds: Bounds3 {
                min: [min_x, min_y, min_z],
                max: [max_x, max_y, max_z],
            },
            world_error,
            used_tex_ids,
        });
        0
    })
}

/// Coordinator: Assemble the final 3D Tiles 1.1 `tileset.json` + `.3tz` archive from all submitted
/// tile GLBs and the scene's KTX2/passthrough textures into `OUT_BUF`!
/// Computes exact bottom-up bounds union, strictly decreasing `geometricError`, Z-up
/// `boundingVolume.box`, `root.transform = None`, Slicing-by-8 CRC-32, and `@3dtilesIndex1@`.
/// Releases intermediate tile GLBs and `tile_plan` immediately after writing `OUT_BUF`.
#[no_mangle]
pub extern "C" fn bw_tile_pack_3tz(codec: u32, texture_mode: u32) -> i32 {
    STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        clear_error(&mut st);
        st.out_buf = Vec::new();

        let codec = match BelowCodec::from_u32(codec) {
            Ok(c) => c,
            Err(e) => {
                set_error(&mut st, e);
                return -1;
            }
        };
        let tex_mode = if texture_mode == 1 {
            TextureMode::Embedded
        } else {
            TextureMode::External
        };

        let WasmState {
            ref mut scene,
            ref mut src_textures,
            ref mut out_buf,
            ref mut stats,
            ref mut tile_plan,
            ..
        } = *st;

        let Some(plan) = tile_plan.take() else {
            set_error(&mut st, "bw_tile_pack_3tz: no active tile plan");
            return -1;
        };
        let Some(scene) = scene.as_mut() else {
            set_error(&mut st, "bw_tile_pack_3tz: no scene loaded");
            return -1;
        };

        reconcile_scene_images(scene, src_textures);

        let node_count = plan.bvh.nodes.len();
        for (i, slot) in plan.results.iter().enumerate() {
            if slot.is_none() {
                set_error(
                    &mut st,
                    format!("bw_tile_pack_3tz: missing submitted result for node {i}"),
                );
                return -1;
            }
        }

        let box_pad_factor = codec.box_pad_factor();
        let mut used_tex_set: BTreeSet<usize> = BTreeSet::new();

        fn build_node(
            nid: usize,
            bvh: &SpatialBvh,
            results: &[Option<SubmittedTile>],
            box_pad_factor: f64,
            used_tex_set: &mut BTreeSet<usize>,
        ) -> (TileNode, Bounds3, f64) {
            let bnode = &bvh.nodes[nid];
            let sub = results[nid].as_ref().unwrap();
            for &tid in &sub.used_tex_ids {
                used_tex_set.insert(tid);
            }

            let uri = format!("{}.glb", bnode.name);
            if bnode.is_leaf {
                let zup_box = sub.bounds.to_zup_box(box_pad_factor);
                let tn = TileNode {
                    bounding_box: Some(zup_box),
                    geometric_error: 0.0,
                    refine: None,
                    transform: None,
                    content_uri: Some(uri),
                    children: Vec::new(),
                };
                return (tn, sub.bounds, 0.0);
            }

            let mut children = Vec::with_capacity(bnode.children.len());
            let mut base_bounds = Bounds3::EMPTY;
            let mut max_child_err = 0.0f64;
            for &cid in &bnode.children {
                let (ct, cb, cerr) =
                    build_node(cid, bvh, results, box_pad_factor, used_tex_set);
                base_bounds = base_bounds.union(&cb);
                if cerr > max_child_err {
                    max_child_err = cerr;
                }
                children.push(ct);
            }

            let bounds = sub.bounds.union(&base_bounds);
            let diag = bounds.diagonal();
            let floor_err = if max_child_err > 0.0 {
                (max_child_err * 1.5).max(max_child_err + (diag * 0.005).max(1e-4))
            } else {
                (diag * 0.02).max(1e-3)
            };
            let geometric_error = sub.world_error.max(floor_err);
            let zup_box = bounds.to_zup_box(box_pad_factor);
            let tn = TileNode {
                bounding_box: Some(zup_box),
                geometric_error,
                refine: None,
                transform: None,
                content_uri: Some(uri),
                children,
            };
            (tn, bounds, geometric_error)
        }

        let (mut root_tile, root_bounds, root_err) = build_node(
            plan.bvh.root_id,
            &plan.bvh,
            &plan.results,
            box_pad_factor,
            &mut used_tex_set,
        );
        root_tile.refine = Some(Refine::Replace);
        root_tile.transform = None;

        let tileset = Tileset {
            version: "1.1".to_string(),
            generator: "below-rs/below-wasm".to_string(),
            asset_extras: scene.credits_json(),
            geometric_error: if root_err > 0.0 {
                root_err * 2.0
            } else {
                root_bounds.diagonal().max(1e-3)
            },
            root: root_tile,
        };
        let tileset_json = tileset.to_json_bytes();

        let mut entries: Vec<ArchiveEntry<'_>> =
            Vec::with_capacity(1 + node_count + used_tex_set.len());
        entries.push(ArchiveEntry::new(TILESET_FILENAME, &tileset_json));
        for (nid, slot) in plan.results.iter().enumerate() {
            let sub = slot.as_ref().unwrap();
            let uri = format!("{}.glb", plan.bvh.nodes[nid].name);
            entries.push(ArchiveEntry::new(uri, &sub.glb));
        }
        if tex_mode == TextureMode::External && plan.texture_mode == TextureMode::External {
            for &tid in &used_tex_set {
                if let (Some(img), Some(meta_img)) =
                    (scene.images.get(tid), plan.meta.images.get(tid))
                {
                    entries.push(ArchiveEntry::new(meta_img.uri.clone(), &img.data));
                }
            }
        }

        stats[5] = node_count as u32;
        stats[6] = plan.bvh.max_depth as u32;
        stats[7] = plan.bvh.leaf_ids.len() as u32;

        let res = write_3tz_to_writer(
            &entries,
            out_buf,
            ArchiveWriteOptions {
                require_tileset_json: true,
                force_zip64: false,
                threads: 1,
            },
        );
        if let Err(e) = res {
            out_buf.clear();
            set_error(&mut st, format!("bw_tile_pack_3tz write failed: {e}"));
            return -1;
        }
        0
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use below_3tz::MemoryArchiveReader;
    use below_glb::{parse_glb_chunks, parse_json, write_glb, Material, MeshPrim, Scene};

    fn make_curved_no_normal_glb() -> Vec<u8> {
        // 16x16 curved surface split into 2 primitives sharing edge x=8, NO normals.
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
            let mut uvs = Vec::new();
            let mut indices = Vec::new();
            for z in 0..=n {
                for x in x0..=x1 {
                    let xf = x as f32;
                    let zf = z as f32;
                    let yf = (xf * 0.25).sin() * 1.5 + (zf * 0.25).cos() * 0.8;
                    positions.push([xf, yf, if p == 1 && z == 0 { -0.0 } else { zf }]);
                    uvs.push([xf / n as f32, zf / n as f32]);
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
                uvs: Some(uvs),
                colors: None,
                indices,
                material_idx: p,
            });
        }
        write_glb(&scene).expect("write test GLB")
    }

    fn alloc_copy(bytes: &[u8]) -> *mut u8 {
        let ptr = bw_alloc(bytes.len());
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
        }
        ptr
    }

    #[test]
    fn exports_add_normals_and_keep_parts_together() {
        let glb = make_curved_no_normal_glb();
        assert_eq!(bw_scene_load(alloc_copy(&glb), glb.len()), 0);
        for target in [400, 200] {
            assert_eq!(bw_scene_simplify(target), 0);
            for codec in 0..=6 {
                assert_eq!(bw_scene_export_glb(codec), 0);
                let out = STATE.with(|cell| decode_glb_bytes(&cell.borrow().out_buf).unwrap());
                assert!(out.primitives.iter().all(|p| p.normals.is_some()), "codec {codec}");
                let [a, b] = &out.primitives[..] else { panic!("codec {codec}: parts") };
                let on_edge = |p: &MeshPrim| -> Vec<[f32; 3]> {
                    let mut points: Vec<_> =
                        p.positions.iter().copied().filter(|p| (p[0] - 8.0).abs() < 0.01).collect();
                    points.sort_by(|p, q| p[2].total_cmp(&q[2]));
                    points
                };
                assert!(on_edge(a).len() >= 5, "codec {codec}");
                assert_eq!(on_edge(a), on_edge(b), "codec {codec}: a pinhole is left");
            }
            // The next, smaller version must work its normals out again.
            STATE.with(|cell| {
                assert!(cell.borrow().scene.as_ref().unwrap().primitives.iter().all(|p| p.normals.is_none()));
            });
        }
        bw_scene_free();
    }

    fn read_out_bytes() -> Vec<u8> {
        let ptr = bw_out_ptr();
        let len = bw_out_len();
        unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec()
    }

    fn glb_has_normal_every_prim(glb: &[u8]) -> bool {
        let chunks = parse_glb_chunks(glb).expect("valid GLB chunks");
        let root = parse_json(chunks.json).expect("valid GLB JSON");
        let meshes = root.get("meshes").and_then(|v| v.as_array()).expect("meshes");
        assert!(!meshes.is_empty());
        for m in meshes {
            let prims = m.get("primitives").and_then(|v| v.as_array()).expect("prims");
            assert!(!prims.is_empty());
            for p in prims {
                let attrs = p.get("attributes").and_then(|v| v.as_object()).expect("attrs");
                if !attrs.iter().any(|(k, _)| k == "NORMAL") {
                    return false;
                }
            }
        }
        true
    }

    #[test]
    fn test_tile_codecs_all_have_normals_leaves_and_parents() {
        let src_glb = make_curved_no_normal_glb();

        // A single GLB gets them as well.
        let p = alloc_copy(&src_glb);
        assert_eq!(bw_scene_load(p, src_glb.len()), 0);
        assert_eq!(bw_scene_export_glb(0), 0); // DracoSeq20
        let single_out = read_out_bytes();
        assert!(glb_has_normal_every_prim(&single_out), "single GLB: normals missing");
        bw_scene_free();

        // Now verify tile exports via bw_scene_build_3tz for meshopt (1), quantized (2), and draco (3).
        for &(codec_code, label) in &[(1u32, "meshopt"), (2u32, "quantized"), (3u32, "draco")] {
            let ptr = alloc_copy(&src_glb);
            assert_eq!(bw_scene_load(ptr, src_glb.len()), 0, "{label}: load failed");
            // max_leaf_tris = 100 on 512 tris forces multiple leaf tiles + parent root tile!
            assert_eq!(bw_scene_build_3tz(codec_code, 100, 4, 0), 0, "{label}: build_3tz failed");
            let archive = read_out_bytes();
            let tile_count = bw_last_stat(5) as usize;
            let leaf_count = bw_last_stat(7) as usize;
            assert!(
                tile_count > leaf_count && leaf_count >= 2,
                "{label}: expected both parent and leaf tiles (tiles={tile_count}, leaves={leaf_count})"
            );

            let reader = MemoryArchiveReader::open(&archive).expect("parse 3tz");
            let mut checked_tiles = 0usize;
            for path in reader.dir.entries.keys() {
                if !path.ends_with(".glb") {
                    continue;
                }
                checked_tiles += 1;
                let tile_glb = reader.read_slice(path).expect("read tile slice");
                assert!(
                    glb_has_normal_every_prim(tile_glb),
                    "{label}: tile {} missing NORMAL attribute",
                    path
                );
            }
            assert_eq!(checked_tiles, tile_count, "{label}: checked every tile");
            bw_scene_free();
        }

        // Also verify parallel worker plan path (bw_tile_plan_3tz) populates normals on the scene!
        let ptr = alloc_copy(&src_glb);
        assert_eq!(bw_scene_load(ptr, src_glb.len()), 0);
        assert_eq!(bw_tile_plan_3tz(100, 4, 0, 0), 0);
        STATE.with(|cell| {
            let st = cell.borrow();
            let scene = st.scene.as_ref().unwrap();
            assert!(scene.primitives.iter().all(|p| p.normals.is_some()), "bw_tile_plan_3tz must populate normals");
        });
        bw_scene_free();
    }
}
