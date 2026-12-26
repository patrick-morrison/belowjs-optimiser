//! Parallel seek-based 3D Tiles 1.1 `untile` engine.
//!
//! - Reads `tileset.json` and selects only the tiles needed for `--depth` / `--max-error` / full leaves.
//! - Uses lock-free `pread` (via `TilesetSource`) and `std::thread::scope` to read + decode + transform
//!   selected `.glb` tiles across all CPU cores simultaneously.
//! - Applies `Z_UP_TO_Y_UP * world * Y_UP_TO_Z_UP` to positions, inverse-transpose normal matrix to
//!   normals, and flips winding when `det < 0`.
//! - Deduplicates shared external URIs (reading each external texture once) and embedded textures
//!   (by 16-byte MD5 digest).
//! - Merges decoded primitives grouped by `(material_key, attribute_signature)`.

use std::collections::{BTreeMap, HashMap};

use crate::archive::normalize_3tz_path;
use crate::md5::md5;
use crate::tileset::{SelectOptions, SelectedTile, Tileset, compute_normal_matrix3, select_tiles};

/// Reference to a texture discovered inside a decoded tile GLB.
#[derive(Clone, Debug)]
pub enum TileTextureRef {
    /// External archive-relative URI (resolved relative to tile directory).
    External { uri: String, mime_type: String },
    /// Embedded payload bytes inside the tile GLB.
    Embedded { bytes: Vec<u8>, mime_type: String },
}

/// Decoded primitive returned by the caller's GLB/Draco/Meshopt tile decoder.
#[derive(Clone, Debug)]
pub struct DecodedTilePrim {
    /// Opaque material key for grouping compatible primitives across tiles.
    pub material_key: String,
    /// Caller-chosen material payload index or descriptor (carried through to the first prim of each group).
    pub material_tag: usize,
    /// Texture slots referenced by this primitive's material (e.g. `(slot_name, ref)`).
    pub textures: Vec<(String, TileTextureRef)>,
    pub positions: Vec<[f32; 3]>,
    pub normals: Option<Vec<[f32; 3]>>,
    pub uv0: Option<Vec<[f32; 2]>>,
    pub uv1: Option<Vec<[f32; 2]>>,
    pub colors: Option<Vec<[f32; 4]>>,
    pub indices: Vec<u32>,
}

/// A deduplicated texture ready to be embedded once in the merged output GLB.
#[derive(Clone, Debug)]
pub struct MergedTexture {
    pub bytes: Vec<u8>,
    pub mime_type: String,
}

/// A merged primitive group ready to be welded / simplified / written to GLB.
#[derive(Clone, Debug)]
pub struct MergedPrimGroup {
    pub material_key: String,
    pub material_tag: usize,
    /// Resolved `(slot_name, merged_texture_index)`.
    pub texture_slots: Vec<(String, usize)>,
    pub positions: Vec<[f32; 3]>,
    pub normals: Option<Vec<[f32; 3]>>,
    pub uv0: Option<Vec<[f32; 2]>>,
    pub uv1: Option<Vec<[f32; 2]>>,
    pub colors: Option<Vec<[f32; 4]>>,
    pub indices: Vec<u32>,
}

/// Result of the parallel `untile` read + decode + merge phase.
pub struct UntileOutput {
    pub tile_count: usize,
    pub total_triangles: usize,
    pub textures: Vec<MergedTexture>,
    pub groups: Vec<MergedPrimGroup>,
    pub decode_ms: f64,
    pub merge_ms: f64,
}

/// Apply a column-major 4x4 Y-up root transform to a decoded tile primitive in place.
pub fn transform_prim_in_place(prim: &mut DecodedTilePrim, m: &[f64; 16]) {
    let m0 = m[0] as f32; let m1 = m[1] as f32; let m2 = m[2] as f32;
    let m4 = m[4] as f32; let m5 = m[5] as f32; let m6 = m[6] as f32;
    let m8 = m[8] as f32; let m9 = m[9] as f32; let m10 = m[10] as f32;
    let m12 = m[12] as f32; let m13 = m[13] as f32; let m14 = m[14] as f32;

    for p in &mut prim.positions {
        let x = p[0];
        let y = p[1];
        let z = p[2];
        p[0] = m0 * x + m4 * y + m8 * z + m12;
        p[1] = m1 * x + m5 * y + m9 * z + m13;
        p[2] = m2 * x + m6 * y + m10 * z + m14;
    }

    let (det, nm) = compute_normal_matrix3(m);
    if let Some(ref mut normals) = prim.normals {
        let n0 = nm[0] as f32; let n1 = nm[1] as f32; let n2 = nm[2] as f32;
        let n3 = nm[3] as f32; let n4 = nm[4] as f32; let n5 = nm[5] as f32;
        let n6 = nm[6] as f32; let n7 = nm[7] as f32; let n8 = nm[8] as f32;
        for n in normals.iter_mut() {
            let nx = n0 * n[0] + n1 * n[1] + n2 * n[2];
            let ny = n3 * n[0] + n4 * n[1] + n5 * n[2];
            let nz = n6 * n[0] + n7 * n[1] + n8 * n[2];
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            if len > 1e-12 {
                let inv = 1.0 / len;
                n[0] = nx * inv;
                n[1] = ny * inv;
                n[2] = nz * inv;
            }
        }
    }

    if det < 0.0 {
        for tri in prim.indices.chunks_exact_mut(3) {
            tri.swap(1, 2);
        }
    }
}

/// Resolve an image URI relative to a tile's archive directory.
pub fn resolve_tile_uri(tile_uri: &str, rel_uri: &str) -> String {
    if let Some(idx) = tile_uri.rfind('/') {
        normalize_3tz_path(&format!("{}/{}", &tile_uri[..idx], rel_uri))
    } else {
        normalize_3tz_path(rel_uri)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn now_ms() -> f64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64() * 1000.0)
        .unwrap_or(0.0)
}

#[cfg(target_arch = "wasm32")]
fn now_ms() -> f64 {
    0.0
}

/// Execute parallel tile read + decode + coordinate restoration + texture dedup + primitive merge.
///
/// - `read_entry`: thread-safe archive reader closure (`Fn(&str) -> Result<Vec<u8>, String> + Sync`).
/// - `decode_tile`: thread-safe GLB decoder closure (`Fn(&SelectedTile, &[u8]) -> Result<Vec<DecodedTilePrim>, String> + Sync`).
pub fn untile_parallel<R, D>(
    tileset: &Tileset,
    select_opts: SelectOptions,
    threads: usize,
    read_entry: R,
    decode_tile: D,
) -> Result<UntileOutput, String>
where
    R: Fn(&str) -> Result<Vec<u8>, String> + Sync,
    D: Fn(&SelectedTile, &[u8]) -> Result<Vec<DecodedTilePrim>, String> + Sync,
{
    let selected = select_tiles(tileset, select_opts)?;
    if selected.is_empty() {
        return Err("No .glb tiles selected from tileset".into());
    }

    let t_dec0 = now_ms();

    #[cfg(not(target_arch = "wasm32"))]
    let n_threads = if threads > 0 {
        threads
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    }
    .min(selected.len().max(1));

    #[cfg(target_arch = "wasm32")]
    let n_threads = {
        let _ = threads;
        1usize
    };

    let decode_one = |tile: &SelectedTile| -> Result<Vec<DecodedTilePrim>, String> {
        let glb_bytes = read_entry(&tile.uri)?;
        let mut prims = decode_tile(tile, &glb_bytes)?;
        if !tile.is_identity_transform {
            for p in &mut prims {
                transform_prim_in_place(p, &tile.tile_to_root_yup);
            }
        }
        Ok(prims)
    };

    let decoded_tiles: Vec<Vec<DecodedTilePrim>> = if n_threads <= 1 || selected.len() == 1 {
        let mut out = Vec::with_capacity(selected.len());
        for tile in &selected {
            out.push(decode_one(tile)?);
        }
        out
    } else {
        #[cfg(not(target_arch = "wasm32"))]
        {
            use std::sync::atomic::{AtomicUsize, Ordering};
            let next = AtomicUsize::new(0);
            let batches: Vec<Vec<(usize, Result<Vec<DecodedTilePrim>, String>)>> =
                std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(n_threads);
                    for _ in 0..n_threads {
                        let next_ref = &next;
                        let sel_ref = &selected;
                        let dec_ref = &decode_one;
                        handles.push(s.spawn(move || {
                            let mut local = Vec::new();
                            loop {
                                let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                                if idx >= sel_ref.len() {
                                    break;
                                }
                                local.push((idx, dec_ref(&sel_ref[idx])));
                            }
                            local
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });

            let mut ordered: Vec<Option<Vec<DecodedTilePrim>>> =
                (0..selected.len()).map(|_| None).collect();
            for batch in batches {
                for (idx, res) in batch {
                    ordered[idx] = Some(res?);
                }
            }
            ordered.into_iter().map(|o| o.unwrap()).collect()
        }
        #[cfg(target_arch = "wasm32")]
        unreachable!()
    };

    let decode_ms = now_ms() - t_dec0;
    let t_merge0 = now_ms();

    // Deduplicate external & embedded textures once.
    let mut tex_map: HashMap<String, usize> = HashMap::new();
    let mut textures: Vec<MergedTexture> = Vec::new();

    let mut resolve_tex = |tref: &TileTextureRef| -> Result<usize, String> {
        match tref {
            TileTextureRef::External { uri, mime_type } => {
                let norm = normalize_3tz_path(uri);
                let key = format!("ext:{norm}");
                if let Some(&idx) = tex_map.get(&key) {
                    return Ok(idx);
                }
                let bytes = read_entry(&norm)?;
                let idx = textures.len();
                textures.push(MergedTexture {
                    bytes,
                    mime_type: mime_type.clone(),
                });
                tex_map.insert(key, idx);
                Ok(idx)
            }
            TileTextureRef::Embedded { bytes, mime_type } => {
                let digest = md5(bytes);
                let mut key = String::with_capacity(36);
                key.push_str("emb:");
                for b in digest {
                    use std::fmt::Write as _;
                    let _ = write!(&mut key, "{b:02x}");
                }
                if let Some(&idx) = tex_map.get(&key) {
                    return Ok(idx);
                }
                let idx = textures.len();
                textures.push(MergedTexture {
                    bytes: bytes.clone(),
                    mime_type: mime_type.clone(),
                });
                tex_map.insert(key, idx);
                Ok(idx)
            }
        }
    };

    // Group primitives by (attr_sig, material_key, resolved_texture_slots).
    struct AccumGroup {
        material_key: String,
        material_tag: usize,
        texture_slots: Vec<(String, usize)>,
        prims: Vec<DecodedTilePrim>,
        total_v: usize,
        total_i: usize,
        has_n: bool,
        has_u0: bool,
        has_u1: bool,
        has_c: bool,
    }

    let mut group_order: Vec<String> = Vec::new();
    let mut groups_map: BTreeMap<String, AccumGroup> = BTreeMap::new();

    for tile_prims in decoded_tiles {
        for p in tile_prims {
            if p.indices.is_empty() || p.positions.is_empty() {
                continue;
            }
            let mut resolved_slots = Vec::with_capacity(p.textures.len());
            for (slot_name, tref) in &p.textures {
                let tid = resolve_tex(tref)?;
                resolved_slots.push((slot_name.clone(), tid));
            }
            let mut full_key = String::with_capacity(p.material_key.len() + 32);
            if p.normals.is_some() { full_key.push('N'); }
            if p.uv0.is_some() { full_key.push('U'); }
            if p.uv1.is_some() { full_key.push('V'); }
            if p.colors.is_some() { full_key.push('C'); }
            full_key.push('|');
            full_key.push_str(&p.material_key);
            for (sn, tid) in &resolved_slots {
                use std::fmt::Write as _;
                let _ = write!(&mut full_key, "|{sn}={tid}");
            }

            let entry = groups_map.entry(full_key.clone()).or_insert_with(|| {
                group_order.push(full_key.clone());
                AccumGroup {
                    material_key: p.material_key.clone(),
                    material_tag: p.material_tag,
                    texture_slots: resolved_slots,
                    prims: Vec::new(),
                    total_v: 0,
                    total_i: 0,
                    has_n: p.normals.is_some(),
                    has_u0: p.uv0.is_some(),
                    has_u1: p.uv1.is_some(),
                    has_c: p.colors.is_some(),
                }
            });
            entry.total_v += p.positions.len();
            entry.total_i += p.indices.len();
            entry.has_n &= p.normals.is_some();
            entry.has_u0 &= p.uv0.is_some();
            entry.has_u1 &= p.uv1.is_some();
            entry.has_c &= p.colors.is_some();
            entry.prims.push(p);
        }
    }

    // Merge each group's primitives into flat contiguous arrays (in parallel across groups natively!).
    let accum_groups: Vec<AccumGroup> = group_order
        .into_iter()
        .map(|k| groups_map.remove(&k).unwrap())
        .collect();

    let merge_one_group = |g: AccumGroup| -> MergedPrimGroup {
        let mut positions = Vec::with_capacity(g.total_v);
        let mut normals = if g.has_n { Some(Vec::with_capacity(g.total_v)) } else { None };
        let mut uv0 = if g.has_u0 { Some(Vec::with_capacity(g.total_v)) } else { None };
        let mut uv1 = if g.has_u1 { Some(Vec::with_capacity(g.total_v)) } else { None };
        let mut colors = if g.has_c { Some(Vec::with_capacity(g.total_v)) } else { None };
        let mut indices = Vec::with_capacity(g.total_i);

        let mut v_off = 0u32;
        for p in g.prims {
            let vc = p.positions.len() as u32;
            positions.extend_from_slice(&p.positions);
            if let (Some(dst), Some(src)) = (normals.as_mut(), p.normals.as_ref()) {
                dst.extend_from_slice(src);
            }
            if let (Some(dst), Some(src)) = (uv0.as_mut(), p.uv0.as_ref()) {
                dst.extend_from_slice(src);
            }
            if let (Some(dst), Some(src)) = (uv1.as_mut(), p.uv1.as_ref()) {
                dst.extend_from_slice(src);
            }
            if let (Some(dst), Some(src)) = (colors.as_mut(), p.colors.as_ref()) {
                dst.extend_from_slice(src);
            }
            for i in p.indices {
                indices.push(i + v_off);
            }
            v_off += vc;
        }
        MergedPrimGroup {
            material_key: g.material_key,
            material_tag: g.material_tag,
            texture_slots: g.texture_slots,
            positions,
            normals,
            uv0,
            uv1,
            colors,
            indices,
        }
    };

    let groups: Vec<MergedPrimGroup> = {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if n_threads > 1 && accum_groups.len() > 1 {
                let mut slots: Vec<Option<AccumGroup>> = accum_groups.into_iter().map(Some).collect();
                let count = slots.len();
                let slots_mtx = std::sync::Mutex::new(slots.as_mut_slice());
                let next = std::sync::atomic::AtomicUsize::new(0);
                let workers = n_threads.min(count);
                let batches: Vec<Vec<(usize, MergedPrimGroup)>> = std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(workers);
                    for _ in 0..workers {
                        let next_ref = &next;
                        let mtx_ref = &slots_mtx;
                        let fn_ref = &merge_one_group;
                        handles.push(s.spawn(move || {
                            let mut local = Vec::new();
                            loop {
                                let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if idx >= count {
                                    break;
                                }
                                let g = mtx_ref.lock().unwrap()[idx].take().unwrap();
                                local.push((idx, fn_ref(g)));
                            }
                            local
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                let mut out: Vec<Option<MergedPrimGroup>> = (0..count).map(|_| None).collect();
                for batch in batches {
                    for (idx, mg) in batch {
                        out[idx] = Some(mg);
                    }
                }
                out.into_iter().map(|o| o.unwrap()).collect()
            } else {
                accum_groups.into_iter().map(merge_one_group).collect()
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            accum_groups.into_iter().map(merge_one_group).collect()
        }
    };

    let total_triangles: usize = groups.iter().map(|g| g.indices.len() / 3).sum();

    let merge_ms = now_ms() - t_merge0;

    Ok(UntileOutput {
        tile_count: selected.len(),
        total_triangles,
        textures,
        groups,
        decode_ms,
        merge_ms,
    })
}
