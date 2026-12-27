//! Parallel bottom-up 4-way HLOD DAG scheduler for 3D Tiles 1.1 `.3tz` generation.
//!
//! - Uses `std::thread::scope` + work-stealing ready queue on native targets (sequential on `wasm32`).
//! - Leaves run immediately in parallel; each parent fires the instant its last child finishes
//!   (zero level-barrier idle tail!).
//! - Thread-local generation-stamped vertex remappers (`O(1)` reset between leaves!).
//! - Child geometry slices are dropped immediately once merged into their parent (low peak RAM on 20M+ tris).
//! - Pluggable `TileProcessor` trait supports `--codec quantized`, `--codec meshopt`, and `--codec draco`.

use std::collections::{BTreeMap, BTreeSet};

use crate::archive::{ArchiveEntry, ArchiveWriteOptions, ArchiveWriteStats, TILESET_FILENAME, write_3tz_to_writer};
use crate::bvh::{Bounds3, BvhOptions, BvhPrimRef, SpatialBvh, build_spatial_bvh};
use crate::tileset::{Refine, TileNode, Tileset};

/// Tile geometry encoding mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileCodec {
    /// Uncompressed raw float32 GLB (or quantized raw when `quantize` is enabled).
    None,
    /// `KHR_mesh_quantization` (INT16/UINT16 positions + INT8 octahedral normals + UINT16 UVs — 0.0 ms decode!).
    Quantized,
    /// `KHR_mesh_quantization` + `EXT_meshopt_compression` (<1 ms decode, ultra-compact!).
    Meshopt,
    /// `KHR_draco_mesh_compression` (pure-Rust `below-draco` sequential or edgebreaker).
    Draco,
}

/// Texture storage mode inside the `.3tz` archive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureMode {
    /// Each unique texture stored once at `textures/tex_<id>.<ext>`, referenced by tile GLBs via `images[i].uri`.
    External,
    /// Each tile GLB embeds its own referenced textures.
    Embedded,
}

/// A compact per-primitive geometry slice belonging to a tile.
#[derive(Clone, Debug)]
pub struct PrimSlice {
    pub prim_index: usize,
    pub material_id: Option<usize>,
    pub positions: Vec<[f32; 3]>,
    pub normals: Option<Vec<[f32; 3]>>,
    pub uv0: Option<Vec<[f32; 2]>>,
    pub uv1: Option<Vec<[f32; 2]>>,
    pub colors: Option<Vec<[f32; 4]>>,
    pub indices: Vec<u32>,
}

impl PrimSlice {
    #[inline]
    pub fn tri_count(&self) -> usize {
        self.indices.len() / 3
    }

    pub fn bounds(&self) -> Bounds3 {
        let mut b = Bounds3::EMPTY;
        for &p in &self.positions {
            b.expand_point(p);
        }
        b
    }
}

/// Compute union bounds across a list of `PrimSlice`s.
pub fn compute_slices_bounds(slices: &[PrimSlice]) -> Bounds3 {
    let mut b = Bounds3::EMPTY;
    for s in slices {
        for &p in &s.positions {
            b.expand_point(p);
        }
    }
    b
}

/// Count total triangles across a list of `PrimSlice`s.
pub fn count_slices_triangles(slices: &[PrimSlice]) -> usize {
    slices.iter().map(|s| s.tri_count()).sum()
}

/// Compact a `PrimSlice` to only the vertices referenced by `new_indices`.
pub fn compact_slice(slice: &PrimSlice, new_indices: &[u32]) -> PrimSlice {
    let v_count = slice.positions.len();
    let mut remap = vec![u32::MAX; v_count];
    let mut used_verts: Vec<u32> = Vec::with_capacity(new_indices.len().min(v_count));
    let mut out_idx = Vec::with_capacity(new_indices.len());

    for &sv in new_indices {
        let su = sv as usize;
        let mut lv = remap[su];
        if lv == u32::MAX {
            lv = used_verts.len() as u32;
            remap[su] = lv;
            used_verts.push(sv);
        }
        out_idx.push(lv);
    }

    let n = used_verts.len();
    let mut positions = Vec::with_capacity(n);
    let mut normals = slice.normals.as_ref().map(|_| Vec::with_capacity(n));
    let mut uv0 = slice.uv0.as_ref().map(|_| Vec::with_capacity(n));
    let mut uv1 = slice.uv1.as_ref().map(|_| Vec::with_capacity(n));
    let mut colors = slice.colors.as_ref().map(|_| Vec::with_capacity(n));

    for &sv in &used_verts {
        let u = sv as usize;
        positions.push(slice.positions[u]);
        if let (Some(dst), Some(src)) = (normals.as_mut(), slice.normals.as_ref()) {
            dst.push(src[u]);
        }
        if let (Some(dst), Some(src)) = (uv0.as_mut(), slice.uv0.as_ref()) {
            dst.push(src[u]);
        }
        if let (Some(dst), Some(src)) = (uv1.as_mut(), slice.uv1.as_ref()) {
            dst.push(src[u]);
        }
        if let (Some(dst), Some(src)) = (colors.as_mut(), slice.colors.as_ref()) {
            dst.push(src[u]);
        }
    }

    PrimSlice {
        prim_index: slice.prim_index,
        material_id: slice.material_id,
        positions,
        normals,
        uv0,
        uv1,
        colors,
        indices: out_idx,
    }
}

/// Merge child `PrimSlice` lists grouped by `prim_index` (preserves material separation).
pub fn merge_child_slices(child_lists: Vec<Vec<PrimSlice>>) -> Vec<PrimSlice> {
    let mut by_prim: BTreeMap<usize, Vec<PrimSlice>> = BTreeMap::new();
    for list in child_lists {
        for s in list {
            by_prim.entry(s.prim_index).or_default().push(s);
        }
    }

    let mut merged = Vec::with_capacity(by_prim.len());
    for (p_idx, mut group) in by_prim {
        if group.len() == 1 {
            merged.push(group.pop().unwrap());
            continue;
        }
        let mat_id = group[0].material_id;
        let has_n = group.iter().all(|g| g.normals.is_some());
        let has_u0 = group.iter().all(|g| g.uv0.is_some());
        let has_u1 = group.iter().all(|g| g.uv1.is_some());
        let has_c = group.iter().all(|g| g.colors.is_some());
        let total_v: usize = group.iter().map(|g| g.positions.len()).sum();
        let total_i: usize = group.iter().map(|g| g.indices.len()).sum();

        let mut positions = Vec::with_capacity(total_v);
        let mut normals = if has_n { Some(Vec::with_capacity(total_v)) } else { None };
        let mut uv0 = if has_u0 { Some(Vec::with_capacity(total_v)) } else { None };
        let mut uv1 = if has_u1 { Some(Vec::with_capacity(total_v)) } else { None };
        let mut colors = if has_c { Some(Vec::with_capacity(total_v)) } else { None };
        let mut indices = Vec::with_capacity(total_i);

        let mut v_off = 0u32;
        for g in group {
            let vc = g.positions.len() as u32;
            positions.extend_from_slice(&g.positions);
            if let (Some(dst), Some(src)) = (normals.as_mut(), g.normals.as_ref()) {
                dst.extend_from_slice(src);
            }
            if let (Some(dst), Some(src)) = (uv0.as_mut(), g.uv0.as_ref()) {
                dst.extend_from_slice(src);
            }
            if let (Some(dst), Some(src)) = (uv1.as_mut(), g.uv1.as_ref()) {
                dst.extend_from_slice(src);
            }
            if let (Some(dst), Some(src)) = (colors.as_mut(), g.colors.as_ref()) {
                dst.extend_from_slice(src);
            }
            for idx in g.indices {
                indices.push(idx + v_off);
            }
            v_off += vc;
        }

        merged.push(PrimSlice {
            prim_index: p_idx,
            material_id: mat_id,
            positions,
            normals,
            uv0,
            uv1,
            colors,
            indices,
        });
    }
    merged
}

/// Source primitive view passed to the HLOD tiler (borrows source buffers with zero copy).
pub struct SourcePrim<'a> {
    pub material_id: Option<usize>,
    pub positions: &'a [[f32; 3]],
    pub normals: Option<&'a [[f32; 3]]>,
    pub uv0: Option<&'a [[f32; 2]]>,
    pub uv1: Option<&'a [[f32; 2]]>,
    pub colors: Option<&'a [[f32; 4]]>,
    pub indices: &'a [u32],
}

/// External texture asset stored once in the `.3tz` archive when `TextureMode::External`.
pub struct SourceTexture<'a> {
    pub uri: String,
    pub bytes: &'a [u8],
}

/// Output from encoding one tile GLB via `TileProcessor`.
pub struct EncodedTile {
    pub glb_bytes: Vec<u8>,
    pub used_texture_ids: Vec<usize>,
    pub bounds: Bounds3,
}

/// Result of simplifying an internal parent tile's merged slices.
pub struct SimplifiedTile {
    pub slices: Vec<PrimSlice>,
    pub world_error: f64,
}

/// Pluggable simplifier + GLB encoder called concurrently from worker threads during HLOD build.
pub trait TileProcessor: Sync {
    /// Simplify merged child slices for an internal HLOD node down to `target_tris`.
    fn simplify(
        &self,
        slices: Vec<PrimSlice>,
        target_tris: usize,
        error_limit: f32,
    ) -> Result<SimplifiedTile, String>;

    /// Encode a tile's `PrimSlice`s into a complete GLB 2.0 byte buffer.
    fn encode_tile(&self, slices: &[PrimSlice], codec: TileCodec, texture_mode: TextureMode) -> Result<EncodedTile, String>;
}

/// Configuration options for the HLOD 3D Tiles 1.1 builder.
#[derive(Clone, Debug)]
pub struct HlodOptions {
    pub max_leaf_triangles: usize,
    pub max_parent_triangles: usize,
    pub max_depth: usize,
    pub branch_factor: usize,
    pub min_split_triangles: usize,
    pub parent_simplify_ratio: f64,
    pub simplify_error_limit: f32,
    pub codec: TileCodec,
    pub texture_mode: TextureMode,
    pub box_pad_factor: f64,
    pub root_transform: Option<[f64; 16]>,
    pub refine: Refine,
    pub threads: usize,
    pub generator: String,
    /// JSON text for the tileset's `asset.extras` (the source model's credits).
    pub asset_extras: Option<String>,
}

impl Default for HlodOptions {
    fn default() -> Self {
        Self {
            max_leaf_triangles: 200_000,
            max_parent_triangles: 200_000,
            max_depth: 8,
            branch_factor: 4,
            min_split_triangles: 64,
            parent_simplify_ratio: 0.5,
            simplify_error_limit: 0.05,
            codec: TileCodec::Meshopt,
            texture_mode: TextureMode::External,
            box_pad_factor: 2.5e-5, // Safe for 16-bit quantization / Draco
            root_transform: None,   // 3D Tiles 1.1 spec: Z-up box, no double rotation!
            refine: Refine::Replace,
            threads: 0,             // 0 = auto all cores
            generator: "below-rs/below-3tz".to_string(),
            asset_extras: None,
        }
    }
}

/// Per-tile statistics collected during the HLOD build.
#[derive(Clone, Debug)]
pub struct TileStat {
    pub uri: String,
    pub depth: usize,
    pub is_leaf: bool,
    pub triangles: usize,
    pub bytes: usize,
    pub geometric_error: f64,
}

/// Full output of the HLOD tiling pipeline (ready to stream into `.3tz`).
pub struct HlodBuildOutput {
    pub tileset: Tileset,
    pub tileset_json: Vec<u8>,
    pub tile_glbs: Vec<(String, Vec<u8>)>,
    pub used_texture_ids: Vec<usize>,
    pub tile_stats: Vec<TileStat>,
    pub source_triangles: usize,
    pub leaf_count: usize,
    pub internal_count: usize,
    pub max_depth: usize,
    pub partition_ms: f64,
    pub tiles_ms: f64,
}

/// Thread-local generation-stamped vertex remapper (`O(1)` reset between leaves!).
struct LeafRemapScratch {
    /// Per-primitive `(stamp, local_vert_id)` arrays.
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

    fn extract_leaf(
        &mut self,
        prims: &[SourcePrim<'_>],
        bvh: &SpatialBvh,
        start: usize,
        end: usize,
    ) -> Vec<PrimSlice> {
        let mut buckets: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
        for &g_tri in &bvh.tri_order[start..end] {
            let (p_idx, local_tri) = bvh.resolve_tri(g_tri);
            buckets.entry(p_idx).or_default().push(local_tri);
        }

        let mut slices = Vec::with_capacity(buckets.len());
        for (p_idx, tris) in buckets {
            let src = &prims[p_idx];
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
            let mut normals = src.normals.map(|_| Vec::with_capacity(n));
            let mut uv0 = src.uv0.map(|_| Vec::with_capacity(n));
            let mut uv1 = src.uv1.map(|_| Vec::with_capacity(n));
            let mut colors = src.colors.map(|_| Vec::with_capacity(n));

            for &sv in &used_verts {
                let u = sv as usize;
                positions.push(src.positions[u]);
                if let (Some(dst), Some(sn)) = (normals.as_mut(), src.normals) {
                    dst.push(sn[u]);
                }
                if let (Some(dst), Some(su)) = (uv0.as_mut(), src.uv0) {
                    dst.push(su[u]);
                }
                if let (Some(dst), Some(su1)) = (uv1.as_mut(), src.uv1) {
                    dst.push(su1[u]);
                }
                if let (Some(dst), Some(sc)) = (colors.as_mut(), src.colors) {
                    dst.push(sc[u]);
                }
            }

            slices.push(PrimSlice {
                prim_index: p_idx,
                material_id: src.material_id,
                positions,
                normals,
                uv0,
                uv1,
                colors,
                indices: out_idx,
            });
        }
        slices
    }
}

struct NodeOutput {
    slices: Option<Vec<PrimSlice>>,
    bounds: Bounds3,
    geometric_error: f64,
    tile_node: TileNode,
    uri: String,
    glb: Vec<u8>,
    used_tex_ids: Vec<usize>,
    stat: TileStat,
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

fn process_single_node<P: TileProcessor>(
    node_id: usize,
    bvh: &SpatialBvh,
    prims: &[SourcePrim<'_>],
    child_results: Vec<NodeOutput>,
    processor: &P,
    opts: &HlodOptions,
    scratch: &mut LeafRemapScratch,
) -> Result<(NodeOutput, Vec<(String, Vec<u8>)>, Vec<TileStat>, Vec<usize>), String> {
    let node = &bvh.nodes[node_id];
    let mut collected_glbs: Vec<(String, Vec<u8>)> = Vec::new();
    let mut collected_stats: Vec<TileStat> = Vec::new();
    let mut collected_tex: Vec<usize> = Vec::new();

    let (slices, base_bounds, max_child_err, child_tile_nodes, world_error) = if node.is_leaf {
        let leaf_slices = scratch.extract_leaf(prims, bvh, node.start, node.end);
        (leaf_slices, Bounds3::EMPTY, 0.0f64, Vec::new(), 0.0f64)
    } else {
        let mut child_slices = Vec::with_capacity(child_results.len());
        let mut base_bounds = Bounds3::EMPTY;
        let mut max_child_err = 0.0f64;
        let mut child_tile_nodes = Vec::with_capacity(child_results.len());

        for mut r in child_results {
            if let Some(s) = r.slices.take() {
                child_slices.push(s);
            }
            base_bounds = base_bounds.union(&r.bounds);
            if r.geometric_error > max_child_err {
                max_child_err = r.geometric_error;
            }
            child_tile_nodes.push(r.tile_node);
            collected_glbs.push((r.uri, r.glb));
            collected_stats.push(r.stat);
            collected_tex.extend(r.used_tex_ids);
        }

        let merged = merge_child_slices(child_slices);
        let merged_tris = count_slices_triangles(&merged);
        let target_tris = opts.min_split_triangles.max(
            opts.max_parent_triangles
                .min(((merged_tris as f64) * opts.parent_simplify_ratio).round() as usize),
        );
        let simp = if merged_tris > target_tris {
            processor.simplify(merged, target_tris, opts.simplify_error_limit)?
        } else {
            SimplifiedTile {
                slices: merged,
                world_error: 0.0,
            }
        };
        (
            simp.slices,
            base_bounds,
            max_child_err,
            child_tile_nodes,
            simp.world_error,
        )
    };

    let tri_count = count_slices_triangles(&slices);
    let encoded = processor.encode_tile(&slices, opts.codec, opts.texture_mode)?;

    let (bounds, geometric_error) = if node.is_leaf {
        (encoded.bounds, 0.0)
    } else {
        let bounds = encoded.bounds.union(&base_bounds);
        let diag = bounds.diagonal();
        let floor_err = if max_child_err > 0.0 {
            (max_child_err * 1.5).max(max_child_err + (diag * 0.005).max(1e-4))
        } else {
            (diag * 0.02).max(1e-3)
        };
        (bounds, world_error.max(floor_err))
    };

    let uri = format!("{}.glb", node.name);
    let zup_box = bounds.to_zup_box(opts.box_pad_factor);
    let glb_len = encoded.glb_bytes.len();
    let tile_node = TileNode {
        bounding_box: Some(zup_box),
        geometric_error,
        refine: None,
        transform: None,
        content_uri: Some(uri.clone()),
        children: child_tile_nodes,
    };

    let stat = TileStat {
        uri: uri.clone(),
        depth: node.depth,
        is_leaf: node.is_leaf,
        triangles: tri_count,
        bytes: glb_len,
        geometric_error,
    };

    let keep_slices = node.parent.is_some();
    let out = NodeOutput {
        slices: if keep_slices { Some(slices) } else { None },
        bounds,
        geometric_error,
        tile_node,
        uri,
        glb: encoded.glb_bytes,
        used_tex_ids: encoded.used_texture_ids,
        stat,
    };

    Ok((out, collected_glbs, collected_stats, collected_tex))
}

/// Build the full 3D Tiles 1.1 HLOD hierarchy using parallel bottom-up DAG scheduling.
pub fn build_hlod_tiles<P: TileProcessor>(
    prims: &[SourcePrim<'_>],
    processor: &P,
    opts: &HlodOptions,
) -> Result<HlodBuildOutput, String> {
    let source_triangles: usize = prims.iter().map(|p| p.indices.len() / 3).sum();
    if source_triangles == 0 {
        return Err("Cannot build 3D Tiles archive: scene has 0 triangles".into());
    }

    let t_part0 = now_ms();
    let bvh_refs: Vec<BvhPrimRef<'_>> = prims
        .iter()
        .map(|p| BvhPrimRef {
            positions: p.positions,
            indices: p.indices,
        })
        .collect();
    let bvh = build_spatial_bvh(
        &bvh_refs,
        BvhOptions {
            max_leaf_triangles: opts.max_leaf_triangles,
            max_depth: opts.max_depth,
            min_split_triangles: opts.min_split_triangles,
            branch_factor: opts.branch_factor,
            threads: opts.threads,
        },
    );
    let partition_ms = now_ms() - t_part0;

    let node_count = bvh.nodes.len();
    let leaf_count = bvh.leaf_ids.len();
    let internal_count = node_count - leaf_count;
    let max_depth = bvh.max_depth;

    let t_tiles0 = now_ms();

    #[cfg(not(target_arch = "wasm32"))]
    let n_threads = if opts.threads > 0 {
        opts.threads
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    }
    .min(node_count.max(1));

    #[cfg(target_arch = "wasm32")]
    let n_threads = 1usize;

    let mut all_glbs: Vec<(String, Vec<u8>)> = Vec::with_capacity(node_count);
    let mut all_stats: Vec<TileStat> = Vec::with_capacity(node_count);
    let mut used_tex_set: BTreeSet<usize> = BTreeSet::new();

    let root_out: NodeOutput = if n_threads <= 1 {
        let mut scratch = LeafRemapScratch::new(prims.len());
        fn walk_seq<P: TileProcessor>(
            node_id: usize,
            bvh: &SpatialBvh,
            prims: &[SourcePrim<'_>],
            processor: &P,
            opts: &HlodOptions,
            scratch: &mut LeafRemapScratch,
            all_glbs: &mut Vec<(String, Vec<u8>)>,
            all_stats: &mut Vec<TileStat>,
            used_tex_set: &mut BTreeSet<usize>,
        ) -> Result<NodeOutput, String> {
            let mut ch_res = Vec::with_capacity(bvh.nodes[node_id].children.len());
            for &cid in &bvh.nodes[node_id].children {
                ch_res.push(walk_seq(
                    cid,
                    bvh,
                    prims,
                    processor,
                    opts,
                    scratch,
                    all_glbs,
                    all_stats,
                    used_tex_set,
                )?);
            }
            let (out, glbs, stats, texs) =
                process_single_node(node_id, bvh, prims, ch_res, processor, opts, scratch)?;
            all_glbs.extend(glbs);
            all_stats.extend(stats);
            for t in texs {
                used_tex_set.insert(t);
            }
            Ok(out)
        }
        walk_seq(
            bvh.root_id,
            &bvh,
            prims,
            processor,
            opts,
            &mut scratch,
            &mut all_glbs,
            &mut all_stats,
            &mut used_tex_set,
        )?
    } else {
        #[cfg(not(target_arch = "wasm32"))]
        {
            use std::collections::VecDeque;
            use std::sync::{Condvar, Mutex};

            struct DagState {
                ready: VecDeque<usize>,
                remaining_children: Vec<usize>,
                child_slots: Vec<Vec<Option<NodeOutput>>>,
                done: bool,
                error: Option<String>,
                root_out: Option<NodeOutput>,
                all_glbs: Vec<(String, Vec<u8>)>,
                all_stats: Vec<TileStat>,
                used_tex: BTreeSet<usize>,
            }

            let mut remaining_children = Vec::with_capacity(node_count);
            let mut child_slots = Vec::with_capacity(node_count);
            for n in &bvh.nodes {
                remaining_children.push(n.children.len());
                let mut slots = Vec::with_capacity(n.children.len());
                for _ in 0..n.children.len() {
                    slots.push(None);
                }
                child_slots.push(slots);
            }

            let mut ready = VecDeque::with_capacity(leaf_count);
            for &lid in &bvh.leaf_ids {
                ready.push_back(lid);
            }

            let state = Mutex::new(DagState {
                ready,
                remaining_children,
                child_slots,
                done: false,
                error: None,
                root_out: None,
                all_glbs: Vec::with_capacity(node_count),
                all_stats: Vec::with_capacity(node_count),
                used_tex: BTreeSet::new(),
            });
            let cv = Condvar::new();

            std::thread::scope(|s| {
                for _ in 0..n_threads {
                    let state_ref = &state;
                    let cv_ref = &cv;
                    let bvh_ref = &bvh;
                    s.spawn(move || {
                        let mut scratch = LeafRemapScratch::new(prims.len());
                        loop {
                            let (node_id, ch_res) = {
                                let mut g = state_ref.lock().unwrap();
                                loop {
                                    if g.done || g.error.is_some() {
                                        return;
                                    }
                                    if let Some(nid) = g.ready.pop_front() {
                                        let ch = std::mem::take(&mut g.child_slots[nid])
                                            .into_iter()
                                            .map(|o| o.expect("child output missing"))
                                            .collect::<Vec<_>>();
                                        break (nid, ch);
                                    }
                                    g = cv_ref.wait(g).unwrap();
                                }
                            };

                            let res = process_single_node(
                                node_id,
                                bvh_ref,
                                prims,
                                ch_res,
                                processor,
                                opts,
                                &mut scratch,
                            );

                            let mut g = state_ref.lock().unwrap();
                            match res {
                                Ok((out, glbs, stats, texs)) => {
                                    g.all_glbs.extend(glbs);
                                    g.all_stats.extend(stats);
                                    for t in texs {
                                        g.used_tex.insert(t);
                                    }
                                    let node = &bvh_ref.nodes[node_id];
                                    if let Some(pid) = node.parent {
                                        g.child_slots[pid][node.child_index] = Some(out);
                                        g.remaining_children[pid] -= 1;
                                        if g.remaining_children[pid] == 0 {
                                            g.ready.push_back(pid);
                                            cv_ref.notify_one();
                                        }
                                    } else {
                                        g.root_out = Some(out);
                                        g.done = true;
                                        cv_ref.notify_all();
                                        return;
                                    }
                                }
                                Err(e) => {
                                    if g.error.is_none() {
                                        g.error = Some(e);
                                    }
                                    g.done = true;
                                    cv_ref.notify_all();
                                    return;
                                }
                            }
                        }
                    });
                }
            });

            let final_state = state.into_inner().unwrap();
            if let Some(err) = final_state.error {
                return Err(err);
            }
            all_glbs = final_state.all_glbs;
            all_stats = final_state.all_stats;
            used_tex_set = final_state.used_tex;
            final_state.root_out.ok_or("HLOD DAG finished without root output")?
        }
        #[cfg(target_arch = "wasm32")]
        unreachable!()
    };

    let tiles_ms = now_ms() - t_tiles0;

    // Collect root tile GLB & stat as well.
    all_glbs.push((root_out.uri, root_out.glb));
    all_stats.push(root_out.stat);
    for t in root_out.used_tex_ids {
        used_tex_set.insert(t);
    }

    let root_diag = root_out.bounds.diagonal();
    let mut root_tile = root_out.tile_node;
    root_tile.refine = Some(opts.refine);
    root_tile.transform = opts.root_transform;

    let tileset = Tileset {
        version: "1.1".to_string(),
        generator: opts.generator.clone(),
        asset_extras: opts.asset_extras.clone(),
        geometric_error: if root_out.geometric_error > 0.0 {
            root_out.geometric_error * 2.0
        } else {
            root_diag.max(1e-3)
        },
        root: root_tile,
    };
    let tileset_json = tileset.to_json_bytes();

    Ok(HlodBuildOutput {
        tileset,
        tileset_json,
        tile_glbs: all_glbs,
        used_texture_ids: used_tex_set.into_iter().collect(),
        tile_stats: all_stats,
        source_triangles,
        leaf_count,
        internal_count,
        max_depth,
        partition_ms,
        tiles_ms,
    })
}

/// Write an `HlodBuildOutput` plus referenced external textures directly to any `Write` sink as `.3tz`.
pub fn write_hlod_to_3tz<W: std::io::Write>(
    hlod: &HlodBuildOutput,
    textures: &[SourceTexture<'_>],
    texture_mode: TextureMode,
    writer: &mut W,
    archive_opts: ArchiveWriteOptions,
) -> std::io::Result<ArchiveWriteStats> {
    let mut entries: Vec<ArchiveEntry<'_>> =
        Vec::with_capacity(1 + hlod.tile_glbs.len() + hlod.used_texture_ids.len());
    entries.push(ArchiveEntry::new(TILESET_FILENAME, &hlod.tileset_json));
    for (uri, bytes) in &hlod.tile_glbs {
        entries.push(ArchiveEntry::new(uri.clone(), bytes));
    }
    if texture_mode == TextureMode::External {
        for &tid in &hlod.used_texture_ids {
            if let Some(tex) = textures.get(tid) {
                entries.push(ArchiveEntry::new(tex.uri.clone(), tex.bytes));
            }
        }
    }
    write_3tz_to_writer(&entries, writer, archive_opts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::archive::MemoryArchiveReader;

    struct DummyProcessor;
    impl TileProcessor for DummyProcessor {
        fn simplify(
            &self,
            mut slices: Vec<PrimSlice>,
            target_tris: usize,
            _error_limit: f32,
        ) -> Result<SimplifiedTile, String> {
            // Simple decimation stub for unit-testing the HLOD DAG scheduler.
            for s in &mut slices {
                let keep_idx = (target_tris * 3).min(s.indices.len());
                let kept = s.indices[..keep_idx].to_vec();
                *s = compact_slice(s, &kept);
            }
            Ok(SimplifiedTile {
                slices,
                world_error: 0.01,
            })
        }

        fn encode_tile(
            &self,
            slices: &[PrimSlice],
            _codec: TileCodec,
            _texture_mode: TextureMode,
        ) -> Result<EncodedTile, String> {
            let bounds = compute_slices_bounds(slices);
            let mut used = Vec::new();
            for s in slices {
                if let Some(m) = s.material_id {
                    used.push(m);
                }
            }
            // Minimal valid-looking placeholder bytes for scheduler test.
            let glb_bytes = format!("GLB:tris={}", count_slices_triangles(slices)).into_bytes();
            Ok(EncodedTile {
                glb_bytes,
                used_texture_ids: used,
                bounds,
            })
        }
    }

    #[test]
    fn test_hlod_parallel_dag_and_3tz_pack() {
        let mut pos = Vec::new();
        let mut idx = Vec::new();
        for y in 0..=40 {
            for x in 0..=40 {
                pos.push([x as f32, 0.5, y as f32]);
            }
        }
        for y in 0..40u32 {
            for x in 0..40u32 {
                let v0 = y * 41 + x;
                let v1 = v0 + 1;
                let v2 = v0 + 41;
                let v3 = v2 + 1;
                idx.extend_from_slice(&[v0, v1, v2, v1, v3, v2]);
            }
        }
        let prims = [SourcePrim {
            material_id: Some(0),
            positions: &pos,
            normals: None,
            uv0: None,
            uv1: None,
            colors: None,
            indices: &idx,
        }];
        let opts = HlodOptions {
            max_leaf_triangles: 400,
            max_parent_triangles: 400,
            branch_factor: 4,
            threads: 4,
            ..Default::default()
        };
        let hlod = build_hlod_tiles(&prims, &DummyProcessor, &opts).unwrap();
        assert_eq!(hlod.source_triangles, 3200);
        assert!(hlod.leaf_count >= 8);
        assert!(hlod.internal_count >= 1);
        assert!(hlod.tileset.root.transform.is_none());

        // Check strictly decreasing geometricError from root to leaves.
        fn check_geo_err(node: &TileNode) {
            if node.children.is_empty() {
                assert_eq!(node.geometric_error, 0.0);
            } else {
                for ch in &node.children {
                    assert!(
                        node.geometric_error > ch.geometric_error,
                        "expected parent err {} > child err {}",
                        node.geometric_error,
                        ch.geometric_error
                    );
                    check_geo_err(ch);
                }
            }
        }
        check_geo_err(&hlod.tileset.root);

        let tex_data = b"KTX2_DUMMY";
        let texs = [SourceTexture {
            uri: "textures/tex_0.ktx2".into(),
            bytes: tex_data,
        }];
        let mut archive = Vec::new();
        let astats = write_hlod_to_3tz(
            &hlod,
            &texs,
            TextureMode::External,
            &mut archive,
            ArchiveWriteOptions::default(),
        )
        .unwrap();
        assert!(astats.entry_count >= 10);

        let reader = MemoryArchiveReader::open(&archive).unwrap();
        assert!(reader.dir.index_is_last());
        assert_eq!(reader.read_slice("textures/tex_0.ktx2").unwrap(), tex_data);
    }
}
