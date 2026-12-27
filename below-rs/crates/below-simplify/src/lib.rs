//! `below-simplify`: 100% pure-Rust, zero-dependency QEM mesh simplifier.
//!
//! Designed for high-density photogrammetry meshes (single-page & multi-page UDIM/patchwork):
//! - Garland-Heckbert symmetric 4x4 position quadrics + Hoppe compact UV attribute gradients
//! - Exact position-space wedge linkage with strict page preservation (`crossPage == 0`, zero cracks)
//! - `LockBorder` + `Permissive` seam handling + live 1-ring normal-dot fold-over prevention
//! - O(N) meshoptimizer-style batched rounds with 1-pass L1-resident logarithmic radix sort
//! - Native multi-threaded spatial divide-and-conquer (`std::thread::scope`) + `wasm32-simd128`

mod core;
mod parallel;
mod quadric;
mod topology;
#[cfg(target_arch = "wasm32")]
pub mod wasm_api;

pub use crate::core::compute_bounds_scale;
pub use crate::topology::{cross_page_count, open_edge_count};

/// Configuration options for [`simplify`], [`simplify_flat`], and [`simplify_escalating`].
#[derive(Clone, Debug)]
pub struct SimplifyOptions<'a> {
    /// Lock open boundary vertices so outer mesh outlines and tile cut boundaries do not move.
    /// Matches meshoptimizer `LockBorder`. Default: `true`.
    pub lock_border: bool,
    /// Allow permissive collapses on complex / multi-wedge photogrammetry seams.
    /// Matches meshoptimizer `Permissive`. Default: `true`.
    pub permissive: bool,
    /// Attribute weight applied to `(u, v)` coordinates when `uvs` is `Some`. With `0.0` the
    /// coordinates still mark where texture seams are, so no triangle ever crosses one.
    /// Default: `0.5` (matches Below Optimiser `SIMPLIFY_ATTRIBUTE_WEIGHTS = [0.5, 0.5, 100]`).
    pub uv_weight: f32,
    /// Attribute weight applied to `page_ids` when `strict_page_preservation` is `false`.
    /// Default: `100.0`.
    pub page_weight: f32,
    /// Strictly forbid any collapse that would merge vertices across different `page_ids`,
    /// guaranteeing zero cross-page triangles while allowing same-page seam collapses in lockstep.
    /// Default: `true`.
    pub strict_page_preservation: bool,
    /// Interpret `max_error` and the returned `achieved_error` in absolute world units rather than
    /// relative to the mesh bounding-box maximum extent. Default: `false`.
    pub error_absolute: bool,
    /// Optional per-vertex lock flags (`!= 0` prevents a vertex from collapsing away).
    /// Length must equal `positions.len()` when `Some`. Default: `None`.
    pub vertex_lock: Option<&'a [u8]>,
    /// Number of threads on native targets (`0` = auto-detect via `available_parallelism`,
    /// `1` = single-threaded). Ignored on `wasm32`. Default: `0`.
    pub threads: usize,
}

impl Default for SimplifyOptions<'_> {
    fn default() -> Self {
        Self {
            lock_border: true,
            permissive: true,
            uv_weight: 0.5,
            page_weight: 100.0,
            strict_page_preservation: true,
            error_absolute: false,
            vertex_lock: None,
            threads: 0,
        }
    }
}

fn resolve_threads(requested: usize) -> usize {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = requested;
        1
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if requested > 0 {
            requested
        } else {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        }
    }
}

/// Simplify an indexed triangle mesh to `target_tris` triangles within `max_error`.
///
/// - `positions`: per-vertex 3D positions (`&[[f32; 3]]`).
/// - `uvs`: optional per-vertex `TEXCOORD_0` (`&[[f32; 2]]`), length == `positions.len()`.
/// - `page_ids`: optional per-vertex texture-page / material index (`&[u32]`), length == `positions.len()`.
/// - `indices`: triangle index list (`length = 3 * tri_count`).
/// - `target_tris`: desired maximum output triangle count.
/// - `max_error`: maximum allowed geometric error (relative to bounding-box extent unless `opts.error_absolute`).
/// - `opts`: [`SimplifyOptions`].
///
/// Returns `(new_indices, achieved_error)`. All surviving indices reference original vertex IDs
/// (preserving `NORMAL`, `COLOR_0`, `TEXCOORD_0`, etc. intact for downstream compaction).
pub fn simplify(
    positions: &[[f32; 3]],
    uvs: Option<&[[f32; 2]]>,
    page_ids: Option<&[u32]>,
    indices: &[u32],
    target_tris: usize,
    max_error: f32,
    opts: &SimplifyOptions<'_>,
) -> (Vec<u32>, f32) {
    debug_assert!(uvs.map_or(true, |u| u.len() == positions.len()));
    debug_assert!(page_ids.map_or(true, |p| p.len() == positions.len()));
    debug_assert!(opts.vertex_lock.map_or(true, |l| l.len() == positions.len()));

    let threads = resolve_threads(opts.threads);
    parallel::simplify_spatial_dc(
        positions,
        uvs,
        page_ids,
        indices,
        target_tris,
        max_error,
        opts,
        threads,
    )
}

/// Convenience wrapper accepting flat `&[f32]` slices (`positions_xyz.len() == 3 * V`,
/// `uvs_xy.len() == 2 * V`) with zero copies on native and WASM.
pub fn simplify_flat(
    positions_xyz: &[f32],
    uvs_xy: Option<&[f32]>,
    page_ids: Option<&[u32]>,
    indices: &[u32],
    target_tris: usize,
    max_error: f32,
    opts: &SimplifyOptions<'_>,
) -> (Vec<u32>, f32) {
    let v_count = positions_xyz.len() / 3;
    // Safe zero-copy view: `[f32; 3]` has identical alignment & size to 3 contiguous `f32`s
    let positions: &[[f32; 3]] = unsafe {
        std::slice::from_raw_parts(positions_xyz.as_ptr() as *const [f32; 3], v_count)
    };
    let uvs: Option<&[[f32; 2]]> = uvs_xy.map(|u| unsafe {
        std::slice::from_raw_parts(u.as_ptr() as *const [f32; 2], u.len() / 2)
    });
    simplify(positions, uvs, page_ids, indices, target_tris, max_error, opts)
}

/// Simplify with escalating error limits (e.g. `&[0.01, 0.02, 0.05]`), matching Below Optimiser's
/// `simplifyDocument` contract: stops on the first limit that reaches `<= target_tris`.
pub fn simplify_escalating(
    positions: &[[f32; 3]],
    uvs: Option<&[[f32; 2]]>,
    page_ids: Option<&[u32]>,
    indices: &[u32],
    target_tris: usize,
    error_limits: &[f32],
    opts: &SimplifyOptions<'_>,
) -> (Vec<u32>, f32) {
    if error_limits.is_empty() || indices.len() / 3 <= target_tris {
        return (indices.to_vec(), 0.0);
    }
    let mut best_idx = Vec::new();
    let mut best_err = 0.0f32;
    for &limit in error_limits {
        let (res, err) = simplify(positions, uvs, page_ids, indices, target_tris, limit, opts);
        best_idx = res;
        best_err = err;
        if best_idx.len() / 3 <= target_tris {
            break;
        }
    }
    (best_idx, best_err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Exact port of `patchworkTerrain(size = 160, patch = 8)` from `test/simplify.test.mjs`.
    fn patchwork_terrain(size: usize, patch: usize) -> (Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>, Vec<u32>) {
        let height = |x: usize, y: usize| -> f32 {
            ((x as f32) * 0.05).sin() * 2.0 + ((y as f32) * 0.07).cos() * 1.5
        };

        let mut positions = Vec::new();
        let mut uvs = Vec::new();
        let mut page_ids = Vec::new();
        let mut indices = Vec::new();

        for page in 0u32..2u32 {
            let mut vertex_ids: HashMap<(usize, usize), u32> = HashMap::new();
            let mut get_v = |x: usize, y: usize| -> u32 {
                *vertex_ids.entry((x, y)).or_insert_with(|| {
                    let id = positions.len() as u32;
                    positions.push([x as f32, height(x, y), y as f32]);
                    uvs.push([x as f32 / size as f32, y as f32 / size as f32]);
                    page_ids.push(page);
                    id
                })
            };
            for y in 0..size {
                for x in 0..size {
                    if (((x / patch) + (y / patch)) % 2) as u32 != page {
                        continue;
                    }
                    let a = get_v(x, y);
                    let b = get_v(x + 1, y);
                    let c = get_v(x, y + 1);
                    let d = get_v(x + 1, y + 1);
                    indices.extend_from_slice(&[a, c, b, b, c, d]);
                }
            }
        }

        (positions, uvs, page_ids, indices)
    }

    #[test]
    fn patchwork_terrain_simplifies_to_target_without_cracks_or_cross_page() {
        let (positions, uvs, page_ids, indices) = patchwork_terrain(160, 8);
        assert_eq!(indices.len() / 3, 160 * 160 * 2);
        let outline_before = open_edge_count(&positions, &indices);
        assert_eq!(outline_before, 160 * 4);

        let target = 5000;
        let opts = SimplifyOptions::default();
        let (out, err) = simplify_escalating(
            &positions,
            Some(&uvs),
            Some(&page_ids),
            &indices,
            target,
            &[0.01, 0.02, 0.05],
            &opts,
        );

        let after_tris = out.len() / 3;
        let cross = cross_page_count(&page_ids, &out);
        let outline_after = open_edge_count(&positions, &out);

        assert!(
            after_tris <= target,
            "expected at most {target} tris, got {after_tris}"
        );
        assert!(
            after_tris >= target / 2,
            "unexpectedly over-simplified to {after_tris} tris"
        );
        assert_eq!(cross, 0, "no triangle may span two texture pages");
        assert!(
            outline_after <= outline_before,
            "simplification opened cracks: open edges went from {outline_before} to {outline_after}"
        );
        assert!(err <= 0.05, "achieved error {err} exceeded 0.05");

        // Both pages must retain triangles
        let mut page_tris = [0usize; 2];
        for tri in out.chunks_exact(3) {
            page_tris[page_ids[tri[0] as usize] as usize] += 1;
        }
        assert!(page_tris[0] > 0 && page_tris[1] > 0, "both pages must survive");
    }

    /// Flat ground cut into square patches that sit in shuffled places in the texture, as
    /// photogrammetry software packs them. Neighbouring patches share edges but no vertices.
    fn shuffled_atlas(cells: usize, patch: usize) -> (Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>, Vec<u32>) {
        let per_side = cells / patch;
        let slots = per_side * per_side;
        let (mut positions, mut uvs, mut patches, mut indices) = (vec![], vec![], vec![], vec![]);
        for p in 0..slots {
            let (px, py) = (p % per_side, p / per_side);
            let slot = (p * 37 + 11) % slots; // 37 shares no factor with the slot count
            let (sx, sy) = (slot % per_side, slot / per_side);
            let base = positions.len() as u32;
            for y in 0..=patch {
                for x in 0..=patch {
                    positions.push([(px * patch + x) as f32, 0.0, (py * patch + y) as f32]);
                    let at = |s: usize, k: usize| (s as f32 + 0.05 + 0.9 * k as f32 / patch as f32) / per_side as f32;
                    uvs.push([at(sx, x), at(sy, y)]);
                    patches.push(p as u32);
                }
            }
            let w = patch as u32 + 1;
            for y in 0..patch as u32 {
                for x in 0..patch as u32 {
                    let a = base + y * w + x;
                    indices.extend_from_slice(&[a, a + w, a + 1, a + 1, a + w, a + w + 1]);
                }
            }
        }
        (positions, uvs, patches, indices)
    }

    #[test]
    fn triangles_never_cross_from_one_texture_patch_to_another() {
        // The larger mesh is split between threads and joined again.
        for (cells, patch, target) in [(80, 8, 1_500), (480, 24, 40_000)] {
            let (positions, uvs, patches, indices) = shuffled_atlas(cells, patch);
            for uv_weight in [0.0, 0.5] {
                let opts = SimplifyOptions { uv_weight, threads: 4, ..SimplifyOptions::default() };
                let (out, _) = simplify(&positions, Some(&uvs), None, &indices, target, 0.05, &opts);
                assert!(out.len() / 3 <= target, "{} triangles, wanted {target}", out.len() / 3);
                assert_eq!(cross_page_count(&patches, &out), 0);
                assert!(open_edge_count(&positions, &out) <= cells * 4, "a crack opened along a seam");
            }
        }
    }

    #[test]
    fn a_ragged_patch_outline_on_flat_ground_is_not_straightened() {
        // Flat ground in two patches that meet along a zigzag. Its shape is no reason to keep the
        // zigzag, but a triangle that cuts across it reads the texture outside its patch.
        let cells = 160usize;
        let left = |x: usize, y: usize| x < 74 + (y % 24).min(24 - y % 24);
        let (mut positions, mut uvs, mut patches, mut indices) = (vec![], vec![], vec![], vec![]);
        for patch in 0..2u32 {
            let mut ids = vec![u32::MAX; (cells + 1) * (cells + 1)];
            for (x, y) in (0..cells * cells).map(|i| (i % cells, i / cells)) {
                if left(x, y) != (patch == 0) {
                    continue;
                }
                let [a, b, c, d] = [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)].map(|(x, y)| {
                    let id = &mut ids[y * (cells + 1) + x];
                    if *id == u32::MAX {
                        *id = positions.len() as u32;
                        positions.push([x as f32, 0.0, y as f32]);
                        uvs.push([(x as f32 / cells as f32 + patch as f32) / 2.0, y as f32 / cells as f32]);
                        patches.push(patch);
                    }
                    *id
                });
                indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
        let target = 3_000;
        let (out, _) = simplify(&positions, Some(&uvs), None, &indices, target, 0.05, &SimplifyOptions { uv_weight: 0.0, ..SimplifyOptions::default() });
        assert!(out.len() / 3 <= target, "{} triangles, wanted {target}", out.len() / 3);
        assert_eq!(cross_page_count(&patches, &out), 0);
        let mut outside = 0.0;
        for t in out.chunks_exact(3) {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| positions[i as usize]);
            let area = ((b[0] - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (b[2] - a[2])).abs() / 2.0;
            let n = 12;
            let mut wrong = 0;
            for (i, j) in (0..n * n).map(|k| (k / n, k % n)).filter(|(i, j)| i + j < n) {
                let (u, v) = ((i as f32 + 0.33) / n as f32, (j as f32 + 0.33) / n as f32);
                let at = |k: usize| (a[k] + u * (b[k] - a[k]) + v * (c[k] - a[k])) as usize;
                wrong += (left(at(0), at(2)) != (patches[t[0] as usize] == 0)) as usize;
            }
            outside += area * wrong as f32 / (n * (n + 1) / 2) as f32;
        }
        assert!(outside < 5.0, "{outside} cells of ground read the wrong part of the texture");
    }

    #[test]
    fn detail_survives_while_flat_ground_can_still_be_thinned() {
        // Sharp ridges on a quarter of the ground, the rest nearly flat. There is room to keep
        // every ridge, so nothing should be flattened to reach the target.
        let size = 160usize;
        let height = |x: usize, y: usize| {
            let gentle = (x as f32 * 0.03).sin() * 0.2 + (y as f32 * 0.04).cos() * 0.2;
            if x < 80 && y < 80 { gentle + (x % 8).min(8 - x % 8) as f32 } else { gentle }
        };
        let w = size + 1;
        let positions: Vec<_> = (0..w * w).map(|i| [(i % w) as f32, height(i % w, i / w), (i / w) as f32]).collect();
        let mut indices = vec![];
        for (x, y) in (0..size * size).map(|i| (i % size, i / size)) {
            let a = (y * w + x) as u32;
            let c = a + w as u32;
            indices.extend_from_slice(&[a, c, a + 1, a + 1, c, c + 1]);
        }
        let target = 7_000;
        let (out, _) = simplify(&positions, None, None, &indices, target, 0.05, &SimplifyOptions::default());
        assert!(out.len() / 3 <= target, "{} triangles, wanted {target}", out.len() / 3);

        let mut worst = 0.0f32;
        for t in out.chunks_exact(3) {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| positions[i as usize]);
            let area = (b[0] - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (b[2] - a[2]);
            let range = |k: usize| a[k].min(b[k]).min(c[k]) as usize..=a[k].max(b[k]).max(c[k]) as usize;
            for (x, y) in range(0).flat_map(|x| range(2).map(move |y| (x, y))) {
                let (px, py) = (x as f32 - a[0], y as f32 - a[2]);
                let u = (px * (c[2] - a[2]) - (c[0] - a[0]) * py) / area;
                let v = ((b[0] - a[0]) * py - px * (b[2] - a[2])) / area;
                if u >= 0.0 && v >= 0.0 && u + v <= 1.0 {
                    let y_here = a[1] + u * (b[1] - a[1]) + v * (c[1] - a[1]);
                    worst = worst.max((y_here - height(x, y)).abs());
                }
            }
        }
        assert!(worst < 0.5, "the surface moved {worst} on ridges 4 high");
    }

    #[test]
    fn unlit_vertex_color_mesh_preserves_normals_and_colors() {
        let size = 80usize;
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut colors = Vec::new();
        let mut indices = Vec::new();

        for y in 0..=size {
            for x in 0..=size {
                positions.push([x as f32, ((x as f32) * 0.1).sin() * 2.0, y as f32]);
                let slope = ((x as f32) * 0.1).cos() * 0.2;
                let len = (slope * slope + 1.0).sqrt();
                normals.push([-slope / len, 1.0 / len, 0.0]);
                colors.push([x as f32 / size as f32, y as f32 / size as f32, 0.5]);
            }
        }
        for y in 0..size {
            for x in 0..size {
                let a = (y * (size + 1) + x) as u32;
                let b = a + 1;
                let c = a + (size as u32) + 1;
                let d = c + 1;
                indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }

        let target = 2000;
        let opts = SimplifyOptions::default();
        let (out, _err) = simplify_escalating(
            &positions,
            None,
            None,
            &indices,
            target,
            &[0.01, 0.02, 0.05],
            &opts,
        );
        let after = out.len() / 3;
        assert!(after <= target, "expected <= {target}, got {after}");
        assert!(after >= 1500, "over-simplified to {after}");

        // Every surviving index validly indexes original POSITION, NORMAL, and COLOR_0!
        for &idx in &out {
            let i = idx as usize;
            assert!(i < positions.len());
            let n = normals[i];
            let nlen = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((nlen - 1.0).abs() < 1e-4, "NORMAL must remain valid unit vector");
            assert!(colors[i][2] == 0.5, "COLOR_0 must remain intact");
        }
    }

    #[test]
    fn parallel_divide_and_conquer_matches_crack_free_contract() {
        // Large enough to trigger parallel D&C (>400K tris: 500x500x2 = 500,000 tris!)
        let (positions, uvs, page_ids, indices) = patchwork_terrain(500, 25);
        assert_eq!(indices.len() / 3, 500_000);
        let outline_before = open_edge_count(&positions, &indices);

        let target = 50_000;
        let opts = SimplifyOptions {
            threads: 4,
            ..SimplifyOptions::default()
        };
        let (out, err) = simplify(
            &positions,
            Some(&uvs),
            Some(&page_ids),
            &indices,
            target,
            0.05,
            &opts,
        );

        let after = out.len() / 3;
        let cross = cross_page_count(&page_ids, &out);
        let outline_after = open_edge_count(&positions, &out);

        assert!(after <= target, "expected <= {target}, got {after}");
        assert_eq!(cross, 0, "parallel D&C produced {cross} cross-page tris");
        assert!(
            outline_after <= outline_before,
            "parallel D&C opened cracks: {outline_before} -> {outline_after}"
        );
        assert!(err <= 0.05);
    }

    #[test]
    fn simplify_flat_matches_slice_api() {
        let (positions, uvs, page_ids, indices) = patchwork_terrain(40, 8);
        let pos_flat: Vec<f32> = positions.iter().flat_map(|p| *p).collect();
        let uv_flat: Vec<f32> = uvs.iter().flat_map(|u| *u).collect();
        let opts = SimplifyOptions { threads: 1, ..SimplifyOptions::default() };
        let (a, ea) = simplify(&positions, Some(&uvs), Some(&page_ids), &indices, 500, 0.05, &opts);
        let (b, eb) = simplify_flat(&pos_flat, Some(&uv_flat), Some(&page_ids), &indices, 500, 0.05, &opts);
        assert_eq!(a, b);
        assert_eq!(ea, eb);
    }

    #[test]
    fn edge_cases_empty_noop_vertex_lock_and_unlocked_border() {
        let opts = SimplifyOptions::default();
        // Empty mesh
        let (out, err) = simplify(&[], None, None, &[], 100, 0.05, &opts);
        assert!(out.is_empty());
        assert_eq!(err, 0.0);

        // Already below target -> exact no-op
        let (positions, uvs, page_ids, indices) = patchwork_terrain(16, 4);
        let (out, err) = simplify(&positions, Some(&uvs), Some(&page_ids), &indices, 10_000, 0.05, &opts);
        assert_eq!(out, indices);
        assert_eq!(err, 0.0);

        // Caller vertex_lock locks all vertices -> zero collapses
        let all_locked = vec![1u8; positions.len()];
        let locked_opts = SimplifyOptions {
            vertex_lock: Some(&all_locked),
            ..SimplifyOptions::default()
        };
        let (out_l, _) = simplify(&positions, Some(&uvs), Some(&page_ids), &indices, 50, 0.05, &locked_opts);
        assert_eq!(out_l.len(), indices.len());

        // Unlocked border mode simplifies further without cross-page triangles or cracks
        let open_before = open_edge_count(&positions, &indices);
        let unlocked_opts = SimplifyOptions {
            lock_border: false,
            ..SimplifyOptions::default()
        };
        let (out_u, _) = simplify(&positions, Some(&uvs), Some(&page_ids), &indices, 100, 0.1, &unlocked_opts);
        assert!(out_u.len() / 3 <= 100);
        assert_eq!(cross_page_count(&page_ids, &out_u), 0);
        assert!(open_edge_count(&positions, &out_u) <= open_before);
    }
}
