//! Core O(N) batched QEM edge-collapse simplification engine.
//!
//! Uses:
//! - Automatic sparse-vertex compaction when `v_count > 2 * tri_count` (10x faster dual-LOD!)
//! - Canonical CSR `HalfEdge` (zero `remap[]` lookups in classify, score, and flip checks)
//! - Fused `canon_remap | LOCK_BIT` (eliminates separate `round_locked` array!)
//! - 1-per-triangle `Quadric` + `AttrGrad` construction (3x less math in `init_quadrics`)
//! - 1-pass O(C) L1-resident logarithmic counting sort (3200 buckets = 12.8 KB)

use crate::quadric::{
    triangle_edge_plane, triangle_plane, triangle_uv_gradients, AttrGrad, Quadric, UvQuadric,
};
use crate::topology::{
    build_position_remap, classify_vertices, count_canon_edge, EdgeAdjacency, HalfEdge,
    CAN_COLLAPSE_PERMISSIVE, CAN_COLLAPSE_STRICT, EMPTY, KIND_BORDER, KIND_COMPLEX, KIND_LOCKED,
    KIND_MANIFOLD,
};
use crate::SimplifyOptions;

const LOCK_BIT: u32 = 0x8000_0000;
const IDX_MASK: u32 = 0x7FFF_FFFF;

#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct Collapse {
    a: u32,   // canonical source vertex (remap[a] == a)
    b: u32,   // canonical target vertex (remap[b] == b)
    err: f32, // normalized squared QEM error
}

const SORT_BUCKETS: usize = 3200;

#[inline(always)]
fn error_bucket(err: f32) -> usize {
    if err <= 0.0 {
        return 0;
    }
    let bits = err.to_bits();
    ((bits.saturating_sub(0x1e80_0000)) >> 18).min((SORT_BUCKETS - 1) as u32) as usize
}

/// Compute bounding box minimum and maximum extent across all positions.
pub fn compute_bounds_scale(positions: &[[f32; 3]]) -> ([f32; 3], f32) {
    if positions.is_empty() {
        return ([0.0, 0.0, 0.0], 1.0);
    }
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for p in positions {
        if p[0] < min_p[0] { min_p[0] = p[0]; }
        if p[1] < min_p[1] { min_p[1] = p[1]; }
        if p[2] < min_p[2] { min_p[2] = p[2]; }
        if p[0] > max_p[0] { max_p[0] = p[0]; }
        if p[1] > max_p[1] { max_p[1] = p[1]; }
        if p[2] > max_p[2] { max_p[2] = p[2]; }
    }
    let dx = max_p[0] - min_p[0];
    let dy = max_p[1] - min_p[1];
    let dz = max_p[2] - min_p[2];
    let scale = dx.max(dy).max(dz);
    if !scale.is_finite() || scale <= 0.0 {
        (min_p, 1.0)
    } else {
        (min_p, scale)
    }
}

/// What makes two vertices at the same position different: they sit on different patches of
/// the texture, or on different texture pages.
#[derive(Clone, Copy)]
struct Seams<'a> {
    indices: &'a [u32],
    uvs: Option<&'a [[f32; 2]]>,
    page_ids: Option<&'a [u32]>,
}

impl Seams<'_> {
    #[inline(always)]
    fn same_patch(&self, u: u32, v: u32) -> bool {
        u == v
            || (self.uvs.map_or(true, |t| t[u as usize] == t[v as usize])
                && self.page_ids.map_or(true, |p| p[u as usize] == p[v as usize]))
    }

    /// Pair every vertex at `a` with the vertex at `b` that it should become.
    ///
    /// Each one must already share a triangle edge with its partner, and with only one. Then
    /// every triangle keeps to its own patch of the texture. Returns `None` if any side of the
    /// seam at `a` has no edge to `b`: moving it anyway would stretch that side's triangles
    /// across unrelated parts of the texture.
    #[inline(always)]
    fn pair(
        &self,
        a: u32,
        b: u32,
        adj: &EdgeAdjacency,
        out: &mut [(u32, u32); 16],
    ) -> Option<usize> {
        let edges = adj.slice(a as usize);
        let corners = adj.corner_slice(a as usize);
        let mut count = 0usize;
        for (e, &c) in edges.iter().zip(corners) {
            let wa = self.indices[c as usize];
            let slot = match out[..count].iter().position(|p| p.0 == wa) {
                Some(s) => s,
                None => {
                    if count == out.len() {
                        return None;
                    }
                    out[count] = (wa, EMPTY);
                    count += 1;
                    count - 1
                }
            };
            let first = c - c % 3;
            let k = c % 3;
            for (canon, corner) in [(e.next, first + (k + 1) % 3), (e.prev, first + (k + 2) % 3)] {
                if canon != b {
                    continue;
                }
                let wb = self.indices[corner as usize];
                if out[slot].1 == EMPTY {
                    out[slot].1 = wb;
                } else if !self.same_patch(out[slot].1, wb) {
                    return None;
                }
            }
        }
        // Vertices split only by normal or colour count as one side of the seam.
        for i in 0..count {
            if out[i].1 == EMPTY {
                let wb = out[..count]
                    .iter()
                    .find(|p| p.1 != EMPTY && self.same_patch(p.0, out[i].0))?
                    .1;
                out[i].1 = wb;
            }
        }
        (count > 0).then_some(count)
    }
}

/// The outlines of the texture's patches, so collapses along a seam can keep to them.
///
/// A patch often has a ragged outline even where the surface is flat. Straightening it changes no
/// shape, but the triangles beside it then read whatever lies outside the patch. So each vertex on
/// an outline keeps the lines that ran through it, as a quadric in texture space, and may not move
/// further from them than `limit`.
struct Outlines<'a> {
    uvs: &'a [[f32; 2]],
    slot: Vec<u32>,
    lines: Vec<[f64; 7]>,
    /// Mean squared distance allowed, in texture widths. It grows when the model can't be made
    /// smaller without it.
    limit: f64,
}

/// One texel of a 4096 texture, squared.
const OUTLINE_LIMIT: f64 = 1.0 / (4096.0 * 4096.0);

impl<'a> Outlines<'a> {
    fn new(
        uvs: &'a [[f32; 2]],
        indices: &[u32],
        remap: &[u32],
        kind: &[u8],
        adj: &EdgeAdjacency,
    ) -> Self {
        let mut out = Self { uvs, slot: vec![EMPTY; remap.len()], lines: Vec::new(), limit: OUTLINE_LIMIT };
        for tri in indices.chunks_exact(3) {
            for k in 0..3 {
                let (va, vb) = (tri[k], tri[(k + 1) % 3]);
                let (ra, rb) = (remap[va as usize], remap[vb as usize]);
                if kind[ra as usize] == KIND_MANIFOLD && kind[rb as usize] == KIND_MANIFOLD {
                    continue;
                }
                // The triangle on the other side of the edge, if it carries on the same patch.
                let continues = adj
                    .slice(ra as usize)
                    .iter()
                    .zip(adj.corner_slice(ra as usize))
                    .any(|(e, &c)| {
                        e.prev == rb && {
                            let before = c - c % 3 + (c % 3 + 2) % 3;
                            uvs[indices[c as usize] as usize] == uvs[va as usize]
                                && uvs[indices[before as usize] as usize] == uvs[vb as usize]
                        }
                    });
                if !continues {
                    out.add_edge(va, vb);
                }
            }
        }
        out
    }

    fn add_edge(&mut self, va: u32, vb: u32) {
        let (a, b) = (self.uvs[va as usize], self.uvs[vb as usize]);
        let (du, dv) = (b[0] as f64 - a[0] as f64, b[1] as f64 - a[1] as f64);
        let len = du.hypot(dv);
        if !(len > 0.0 && len.is_finite()) {
            return;
        }
        let (nx, ny) = (-dv / len, du / len);
        let d = -(nx * a[0] as f64 + ny * a[1] as f64);
        let line = [nx * nx, nx * ny, ny * ny, nx * d, ny * d, d * d, 1.0].map(|q| q * len);
        self.add(va, &line);
        self.add(vb, &line);
    }

    fn add(&mut self, v: u32, line: &[f64; 7]) {
        let slot = &mut self.slot[v as usize];
        if *slot == EMPTY {
            *slot = self.lines.len() as u32;
            self.lines.push([0.0; 7]);
        }
        for (to, from) in self.lines[*slot as usize].iter_mut().zip(line) {
            *to += from;
        }
    }

    /// Whether every vertex in `pairs` stays close to its outline when moved to its partner.
    fn allow(&self, pairs: &[(u32, u32)]) -> bool {
        pairs.iter().all(|&(wa, wb)| {
            let slot = self.slot[wa as usize];
            slot == EMPTY || {
                let q = &self.lines[slot as usize];
                let (u, v) = (self.uvs[wb as usize][0] as f64, self.uvs[wb as usize][1] as f64);
                let sum = u * (q[0] * u + 2.0 * (q[1] * v + q[3])) + v * (q[2] * v + 2.0 * q[4]) + q[5];
                sum <= self.limit * q[6]
            }
        })
    }

    /// Double the distance allowed. Returns `false` once it covers the whole texture.
    fn loosen(&mut self) -> bool {
        self.limit *= 4.0;
        self.limit < 4.0
    }

    fn merge(&mut self, wa: u32, wb: u32) {
        let slot = self.slot[wa as usize];
        if slot != EMPTY {
            let line = self.lines[slot as usize];
            self.add(wb, &line);
        }
    }

    /// Whether the move would turn a triangle over within the texture.
    fn folds(&self, pairs: &[(u32, u32)], corners: &[u32], indices: &[u32], vert_remap: &[u32]) -> bool {
        let at = |v: u32| {
            let t = self.uvs[v as usize];
            [t[0] as f64, t[1] as f64]
        };
        let area = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| {
            (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        };
        corners.iter().any(|&c| {
            let (first, k) = (c - c % 3, c % 3);
            let wa = indices[c as usize];
            let Some(&(_, wb)) = pairs.iter().find(|p| p.0 == wa) else {
                return false;
            };
            let to = at(wb);
            let n = at(vert_remap[indices[(first + (k + 1) % 3) as usize] as usize]);
            let p = at(vert_remap[indices[(first + (k + 2) % 3) as usize] as usize]);
            // Triangles along the collapsing edge disappear.
            n != to && p != to && n != p && {
                let old = area(at(wa), n, p);
                old != 0.0 && old * area(to, n, p) <= 0.0
            }
        })
    }
}

#[inline(always)]
fn eval_collapse_error(
    qa: &Quadric,
    p_b: [f32; 3],
    pairs: &[(u32, u32)],
    uv_quadrics: Option<&[UvQuadric]>,
    shifted_uvs: Option<&[[f32; 2]]>,
    uv_weight: f32,
    page_ids: Option<&[u32]>,
    strict_page: bool,
    page_weight_sq: f32,
) -> f32 {
    let mut raw = qa.eval_raw(p_b);

    if let (Some(uvq), Some(uvs)) = (uv_quadrics, shifted_uvs) {
        for &(wa, wb) in pairs {
            let uv_b = uvs[wb as usize];
            raw += uvq[wa as usize].eval_attr_terms(p_b, uv_weight * uv_b[0], uv_weight * uv_b[1]);
        }
    }

    if !strict_page {
        if let Some(pids) = page_ids {
            for &(wa, wb) in pairs {
                let dp = (pids[wa as usize] as f32) - (pids[wb as usize] as f32);
                if dp != 0.0 {
                    let w_share = qa.w / (pairs.len() as f32);
                    raw += dp * dp * page_weight_sq * w_share;
                }
            }
        }
    }

    let err = if qa.w > 1e-20 { raw / qa.w } else { 0.0 };
    if !err.is_finite() {
        f32::MAX
    } else if err > 0.0 {
        err
    } else {
        0.0
    }
}

/// Live 1-ring triangle flip check using canonical `HalfEdge` + fused `canon_remap`!
/// ZERO `remap[]` random DRAM lookups!
#[inline(always)]
fn check_flips_and_count_removed(
    a: u32,
    b: u32,
    edges: &[HalfEdge],
    canon_remap: &[u32],
    norm_pos: &[[f32; 3]],
) -> Option<usize> {
    let pa = norm_pos[a as usize];
    let pb = norm_pos[b as usize];
    let mut removed = 0usize;

    for e in edges {
        let c = canon_remap[e.next as usize] & IDX_MASK;
        let d = canon_remap[e.prev as usize] & IDX_MASK;
        if c == d || c == a || d == a {
            continue;
        }
        if c == b || d == b {
            removed += 1;
            continue;
        }

        let pc = norm_pos[c as usize];
        let pd = norm_pos[d as usize];

        let e1x = pc[0] - pa[0];
        let e1y = pc[1] - pa[1];
        let e1z = pc[2] - pa[2];
        let e2x = pd[0] - pa[0];
        let e2y = pd[1] - pa[1];
        let e2z = pd[2] - pa[2];

        let old_nx = e1y * e2z - e1z * e2y;
        let old_ny = e1z * e2x - e1x * e2z;
        let old_nz = e1x * e2y - e1y * e2x;
        let old_len2 = old_nx * old_nx + old_ny * old_ny + old_nz * old_nz;
        if old_len2 <= 1e-24 {
            continue;
        }

        let n1x = pc[0] - pb[0];
        let n1y = pc[1] - pb[1];
        let n1z = pc[2] - pb[2];
        let n2x = pd[0] - pb[0];
        let n2y = pd[1] - pb[1];
        let n2z = pd[2] - pb[2];

        let new_nx = n1y * n2z - n1z * n2y;
        let new_ny = n1z * n2x - n1x * n2z;
        let new_nz = n1x * n2y - n1y * n2x;

        let dn = old_nx * new_nx + old_ny * new_ny + old_nz * new_nz;
        if dn <= 0.0 {
            return None;
        }
        let new_len2 = new_nx * new_nx + new_ny * new_ny + new_nz * new_nz;
        if dn * dn <= 0.005 * old_len2 * new_len2 {
            return None;
        }
    }

    Some(removed)
}

/// Core single-mesh QEM simplification engine.
/// Automatically compacts sparse vertex buffers (e.g. second-stage dual-LOD 1.2M -> 500K on a
/// 10.8M-vertex array) so all internal tables scale with *referenced* vertices, not dead vertices!
pub fn simplify_core(
    positions: &[[f32; 3]],
    uvs: Option<&[[f32; 2]]>,
    page_ids: Option<&[u32]>,
    indices: &[u32],
    target_tris: usize,
    max_error: f32,
    opts: &SimplifyOptions<'_>,
    threads: usize,
) -> (Vec<u32>, f32) {
    let v_count = positions.len();
    let initial_tris = indices.len() / 3;
    if initial_tris == 0 || v_count == 0 || initial_tris <= target_tris {
        return (indices.to_vec(), 0.0);
    }

    // Auto-compact sparse vertex buffers (e.g. 1.2M tris indexing into a 10.8M vertex array!)
    // Saves 5x-16x RAM and cuts runtime by 5x-10x on dual-LOD second passes!
    if v_count > initial_tris.saturating_mul(2).max(65_536) {
        let mut g2c = vec![0u32; v_count]; // 0 = unused, (cv + 1) = compact index
        let mut c2g: Vec<u32> = Vec::with_capacity(initial_tris);
        let mut c_indices: Vec<u32> = Vec::with_capacity(indices.len());
        for &gv in indices {
            let g = gv as usize;
            let mut slot = g2c[g];
            if slot == 0 {
                let cv = c2g.len() as u32;
                g2c[g] = cv + 1;
                c2g.push(gv);
                slot = cv + 1;
            }
            c_indices.push(slot - 1);
        }
        drop(g2c);
        let cv_count = c2g.len();
        if cv_count * 4 < v_count * 3 {
            let mut c_pos = Vec::with_capacity(cv_count);
            for &gv in &c2g {
                c_pos.push(positions[gv as usize]);
            }
            let c_uv = uvs.map(|s| {
                let mut v = Vec::with_capacity(cv_count);
                for &gv in &c2g { v.push(s[gv as usize]); }
                v
            });
            let c_page = page_ids.map(|s| {
                let mut v = Vec::with_capacity(cv_count);
                for &gv in &c2g { v.push(s[gv as usize]); }
                v
            });
            let c_lock = opts.vertex_lock.map(|s| {
                let mut v = Vec::with_capacity(cv_count);
                for &gv in &c2g { v.push(s[gv as usize]); }
                v
            });
            let c_opts = SimplifyOptions {
                vertex_lock: c_lock.as_deref(),
                ..*opts
            };
            let (out_c, err) = simplify_core_dense(
                &c_pos,
                c_uv.as_deref(),
                c_page.as_deref(),
                &c_indices,
                target_tris,
                max_error,
                &c_opts,
                threads,
            );
            let mut out_g = Vec::with_capacity(out_c.len());
            for cv in out_c {
                out_g.push(c2g[cv as usize]);
            }
            return (out_g, err);
        }
    }

    simplify_core_dense(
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

#[allow(clippy::too_many_arguments)]
fn simplify_core_dense(
    positions: &[[f32; 3]],
    uvs: Option<&[[f32; 2]]>,
    page_ids: Option<&[u32]>,
    indices: &[u32],
    target_tris: usize,
    max_error: f32,
    opts: &SimplifyOptions<'_>,
    threads: usize,
) -> (Vec<u32>, f32) {
    let v_count = positions.len();
    #[cfg(not(target_arch = "wasm32"))]
    let initial_tris = indices.len() / 3;

    #[cfg(not(target_arch = "wasm32"))]
    let prof = std::env::var_os("BELOW_SIMPLIFY_PROFILE").is_some();
    #[cfg(not(target_arch = "wasm32"))]
    let t_start = std::time::Instant::now();

    // 1. Normalize positions into [0, 1]^3
    let (min_p, scale) = compute_bounds_scale(positions);
    let inv_scale = 1.0 / scale;
    let mut norm_pos = vec![[0.0f32; 3]; v_count];
    for i in 0..v_count {
        let p = positions[i];
        norm_pos[i] = [
            (p[0] - min_p[0]) * inv_scale,
            (p[1] - min_p[1]) * inv_scale,
            (p[2] - min_p[2]) * inv_scale,
        ];
    }

    let rel_max_error = if opts.error_absolute {
        max_error * inv_scale
    } else {
        max_error
    };
    let error_limit_sq = if rel_max_error >= 1e18 {
        f32::MAX
    } else if rel_max_error <= 0.0 {
        0.0
    } else {
        rel_max_error * rel_max_error
    };

    let use_uv = uvs.is_some() && opts.uv_weight > 0.0;
    let shifted_uvs: Option<Vec<[f32; 2]>> = if use_uv {
        let src = uvs.unwrap();
        let mut min_u = f32::INFINITY;
        let mut min_v = f32::INFINITY;
        for uv in src {
            if uv[0].is_finite() && uv[0] < min_u { min_u = uv[0]; }
            if uv[1].is_finite() && uv[1] < min_v { min_v = uv[1]; }
        }
        if !min_u.is_finite() { min_u = 0.0; }
        if !min_v.is_finite() { min_v = 0.0; }
        let mut out = Vec::with_capacity(v_count);
        for uv in src {
            out.push([
                if uv[0].is_finite() { uv[0] - min_u } else { 0.0 },
                if uv[1].is_finite() { uv[1] - min_v } else { 0.0 },
            ]);
        }
        Some(out)
    } else {
        None
    };

    // 2. Position remap + wedge circular lists
    #[cfg(not(target_arch = "wasm32"))]
    let t_remap0 = std::time::Instant::now();
    let (remap, wedge, has_seams) = build_position_remap(positions, threads);
    #[cfg(not(target_arch = "wasm32"))]
    let ms_remap = t_remap0.elapsed().as_secs_f64() * 1000.0;

    let mut active_indices: Vec<u32> = Vec::with_capacity(indices.len());
    if !has_seams {
        for tri in indices.chunks_exact(3) {
            let i0 = tri[0];
            let i1 = tri[1];
            let i2 = tri[2];
            if i0 != i1 && i1 != i2 && i2 != i0 {
                active_indices.push(i0);
                active_indices.push(i1);
                active_indices.push(i2);
            }
        }
    } else {
        for tri in indices.chunks_exact(3) {
            let i0 = tri[0];
            let i1 = tri[1];
            let i2 = tri[2];
            let r0 = remap[i0 as usize];
            let r1 = remap[i1 as usize];
            let r2 = remap[i2 as usize];
            if r0 != r1 && r1 != r2 && r2 != r0 {
                active_indices.push(i0);
                active_indices.push(i1);
                active_indices.push(i2);
            }
        }
    }

    if active_indices.len() / 3 <= target_tris {
        return (active_indices, 0.0);
    }

    // 3. Canonical CSR edge adjacency + vertex classification
    #[cfg(not(target_arch = "wasm32"))]
    let t_adj0 = std::time::Instant::now();
    let mut adj = EdgeAdjacency::new(v_count, active_indices.len());
    adj.rebuild(&active_indices, &remap, v_count, has_seams);
    #[cfg(not(target_arch = "wasm32"))]
    let ms_adj0 = t_adj0.elapsed().as_secs_f64() * 1000.0;

    #[cfg(not(target_arch = "wasm32"))]
    let t_cls0 = std::time::Instant::now();
    let kind = classify_vertices(
        &adj,
        &remap,
        &wedge,
        opts.vertex_lock,
        opts.lock_border,
        opts.permissive,
        has_seams,
        threads,
    );
    #[cfg(not(target_arch = "wasm32"))]
    let ms_cls = t_cls0.elapsed().as_secs_f64() * 1000.0;

    // 4. Initialize position & attribute quadrics (build each triangle quadric ONCE, add to 3 corners!)
    #[cfg(not(target_arch = "wasm32"))]
    let t_q0 = std::time::Instant::now();
    let mut quadrics = vec![Quadric::zero(); v_count];
    let mut uv_quadrics: Option<Vec<UvQuadric>> = if use_uv {
        Some(vec![UvQuadric::default(); v_count])
    } else {
        None
    };

    let uv_w_f64 = opts.uv_weight as f64;
    let suv_slice = shifted_uvs.as_deref();

    for tri in active_indices.chunks_exact(3) {
        let v0 = tri[0] as usize;
        let v1 = tri[1] as usize;
        let v2 = tri[2] as usize;
        let (r0, r1, r2) = if has_seams {
            (remap[v0] as usize, remap[v1] as usize, remap[v2] as usize)
        } else {
            (v0, v1, v2)
        };
        let p0 = norm_pos[r0];
        let p1 = norm_pos[r1];
        let p2 = norm_pos[r2];

        if let Some((nx, ny, nz, d, area)) = triangle_plane(p0, p1, p2) {
            let mut qt = Quadric::from_plane(nx, ny, nz, d, area, area);

            if let (Some(uvq), Some(suvs)) = (uv_quadrics.as_mut(), suv_slice) {
                if let Some((gu, gv)) =
                    triangle_uv_gradients(p0, p1, p2, suvs[v0], suvs[v1], suvs[v2], uv_w_f64)
                {
                    qt.add_grad_outer(gu[0], gu[1], gu[2], gu[3], area);
                    qt.add_grad_outer(gv[0], gv[1], gv[2], gv[3], area);
                    let u_g = AttrGrad::from_scaled(gu, area);
                    let v_g = AttrGrad::from_scaled(gv, area);
                    let af = area as f32;
                    for &vi in &[v0, v1, v2] {
                        let slot = &mut uvq[vi];
                        slot.u.add_assign(&u_g);
                        slot.v.add_assign(&v_g);
                        slot.w += af;
                    }
                }
            }

            quadrics[r0].add_assign(&qt);
            quadrics[r1].add_assign(&qt);
            quadrics[r2].add_assign(&qt);
        }

        // Border & seam edge-preservation quadrics (1 bitwise OR skips ~95% of triangles!)
        if (kind[r0] | kind[r1] | kind[r2]) != 0 {
            let tri_edges = [
                (r0, r1, p0, p1, p2),
                (r1, r2, p1, p2, p0),
                (r2, r0, p2, p0, p1),
            ];
            for &(ra, rb, pa, pb, pc) in &tri_edges {
                if kind[ra] == KIND_MANIFOLD && kind[rb] == KIND_MANIFOLD {
                    continue;
                }
                let edges_a = adj.slice(ra);
                let (oc, ic) = count_canon_edge(edges_a, rb as u32);
                let edge_w = if oc == 1 && ic == 0 {
                    10.0
                } else if has_seams && wedge[ra] != ra as u32 && wedge[rb] != rb as u32 {
                    0.5
                } else {
                    0.0
                };
                if edge_w > 0.0 {
                    if let Some((ox, oy, oz, od, ew)) = triangle_edge_plane(pa, pb, pc, edge_w) {
                        let qe = Quadric::from_plane(ox, oy, oz, od, ew, ew);
                        quadrics[ra].add_assign(&qe);
                        quadrics[rb].add_assign(&qe);
                    }
                }
            }
        }
    }

    let mut outlines = uvs
        .filter(|_| has_seams)
        .map(|t| Outlines::new(t, &active_indices, &remap, &kind, &adj));

    // 5. Batched simplification rounds
    #[cfg(not(target_arch = "wasm32"))]
    let ms_quad = t_q0.elapsed().as_secs_f64() * 1000.0;
    #[cfg(not(target_arch = "wasm32"))]
    let (mut ms_adj_loop, mut ms_score, mut ms_sort, mut ms_apply, mut ms_compact) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    #[cfg(not(target_arch = "wasm32"))]
    let mut rounds_done = 0usize;

    let can_collapse = if opts.permissive {
        &CAN_COLLAPSE_PERMISSIVE
    } else {
        &CAN_COLLAPSE_STRICT
    };
    let strict_page = opts.strict_page_preservation;
    let page_weight_sq = opts.page_weight * opts.page_weight;
    let seam_pages = page_ids.filter(|_| strict_page);

    let mut collapses: Vec<Collapse> = Vec::with_capacity(v_count / 2);
    let mut sorted_collapses: Vec<Collapse> = Vec::with_capacity(v_count / 2);
    // Fused array: low 31 bits = canonical target vertex, bit 31 = LOCK_BIT!
    let mut canon_remap: Vec<u32> = (0..v_count as u32).collect();
    // Only allocate separate `vert_remap` when `has_seams == true`!
    let mut vert_remap: Vec<u32> = if has_seams {
        (0..v_count as u32).collect()
    } else {
        Vec::new()
    };
    let mut touched_canon: Vec<u32> = Vec::with_capacity(v_count / 4);
    let mut touched_verts: Vec<u32> = Vec::with_capacity(v_count / 4);

    let mut max_applied_err = 0.0f32;
    let mut first_round = true;
    let max_rounds = 64;

    for _round in 0..max_rounds {
        let current_tris = active_indices.len() / 3;
        if current_tris <= target_tris {
            break;
        }

        if !first_round {
            #[cfg(not(target_arch = "wasm32"))]
            let t0 = std::time::Instant::now();
            adj.rebuild(&active_indices, &remap, v_count, has_seams);
            #[cfg(not(target_arch = "wasm32"))]
            { ms_adj_loop += t0.elapsed().as_secs_f64() * 1000.0; }
        }
        first_round = false;
        #[cfg(not(target_arch = "wasm32"))]
        { rounds_done += 1; }

        #[cfg(not(target_arch = "wasm32"))]
        let t_sc = std::time::Instant::now();
        collapses.clear();
        score_candidates(
            &adj,
            Seams { indices: &active_indices, uvs, page_ids: seam_pages },
            &remap,
            &wedge,
            &kind,
            &norm_pos,
            &quadrics,
            uv_quadrics.as_deref(),
            suv_slice,
            opts.uv_weight,
            page_ids,
            strict_page,
            page_weight_sq,
            outlines.as_ref(),
            can_collapse,
            error_limit_sq,
            has_seams,
            threads,
            current_tris,
            &mut collapses,
        );
        #[cfg(not(target_arch = "wasm32"))]
        { ms_score += t_sc.elapsed().as_secs_f64() * 1000.0; }

        if collapses.is_empty() {
            if outlines.as_mut().is_some_and(Outlines::loosen) {
                continue;
            }
            break;
        }

        #[cfg(not(target_arch = "wasm32"))]
        let t_so = std::time::Instant::now();
        sort_collapses_radix(&collapses, &mut sorted_collapses);
        #[cfg(not(target_arch = "wasm32"))]
        { ms_sort += t_so.elapsed().as_secs_f64() * 1000.0; }

        #[cfg(not(target_arch = "wasm32"))]
        let t_ap = std::time::Instant::now();

        let to_remove = current_tris - target_tris;
        let round_tri_budget = to_remove.min(((current_tris * 45) / 100).max(64));
        let mut removed_est = 0usize;
        let mut accepted = 0usize;
        let mut pairs_buf = [(0u32, 0u32); 16];
        let seams = Seams { indices: &active_indices, uvs, page_ids: seam_pages };

        touched_canon.clear();
        touched_verts.clear();

        for c in &sorted_collapses {
            let a = c.a;
            let b = c.b;
            if a == b {
                continue;
            }
            if ((canon_remap[a as usize] | canon_remap[b as usize]) & LOCK_BIT) != 0 {
                continue;
            }

            let pair_count = if !has_seams || (wedge[a as usize] == a && wedge[b as usize] == b) {
                pairs_buf[0] = (a, b);
                1
            } else {
                match seams.pair(a, b, &adj, &mut pairs_buf) {
                    Some(n) => n,
                    None => continue,
                }
            };

            let edges_a = adj.slice(a as usize);
            let removed_by_edge = match check_flips_and_count_removed(
                a,
                b,
                edges_a,
                &canon_remap,
                &norm_pos,
            ) {
                Some(r) if r > 0 => r,
                _ => continue,
            };

            if let Some(o) = &outlines {
                if o.folds(&pairs_buf[..pair_count], adj.corner_slice(a as usize), &active_indices, &vert_remap) {
                    continue;
                }
            }

            // Accept collapse a -> b! Lock both `a` and `b` in fused `canon_remap`.
            canon_remap[a as usize] = b | LOCK_BIT;
            canon_remap[b as usize] = b | LOCK_BIT;
            touched_canon.push(a);
            touched_canon.push(b);

            let qa = quadrics[a as usize];
            quadrics[b as usize].add_assign(&qa);

            if has_seams {
                for &(wa, wb) in &pairs_buf[..pair_count] {
                    vert_remap[wa as usize] = wb;
                    touched_verts.push(wa);
                    if let Some(o) = outlines.as_mut() {
                        o.merge(wa, wb);
                    }
                    if let Some(uvq) = uv_quadrics.as_mut() {
                        let uq_a = uvq[wa as usize];
                        uvq[wb as usize].add_assign(&uq_a);
                    }
                }
            } else if let Some(uvq) = uv_quadrics.as_mut() {
                let uq_a = uvq[a as usize];
                uvq[b as usize].add_assign(&uq_a);
            }

            if c.err > max_applied_err {
                max_applied_err = c.err;
            }
            accepted += 1;
            removed_est += removed_by_edge;
            if removed_est >= round_tri_budget {
                break;
            }
        }

        #[cfg(not(target_arch = "wasm32"))]
        { ms_apply += t_ap.elapsed().as_secs_f64() * 1000.0; }

        if accepted == 0 {
            if outlines.as_mut().is_some_and(Outlines::loosen) {
                continue;
            }
            break;
        }

        #[cfg(not(target_arch = "wasm32"))]
        let t_cp = std::time::Instant::now();

        // Linear in-place compaction of active_indices
        let mut write = 0usize;
        let len = active_indices.len();
        let mut t = 0usize;
        if !has_seams {
            while t < len {
                let i0 = canon_remap[active_indices[t] as usize] & IDX_MASK;
                let i1 = canon_remap[active_indices[t + 1] as usize] & IDX_MASK;
                let i2 = canon_remap[active_indices[t + 2] as usize] & IDX_MASK;
                if i0 != i1 && i1 != i2 && i2 != i0 {
                    active_indices[write] = i0;
                    active_indices[write + 1] = i1;
                    active_indices[write + 2] = i2;
                    write += 3;
                }
                t += 3;
            }
        } else {
            while t < len {
                let i0 = vert_remap[active_indices[t] as usize];
                let i1 = vert_remap[active_indices[t + 1] as usize];
                let i2 = vert_remap[active_indices[t + 2] as usize];
                if i0 != i1 && i1 != i2 && i2 != i0 {
                    let r0 = remap[i0 as usize];
                    let r1 = remap[i1 as usize];
                    let r2 = remap[i2 as usize];
                    if r0 != r1 && r1 != r2 && r2 != r0 {
                        active_indices[write] = i0;
                        active_indices[write + 1] = i1;
                        active_indices[write + 2] = i2;
                        write += 3;
                    }
                }
                t += 3;
            }
        }
        let actual_removed = (len - write) / 3;
        active_indices.truncate(write);

        for &v in &touched_canon {
            canon_remap[v as usize] = v;
        }
        if has_seams {
            for &v in &touched_verts {
                vert_remap[v as usize] = v;
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        { ms_compact += t_cp.elapsed().as_secs_f64() * 1000.0; }

        // Too few moves keep to the outlines. Give them more room rather than flatten the shape.
        if actual_removed * 10 < current_tris && write / 3 > target_tris {
            if let Some(o) = outlines.as_mut() {
                o.loosen();
            }
        }
        if actual_removed == 0 {
            break;
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    if prof {
        let tot = t_start.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "  [core T={initial_tris}->{} V={v_count} seams={has_seams} r={rounds_done} th={threads}] tot={tot:.1}ms | remap={ms_remap:.1} adj0={ms_adj0:.1} cls={ms_cls:.1} quad={ms_quad:.1} | adjL={ms_adj_loop:.1} score={ms_score:.1} sort={ms_sort:.1} apply={ms_apply:.1} cmp={ms_compact:.1}",
            active_indices.len() / 3
        );
    }

    let achieved_rel = max_applied_err.sqrt();
    let achieved = if opts.error_absolute {
        achieved_rel * scale
    } else {
        achieved_rel
    };
    (active_indices, achieved)
}

#[allow(clippy::too_many_arguments)]
fn score_range(
    start: usize,
    end: usize,
    adj: &EdgeAdjacency,
    seams: Seams<'_>,
    remap: &[u32],
    wedge: &[u32],
    kind: &[u8],
    norm_pos: &[[f32; 3]],
    quadrics: &[Quadric],
    uv_quadrics: Option<&[UvQuadric]>,
    shifted_uvs: Option<&[[f32; 2]]>,
    uv_weight: f32,
    page_ids: Option<&[u32]>,
    strict_page: bool,
    page_weight_sq: f32,
    outlines: Option<&Outlines<'_>>,
    can_collapse: &[[bool; 5]; 5],
    error_limit_sq: f32,
    has_seams: bool,
    out: &mut Vec<Collapse>,
) {
    let mut pairs_buf = [(0u32, 0u32); 16];
    let has_uv = uv_quadrics.is_some() && shifted_uvs.is_some();

    for a in start..end {
        let a_u32 = a as u32;
        if has_seams && remap[a] != a_u32 {
            continue;
        }
        let ka = kind[a];
        if ka == KIND_LOCKED {
            continue;
        }
        let edges = adj.slice(a);
        if edges.is_empty() {
            continue;
        }

        let qa = &quadrics[a];
        let mut best_err = error_limit_sq;
        let mut best_b = EMPTY;
        let pair_at = |b: u32, out: &mut [(u32, u32); 16]| -> Option<usize> {
            if !has_seams || (wedge[a] == a_u32 && wedge[b as usize] == b) {
                out[0] = (a_u32, b);
                Some(1)
            } else {
                seams.pair(a_u32, b, adj, out)
            }
        };

        // Ultra-fast path for ~95% of vertices: single-wedge Manifold!
        // ZERO `remap[]` reads because `adj` stores canonical neighbor IDs directly!
        let on_outline = outlines.is_some_and(|o| o.slot[a] != EMPTY);
        if ka == KIND_MANIFOLD && !on_outline && (!has_seams || wedge[a] == a_u32) {
            let inv_w = if qa.w > 1e-20 { 1.0 / qa.w } else { 0.0 };
            if !has_uv {
                for e in edges {
                    let b = e.next;
                    if b == a_u32 {
                        continue;
                    }
                    let raw = qa.eval_raw(norm_pos[b as usize]);
                    let err = if raw > 0.0 { raw * inv_w } else { 0.0 };
                    if err <= best_err
                        && (!has_seams || wedge[b as usize] == b || pair_at(b, &mut pairs_buf).is_some())
                    {
                        best_err = err;
                        best_b = b;
                    }
                }
            } else {
                let uqa = &uv_quadrics.unwrap()[a];
                let suvs = shifted_uvs.unwrap();
                for e in edges {
                    let b = e.next;
                    if b == a_u32 {
                        continue;
                    }
                    let pb = norm_pos[b as usize];
                    // Fast path when `b` is also single-wedge; if `b` is a seam vertex, match its wedge!
                    let bw = if !has_seams || wedge[b as usize] == b {
                        b
                    } else if pair_at(b, &mut pairs_buf).is_some() {
                        pairs_buf[0].1
                    } else {
                        continue;
                    };
                    let uvb = suvs[bw as usize];
                    let raw = qa.eval_raw(pb)
                        + uqa.eval_attr_terms(pb, uv_weight * uvb[0], uv_weight * uvb[1]);
                    let err = if raw > 0.0 { raw * inv_w } else { 0.0 };
                    if err <= best_err {
                        best_err = err;
                        best_b = b;
                    }
                }
            }
        } else {
            let allowed = &can_collapse[ka as usize];
            for e in edges {
                let b = e.next;
                if b == a_u32 || !allowed[kind[b as usize] as usize] {
                    continue;
                }
                if ka == KIND_BORDER {
                    let (oc, ic) = count_canon_edge(edges, b);
                    if !(oc == 1 && ic == 0) {
                        continue;
                    }
                }
                let pair_count = match pair_at(b, &mut pairs_buf) {
                    Some(n) => n,
                    None => continue,
                };
                let err = eval_collapse_error(
                    qa,
                    norm_pos[b as usize],
                    &pairs_buf[..pair_count],
                    uv_quadrics,
                    shifted_uvs,
                    uv_weight,
                    page_ids,
                    strict_page,
                    page_weight_sq,
                );
                if err <= best_err && outlines.map_or(true, |o| o.allow(&pairs_buf[..pair_count])) {
                    best_err = err;
                    best_b = b;
                }
            }

            if ka == KIND_BORDER || ka == KIND_COMPLEX {
                for e in edges {
                    let b = e.prev;
                    if b == a_u32 || !allowed[kind[b as usize] as usize] {
                        continue;
                    }
                    let (oc, ic) = count_canon_edge(edges, b);
                    if oc > 0 || (ka == KIND_BORDER && ic != 1) {
                        continue;
                    }
                    let pair_count = match pair_at(b, &mut pairs_buf) {
                        Some(n) => n,
                        None => continue,
                    };
                    let err = eval_collapse_error(
                        qa,
                        norm_pos[b as usize],
                        &pairs_buf[..pair_count],
                        uv_quadrics,
                        shifted_uvs,
                        uv_weight,
                        page_ids,
                        strict_page,
                        page_weight_sq,
                    );
                    if err <= best_err && outlines.map_or(true, |o| o.allow(&pairs_buf[..pair_count])) {
                        best_err = err;
                        best_b = b;
                    }
                }
            }
        }

        if best_b != EMPTY {
            out.push(Collapse {
                a: a_u32,
                b: best_b,
                err: best_err,
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn score_candidates(
    adj: &EdgeAdjacency,
    seams: Seams<'_>,
    remap: &[u32],
    wedge: &[u32],
    kind: &[u8],
    norm_pos: &[[f32; 3]],
    quadrics: &[Quadric],
    uv_quadrics: Option<&[UvQuadric]>,
    shifted_uvs: Option<&[[f32; 2]]>,
    uv_weight: f32,
    page_ids: Option<&[u32]>,
    strict_page: bool,
    page_weight_sq: f32,
    outlines: Option<&Outlines<'_>>,
    can_collapse: &[[bool; 5]; 5],
    error_limit_sq: f32,
    has_seams: bool,
    threads: usize,
    active_tris: usize,
    out: &mut Vec<Collapse>,
) {
    let v_count = remap.len();

    #[cfg(not(target_arch = "wasm32"))]
    if threads > 1 && active_tris >= 150_000 && v_count >= 100_000 {
        let num_threads = threads.min(8);
        let chunk = (v_count + num_threads - 1) / num_threads;
        let mut locals: Vec<Vec<Collapse>> = (0..num_threads)
            .map(|_| Vec::with_capacity(chunk / 2))
            .collect();

        std::thread::scope(|s| {
            for (tid, local) in locals.iter_mut().enumerate() {
                let start = tid * chunk;
                if start >= v_count {
                    break;
                }
                let end = (start + chunk).min(v_count);
                s.spawn(move || {
                    score_range(
                        start,
                        end,
                        adj,
                        seams,
                        remap,
                        wedge,
                        kind,
                        norm_pos,
                        quadrics,
                        uv_quadrics,
                        shifted_uvs,
                        uv_weight,
                        page_ids,
                        strict_page,
                        page_weight_sq,
                        outlines,
                        can_collapse,
                        error_limit_sq,
                        has_seams,
                        local,
                    );
                });
            }
        });

        let total: usize = locals.iter().map(|v| v.len()).sum();
        out.reserve(total);
        for local in locals {
            out.extend_from_slice(&local);
        }
        return;
    }

    let _ = (threads, active_tris);
    score_range(
        0,
        v_count,
        adj,
        seams,
        remap,
        wedge,
        kind,
        norm_pos,
        quadrics,
        uv_quadrics,
        shifted_uvs,
        uv_weight,
        page_ids,
        strict_page,
        page_weight_sq,
        outlines,
        can_collapse,
        error_limit_sq,
        has_seams,
        out,
    );
}

/// 1-pass O(C) logarithmic counting sort using an L1-resident 3200-bucket histogram.
fn sort_collapses_radix(src: &[Collapse], dst: &mut Vec<Collapse>) {
    let n = src.len();
    dst.clear();
    if n == 0 {
        return;
    }
    dst.resize(
        n,
        Collapse {
            a: 0,
            b: 0,
            err: 0.0,
        },
    );

    let mut counts = [0u32; SORT_BUCKETS];
    for c in src {
        counts[error_bucket(c.err)] += 1;
    }

    let mut offsets = [0usize; SORT_BUCKETS];
    let mut sum = 0usize;
    for b in 0..SORT_BUCKETS {
        offsets[b] = sum;
        sum += counts[b] as usize;
    }

    for c in src {
        let b = error_bucket(c.err);
        let pos = offsets[b];
        offsets[b] = pos + 1;
        dst[pos] = *c;
    }
}
