//! High-speed zero-allocation-per-entry geometry operations:
//! - `join_by_material()`
//! - `weld_exact()` (open-addressed flat `Vec<i32>` power-of-2 hash table)
//! - `weld_tolerance(eps)` (O(N) quantized 3D spatial hash grid for Draco tile seams)
//! - `compact_prim()` (O(V+I) unreferenced vertex & degenerate triangle removal)

use std::collections::{HashMap, HashSet};

use crate::types::{MeshPrim, Scene};

/// Join all primitives sharing the same `material_idx` into one contiguous `MeshPrim` per material.
/// Pre-allocates exact capacities with zero reallocations.
pub fn join_by_material(scene: &mut Scene) {
    if scene.primitives.len() <= 1 {
        return;
    }
    let old = std::mem::take(&mut scene.primitives);
    scene.primitives = join_primitives_by_material(old);
}

/// Pure function version of `join_by_material`.
pub fn join_primitives_by_material(prims: Vec<MeshPrim>) -> Vec<MeshPrim> {
    if prims.len() <= 1 {
        return prims;
    }

    // Group indices by material_idx preserving first-seen order
    let mut group_mats: Vec<usize> = Vec::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();

    for (i, p) in prims.iter().enumerate() {
        if let Some(pos) = group_mats.iter().position(|&m| m == p.material_idx) {
            groups[pos].push(i);
        } else {
            group_mats.push(p.material_idx);
            groups.push(vec![i]);
        }
    }

    if groups.len() == prims.len() {
        return prims;
    }

    let mut prim_opts: Vec<Option<MeshPrim>> = prims.into_iter().map(Some).collect();
    let mut out = Vec::with_capacity(groups.len());

    for (mat_idx, member_ids) in group_mats.into_iter().zip(groups.into_iter()) {
        if member_ids.len() == 1 {
            out.push(prim_opts[member_ids[0]].take().unwrap());
            continue;
        }

        let mut total_v = 0usize;
        let mut total_i = 0usize;
        let mut any_norm = false;
        let mut any_uv = false;
        let mut any_col = false;

        for &id in &member_ids {
            let p = prim_opts[id].as_ref().unwrap();
            total_v += p.positions.len();
            total_i += p.indices.len();
            any_norm |= p.normals.is_some();
            any_uv |= p.uvs.is_some();
            any_col |= p.colors.is_some();
        }

        let mut positions = Vec::with_capacity(total_v);
        let mut normals = if any_norm { Some(Vec::with_capacity(total_v)) } else { None };
        let mut uvs = if any_uv { Some(Vec::with_capacity(total_v)) } else { None };
        let mut colors = if any_col { Some(Vec::with_capacity(total_v)) } else { None };
        let mut indices = Vec::with_capacity(total_i);

        for &id in &member_ids {
            let p = prim_opts[id].take().unwrap();
            let base = positions.len() as u32;
            let vc = p.positions.len();
            positions.extend_from_slice(&p.positions);

            if let Some(ref mut dst) = normals {
                if let Some(ref src) = p.normals {
                    dst.extend_from_slice(src);
                } else {
                    dst.resize(dst.len() + vc, [0.0, 1.0, 0.0]);
                }
            }
            if let Some(ref mut dst) = uvs {
                if let Some(ref src) = p.uvs {
                    dst.extend_from_slice(src);
                } else {
                    dst.resize(dst.len() + vc, [0.0, 0.0]);
                }
            }
            if let Some(ref mut dst) = colors {
                if let Some(ref src) = p.colors {
                    dst.extend_from_slice(src);
                } else {
                    dst.resize(dst.len() + vc, [1.0, 1.0, 1.0, 1.0]);
                }
            }
            for &idx in &p.indices {
                indices.push(idx + base);
            }
        }

        out.push(MeshPrim {
            positions,
            normals,
            uvs,
            colors,
            indices,
            material_idx: mat_idx,
        });
    }

    out
}

#[inline]
fn canon_f32_bits(v: f32) -> u32 {
    let b = v.to_bits();
    if b == 0x8000_0000 { 0 } else { b }
}

#[inline]
fn hash_mix(mut h: u64, v: u32) -> u64 {
    h ^= v as u64;
    h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h
}

#[inline]
fn hash_finish(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    h
}

/// Blazing-fast exact vertex welding using an open-addressed flat power-of-2 hash table
/// with 8-bit inline hash tag fingerprint (zero per-entry allocations, zero `-1` memset).
/// Canonicalizes `-0.0` to `+0.0`.
/// Returns the number of duplicate vertices removed.
pub fn weld_exact(prim: &mut MeshPrim) -> usize {
    let n = prim.positions.len();
    if n <= 1 {
        return 0;
    }

    let cap = (n.saturating_mul(2)).next_power_of_two().max(16);
    let mask = cap - 1;
    let mut remap: Vec<u32> = vec![0; n];

    let pos = &prim.positions;
    let norms = prim.normals.as_deref();
    let uvs = prim.uvs.as_deref();
    let cols = prim.colors.as_deref();

    let mut unique_indices: Vec<u32> = Vec::with_capacity(n);

    if n < (1 << 24) {
        // Fast path (< 16.7M verts): pack `(tag8 << 24) | (new_id + 1)` into zero-initialized Vec<u32>.
        // Rejects 99.6% of hash collisions in 1 register compare without touching attribute arrays!
        let mut table: Vec<u32> = vec![0; cap];

        for i in 0..n {
            let p = pos[i];
            let mut h = 0x517C_C1B7_2722_0A95u64;
            h = hash_mix(h, canon_f32_bits(p[0]));
            h = hash_mix(h, canon_f32_bits(p[1]));
            h = hash_mix(h, canon_f32_bits(p[2]));
            if let Some(ns) = norms {
                let nv = ns[i];
                h = hash_mix(h, canon_f32_bits(nv[0]));
                h = hash_mix(h, canon_f32_bits(nv[1]));
                h = hash_mix(h, canon_f32_bits(nv[2]));
            }
            if let Some(us) = uvs {
                let uv = us[i];
                h = hash_mix(h, canon_f32_bits(uv[0]));
                h = hash_mix(h, canon_f32_bits(uv[1]));
            }
            if let Some(cs) = cols {
                let c = cs[i];
                h = hash_mix(h, canon_f32_bits(c[0]));
                h = hash_mix(h, canon_f32_bits(c[1]));
                h = hash_mix(h, canon_f32_bits(c[2]));
                h = hash_mix(h, canon_f32_bits(c[3]));
            }

            let hfin = hash_finish(h);
            let tag = ((hfin >> 56) as u32) << 24;
            let mut slot = (hfin as usize) & mask;
            loop {
                let entry = table[slot];
                if entry == 0 {
                    let new_id = unique_indices.len() as u32;
                    table[slot] = tag | (new_id + 1);
                    unique_indices.push(i as u32);
                    remap[i] = new_id;
                    break;
                }
                if (entry & 0xFF00_0000) == tag {
                    let cand_new = (entry & 0x00FF_FFFF) - 1;
                    let cand = unique_indices[cand_new as usize] as usize;
                    if vertices_exact_eq(pos, norms, uvs, cols, i, cand) {
                        remap[i] = cand_new;
                        break;
                    }
                }
                slot = (slot + 1) & mask;
            }
        }
    } else {
        let mut table: Vec<i32> = vec![-1; cap];

        for i in 0..n {
            let p = pos[i];
            let mut h = 0x517C_C1B7_2722_0A95u64;
            h = hash_mix(h, canon_f32_bits(p[0]));
            h = hash_mix(h, canon_f32_bits(p[1]));
            h = hash_mix(h, canon_f32_bits(p[2]));
            if let Some(ns) = norms {
                let nv = ns[i];
                h = hash_mix(h, canon_f32_bits(nv[0]));
                h = hash_mix(h, canon_f32_bits(nv[1]));
                h = hash_mix(h, canon_f32_bits(nv[2]));
            }
            if let Some(us) = uvs {
                let uv = us[i];
                h = hash_mix(h, canon_f32_bits(uv[0]));
                h = hash_mix(h, canon_f32_bits(uv[1]));
            }
            if let Some(cs) = cols {
                let c = cs[i];
                h = hash_mix(h, canon_f32_bits(c[0]));
                h = hash_mix(h, canon_f32_bits(c[1]));
                h = hash_mix(h, canon_f32_bits(c[2]));
                h = hash_mix(h, canon_f32_bits(c[3]));
            }

            let mut slot = (hash_finish(h) as usize) & mask;
            loop {
                let entry = table[slot];
                if entry == -1 {
                    let new_id = unique_indices.len() as u32;
                    table[slot] = new_id as i32;
                    unique_indices.push(i as u32);
                    remap[i] = new_id;
                    break;
                }
                let cand_new = entry as usize;
                let cand = unique_indices[cand_new] as usize;
                if vertices_exact_eq(pos, norms, uvs, cols, i, cand) {
                    remap[i] = cand_new as u32;
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
    }

    let unique_count = unique_indices.len();
    let removed = n - unique_count;
    if removed == 0 {
        return 0;
    }

    // Compact vertex attributes in-place (since unique_indices[k] >= k always!)
    for (dst, &src_u32) in unique_indices.iter().enumerate() {
        let src = src_u32 as usize;
        prim.positions[dst] = prim.positions[src];
    }
    prim.positions.truncate(unique_count);

    if let Some(ref mut ns) = prim.normals {
        for (dst, &src_u32) in unique_indices.iter().enumerate() {
            ns[dst] = ns[src_u32 as usize];
        }
        ns.truncate(unique_count);
    }
    if let Some(ref mut us) = prim.uvs {
        for (dst, &src_u32) in unique_indices.iter().enumerate() {
            us[dst] = us[src_u32 as usize];
        }
        us.truncate(unique_count);
    }
    if let Some(ref mut cs) = prim.colors {
        for (dst, &src_u32) in unique_indices.iter().enumerate() {
            cs[dst] = cs[src_u32 as usize];
        }
        cs.truncate(unique_count);
    }

    for idx in &mut prim.indices {
        let i = *idx as usize;
        if i < remap.len() {
            *idx = remap[i];
        }
    }

    removed
}

#[inline]
fn vertices_exact_eq(
    pos: &[[f32; 3]],
    norms: Option<&[[f32; 3]]>,
    uvs: Option<&[[f32; 2]]>,
    cols: Option<&[[f32; 4]]>,
    a: usize,
    b: usize,
) -> bool {
    let pa = pos[a];
    let pb = pos[b];
    if canon_f32_bits(pa[0]) != canon_f32_bits(pb[0])
        || canon_f32_bits(pa[1]) != canon_f32_bits(pb[1])
        || canon_f32_bits(pa[2]) != canon_f32_bits(pb[2])
    {
        return false;
    }
    if let Some(us) = uvs {
        let ua = us[a];
        let ub = us[b];
        if canon_f32_bits(ua[0]) != canon_f32_bits(ub[0])
            || canon_f32_bits(ua[1]) != canon_f32_bits(ub[1])
        {
            return false;
        }
    }
    if let Some(ns) = norms {
        let na = ns[a];
        let nb = ns[b];
        if canon_f32_bits(na[0]) != canon_f32_bits(nb[0])
            || canon_f32_bits(na[1]) != canon_f32_bits(nb[1])
            || canon_f32_bits(na[2]) != canon_f32_bits(nb[2])
        {
            return false;
        }
    }
    if let Some(cs) = cols {
        let ca = cs[a];
        let cb = cs[b];
        if canon_f32_bits(ca[0]) != canon_f32_bits(cb[0])
            || canon_f32_bits(ca[1]) != canon_f32_bits(cb[1])
            || canon_f32_bits(ca[2]) != canon_f32_bits(cb[2])
            || canon_f32_bits(ca[3]) != canon_f32_bits(cb[3])
        {
            return false;
        }
    }
    true
}

#[inline]
fn hash_cell(cx: i64, cy: i64, cz: i64, mask: usize) -> usize {
    let h = (cx as u64).wrapping_mul(73856093)
        ^ (cy as u64).wrapping_mul(19349663)
        ^ (cz as u64).wrapping_mul(83492791);
    ((h ^ (h >> 29)) as usize) & mask
}

/// O(N) quantized 3D spatial hash grid welding for Draco/tile seams.
/// Welds vertices within Euclidean distance `eps` whose UVs/normals/colors also agree
/// (preserving UV chart seams and sharp shading creases). Drops any triangles that become degenerate.
/// Returns the number of vertices removed.
pub fn weld_tolerance(prim: &mut MeshPrim, eps: f32) -> usize {
    weld_tolerance_impl(prim, eps, true)
}

/// O(N) quantized 3D spatial hash grid welding matching positions only (ignores UV/normal differences).
/// Returns the number of vertices removed.
pub fn weld_positions_tolerance(prim: &mut MeshPrim, eps: f32) -> usize {
    weld_tolerance_impl(prim, eps, false)
}

fn weld_tolerance_impl(prim: &mut MeshPrim, eps: f32, check_attrs: bool) -> usize {
    let n = prim.positions.len();
    if n <= 1 {
        return 0;
    }
    if eps <= 0.0 {
        return weld_exact(prim);
    }

    let inv_cell = 1.0f64 / (eps as f64).max(1e-9);
    let eps2 = eps * eps;
    let uv_eps2 = 1e-4f32 * 1e-4f32;
    let col_eps2 = 1e-2f32 * 1e-2f32;
    let norm_dot_min = 0.9f32;

    let cap = (n.saturating_mul(2)).next_power_of_two().max(64);
    let mask = cap - 1;

    // Flat intrusive singly-linked hash buckets (ZERO per-bucket heap allocations!)
    let mut head: Vec<i32> = vec![-1; cap];
    let mut next: Vec<i32> = Vec::with_capacity(n);
    let mut unique_indices: Vec<u32> = Vec::with_capacity(n);
    let mut remap: Vec<u32> = vec![0; n];

    let pos = &prim.positions;
    let norms = if check_attrs { prim.normals.as_deref() } else { None };
    let uvs = if check_attrs { prim.uvs.as_deref() } else { None };
    let cols = if check_attrs { prim.colors.as_deref() } else { None };

    // Neighbor offset order: (0,0,0) first for fast hit on exact / same-cell duplicates
    const NEIGHBORS: [(i64, i64, i64); 27] = [
        (0, 0, 0),
        (-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1),
        (-1, -1, 0), (-1, 1, 0), (1, -1, 0), (1, 1, 0),
        (-1, 0, -1), (-1, 0, 1), (1, 0, -1), (1, 0, 1),
        (0, -1, -1), (0, -1, 1), (0, 1, -1), (0, 1, 1),
        (-1, -1, -1), (-1, -1, 1), (-1, 1, -1), (-1, 1, 1),
        (1, -1, -1), (1, -1, 1), (1, 1, -1), (1, 1, 1),
    ];

    for i in 0..n {
        let p = pos[i];
        let cx = (p[0] as f64 * inv_cell).floor() as i64;
        let cy = (p[1] as f64 * inv_cell).floor() as i64;
        let cz = (p[2] as f64 * inv_cell).floor() as i64;

        let mut found: Option<u32> = None;

        'search: for &(dx, dy, dz) in &NEIGHBORS {
            let bucket = hash_cell(cx + dx, cy + dy, cz + dz, mask);
            let mut cur = head[bucket];
            while cur != -1 {
                let u_idx = cur as usize;
                let orig = unique_indices[u_idx] as usize;
                let q = pos[orig];
                let d0 = p[0] - q[0];
                let d1 = p[1] - q[1];
                let d2 = p[2] - q[2];
                if d0 * d0 + d1 * d1 + d2 * d2 <= eps2 {
                    let mut ok = true;
                    if let Some(us) = uvs {
                        let du = us[i][0] - us[orig][0];
                        let dv = us[i][1] - us[orig][1];
                        if du * du + dv * dv > uv_eps2 {
                            ok = false;
                        }
                    }
                    if ok {
                        if let Some(ns) = norms {
                            let na = ns[i];
                            let nb = ns[orig];
                            if na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2] < norm_dot_min {
                                ok = false;
                            }
                        }
                    }
                    if ok {
                        if let Some(cs) = cols {
                            let ca = cs[i];
                            let cb = cs[orig];
                            let dc = (ca[0] - cb[0]).powi(2)
                                + (ca[1] - cb[1]).powi(2)
                                + (ca[2] - cb[2]).powi(2)
                                + (ca[3] - cb[3]).powi(2);
                            if dc > col_eps2 {
                                ok = false;
                            }
                        }
                    }
                    if ok {
                        found = Some(u_idx as u32);
                        break 'search;
                    }
                }
                cur = next[u_idx];
            }
        }

        if let Some(new_id) = found {
            remap[i] = new_id;
        } else {
            let new_id = unique_indices.len() as u32;
            unique_indices.push(i as u32);
            let bucket = hash_cell(cx, cy, cz, mask);
            next.push(head[bucket]);
            head[bucket] = new_id as i32;
            remap[i] = new_id;
        }
    }

    let unique_count = unique_indices.len();
    let removed = n - unique_count;
    if removed == 0 {
        return 0;
    }

    for (dst, &src_u32) in unique_indices.iter().enumerate() {
        prim.positions[dst] = prim.positions[src_u32 as usize];
    }
    prim.positions.truncate(unique_count);

    if let Some(ref mut ns) = prim.normals {
        for (dst, &src_u32) in unique_indices.iter().enumerate() {
            ns[dst] = ns[src_u32 as usize];
        }
        ns.truncate(unique_count);
    }
    if let Some(ref mut us) = prim.uvs {
        for (dst, &src_u32) in unique_indices.iter().enumerate() {
            us[dst] = us[src_u32 as usize];
        }
        us.truncate(unique_count);
    }
    if let Some(ref mut cs) = prim.colors {
        for (dst, &src_u32) in unique_indices.iter().enumerate() {
            cs[dst] = cs[src_u32 as usize];
        }
        cs.truncate(unique_count);
    }

    // Remap indices and drop degenerate triangles created by tolerance collapse
    let mut write_idx = 0usize;
    let tri_count = prim.indices.len() / 3;
    for t in 0..tri_count {
        let a = remap[prim.indices[t * 3] as usize];
        let b = remap[prim.indices[t * 3 + 1] as usize];
        let c = remap[prim.indices[t * 3 + 2] as usize];
        if a != b && b != c && c != a {
            prim.indices[write_idx] = a;
            prim.indices[write_idx + 1] = b;
            prim.indices[write_idx + 2] = c;
            write_idx += 3;
        }
    }
    prim.indices.truncate(write_idx);

    removed
}

/// Remove unreferenced vertices and degenerate triangles in O(V + I) linear time.
/// Returns the number of vertices removed.
pub fn compact_prim(prim: &mut MeshPrim) -> usize {
    let vcount = prim.positions.len();
    if vcount == 0 {
        prim.indices.clear();
        return 0;
    }

    // Filter degenerate and out-of-bounds triangles, assign compact vertex IDs in first-use order
    let mut remap: Vec<u32> = vec![u32::MAX; vcount];
    let mut order: Vec<u32> = Vec::with_capacity(vcount);
    let mut write_idx = 0usize;
    let tri_count = prim.indices.len() / 3;

    for t in 0..tri_count {
        let a = prim.indices[t * 3];
        let b = prim.indices[t * 3 + 1];
        let c = prim.indices[t * 3 + 2];
        if a == b || b == c || c == a {
            continue;
        }
        if (a as usize) >= vcount || (b as usize) >= vcount || (c as usize) >= vcount {
            continue;
        }
        let mut map_v = |v: u32| -> u32 {
            let slot = &mut remap[v as usize];
            if *slot == u32::MAX {
                let id = order.len() as u32;
                *slot = id;
                order.push(v);
                id
            } else {
                *slot
            }
        };
        let na = map_v(a);
        let nb = map_v(b);
        let nc = map_v(c);
        prim.indices[write_idx] = na;
        prim.indices[write_idx + 1] = nb;
        prim.indices[write_idx + 2] = nc;
        write_idx += 3;
    }
    prim.indices.truncate(write_idx);

    let new_vcount = order.len();
    let removed = vcount - new_vcount;

    // Reorder attributes to match compact first-use order (also improves vertex fetch locality!)
    let mut new_pos = Vec::with_capacity(new_vcount);
    for &old in &order {
        new_pos.push(prim.positions[old as usize]);
    }
    prim.positions = new_pos;

    if let Some(ref ns) = prim.normals {
        let mut new_ns = Vec::with_capacity(new_vcount);
        for &old in &order {
            new_ns.push(ns[old as usize]);
        }
        prim.normals = Some(new_ns);
    }
    if let Some(ref us) = prim.uvs {
        let mut new_us = Vec::with_capacity(new_vcount);
        for &old in &order {
            new_us.push(us[old as usize]);
        }
        prim.uvs = Some(new_us);
    }
    if let Some(ref cs) = prim.colors {
        let mut new_cs = Vec::with_capacity(new_vcount);
        for &old in &order {
            new_cs.push(cs[old as usize]);
        }
        prim.colors = Some(new_cs);
    }

    removed
}

#[inline]
fn accumulate_prim_face_normals(prim: &MeshPrim) -> Vec<[f32; 3]> {
    let pos = &prim.positions;
    let vc = pos.len();
    let mut acc = vec![[0.0f32; 3]; vc];
    for tri in prim.indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        if i0 >= vc || i1 >= vc || i2 >= vc {
            continue;
        }
        let p0 = pos[i0];
        let p1 = pos[i1];
        let p2 = pos[i2];
        let e1x = p1[0] as f64 - p0[0] as f64;
        let e1y = p1[1] as f64 - p0[1] as f64;
        let e1z = p1[2] as f64 - p0[2] as f64;
        let e2x = p2[0] as f64 - p0[0] as f64;
        let e2y = p2[1] as f64 - p0[1] as f64;
        let e2z = p2[2] as f64 - p0[2] as f64;
        let nx = (e1y * e2z - e1z * e2y) as f32;
        let ny = (e1z * e2x - e1x * e2z) as f32;
        let nz = (e1x * e2y - e1y * e2x) as f32;
        if !nx.is_finite() || !ny.is_finite() || !nz.is_finite() {
            continue;
        }
        acc[i0][0] += nx;
        acc[i0][1] += ny;
        acc[i0][2] += nz;
        acc[i1][0] += nx;
        acc[i1][1] += ny;
        acc[i1][2] += nz;
        acc[i2][0] += nx;
        acc[i2][1] += ny;
        acc[i2][2] += nz;
    }
    acc
}

#[inline]
fn hash_pos_key(kx: u32, ky: u32, kz: u32) -> u64 {
    let mut h = 0x517C_C1B7_2722_0A95u64;
    h = hash_mix(h, kx);
    h = hash_mix(h, ky);
    h = hash_mix(h, kz);
    hash_finish(h)
}

#[inline]
fn normalize_f64_to_f32(ax: f64, ay: f64, az: f64) -> [f32; 3] {
    let len_sq = ax * ax + ay * ay + az * az;
    if len_sq > 0.0 && len_sq.is_finite() {
        let inv = 1.0 / len_sq.sqrt();
        let nx = (ax * inv) as f32;
        let ny = (ay * inv) as f32;
        let nz = (az * inv) as f32;
        if nx.is_finite() && ny.is_finite() && nz.is_finite() {
            return [nx, ny, nz];
        }
    }
    [0.0, 1.0, 0.0]
}

/// Precision for normals the source did not have: within 0.03 degrees, and far smaller than 20 bits.
pub const ADDED_NORMAL_BITS: u8 = 12;

/// Farthest apart two copies of a vertex can be and still be closed up, as a share of the scene's
/// size. Parts rounded to 14 bits over separate boxes, Draco's usual setting, end up at most this
/// far apart: under 3 mm on a 26 m wreck. Parts rounded to 20 bits are 60 times closer.
const PART_GAP: f64 = 1.1e-4;

/// Close hairline gaps between primitives, and return how many points moved.
///
/// Only points on an open edge of one primitive move, only onto such a point of another, and never
/// by more than a quarter of the shortest edge there, so no triangle folds or changes shape visibly.
/// A point that already has an exact copy in another primitive stays where it is.
pub fn close_part_gaps(scene: &mut Scene) -> usize {
    if scene.primitives.len() < 2 {
        return 0;
    }
    let Some((min, max)) = scene.bounds() else { return 0 };
    let size = (0..3).map(|k| max[k] as f64 - min[k] as f64).fold(0.0, f64::max);
    let gap = size * PART_GAP;
    if !(gap > 0.0 && gap.is_finite()) {
        return 0;
    }

    let open: Vec<Vec<([f32; 3], f32)>> = scene.primitives.iter().map(open_edge_points).collect();
    // Points that no other primitive has an exact copy of. Usually there are few, or none.
    let mut lone: HashSet<[u32; 3]> = HashSet::new();
    {
        let mut keys: Vec<[u32; 3]> = open.iter().flatten().map(|(p, _)| p.map(canon_f32_bits)).collect();
        keys.sort_unstable();
        lone.extend(keys.chunk_by(|a, b| a == b).filter(|run| run.len() == 1).map(|run| run[0]));
    }
    if lone.is_empty() {
        return 0;
    }

    let cell_size = gap * 4.0;
    let cell = |v: f64, k: usize| ((v - min[k] as f64) / cell_size).floor() as i64;
    let reach_of = |shortest: f32| gap.min(shortest as f64 * 0.25);
    let cells_within = |p: [f32; 3], reach: f64| {
        let lo: [i64; 3] = std::array::from_fn(|k| cell(p[k] as f64 - reach, k));
        let hi: [i64; 3] = std::array::from_fn(|k| cell(p[k] as f64 + reach, k));
        (lo[0]..=hi[0]).flat_map(move |x| {
            (lo[1]..=hi[1]).flat_map(move |y| (lo[2]..=hi[2]).map(move |z| [x, y, z]))
        })
    };
    // Only points near a lone one are worth remembering.
    let mut grid: HashMap<[i64; 3], Vec<u32>> = HashMap::new();
    for &(p, shortest) in open.iter().flatten() {
        if lone.contains(&p.map(canon_f32_bits)) {
            for c in cells_within(p, reach_of(shortest)) {
                grid.entry(c).or_default();
            }
        }
    }
    // Points met so far that later primitives may close up to, each with how far away they may be.
    let mut anchors: Vec<([f32; 3], f64)> = Vec::new();
    let mut anchored: HashSet<[u32; 3]> = HashSet::new();
    let mut moved = 0;

    for (prim, points) in scene.primitives.iter_mut().zip(open) {
        let own: HashSet<[u32; 3]> = points
            .iter()
            .filter(|(p, _)| grid.contains_key(&std::array::from_fn(|k| cell(p[k] as f64, k))))
            .map(|(p, _)| p.map(canon_f32_bits))
            .collect();
        let mut pairs: Vec<(f64, u32, u32)> = Vec::new();
        for (n, &(p, shortest)) in points.iter().enumerate() {
            if !lone.contains(&p.map(canon_f32_bits)) {
                continue;
            }
            let reach = reach_of(shortest);
            for &i in cells_within(p, reach).filter_map(|c| grid.get(&c)).flatten() {
                let (q, q_reach) = anchors[i as usize];
                let d = (0..3).map(|k| (p[k] as f64 - q[k] as f64).powi(2)).sum::<f64>().sqrt();
                // Moving onto a point this primitive already has would fold it.
                if d <= reach.min(q_reach) && !own.contains(&q.map(canon_f32_bits)) {
                    pairs.push((d, n as u32, i));
                }
            }
        }

        // Closest first, and one to one, again so that nothing folds.
        pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let mut taken: HashSet<u32> = HashSet::new();
        let mut target: HashMap<[u32; 3], [f32; 3]> = HashMap::new();
        for (_, n, i) in pairs {
            let key = points[n as usize].0.map(canon_f32_bits);
            if !target.contains_key(&key) && taken.insert(i) {
                target.insert(key, anchors[i as usize].0);
            }
        }

        for (p, shortest) in points {
            let key = p.map(canon_f32_bits);
            let Some(near) = grid.get_mut(&std::array::from_fn(|k| cell(p[k] as f64, k))) else { continue };
            if !target.contains_key(&key) && anchored.insert(key) {
                near.push(anchors.len() as u32);
                anchors.push((p, reach_of(shortest)));
            }
        }
        if !target.is_empty() {
            moved += target.len();
            for p in &mut prim.positions {
                if let Some(to) = target.get(&p.map(canon_f32_bits)) {
                    *p = *to;
                }
            }
        }
    }
    moved
}

/// Number the distinct positions of a primitive, whatever their other attributes.
fn distinct_positions(positions: &[[f32; 3]]) -> (Vec<u32>, Vec<[f32; 3]>) {
    let mask = (positions.len() * 2).next_power_of_two().max(16) - 1;
    let mut table: Vec<u32> = vec![0; mask + 1];
    let mut points: Vec<[f32; 3]> = Vec::with_capacity(positions.len());
    let point_of = positions
        .iter()
        .map(|p| {
            let key = p.map(canon_f32_bits);
            let mut slot = hash_pos_key(key[0], key[1], key[2]) as usize & mask;
            loop {
                match table[slot] {
                    0 => {
                        points.push(*p);
                        table[slot] = points.len() as u32;
                        return points.len() as u32 - 1;
                    }
                    n if points[n as usize - 1].map(canon_f32_bits) == key => return n - 1,
                    _ => slot = (slot + 1) & mask,
                }
            }
        })
        .collect();
    (point_of, points)
}

/// The points on edges that only one triangle uses, each with the length of its shortest edge.
fn open_edge_points(prim: &MeshPrim) -> Vec<([f32; 3], f32)> {
    let indices = &prim.indices;
    let (point_of, points) = distinct_positions(&prim.positions);
    let mut edges: Vec<u64> = Vec::with_capacity(indices.len());
    for tri in indices.chunks_exact(3) {
        if tri.iter().any(|&i| i as usize >= point_of.len()) {
            continue;
        }
        let [a, b, c] = [0, 1, 2].map(|i| point_of[tri[i] as usize]);
        if a == b || b == c || c == a {
            continue;
        }
        for (x, y) in [(a, b), (b, c), (c, a)] {
            edges.push((x.min(y) as u64) << 32 | x.max(y) as u64);
        }
    }
    edges.sort_unstable();
    let ends = |edge: u64| [(edge >> 32) as usize, edge as u32 as usize];

    let mut open = vec![false; points.len()];
    for run in edges.chunk_by(|a, b| a == b).filter(|run| run.len() == 1) {
        for i in ends(run[0]) {
            open[i] = true;
        }
    }
    let mut shortest = vec![f32::INFINITY; points.len()];
    for [a, b] in edges.into_iter().map(ends).filter(|&[a, b]| open[a] || open[b]) {
        let length = (0..3).map(|k| (points[a][k] - points[b][k]).powi(2)).sum::<f32>().sqrt();
        shortest[a] = shortest[a].min(length);
        shortest[b] = shortest[b].min(length);
    }
    (0..points.len())
        .filter(|&i| open[i] && points[i].iter().all(|v| v.is_finite()))
        .map(|i| (points[i], shortest[i]))
        .collect()
}

/// Compute area-weighted smooth vertex normals across ALL primitives in the scene
/// whenever any primitive has `normals: None`.
///
/// - Uses linearity of vector addition: accumulates local face cross products per primitive
///   in parallel (zero hash lookups inside the triangle loop), then merges vertex sums across
///   exact canonical positions (`-0.0 == +0.0`) via L2-cache-resident tagged hash shards.
/// - Normalises and writes normals ONLY to primitives where `normals.is_none()`;
///   source normals on other primitives are never modified.
/// - Falls back to `[0.0, 1.0, 0.0]` where the accumulated sum is zero or non-finite.
pub fn ensure_normals(scene: &mut Scene) {
    if !scene.primitives.iter().any(|p| p.normals.is_none()) {
        return;
    }

    let total_verts: usize = scene.primitives.iter().map(|p| p.positions.len()).sum();
    if total_verts == 0 {
        for p in &mut scene.primitives {
            if p.normals.is_none() {
                p.normals = Some(Vec::new());
            }
        }
        return;
    }

    // Step 1: Accumulate area-weighted face cross products locally per primitive.
    // On native multi-core, primitives run in parallel with zero contention.
    let local_accs: Vec<Vec<[f32; 3]>> = {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if scene.primitives.len() >= 2 && total_verts >= 65_536 {
                std::thread::scope(|s| {
                    let handles: Vec<_> = scene
                        .primitives
                        .iter()
                        .map(|p| s.spawn(|| accumulate_prim_face_normals(p)))
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                })
            } else {
                scene.primitives.iter().map(accumulate_prim_face_normals).collect()
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            scene.primitives.iter().map(accumulate_prim_face_normals).collect()
        }
    };

    // Step 2: Merge vertex sums across exact canonical positions (kx, ky, kz).
    #[cfg(not(target_arch = "wasm32"))]
    if total_verts >= 131_072 {
        ensure_normals_sharded_parallel(scene, &local_accs, total_verts);
        return;
    }

    ensure_normals_single_table(scene, &local_accs, total_verts);
}

fn ensure_normals_single_table(scene: &mut Scene, local_accs: &[Vec<[f32; 3]>], total_verts: usize) {
    let cap = (total_verts.saturating_mul(2)).next_power_of_two().max(16);
    let mask = cap - 1;
    let mut unique_keys: Vec<[u32; 3]> = Vec::with_capacity(total_verts);
    let mut unique_acc: Vec<[f64; 3]> = Vec::with_capacity(total_verts);
    let mut prim_uids: Vec<Vec<u32>> = Vec::with_capacity(scene.primitives.len());

    if total_verts < (1 << 24) {
        // Fast path (<16.7M verts): pack `(tag8 << 24) | (uid + 1)` in zero-init Vec<u32>.
        let mut table: Vec<u32> = vec![0; cap];
        for (prim, lacc) in scene.primitives.iter().zip(local_accs.iter()) {
            let need_uids = prim.normals.is_none();
            let mut uids = if need_uids {
                Vec::with_capacity(prim.positions.len())
            } else {
                Vec::new()
            };
            for (vi, &p) in prim.positions.iter().enumerate() {
                let kx = canon_f32_bits(p[0]);
                let ky = canon_f32_bits(p[1]);
                let kz = canon_f32_bits(p[2]);
                let hfin = hash_pos_key(kx, ky, kz);
                let tag = ((hfin >> 56) as u32) << 24;
                let a = lacc[vi];
                let mut slot = (hfin as usize) & mask;
                loop {
                    let entry = table[slot];
                    if entry == 0 {
                        let uid = unique_keys.len() as u32;
                        table[slot] = tag | (uid + 1);
                        unique_keys.push([kx, ky, kz]);
                        unique_acc.push([a[0] as f64, a[1] as f64, a[2] as f64]);
                        if need_uids {
                            uids.push(uid);
                        }
                        break;
                    }
                    if (entry & 0xFF00_0000) == tag {
                        let uid = (entry & 0x00FF_FFFF) - 1;
                        let uk = unique_keys[uid as usize];
                        if uk[0] == kx && uk[1] == ky && uk[2] == kz {
                            let dst = &mut unique_acc[uid as usize];
                            dst[0] += a[0] as f64;
                            dst[1] += a[1] as f64;
                            dst[2] += a[2] as f64;
                            if need_uids {
                                uids.push(uid);
                            }
                            break;
                        }
                    }
                    slot = (slot + 1) & mask;
                }
            }
            prim_uids.push(uids);
        }
    } else {
        let mut table: Vec<u32> = vec![0; cap];
        for (prim, lacc) in scene.primitives.iter().zip(local_accs.iter()) {
            let need_uids = prim.normals.is_none();
            let mut uids = if need_uids {
                Vec::with_capacity(prim.positions.len())
            } else {
                Vec::new()
            };
            for (vi, &p) in prim.positions.iter().enumerate() {
                let kx = canon_f32_bits(p[0]);
                let ky = canon_f32_bits(p[1]);
                let kz = canon_f32_bits(p[2]);
                let hfin = hash_pos_key(kx, ky, kz);
                let a = lacc[vi];
                let mut slot = (hfin as usize) & mask;
                loop {
                    let entry = table[slot];
                    if entry == 0 {
                        let uid = unique_keys.len() as u32;
                        table[slot] = uid + 1;
                        unique_keys.push([kx, ky, kz]);
                        unique_acc.push([a[0] as f64, a[1] as f64, a[2] as f64]);
                        if need_uids {
                            uids.push(uid);
                        }
                        break;
                    }
                    let uid = entry - 1;
                    let uk = unique_keys[uid as usize];
                    if uk[0] == kx && uk[1] == ky && uk[2] == kz {
                        let dst = &mut unique_acc[uid as usize];
                        dst[0] += a[0] as f64;
                        dst[1] += a[1] as f64;
                        dst[2] += a[2] as f64;
                        if need_uids {
                            uids.push(uid);
                        }
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
            prim_uids.push(uids);
        }
    }

    drop(unique_keys);
    let unit: Vec<[f32; 3]> = unique_acc
        .iter()
        .map(|a| normalize_f64_to_f32(a[0], a[1], a[2]))
        .collect();
    drop(unique_acc);

    for (prim, uids) in scene.primitives.iter_mut().zip(prim_uids.into_iter()) {
        if prim.normals.is_none() {
            let mut out = Vec::with_capacity(uids.len());
            for u in uids {
                out.push(unit[u as usize]);
            }
            prim.normals = Some(out);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn ensure_normals_sharded_parallel(
    scene: &mut Scene,
    local_accs: &[Vec<[f32; 3]>],
    total_verts: usize,
) {
    const SHARDS: usize = 64;
    const SHARD_SHIFT: u32 = 58; // top 6 bits of hash -> 64 independent L2-resident shards

    #[derive(Clone, Copy)]
    struct ShardVert {
        kx: u32,
        ky: u32,
        kz: u32,
        hash_lo: u32,
        ax: f32,
        ay: f32,
        az: f32,
        /// `u32::MAX` when this vertex belongs to a primitive that already has source normals
        /// (still contributes face normals, never overwritten).
        dst_global: u32,
    }

    // Build flat destination offset per primitive for primitives lacking normals.
    let mut prim_dst_base: Vec<u32> = Vec::with_capacity(scene.primitives.len());
    let mut need_total = 0usize;
    for prim in &scene.primitives {
        if prim.normals.is_none() {
            prim_dst_base.push(need_total as u32);
            need_total += prim.positions.len();
        } else {
            prim_dst_base.push(u32::MAX);
        }
    }

    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(12)
        .max(1);

    // Flatten `(prim_idx, vert_idx)` ranges into `threads` balanced work chunks for parallel scatter.
    let mut prim_prefix: Vec<usize> = Vec::with_capacity(scene.primitives.len() + 1);
    prim_prefix.push(0);
    for p in &scene.primitives {
        prim_prefix.push(prim_prefix.last().unwrap() + p.positions.len());
    }

    // Step 2a: Parallel hash & shard-bucket per thread (zero locks, deterministic order!).
    let chunk_size = (total_verts + threads - 1) / threads;
    let per_thread_shards: Vec<Vec<Vec<ShardVert>>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let start = tid * chunk_size;
            let end = (start + chunk_size).min(total_verts);
            let prims = &scene.primitives;
            let laccs = local_accs;
            let prefix = &prim_prefix;
            let dst_base = &prim_dst_base;
            handles.push(s.spawn(move || {
                let est = ((end.saturating_sub(start)) / SHARDS) + 16;
                let mut buckets: Vec<Vec<ShardVert>> =
                    (0..SHARDS).map(|_| Vec::with_capacity(est)).collect();
                if start >= end {
                    return buckets;
                }
                // Locate starting primitive via binary search.
                let mut pi = match prefix.binary_search(&start) {
                    Ok(i) => i,
                    Err(i) => i - 1,
                };
                let mut g = start;
                while g < end && pi < prims.len() {
                    let p_start = prefix[pi];
                    let p_end = prefix[pi + 1];
                    let v0 = g - p_start;
                    let v1 = end.min(p_end) - p_start;
                    let pos = &prims[pi].positions;
                    let lacc = &laccs[pi];
                    let base = dst_base[pi];
                    for vi in v0..v1 {
                        let p = pos[vi];
                        let kx = canon_f32_bits(p[0]);
                        let ky = canon_f32_bits(p[1]);
                        let kz = canon_f32_bits(p[2]);
                        let hfin = hash_pos_key(kx, ky, kz);
                        let shard = (hfin >> SHARD_SHIFT) as usize;
                        let a = lacc[vi];
                        let dst_global = if base == u32::MAX {
                            u32::MAX
                        } else {
                            base + vi as u32
                        };
                        buckets[shard].push(ShardVert {
                            kx,
                            ky,
                            kz,
                            hash_lo: hfin as u32,
                            ax: a[0],
                            ay: a[1],
                            az: a[2],
                            dst_global,
                        });
                    }
                    g += v1 - v0;
                    pi += 1;
                }
                buckets
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    // Step 2b: Parallel L2-resident dedup + accumulate + normalise across all 64 shards!
    let mut flat_out: Vec<[f32; 3]> = vec![[0.0, 1.0, 0.0]; need_total];
    // Safe concurrent scatter: every `dst_global != u32::MAX` appears in EXACTLY ONE shard once!
    let out_addr = flat_out.as_mut_ptr() as usize;
    let next_shard = std::sync::atomic::AtomicUsize::new(0);

    std::thread::scope(|s| {
        for _ in 0..threads {
            let pts = &per_thread_shards;
            let ns = &next_shard;
            s.spawn(move || {
                let mut table: Vec<u32> = Vec::new();
                let mut ukeys: Vec<[u32; 3]> = Vec::new();
                let mut uacc: Vec<[f64; 3]> = Vec::new();
                let mut dst_pairs: Vec<(u32, u32)> = Vec::new();
                loop {
                    let sh = ns.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if sh >= SHARDS {
                        break;
                    }
                    let count: usize = pts.iter().map(|tb| tb[sh].len()).sum();
                    if count == 0 {
                        continue;
                    }
                    let cap = (count.saturating_mul(2)).next_power_of_two().max(16);
                    let mask = cap - 1;
                    table.clear();
                    table.resize(cap, 0);
                    ukeys.clear();
                    ukeys.reserve(count);
                    uacc.clear();
                    uacc.reserve(count);
                    dst_pairs.clear();
                    dst_pairs.reserve(count);

                    let use_tag = count < (1 << 24);
                    for tb in pts {
                        for sv in &tb[sh] {
                            let h = sv.hash_lo;
                            let mut slot = (h as usize) & mask;
                            if use_tag {
                                let tag = (h >> 24) << 24;
                                loop {
                                    let entry = table[slot];
                                    if entry == 0 {
                                        let uid = ukeys.len() as u32;
                                        table[slot] = tag | (uid + 1);
                                        ukeys.push([sv.kx, sv.ky, sv.kz]);
                                        uacc.push([sv.ax as f64, sv.ay as f64, sv.az as f64]);
                                        if sv.dst_global != u32::MAX {
                                            dst_pairs.push((sv.dst_global, uid));
                                        }
                                        break;
                                    }
                                    if (entry & 0xFF00_0000) == tag {
                                        let uid = (entry & 0x00FF_FFFF) - 1;
                                        let uk = ukeys[uid as usize];
                                        if uk[0] == sv.kx && uk[1] == sv.ky && uk[2] == sv.kz {
                                            let dst = &mut uacc[uid as usize];
                                            dst[0] += sv.ax as f64;
                                            dst[1] += sv.ay as f64;
                                            dst[2] += sv.az as f64;
                                            if sv.dst_global != u32::MAX {
                                                dst_pairs.push((sv.dst_global, uid));
                                            }
                                            break;
                                        }
                                    }
                                    slot = (slot + 1) & mask;
                                }
                            } else {
                                loop {
                                    let entry = table[slot];
                                    if entry == 0 {
                                        let uid = ukeys.len() as u32;
                                        table[slot] = uid + 1;
                                        ukeys.push([sv.kx, sv.ky, sv.kz]);
                                        uacc.push([sv.ax as f64, sv.ay as f64, sv.az as f64]);
                                        if sv.dst_global != u32::MAX {
                                            dst_pairs.push((sv.dst_global, uid));
                                        }
                                        break;
                                    }
                                    let uid = entry - 1;
                                    let uk = ukeys[uid as usize];
                                    if uk[0] == sv.kx && uk[1] == sv.ky && uk[2] == sv.kz {
                                        let dst = &mut uacc[uid as usize];
                                        dst[0] += sv.ax as f64;
                                        dst[1] += sv.ay as f64;
                                        dst[2] += sv.az as f64;
                                        if sv.dst_global != u32::MAX {
                                            dst_pairs.push((sv.dst_global, uid));
                                        }
                                        break;
                                    }
                                    slot = (slot + 1) & mask;
                                }
                            }
                        }
                    }

                    // Normalise shard unique normals in-place in L2 cache and scatter to flat_out.
                    let unit: Vec<[f32; 3]> = uacc
                        .iter()
                        .map(|a| normalize_f64_to_f32(a[0], a[1], a[2]))
                        .collect();
                    let out_ptr = out_addr as *mut [f32; 3];
                    for &(dst_idx, uid) in &dst_pairs {
                        unsafe {
                            *out_ptr.add(dst_idx as usize) = unit[uid as usize];
                        }
                    }
                }
            });
        }
    });

    drop(per_thread_shards);

    // Slice flat_out into primitives lacking normals.
    let mut offset = 0usize;
    for prim in &mut scene.primitives {
        if prim.normals.is_none() {
            let len = prim.positions.len();
            prim.normals = Some(flat_out[offset..offset + len].to_vec());
            offset += len;
        }
    }
}

impl Scene {
    /// Compute area-weighted smooth vertex normals across all primitives for any primitive
    /// missing `normals`, without overwriting existing source normals.
    pub fn close_part_gaps(&mut self) -> usize {
        close_part_gaps(self)
    }

    pub fn ensure_normals(&mut self) {
        ensure_normals(self);
    }

    /// Merge primitives sharing the same material into one primitive per material.
    pub fn join_by_material(&mut self) {
        join_by_material(self);
    }

    /// Exact-weld every primitive in the scene (parallel across primitives on native).
    pub fn weld_exact(&mut self) -> usize {
        run_on_prims(&mut self.primitives, weld_exact)
    }

    /// Tolerance-weld every primitive in the scene (parallel across primitives on native).
    pub fn weld_tolerance(&mut self, eps: f32) -> usize {
        run_on_prims(&mut self.primitives, |p| weld_tolerance(p, eps))
    }

    /// Compact every primitive in the scene (parallel across primitives on native).
    pub fn compact(&mut self) -> usize {
        run_on_prims(&mut self.primitives, compact_prim)
    }
}

fn run_on_prims<F: Fn(&mut MeshPrim) -> usize + Sync>(prims: &mut [MeshPrim], f: F) -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if prims.len() >= 2 {
            let mut total = 0usize;
            std::thread::scope(|s| {
                let handles: Vec<_> = prims.iter_mut().map(|p| s.spawn(|| f(p))).collect();
                for h in handles {
                    total += h.join().unwrap();
                }
            });
            return total;
        }
    }
    prims.iter_mut().map(f).sum()
}
