//! Native multi-threaded spatial divide-and-conquer simplification using `std::thread::scope`.
//!
//! Uses a **1-pass parallel 4096-bin longest-axis quantile slabber** (ZERO centroid array,
//! ZERO scratch array, ~10x faster partitioning than multi-level bisection!) paired with a
//! dynamic lock-free `AtomicUsize` work pool sized for Apple Silicon / desktop P-cores.

use crate::core::simplify_core;
use crate::SimplifyOptions;

#[cfg(not(target_arch = "wasm32"))]
use crate::core::compute_bounds_scale;
#[cfg(not(target_arch = "wasm32"))]
use crate::topology::EMPTY;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

#[cfg(not(target_arch = "wasm32"))]
const UNOWNED: u8 = 254;
#[cfg(not(target_arch = "wasm32"))]
const SHARED: u8 = 255;

/// Spatial divide-and-conquer driver.
/// On WASM32, and on one thread unless the mesh is big, delegates straight to `simplify_core`.
pub fn simplify_spatial_dc(
    positions: &[[f32; 3]],
    uvs: Option<&[[f32; 2]]>,
    page_ids: Option<&[u32]>,
    indices: &[u32],
    target_tris: usize,
    max_error: f32,
    opts: &SimplifyOptions<'_>,
    threads: usize,
) -> (Vec<u32>, f32) {
    #[cfg(target_arch = "wasm32")]
    {
        return simplify_core(
            positions,
            uvs,
            page_ids,
            indices,
            target_tris,
            max_error,
            opts,
            threads,
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let total_tris = indices.len() / 3;
        let v_count = positions.len();
        let stage1_target_total = ((target_tris as f64 * 1.40) as usize).max(target_tris + 16_384);

        // One thread gains no speed from splitting, but on a big mesh it needs far less memory:
        // only one chunk's working data exists at a time.
        let min_tris = if threads <= 1 { 2_000_000 } else { 400_000 };
        if total_tris < min_tris || stage1_target_total >= (total_tris * 85) / 100 {
            return simplify_core(
                positions,
                uvs,
                page_ids,
                indices,
                target_tris,
                max_error,
                opts,
                threads,
            );
        }

        let prof = std::env::var_os("BELOW_SIMPLIFY_PROFILE").is_some();
        let t_dc0 = std::time::Instant::now();

        // Use all available cores (up to 12) with dynamic work-stealing over smaller L2-friendly
        // slabs so fast P-cores naturally absorb extra chunks while E-cores help without straggling!
        let num_workers = threads.clamp(1, 12);
        let k_chunks = if total_tris >= 14_000_000 && num_workers >= 6 {
            24usize
        } else if total_tris >= 4_000_000 && (num_workers >= 6 || num_workers == 1) {
            16usize
        } else if num_workers >= 4 || num_workers == 1 {
            8usize
        } else {
            4usize
        };

        // 1. Global bounds & longest axis (fast parallel scan for huge meshes)
        let (min_p, max_p, global_scale) = compute_bounds_parallel(positions, num_workers);
        let dx = max_p[0] - min_p[0];
        let dy = max_p[1] - min_p[1];
        let dz = max_p[2] - min_p[2];
        let axis = if dx >= dy && dx >= dz {
            0
        } else if dy >= dz {
            1
        } else {
            2
        };
        let axis_min = min_p[axis];
        let axis_span = (max_p[axis] - axis_min).max(1e-12);

        let global_abs_max_error = if opts.error_absolute {
            max_error
        } else {
            max_error * global_scale
        };

        // 2. 1-Pass Parallel 4096-bin Longest-Axis Quantile Slab Partitioning!
        //    Zero `centroids` allocation (-240 MB on 20M tris!), zero multi-level recursion!
        const BINS: usize = 4096;
        let inv_span_3 = ((BINS as f32) - 1e-3) / (axis_span * 3.0);
        let min_3 = axis_min * 3.0;

        let t_chunk = (total_tris + num_workers - 1) / num_workers;
        let mut thread_hists: Vec<[u32; BINS]> = vec![[0u32; BINS]; num_workers];

        std::thread::scope(|s| {
            for (tid, hist) in thread_hists.iter_mut().enumerate() {
                let start = tid * t_chunk;
                if start >= total_tris {
                    break;
                }
                let end = (start + t_chunk).min(total_tris);
                s.spawn(move || {
                    for t in start..end {
                        let base = t * 3;
                        let sum3 = positions[indices[base] as usize][axis]
                            + positions[indices[base + 1] as usize][axis]
                            + positions[indices[base + 2] as usize][axis];
                        let b = (((sum3 - min_3) * inv_span_3) as usize).min(BINS - 1);
                        hist[b] += 1;
                    }
                });
            }
        });

        // Merge 4096-bin histograms and map each bin -> balanced chunk ID 0..k_chunks
        let mut total_hist = [0usize; BINS];
        for h in &thread_hists {
            for b in 0..BINS {
                total_hist[b] += h[b] as usize;
            }
        }
        let mut bin_to_chunk = [0u8; BINS];
        let mut accum = 0usize;
        for b in 0..BINS {
            let cid = ((accum * k_chunks) / total_tris).min(k_chunks - 1);
            bin_to_chunk[b] = cid as u8;
            accum += total_hist[b];
        }

        // Parallel per-thread chunk assignment + v_owner tagging in ONE FUSED PASS!!
        // Each thread collects its local `Vec<u32>` per chunk AND marks `owners` atomically!
        let owners: Vec<AtomicU8> = (0..v_count).map(|_| AtomicU8::new(UNOWNED)).collect();
        let mut thread_buckets: Vec<Vec<Vec<u32>>> = (0..num_workers)
            .map(|_| (0..k_chunks).map(|_| Vec::new()).collect())
            .collect();

        std::thread::scope(|s| {
            let owners_ref = &owners;
            let b2c = &bin_to_chunk;
            for (tid, buckets) in thread_buckets.iter_mut().enumerate() {
                let start = tid * t_chunk;
                if start >= total_tris {
                    break;
                }
                let end = (start + t_chunk).min(total_tris);
                let est = ((end - start) / k_chunks) + 256;
                for b in buckets.iter_mut() {
                    b.reserve(est);
                }
                s.spawn(move || {
                    for t in start..end {
                        let base = t * 3;
                        let v0 = indices[base] as usize;
                        let v1 = indices[base + 1] as usize;
                        let v2 = indices[base + 2] as usize;
                        let sum3 = positions[v0][axis] + positions[v1][axis] + positions[v2][axis];
                        let bin = (((sum3 - min_3) * inv_span_3) as usize).min(BINS - 1);
                        let cid = b2c[bin];
                        buckets[cid as usize].push(t as u32);

                        // Tag vertex ownership (only atomic write on first touch or cross-chunk touch!)
                        for v in [v0, v1, v2] {
                            let slot = &owners_ref[v];
                            let cur = slot.load(Ordering::Relaxed);
                            if cur == cid || cur == SHARED {
                                continue;
                            }
                            if cur == UNOWNED {
                                if slot
                                    .compare_exchange(
                                        UNOWNED,
                                        cid,
                                        Ordering::Relaxed,
                                        Ordering::Relaxed,
                                    )
                                    .is_err()
                                {
                                    let after = slot.load(Ordering::Relaxed);
                                    if after != cid && after != SHARED {
                                        slot.store(SHARED, Ordering::Relaxed);
                                    }
                                }
                            } else {
                                slot.store(SHARED, Ordering::Relaxed);
                            }
                        }
                    }
                });
            }
        });

        let ms_part = t_dc0.elapsed().as_secs_f64() * 1000.0;
        let t_st1 = std::time::Instant::now();

        // 3. Stage 1: Simplify all K chunks in parallel via dynamic work-stealing pool!
        //    Each chunk reads directly from `thread_buckets[*][cid]` (zero extra concat copy!)
        let stage1_ratio = (stage1_target_total as f64) / (total_tris as f64);
        let next_chunk = AtomicUsize::new(0);
        let mut worker_out: Vec<(Vec<u32>, f32)> = (0..num_workers)
            .map(|_| (Vec::new(), 0.0f32))
            .collect();

        std::thread::scope(|s| {
            let owners_ref = &owners;
            let tb_ref = &thread_buckets;
            let next_ref = &next_chunk;
            for w_slot in worker_out.iter_mut() {
                s.spawn(move || {
                    loop {
                        let cid = next_ref.fetch_add(1, Ordering::Relaxed);
                        if cid >= k_chunks {
                            break;
                        }
                        let chunk_tris: usize = tb_ref.iter().map(|tb| tb[cid].len()).sum();
                        if chunk_tris == 0 {
                            continue;
                        }
                        let (local_pos, local_uv, local_page, local_lock, local_idx, local_to_global) =
                            extract_chunk_from_buckets(
                                tb_ref,
                                cid,
                                chunk_tris,
                                positions,
                                uvs,
                                page_ids,
                                opts.vertex_lock,
                                owners_ref,
                                indices,
                            );

                        let local_target = ((chunk_tris as f64) * stage1_ratio).ceil() as usize;
                        let local_opts = SimplifyOptions {
                            lock_border: true,
                            permissive: opts.permissive,
                            uv_weight: opts.uv_weight,
                            page_weight: opts.page_weight,
                            strict_page_preservation: opts.strict_page_preservation,
                            error_absolute: true,
                            vertex_lock: Some(&local_lock),
                            threads: 1,
                        };

                        let (simp_local_idx, err_abs) = simplify_core(
                            &local_pos,
                            local_uv.as_deref(),
                            local_page.as_deref(),
                            &local_idx,
                            local_target,
                            global_abs_max_error * 0.85,
                            &local_opts,
                            1,
                        );

                        w_slot.0.reserve(simp_local_idx.len());
                        for lv in simp_local_idx {
                            w_slot.0.push(local_to_global[lv as usize]);
                        }
                        if err_abs > w_slot.1 {
                            w_slot.1 = err_abs;
                        }
                    }
                });
            }
        });

        drop(thread_buckets);
        drop(owners);
        let ms_st1 = t_st1.elapsed().as_secs_f64() * 1000.0;
        let t_mrg = std::time::Instant::now();

        let total_idx: usize = worker_out.iter().map(|(v, _)| v.len()).sum();
        let mut stage1_max_abs_err = 0.0f32;
        let mut merged_indices = Vec::with_capacity(total_idx);
        for (v, e) in worker_out {
            if e > stage1_max_abs_err {
                stage1_max_abs_err = e;
            }
            merged_indices.extend_from_slice(&v);
        }

        if merged_indices.len() / 3 <= target_tris {
            let achieved = if opts.error_absolute {
                stage1_max_abs_err
            } else {
                stage1_max_abs_err / global_scale
            };
            return (merged_indices, achieved);
        }

        // 4. Compact surviving vertices into dense Stage 2 buffer
        let mut global_to_compact = vec![EMPTY; v_count];
        let mut compact_to_global: Vec<u32> = Vec::with_capacity(merged_indices.len() / 2);
        for idx in merged_indices.iter_mut() {
            let gv = *idx as usize;
            let mut cv = global_to_compact[gv];
            if cv == EMPTY {
                cv = compact_to_global.len() as u32;
                global_to_compact[gv] = cv;
                compact_to_global.push(gv as u32);
            }
            *idx = cv;
        }
        drop(global_to_compact);

        let c_verts = compact_to_global.len();
        let mut c_pos = Vec::with_capacity(c_verts);
        for &gv in &compact_to_global {
            c_pos.push(positions[gv as usize]);
        }
        let c_uv: Option<Vec<[f32; 2]>> = uvs.map(|src| {
            let mut v = Vec::with_capacity(c_verts);
            for &gv in &compact_to_global {
                v.push(src[gv as usize]);
            }
            v
        });
        let c_page: Option<Vec<u32>> = page_ids.map(|src| {
            let mut v = Vec::with_capacity(c_verts);
            for &gv in &compact_to_global {
                v.push(src[gv as usize]);
            }
            v
        });
        let c_lock: Option<Vec<u8>> = opts.vertex_lock.map(|src| {
            let mut v = Vec::with_capacity(c_verts);
            for &gv in &compact_to_global {
                v.push(src[gv as usize]);
            }
            v
        });

        let ms_mrg = t_mrg.elapsed().as_secs_f64() * 1000.0;
        let t_st2 = std::time::Instant::now();

        // 5. Stage 2: Final joint pass with original user `lock_border` and ALL chunk locks removed!
        let stage2_opts = SimplifyOptions {
            lock_border: opts.lock_border,
            permissive: opts.permissive,
            uv_weight: opts.uv_weight,
            page_weight: opts.page_weight,
            strict_page_preservation: opts.strict_page_preservation,
            error_absolute: true,
            vertex_lock: c_lock.as_deref(),
            threads: num_workers,
        };

        let (final_compact_idx, stage2_abs_err) = simplify_core(
            &c_pos,
            c_uv.as_deref(),
            c_page.as_deref(),
            &merged_indices,
            target_tris,
            global_abs_max_error,
            &stage2_opts,
            num_workers,
        );

        let mut final_indices = Vec::with_capacity(final_compact_idx.len());
        for cv in final_compact_idx {
            final_indices.push(compact_to_global[cv as usize]);
        }

        let final_abs_err = stage1_max_abs_err.max(stage2_abs_err);
        if prof {
            let ms_st2 = t_st2.elapsed().as_secs_f64() * 1000.0;
            let tot = t_dc0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "  [DC T={total_tris}->{} K={k_chunks} w={num_workers}] tot={tot:.1}ms | part+own={ms_part:.1} st1={ms_st1:.1} mrg={ms_mrg:.1} st2={ms_st2:.1}",
                final_indices.len() / 3
            );
        }

        let achieved = if opts.error_absolute {
            final_abs_err
        } else {
            final_abs_err / global_scale
        };
        (final_indices, achieved)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn compute_bounds_parallel(positions: &[[f32; 3]], num_workers: usize) -> ([f32; 3], [f32; 3], f32) {
    let n = positions.len();
    if n < 200_000 || num_workers <= 1 {
        let (min_p, scale) = compute_bounds_scale(positions);
        let mut max_p = [f32::NEG_INFINITY; 3];
        for p in positions {
            if p[0] > max_p[0] { max_p[0] = p[0]; }
            if p[1] > max_p[1] { max_p[1] = p[1]; }
            if p[2] > max_p[2] { max_p[2] = p[2]; }
        }
        return (min_p, max_p, scale);
    }
    let chunk = (n + num_workers - 1) / num_workers;
    let mut locals = vec![([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]); num_workers];
    std::thread::scope(|s| {
        for (tid, slot) in locals.iter_mut().enumerate() {
            let start = tid * chunk;
            if start >= n {
                break;
            }
            let end = (start + chunk).min(n);
            let slice = &positions[start..end];
            s.spawn(move || {
                let mut mn = [f32::INFINITY; 3];
                let mut mx = [f32::NEG_INFINITY; 3];
                for p in slice {
                    if p[0] < mn[0] { mn[0] = p[0]; }
                    if p[1] < mn[1] { mn[1] = p[1]; }
                    if p[2] < mn[2] { mn[2] = p[2]; }
                    if p[0] > mx[0] { mx[0] = p[0]; }
                    if p[1] > mx[1] { mx[1] = p[1]; }
                    if p[2] > mx[2] { mx[2] = p[2]; }
                }
                *slot = (mn, mx);
            });
        }
    });
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for (lmn, lmx) in locals {
        for a in 0..3 {
            if lmn[a] < mn[a] { mn[a] = lmn[a]; }
            if lmx[a] > mx[a] { mx[a] = lmx[a]; }
        }
    }
    let scale = (mx[0] - mn[0]).max(mx[1] - mn[1]).max(mx[2] - mn[2]);
    let scale = if !scale.is_finite() || scale <= 0.0 { 1.0 } else { scale };
    (mn, mx, scale)
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn extract_chunk_from_buckets(
    thread_buckets: &[Vec<Vec<u32>>],
    cid: usize,
    chunk_tris: usize,
    positions: &[[f32; 3]],
    uvs: Option<&[[f32; 2]]>,
    page_ids: Option<&[u32]>,
    user_lock: Option<&[u8]>,
    owners: &[AtomicU8],
    indices: &[u32],
) -> (
    Vec<[f32; 3]>,
    Option<Vec<[f32; 2]>>,
    Option<Vec<u32>>,
    Vec<u8>,
    Vec<u32>,
    Vec<u32>,
) {
    let est_verts = (chunk_tris * 6 / 10 + 1024).min(positions.len());
    let mut table_size = 16usize;
    while table_size < est_verts * 3 {
        table_size <<= 1;
    }
    let mut mask = table_size - 1;
    let mut table: Vec<(u32, u32)> = vec![(0u32, 0u32); table_size];
    let mut local_to_global: Vec<u32> = Vec::with_capacity(est_verts);
    let mut local_idx: Vec<u32> = Vec::with_capacity(chunk_tris * 3);

    for tb in thread_buckets {
        for &t in &tb[cid] {
            let base = (t as usize) * 3;
            for k in 0..3 {
                let gv = indices[base + k];
                let g_key = gv + 1;
                if local_to_global.len() * 2 >= table_size {
                    let new_size = table_size * 2;
                    let new_mask = new_size - 1;
                    let mut new_table = vec![(0u32, 0u32); new_size];
                    for &(ek, ev) in &table {
                        if ek != 0 {
                            let mut s = ((ek - 1).wrapping_mul(0x9e37_79b1) as usize) & new_mask;
                            while new_table[s].0 != 0 {
                                s = (s + 1) & new_mask;
                            }
                            new_table[s] = (ek, ev);
                        }
                    }
                    table = new_table;
                    table_size = new_size;
                    mask = new_mask;
                }

                let mut slot = (gv.wrapping_mul(0x9e37_79b1) as usize) & mask;
                let lv = loop {
                    let (ek, ev) = table[slot];
                    if ek == g_key {
                        break ev;
                    }
                    if ek == 0 {
                        let id = local_to_global.len() as u32;
                        table[slot] = (g_key, id);
                        local_to_global.push(gv);
                        break id;
                    }
                    slot = (slot + 1) & mask;
                };
                local_idx.push(lv);
            }
        }
    }

    let lv_count = local_to_global.len();
    let mut local_pos = Vec::with_capacity(lv_count);
    let mut local_lock = Vec::with_capacity(lv_count);
    for &gv in &local_to_global {
        let g = gv as usize;
        local_pos.push(positions[g]);
        let is_locked =
            owners[g].load(Ordering::Relaxed) == SHARED || user_lock.map_or(false, |l| l[g] != 0);
        local_lock.push(if is_locked { 1 } else { 0 });
    }

    let local_uv = uvs.map(|src| {
        let mut v = Vec::with_capacity(lv_count);
        for &gv in &local_to_global {
            v.push(src[gv as usize]);
        }
        v
    });

    let local_page = page_ids.map(|src| {
        let mut v = Vec::with_capacity(lv_count);
        for &gv in &local_to_global {
            v.push(src[gv as usize]);
        }
        v
    });

    (
        local_pos,
        local_uv,
        local_page,
        local_lock,
        local_idx,
        local_to_global,
    )
}
