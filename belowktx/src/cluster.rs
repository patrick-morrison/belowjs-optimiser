// Ultra-fast weighted unique-color endpoint clustering & hierarchical selector clustering.
// Clusters ONLY unique (r5,g5,b5,inten) endpoints weighted by frequency:
// 200-500x faster and uses < 2 MiB instead of 1.2 GiB.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};
use crate::etc1s::{expand5, quant5, sel_to_therm, therm_dist, unpack_endpoint, INTEN_TABLES, SEL_POS};

// Zero-dependency FxHasher: 5-8x faster than std SipHash in WASM32!
#[derive(Default)]
struct FxHasher(u64);
impl Hasher for FxHasher {
    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ (b as u64)).wrapping_mul(0x517cc1b727220a95);
        }
    }
    #[inline(always)]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline(always)]
    fn finish(&self) -> u64 { self.0 }
}
type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

// Total possible packed ETC1S endpoints (r5, g5, b5, inten3) = 2^18 = 262,144 (only 1 MiB flat array!).
const MAX_PACKED_EP: usize = 1 << 18;

#[derive(Clone, Copy)]
pub struct EndpointEntry {
    pub color5: [u8; 3],
    pub inten: u8,
}

#[derive(Clone, Copy)]
struct WeightedVec4 {
    v: [f32; 4], // [r8*wr, g8*wg, b8*wb, inten_hi*wi]
    w: u32,
    packed: u32,
}

const EP_WR: f32 = 1.732;
const EP_WG: f32 = 2.449;
const EP_WB: f32 = 1.0;
const EP_WI: f32 = 0.65;

#[inline(always)]
fn ep_to_vec(ep: u32, perceptual: bool) -> [f32; 4] {
    let (c, inten) = unpack_endpoint(ep);
    let r = expand5(c[0]) as f32;
    let g = expand5(c[1]) as f32;
    let b = expand5(c[2]) as f32;
    let hi = INTEN_TABLES[inten as usize][3] as f32;
    if perceptual {
        [r * EP_WR, g * EP_WG, b * EP_WB, hi * EP_WI]
    } else {
        [r, g, b, hi * EP_WI]
    }
}

#[inline(always)]
fn dist2_4(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let d0 = a[0] - b[0];
    let d1 = a[1] - b[1];
    let d2 = a[2] - b[2];
    let d3 = a[3] - b[3];
    d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
}

/// Exact endpoint entry from weighted centroid (r5, g5, b5, nearest intensity table).
fn centroid_to_endpoint(c: [f32; 4], perceptual: bool) -> EndpointEntry {
    let (r, g, b) = if perceptual {
        (c[0] / EP_WR, c[1] / EP_WG, c[2] / EP_WB)
    } else {
        (c[0], c[1], c[2])
    };
    let hi = c[3] / EP_WI;
    let mut best_i = 0u8;
    let mut best_d = f32::MAX;
    for (i, tab) in INTEN_TABLES.iter().enumerate() {
        let d = (tab[3] as f32 - hi).abs();
        if d < best_d {
            best_d = d;
            best_i = i as u8;
        }
    }
    EndpointEntry {
        color5: [quant5(r.round() as i32), quant5(g.round() as i32), quant5(b.round() as i32)],
        inten: best_i,
    }
}

pub fn build_endpoint_codebook_from_hist(
    freq: &[u32],
    max_clusters: usize,
    perceptual: bool,
    lloyd_iters: usize,
    final_lut: &mut [u16],
) -> Vec<EndpointEntry> {
    let mut items: Vec<WeightedVec4> = Vec::with_capacity(16384);
    for (packed, &w) in freq.iter().enumerate().take(MAX_PACKED_EP) {
        if w > 0 {
            items.push(WeightedVec4 {
                v: ep_to_vec(packed as u32, perceptual),
                w,
                packed: packed as u32,
            });
        }
    }

    let n_unique = items.len();
    if n_unique == 0 {
        return vec![EndpointEntry { color5: [0, 0, 0], inten: 0 }];
    }
    let k = max_clusters.min(n_unique).max(1);

    if n_unique <= k {
        let mut codebook: Vec<EndpointEntry> = Vec::with_capacity(n_unique);
        for (i, it) in items.iter().enumerate() {
            let (c, inten) = unpack_endpoint(it.packed);
            codebook.push(EndpointEntry { color5: c, inten });
            final_lut[it.packed as usize] = i as u16;
        }
        let (codebook, remap) = sort_endpoint_codebook(codebook);
        for it in &items {
            final_lut[it.packed as usize] = remap[final_lut[it.packed as usize] as usize];
        }
        return codebook;
    }

    // 2. Variance-splitting weighted median cut
    struct BoxRange {
        start: usize,
        end: usize,
        var: f64,
        axis: usize,
        centroid: [f32; 4],
    }

    let compute_box = |slice: &[WeightedVec4], start: usize, end: usize| -> BoxRange {
        let mut sw = 0.0f64;
        let mut m = [0.0f64; 4];
        for it in &slice[start..end] {
            let w = it.w as f64;
            sw += w;
            m[0] += it.v[0] as f64 * w;
            m[1] += it.v[1] as f64 * w;
            m[2] += it.v[2] as f64 * w;
            m[3] += it.v[3] as f64 * w;
        }
        let inv = if sw > 0.0 { 1.0 / sw } else { 1.0 };
        let c = [
            (m[0] * inv) as f32,
            (m[1] * inv) as f32,
            (m[2] * inv) as f32,
            (m[3] * inv) as f32,
        ];
        let mut v = [0.0f64; 4];
        for it in &slice[start..end] {
            let w = it.w as f64;
            for d in 0..4 {
                let diff = it.v[d] as f64 - c[d] as f64;
                v[d] += diff * diff * w;
            }
        }
        let mut best_axis = 0;
        let mut best_var = v[0];
        for d in 1..4 {
            if v[d] > best_var {
                best_var = v[d];
                best_axis = d;
            }
        }
        let total_var = if end - start > 1 { v[0] + v[1] + v[2] + v[3] } else { -1.0 };
        BoxRange { start, end, var: total_var, axis: best_axis, centroid: c }
    };

    struct HeapBox(BoxRange);
    impl Eq for HeapBox {}
    impl PartialEq for HeapBox {
        fn eq(&self, other: &Self) -> bool { self.0.var == other.0.var }
    }
    impl Ord for HeapBox {
        fn cmp(&self, other: &Self) -> Ordering {
            self.0.var.partial_cmp(&other.0.var).unwrap_or(Ordering::Equal)
        }
    }
    impl PartialOrd for HeapBox {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.cmp(other)) }
    }

    let mut heap = BinaryHeap::with_capacity(k);
    heap.push(HeapBox(compute_box(&items, 0, n_unique)));

    while heap.len() < k {
        let Some(HeapBox(b)) = heap.pop() else { break };
        if b.end - b.start <= 1 || b.var <= 0.0 {
            heap.push(HeapBox(b));
            break;
        }
        let axis = b.axis;
        let split_val = b.centroid[axis];
        let sub = &mut items[b.start..b.end];
        let mut left = 0usize;
        let mut right = sub.len();
        while left < right {
            if sub[left].v[axis] <= split_val {
                left += 1;
            } else {
                right -= 1;
                sub.swap(left, right);
            }
        }
        let mid = if left == 0 || left == sub.len() {
            sub.sort_unstable_by(|a, c| a.v[axis].partial_cmp(&c.v[axis]).unwrap_or(Ordering::Equal));
            sub.len() / 2
        } else {
            left
        };
        let split_idx = b.start + mid;
        heap.push(HeapBox(compute_box(&items, b.start, split_idx)));
        heap.push(HeapBox(compute_box(&items, split_idx, b.end)));
    }

    let boxes: Vec<BoxRange> = heap.into_iter().map(|h| h.0).collect();
    let num_c = boxes.len();
    let mut centers: Vec<[f32; 4]> = boxes.iter().map(|b| b.centroid).collect();
    let mut assign = vec![0u16; n_unique];
    for (ci, b) in boxes.iter().enumerate() {
        for idx in b.start..b.end {
            assign[idx] = ci as u16;
        }
    }

    // 3. Fast weighted Lloyd iterations on unique endpoints (tiny: ~10-40K entries!)
    let mut sums = vec![[0.0f64; 4]; num_c];
    let mut wsums = vec![0.0f64; num_c];
    for _iter in 0..lloyd_iters {
        let n_coarse = 32.min(num_c);
        let mut coarse_c = Vec::with_capacity(n_coarse);
        for c in 0..n_coarse {
            coarse_c.push(centers[(c * num_c) / n_coarse]);
        }
        let mut buckets: Vec<Vec<u16>> = vec![Vec::new(); n_coarse];
        for (ci, cv) in centers.iter().enumerate() {
            let mut bc = 0;
            let mut bd = f32::MAX;
            for (cc, cvec) in coarse_c.iter().enumerate() {
                let d = dist2_4(cv, cvec);
                if d < bd { bd = d; bc = cc; }
            }
            buckets[bc].push(ci as u16);
        }

        let mut changed = 0usize;
        for (idx, it) in items.iter().enumerate() {
            let mut best_ci = assign[idx] as usize;
            let mut best_d = dist2_4(&it.v, &centers[best_ci]);
            let (mut b0, mut d0) = (0usize, f32::MAX);
            let (mut b1, mut d1) = (0usize, f32::MAX);
            let (mut b2, mut d2) = (0usize, f32::MAX);
            for (cc, cvec) in coarse_c.iter().enumerate() {
                let d = dist2_4(&it.v, cvec);
                if d < d0 { b2 = b1; d2 = d1; b1 = b0; d1 = d0; b0 = cc; d0 = d; }
                else if d < d1 { b2 = b1; d2 = d1; b1 = cc; d1 = d; }
                else if d < d2 { b2 = cc; d2 = d; }
            }
            for &b in &[b0, b1, b2] {
                for &ci in &buckets[b] {
                    let d = dist2_4(&it.v, &centers[ci as usize]);
                    if d < best_d {
                        best_d = d;
                        best_ci = ci as usize;
                    }
                }
            }
            if best_ci != assign[idx] as usize {
                assign[idx] = best_ci as u16;
                changed += 1;
            }
        }

        for s in &mut sums { *s = [0.0; 4]; }
        wsums.fill(0.0);
        for (idx, it) in items.iter().enumerate() {
            let ci = assign[idx] as usize;
            let w = it.w as f64;
            wsums[ci] += w;
            sums[ci][0] += it.v[0] as f64 * w;
            sums[ci][1] += it.v[1] as f64 * w;
            sums[ci][2] += it.v[2] as f64 * w;
            sums[ci][3] += it.v[3] as f64 * w;
        }
        for ci in 0..num_c {
            if wsums[ci] > 0.0 {
                let inv = 1.0 / wsums[ci];
                centers[ci] = [
                    (sums[ci][0] * inv) as f32,
                    (sums[ci][1] * inv) as f32,
                    (sums[ci][2] * inv) as f32,
                    (sums[ci][3] * inv) as f32,
                ];
            }
        }
        if changed * 200 < n_unique {
            break;
        }
    }

    let codebook: Vec<EndpointEntry> = centers
        .iter()
        .map(|&c| centroid_to_endpoint(c, perceptual))
        .collect();
    let (codebook, remap) = sort_endpoint_codebook(codebook);
    for (idx, it) in items.iter().enumerate() {
        final_lut[it.packed as usize] = remap[assign[idx] as usize];
    }
    codebook
}

pub fn cluster_endpoints(
    block_eps: &[u32],
    max_clusters: usize,
    perceptual: bool,
    lloyd_iters: usize,
) -> (Vec<EndpointEntry>, Vec<u16>) {
    // 1. Flat 1 MiB histogram over all 2^18 = 262,144 possible (r5,g5,b5,inten) endpoints!
    let mut freq = vec![0u32; MAX_PACKED_EP];
    for &ep in block_eps {
        let idx = (ep as usize) & (MAX_PACKED_EP - 1);
        freq[idx] = freq[idx].saturating_add(1);
    }
    let mut final_lut = vec![0u16; MAX_PACKED_EP];
    let codebook = build_endpoint_codebook_from_hist(&freq, max_clusters, perceptual, lloyd_iters, &mut final_lut);
    drop(freq);

    let mut out_idx = vec![0u16; block_eps.len()];
    for (i, &ep) in block_eps.iter().enumerate() {
        out_idx[i] = final_lut[(ep as usize) & (MAX_PACKED_EP - 1)];
    }
    (codebook, out_idx)
}

fn sort_endpoint_codebook(codebook: Vec<EndpointEntry>) -> (Vec<EndpointEntry>, Vec<u16>) {
    let n = codebook.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by_key(|&i| {
        let e = codebook[i];
        let mut code = 0u32;
        for bit in 0..5 {
            code |= (((e.color5[1] >> bit) & 1) as u32) << (bit * 3 + 2);
            code |= (((e.color5[0] >> bit) & 1) as u32) << (bit * 3 + 1);
            code |= (((e.color5[2] >> bit) & 1) as u32) << (bit * 3);
        }
        (code << 3) | (e.inten as u32)
    });
    let mut new_cb = Vec::with_capacity(n);
    let mut remap = vec![0u16; n];
    for (new_i, &old_i) in order.iter().enumerate() {
        new_cb.push(codebook[old_i]);
        remap[old_i] = new_i as u16;
    }
    (new_cb, remap)
}

/// Convert packed 16x2-bit selector pattern into continuous [-1..1]^16 vector for accurate k-means.
#[inline(always)]
fn sel_to_vec(s: u32) -> [f32; 16] {
    let mut v = [0.0f32; 16];
    let mut x = s;
    for i in 0..16 {
        v[i] = SEL_POS[(x & 3) as usize];
        x >>= 2;
    }
    v
}

#[inline(always)]
fn vec_to_sel(v: &[f32; 16]) -> u32 {
    let mut s = 0u32;
    for i in 0..16 {
        let val = v[i];
        let idx: u32 = if val < -0.65 {
            0
        } else if val < 0.0 {
            1
        } else if val < 0.65 {
            2
        } else {
            3
        };
        s |= idx << (i * 2);
    }
    s
}

/// Build a contrast-weighted selector codebook directly from a stratified `(ep, sel)` sample!
/// Shared by both CPU `cluster_selectors` and the WebGPU fast path.
pub fn build_selector_codebook_from_sample(
    sample_eps: &[u32],
    sample_sels: &[u32],
    max_selectors: usize,
) -> Vec<u32> {
    let k = max_selectors.min(1024).max(16);
    let mut freq: FxMap<u32, u64> = FxMap::with_capacity_and_hasher(sample_sels.len().min(65536).max(64), Default::default());
    for i in 0..sample_sels.len() {
        let inten = ((sample_eps[i] >> 15) & 7) as usize;
        let hi = INTEN_TABLES[inten][3] as u64;
        let w = (hi * hi) / 16 + 1;
        *freq.entry(sample_sels[i]).or_insert(0) += w;
    }
    for flat in [0x0000_0000u32, 0x5555_5555u32, 0xAAAA_AAAAu32, 0xFFFF_FFFFu32] {
        freq.entry(flat).or_insert(1000);
    }

    if freq.len() <= k {
        let mut cb: Vec<u32> = freq.keys().copied().collect();
        cb.sort_unstable();
        return cb;
    }

    let mut ranked: Vec<(u32, u64)> = freq.into_iter().collect();
    ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1));

    let exact_keep = (k / 3).min(ranked.len());
    let mut cb: Vec<u32> = Vec::with_capacity(k);
    let mut cb_therm: Vec<u64> = Vec::with_capacity(k);
    for &(sel, _) in &ranked[..exact_keep] {
        cb.push(sel);
        cb_therm.push(sel_to_therm(sel));
    }
    let pool_end = ranked.len().min(k * 6);
    if cb.len() < k && pool_end > exact_keep {
        let pool = &ranked[exact_keep..pool_end];
        let pool_therm: Vec<u64> = pool.iter().map(|&(ps, _)| sel_to_therm(ps)).collect();
        let mut min_dist = vec![u32::MAX; pool.len()];
        for &ct in &cb_therm {
            for (pi, &pt) in pool_therm.iter().enumerate() {
                let d = therm_dist(pt, ct);
                if d < min_dist[pi] { min_dist[pi] = d; }
            }
        }
        while cb.len() < k {
            let mut best_pi = 0;
            let mut best_score = 0.0f32;
            for (pi, &(_, w)) in pool.iter().enumerate() {
                if min_dist[pi] == 0 { continue; }
                let score = (min_dist[pi] as f32) * (w as f32).sqrt();
                if score > best_score {
                    best_score = score;
                    best_pi = pi;
                }
            }
            if best_score == 0.0 { break; }
            let picked = pool[best_pi].0;
            let picked_t = pool_therm[best_pi];
            cb.push(picked);
            cb_therm.push(picked_t);
            min_dist[best_pi] = 0;
            for (pi, &pt) in pool_therm.iter().enumerate() {
                let d = therm_dist(pt, picked_t);
                if d < min_dist[pi] { min_dist[pi] = d; }
            }
        }
    }

    let polish_n = ranked.len().min(16384);
    let mut sums = vec![[0.0f32; 16]; cb.len()];
    let mut wsums = vec![0.0f32; cb.len()];
    for _it in 0..2 {
        for s in &mut sums { *s = [0.0; 16]; }
        wsums.fill(0.0);
        for &(sel, w) in &ranked[..polish_n] {
            let st = sel_to_therm(sel);
            let mut best_ci = 0;
            let mut best_d = u32::MAX;
            for (ci, &ct) in cb_therm.iter().enumerate() {
                let d = therm_dist(st, ct);
                if d < best_d {
                    best_d = d;
                    best_ci = ci;
                    if d == 0 { break; }
                }
            }
            let v = sel_to_vec(sel);
            let wf = w as f32;
            wsums[best_ci] += wf;
            for d in 0..16 {
                sums[best_ci][d] += v[d] * wf;
            }
        }
        for (ci, slot) in cb.iter_mut().enumerate() {
            if wsums[ci] > 0.0 {
                let inv = 1.0 / wsums[ci];
                let mut mean = [0.0f32; 16];
                for d in 0..16 { mean[d] = sums[ci][d] * inv; }
                *slot = vec_to_sel(&mean);
                cb_therm[ci] = sel_to_therm(*slot);
            }
        }
    }

    cb.sort_unstable();
    cb.dedup();
    cb
}

/// Ultra-fast contrast-weighted selector codebook builder using 48-bit thermometer codes!
pub fn cluster_selectors(
    block_sels: &[u32],
    block_eps: &[u32],
    max_selectors: usize,
) -> (Vec<u32>, Vec<u16>) {
    let n = block_sels.len();
    let max_samples = 65_536usize.min(n);
    let stride = (n / max_samples).max(1);
    let mut s_eps = Vec::with_capacity(max_samples + 4);
    let mut s_sels = Vec::with_capacity(max_samples + 4);
    let mut i = 0;
    while i < n {
        s_eps.push(block_eps[i]);
        s_sels.push(block_sels[i]);
        i += stride;
    }
    let cb = build_selector_codebook_from_sample(&s_eps, &s_sels, max_selectors);
    let cb_therm: Vec<u64> = cb.iter().map(|&s| sel_to_therm(s)).collect();

    // Flat contiguous coarse buckets (zero indirection!) + 2-way 32K set-associative cache + prev_s fast path!
    let cb_len = cb.len();
    let num_coarse = 24.min(cb_len);
    let coarse_t: Vec<u64> = (0..num_coarse).map(|c| cb_therm[(c * cb_len) / num_coarse]).collect();
    let mut buckets: Vec<Vec<u16>> = vec![Vec::new(); num_coarse];
    for (ci, &st) in cb_therm.iter().enumerate() {
        let mut bc = 0;
        let mut bd = u32::MAX;
        for (c, &ct) in coarse_t.iter().enumerate() {
            let d = therm_dist(st, ct);
            if d < bd { bd = d; bc = c; }
        }
        buckets[bc].push(ci as u16);
    }

    let mut flat_therm = Vec::with_capacity(cb_len);
    let mut flat_ci = Vec::with_capacity(cb_len);
    let mut bucket_ofs = Vec::with_capacity(num_coarse + 1);
    for b in &buckets {
        bucket_ofs.push(flat_therm.len());
        for &ci in b {
            flat_therm.push(cb_therm[ci as usize]);
            flat_ci.push(ci);
        }
    }
    bucket_ofs.push(flat_therm.len());

    const CACHE_SETS: usize = 1 << 15; // 32,768 2-way sets = 65,536 entries (~384 KiB, fits in L2!)
    const EMPTY_KEY: u32 = u32::MAX;
    let mut cache_k0 = vec![EMPTY_KEY; CACHE_SETS];
    let mut cache_v0 = vec![0u16; CACHE_SETS];
    let mut cache_k1 = vec![EMPTY_KEY; CACHE_SETS];
    let mut cache_v1 = vec![0u16; CACHE_SETS];
    let flat3_ci = cb.iter().position(|&x| x == u32::MAX).map(|i| i as u16);
    let mut out = vec![0u16; n];
    let mut prev_s = 0u32;
    let mut prev_ci = {
        let st = sel_to_therm(0);
        let mut best_ci = 0u16;
        let mut best_d = u32::MAX;
        for (ci, &ct) in cb_therm.iter().enumerate() {
            let d = therm_dist(st, ct);
            if d < best_d { best_d = d; best_ci = ci as u16; if d == 0 { break; } }
        }
        best_ci
    };
    for (bi, &s) in block_sels.iter().enumerate() {
        if s == prev_s {
            out[bi] = prev_ci;
            continue;
        }
        if s == EMPTY_KEY {
            if let Some(ci) = flat3_ci {
                prev_s = s;
                prev_ci = ci;
                out[bi] = ci;
                continue;
            }
        }
        let slot = (s.wrapping_mul(0x9E37_79B1) >> 17) as usize;
        if s != EMPTY_KEY {
            if cache_k0[slot] == s {
                let ci = cache_v0[slot];
                prev_s = s;
                prev_ci = ci;
                out[bi] = ci;
                continue;
            }
            if cache_k1[slot] == s {
                let ci = cache_v1[slot];
                // Promote hit to way 0
                cache_k1[slot] = cache_k0[slot];
                cache_v1[slot] = cache_v0[slot];
                cache_k0[slot] = s;
                cache_v0[slot] = ci;
                prev_s = s;
                prev_ci = ci;
                out[bi] = ci;
                continue;
            }
        }
        let st = sel_to_therm(s);
        let (mut c0, mut d0) = (0usize, u32::MAX);
        let (mut c1, mut d1) = (0usize, u32::MAX);
        for (c, &ct) in coarse_t.iter().enumerate() {
            let d = therm_dist(st, ct);
            if d < d0 { c1 = c0; d1 = d0; c0 = c; d0 = d; }
            else if d < d1 { c1 = c; d1 = d; }
        }
        let mut best_ci = 0u16;
        let mut best_d = u32::MAX;
        let s0 = bucket_ofs[c0];
        let e0 = bucket_ofs[c0 + 1];
        for p in s0..e0 {
            let d = therm_dist(st, unsafe { *flat_therm.get_unchecked(p) });
            if d < best_d {
                best_d = d;
                best_ci = unsafe { *flat_ci.get_unchecked(p) };
                if d == 0 { break; }
            }
        }
        if best_d > 1 && c1 != c0 {
            let s1 = bucket_ofs[c1];
            let e1 = bucket_ofs[c1 + 1];
            for p in s1..e1 {
                let d = therm_dist(st, unsafe { *flat_therm.get_unchecked(p) });
                if d < best_d {
                    best_d = d;
                    best_ci = unsafe { *flat_ci.get_unchecked(p) };
                    if d == 0 { break; }
                }
            }
        }
        if s != EMPTY_KEY {
            cache_k1[slot] = cache_k0[slot];
            cache_v1[slot] = cache_v0[slot];
            cache_k0[slot] = s;
            cache_v0[slot] = best_ci;
        }
        prev_s = s;
        prev_ci = best_ci;
        out[bi] = best_ci;
    }

    (cb, out)
}
