//! 30-bit 3D Morton Code (Z-order space-filling curve) + Parallel 3-pass 10-bit LSD Radix Sort
//! + Karras LBVH k-way (`branch_factor=4`) spatial partitioner + exact Z-up `boundingVolume.box`.

/// 3D axis-aligned bounding box in glTF right-handed Y-up space.
#[derive(Clone, Copy, Debug)]
pub struct Bounds3 {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Default for Bounds3 {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Bounds3 {
    pub const EMPTY: Self = Self {
        min: [f32::INFINITY; 3],
        max: [f32::NEG_INFINITY; 3],
    };

    #[inline]
    pub fn is_valid(&self) -> bool {
        self.min[0].is_finite()
    }

    #[inline]
    pub fn expand_point(&mut self, p: [f32; 3]) {
        if p[0] < self.min[0] { self.min[0] = p[0]; }
        if p[1] < self.min[1] { self.min[1] = p[1]; }
        if p[2] < self.min[2] { self.min[2] = p[2]; }
        if p[0] > self.max[0] { self.max[0] = p[0]; }
        if p[1] > self.max[1] { self.max[1] = p[1]; }
        if p[2] > self.max[2] { self.max[2] = p[2]; }
    }

    #[inline]
    pub fn union(&self, other: &Self) -> Self {
        Self {
            min: [
                self.min[0].min(other.min[0]),
                self.min[1].min(other.min[1]),
                self.min[2].min(other.min[2]),
            ],
            max: [
                self.max[0].max(other.max[0]),
                self.max[1].max(other.max[1]),
                self.max[2].max(other.max[2]),
            ],
        }
    }

    #[inline]
    pub fn max_extent(&self) -> f64 {
        if !self.is_valid() {
            return 0.0;
        }
        let dx = (self.max[0] as f64) - (self.min[0] as f64);
        let dy = (self.max[1] as f64) - (self.min[1] as f64);
        let dz = (self.max[2] as f64) - (self.min[2] as f64);
        dx.max(dy).max(dz)
    }

    #[inline]
    pub fn diagonal(&self) -> f64 {
        if !self.is_valid() {
            return 0.0;
        }
        let dx = (self.max[0] as f64) - (self.min[0] as f64);
        let dy = (self.max[1] as f64) - (self.min[1] as f64);
        let dz = (self.max[2] as f64) - (self.min[2] as f64);
        (dx * dx + dy * dy + dz * dz).sqrt()
    }

    /// Convert glTF Y-up bounds to a 3D Tiles 1.1 Z-up `boundingVolume.box` (`[cx, cy, cz, hx, 0, 0, 0, hy, 0, 0, 0, hz]`).
    ///
    /// Per the 3D Tiles 1.1 specification, glTF tiles are automatically rotated Y-up -> Z-up:
    /// `(x, y, z)_gltf -> (x, -z, y)_3dtiles`.
    /// `pad_factor` covers quantization / Draco rounding so every decoded vertex stays strictly inside the box.
    pub fn to_zup_box(&self, pad_factor: f64) -> [f64; 12] {
        if !self.is_valid() {
            return [0.0, 0.0, 0.0, 1e-6, 0.0, 0.0, 0.0, 1e-6, 0.0, 0.0, 0.0, 1e-6];
        }
        let min_x = self.min[0] as f64;
        let min_y = self.min[1] as f64;
        let min_z = self.min[2] as f64;
        let max_x = self.max[0] as f64;
        let max_y = self.max[1] as f64;
        let max_z = self.max[2] as f64;

        let cx = (min_x + max_x) * 0.5;
        let cy = -(min_z + max_z) * 0.5;
        let cz = (min_y + max_y) * 0.5;
        let pad = (self.max_extent() * pad_factor).max(1e-6);
        let hx = (max_x - min_x) * 0.5 + pad;
        let hy = (max_z - min_z) * 0.5 + pad;
        let hz = (max_y - min_y) * 0.5 + pad;
        [cx, cy, cz, hx, 0.0, 0.0, 0.0, hy, 0.0, 0.0, 0.0, hz]
    }
}

/// Expand a 10-bit integer into 30 bits by inserting 2 zeros between every bit.
#[inline]
pub fn expand_bits_10(v: u32) -> u32 {
    let mut x = v & 0x3ff;
    x = (x | (x << 16)) & 0x0300_00ff;
    x = (x | (x << 8)) & 0x0300_f00f;
    x = (x | (x << 4)) & 0x030c_30c3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

/// Compute a 30-bit 3D Morton code from normalized 10-bit coordinates `(ix, iy, iz) in 0..=1023`.
#[inline]
pub fn morton_code_30(ix: u32, iy: u32, iz: u32) -> u32 {
    expand_bits_10(ix) | (expand_bits_10(iy) << 1) | (expand_bits_10(iz) << 2)
}

/// Packed Morton key + triangle index (`u64`: upper 32 bits = 30-bit Morton code, lower 32 bits = tri index).
/// Keeping the Morton code right next to the triangle index eliminates ALL random gather reads
/// during the 3-pass LSD radix sort (massive L1/L2 cache win on 20M triangles!).
#[inline]
fn pack_key(code: u32, tri_idx: u32) -> u64 {
    ((code as u64) << 32) | (tri_idx as u64)
}

#[inline]
fn key_code(k: u64) -> u32 {
    (k >> 32) as u32
}

#[inline]
fn key_tri(k: u64) -> u32 {
    k as u32
}

/// 3-pass 10-bit LSD radix sort on packed `(morton30 << 32 | tri_idx)` pairs.
/// Parallelized with `std::thread::scope` on native targets (sequential on `wasm32`).
pub fn radix_sort_morton_pairs(mut src: Vec<u64>, threads: usize) -> Vec<u64> {
    let n = src.len();
    if n <= 1 {
        return src;
    }

    let mut dst = vec![0u64; n];

    #[cfg(not(target_arch = "wasm32"))]
    let n_threads = if threads > 0 {
        threads
    } else {
        std::thread::available_parallelism()
            .map(|x| x.get())
            .unwrap_or(1)
    }
    .min(16);
    #[cfg(target_arch = "wasm32")]
    let n_threads = {
        let _ = threads;
        1usize
    };

    if n_threads <= 1 || n < 131_072 {
        let mut hist = [0usize; 1024];
        for pass in 0..3 {
            let shift = 32 + pass * 10;
            hist.fill(0);
            for &k in &src {
                hist[((k >> shift) & 0x3ff) as usize] += 1;
            }
            let mut sum = 0usize;
            for h in &mut hist {
                let c = *h;
                *h = sum;
                sum += c;
            }
            for &k in &src {
                let b = ((k >> shift) & 0x3ff) as usize;
                let pos = hist[b];
                hist[b] = pos + 1;
                dst[pos] = k;
            }
            std::mem::swap(&mut src, &mut dst);
        }
        return src;
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let chunk_size = (n + n_threads - 1) / n_threads;
        for pass in 0..3 {
            let shift = 32 + pass * 10;

            // Phase 1: Per-thread 1024-bucket histogram.
            let mut thread_hists: Vec<[usize; 1024]> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_threads);
                for chunk in src.chunks(chunk_size) {
                    handles.push(s.spawn(move || {
                        let mut h = [0usize; 1024];
                        for &k in chunk {
                            h[((k >> shift) & 0x3ff) as usize] += 1;
                        }
                        h
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

            // Phase 2: Compute global exclusive prefix offsets per (bucket, thread).
            let active_threads = thread_hists.len();
            let mut sum = 0usize;
            for b in 0..1024 {
                for th in 0..active_threads {
                    let c = thread_hists[th][b];
                    thread_hists[th][b] = sum;
                    sum += c;
                }
            }

            // Phase 3: Parallel scatter into `dst` (every thread writes to strictly disjoint ranges!).
            let dst_addr = dst.as_mut_ptr() as usize;
            std::thread::scope(|s| {
                for (chunk, mut offsets) in src.chunks(chunk_size).zip(thread_hists.into_iter()) {
                    s.spawn(move || {
                        let dst_ptr = dst_addr as *mut u64;
                        for &k in chunk {
                            let b = ((k >> shift) & 0x3ff) as usize;
                            let pos = offsets[b];
                            offsets[b] = pos + 1;
                            // SAFETY: Prefix-sum offsets partition `0..n` into strictly disjoint
                            // write ranges across threads and buckets, all within `0..n`.
                            unsafe {
                                *dst_ptr.add(pos) = k;
                            }
                        }
                    });
                }
            });

            std::mem::swap(&mut src, &mut dst);
        }
    }

    src
}

/// Karras LBVH binary split: finds the exact highest differing Morton bit boundary inside `[start, end)`.
/// Guards against severely skewed bit splits (>85%/15%) by falling back to the balanced midpoint
/// so sibling tile sizes and root `geometricError` stay tight.
#[inline]
fn find_morton_split(pairs: &[u64], start: usize, end: usize) -> usize {
    let first = key_code(pairs[start]);
    let last = key_code(pairs[end - 1]);
    let count = end - start;
    if first == last || count < 8 {
        return (start + end) >> 1;
    }
    let common_prefix = (first ^ last).leading_zeros();
    let mut lo = start;
    let mut hi = end - 1;
    while hi - lo > 1 {
        let mid = (lo + hi) >> 1;
        if (first ^ key_code(pairs[mid])).leading_zeros() > common_prefix {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let left_count = hi - start;
    let min_side = (count * 3) / 10; // keep sibling balance within 30%/70% for compact depth & tight rErr
    if left_count < min_side || (count - left_count) < min_side {
        (start + end) >> 1
    } else {
        hi
    }
}

/// Options for building the spatial LBVH.
#[derive(Clone, Copy, Debug)]
pub struct BvhOptions {
    pub max_leaf_triangles: usize,
    pub max_depth: usize,
    pub min_split_triangles: usize,
    pub branch_factor: usize,
    pub threads: usize,
}

impl Default for BvhOptions {
    fn default() -> Self {
        Self {
            max_leaf_triangles: 200_000,
            max_depth: 8,
            min_split_triangles: 64,
            branch_factor: 4,
            threads: 0,
        }
    }
}

/// A single node in the flattened LBVH tree.
#[derive(Clone, Debug)]
pub struct BvhNode {
    pub id: usize,
    pub parent: Option<usize>,
    pub child_index: usize,
    pub name: String,
    pub depth: usize,
    pub is_leaf: bool,
    pub start: usize,
    pub end: usize,
    pub children: Vec<usize>,
}

/// Reference to a source primitive's positions and triangle indices for BVH construction.
pub struct BvhPrimRef<'a> {
    pub positions: &'a [[f32; 3]],
    pub indices: &'a [u32],
}

/// Flattened LBVH result ready for parallel bottom-up HLOD execution.
pub struct SpatialBvh {
    pub nodes: Vec<BvhNode>,
    pub root_id: usize,
    pub leaf_ids: Vec<usize>,
    pub max_depth: usize,
    /// Sorted global triangle order.
    pub tri_order: Vec<u32>,
    /// Global triangle -> `(prim_idx, local_tri_idx)` lookup via prefix sums (`prim_tri_offsets`).
    pub prim_tri_offsets: Vec<u32>,
}

impl SpatialBvh {
    /// Map a global triangle index to `(prim_idx, local_tri_idx)` in O(log P) (P is usually 1..16!).
    #[inline]
    pub fn resolve_tri(&self, global_tri: u32) -> (usize, u32) {
        let p = match self.prim_tri_offsets.binary_search(&global_tri) {
            Ok(i) => i,
            Err(i) => i - 1,
        };
        (p, global_tri - self.prim_tri_offsets[p])
    }
}

/// Build a 30-bit Morton LBVH with k-way (`branch_factor=4`) partitioning.
pub fn build_spatial_bvh(prims: &[BvhPrimRef<'_>], opts: BvhOptions) -> SpatialBvh {
    let mut prim_tri_offsets = Vec::with_capacity(prims.len() + 1);
    let mut total_tris = 0usize;
    for p in prims {
        prim_tri_offsets.push(total_tris as u32);
        total_tris += p.indices.len() / 3;
    }
    prim_tri_offsets.push(total_tris as u32);

    if total_tris == 0 {
        let root = BvhNode {
            id: 0,
            parent: None,
            child_index: 0,
            name: "r".to_string(),
            depth: 0,
            is_leaf: true,
            start: 0,
            end: 0,
            children: Vec::new(),
        };
        return SpatialBvh {
            nodes: vec![root],
            root_id: 0,
            leaf_ids: vec![0],
            max_depth: 0,
            tri_order: Vec::new(),
            prim_tri_offsets,
        };
    }

    // Fast path: fits in a single leaf tile — skip centroid & Morton sort completely!
    if total_tris <= opts.max_leaf_triangles || total_tris < opts.min_split_triangles {
        let tri_order: Vec<u32> = (0..total_tris as u32).collect();
        let root = BvhNode {
            id: 0,
            parent: None,
            child_index: 0,
            name: "r".to_string(),
            depth: 0,
            is_leaf: true,
            start: 0,
            end: total_tris,
            children: Vec::new(),
        };
        return SpatialBvh {
            nodes: vec![root],
            root_id: 0,
            leaf_ids: vec![0],
            max_depth: 0,
            tri_order,
            prim_tri_offsets,
        };
    }

    // Step 1: Compute triangle centroids & global centroid bounds (parallel natively).
    let mut centroids: Vec<[f32; 3]> = vec![[0.0; 3]; total_tris];
    let global_bounds = compute_centroids_and_bounds(prims, &prim_tri_offsets, &mut centroids, opts.threads);

    // Step 2: Generate packed `(morton30 << 32 | tri_idx)` keys (parallel natively).
    let span_x = global_bounds.max[0] - global_bounds.min[0];
    let span_y = global_bounds.max[1] - global_bounds.min[1];
    let span_z = global_bounds.max[2] - global_bounds.min[2];
    let has_extent = span_x.max(span_y).max(span_z) > 1e-12;

    let pairs = if has_extent {
        let pairs = compute_morton_pairs(&centroids, global_bounds, opts.threads);
        drop(centroids); // Free 240 MB on 20M tris before radix sort!
        radix_sort_morton_pairs(pairs, opts.threads)
    } else {
        drop(centroids);
        (0..total_tris as u32).map(|t| pack_key(0, t)).collect()
    };

    // Step 3: Build k-way Karras LBVH tree.
    let target_branch = opts.branch_factor.clamp(2, 8);
    let mut nodes: Vec<BvhNode> = Vec::with_capacity((total_tris / opts.max_leaf_triangles.max(1)) * 2 + 4);

    fn partition_morton_kway(
        pairs: &[u64],
        start: usize,
        end: usize,
        k: usize,
        has_extent: bool,
        opts: BvhOptions,
    ) -> Vec<(usize, usize)> {
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(k);
        ranges.push((start, end));
        while ranges.len() < k {
            let mut best_idx: Option<usize> = None;
            let mut best_count = opts.min_split_triangles.saturating_sub(1);
            for (i, &(s, e)) in ranges.iter().enumerate() {
                let c = e - s;
                if c > best_count {
                    best_count = c;
                    best_idx = Some(i);
                }
            }
            let Some(idx) = best_idx else { break };
            let (s, e) = ranges[idx];
            let mid = if has_extent {
                find_morton_split(pairs, s, e)
            } else {
                (s + e) >> 1
            };
            if mid <= s || mid >= e {
                break;
            }
            ranges[idx] = (s, mid);
            ranges.insert(idx + 1, (mid, e));
        }

        // Coalesce adjacent tiny ranges whose merged size still fits within max_leaf_triangles.
        let min_balanced = opts.min_split_triangles.max(opts.max_leaf_triangles / 5);
        let mut i = 0;
        while i + 1 < ranges.len() {
            let a = ranges[i];
            let b = ranges[i + 1];
            let ac = a.1 - a.0;
            let bc = b.1 - b.0;
            if (ac < min_balanced || bc < min_balanced) && ac + bc <= opts.max_leaf_triangles {
                ranges[i] = (a.0, b.1);
                ranges.remove(i + 1);
                if i > 0 {
                    i -= 1;
                }
            } else {
                i += 1;
            }
        }
        ranges
    }

    struct TempNode {
        start: usize,
        end: usize,
        is_leaf: bool,
        children: Vec<TempNode>,
    }

    fn split_recursive(
        pairs: &[u64],
        start: usize,
        end: usize,
        depth: usize,
        target_branch: usize,
        has_extent: bool,
        opts: BvhOptions,
    ) -> TempNode {
        let count = end - start;
        if count <= opts.max_leaf_triangles
            || depth >= opts.max_depth
            || count < opts.min_split_triangles
        {
            return TempNode {
                start,
                end,
                is_leaf: true,
                children: Vec::new(),
            };
        }
        let needed = (count + opts.max_leaf_triangles - 1) / opts.max_leaf_triangles.max(1);
        let k = target_branch.min(needed.max(2));
        let ranges = partition_morton_kway(pairs, start, end, k, has_extent, opts);
        if ranges.len() <= 1 {
            return TempNode {
                start,
                end,
                is_leaf: true,
                children: Vec::new(),
            };
        }

        let raw_children: Vec<TempNode> = ranges
            .into_iter()
            .map(|(s, e)| split_recursive(pairs, s, e, depth + 1, target_branch, has_extent, opts))
            .collect();

        // Collapse adjacent tiny sibling leaves.
        let mut merged: Vec<TempNode> = Vec::with_capacity(raw_children.len());
        let tiny_thresh = opts.min_split_triangles.saturating_mul(4);
        for ch in raw_children {
            if let Some(prev) = merged.last_mut() {
                let pc = prev.end - prev.start;
                let cc = ch.end - ch.start;
                if prev.is_leaf
                    && ch.is_leaf
                    && pc + cc <= opts.max_leaf_triangles
                    && (pc < tiny_thresh || cc < tiny_thresh)
                {
                    prev.end = ch.end;
                    continue;
                }
            }
            merged.push(ch);
        }

        if merged.len() == 1 {
            return merged.pop().unwrap();
        }
        TempNode {
            start,
            end,
            is_leaf: false,
            children: merged,
        }
    }

    let root_tmp = split_recursive(&pairs, 0, total_tris, 0, target_branch, has_extent, opts);

    let mut leaf_ids = Vec::new();
    let mut max_depth = 0usize;

    fn flatten(
        tmp: TempNode,
        parent: Option<usize>,
        child_index: usize,
        name: String,
        depth: usize,
        nodes: &mut Vec<BvhNode>,
        leaf_ids: &mut Vec<usize>,
        max_depth: &mut usize,
    ) -> usize {
        let id = nodes.len();
        if depth > *max_depth {
            *max_depth = depth;
        }
        let is_leaf = tmp.is_leaf;
        nodes.push(BvhNode {
            id,
            parent,
            child_index,
            name: name.clone(),
            depth,
            is_leaf,
            start: tmp.start,
            end: tmp.end,
            children: Vec::with_capacity(tmp.children.len()),
        });
        if is_leaf {
            leaf_ids.push(id);
        } else {
            let mut child_ids = Vec::with_capacity(tmp.children.len());
            for (ci, ch) in tmp.children.into_iter().enumerate() {
                let cname = format!("{name}_{ci}");
                let cid = flatten(ch, Some(id), ci, cname, depth + 1, nodes, leaf_ids, max_depth);
                child_ids.push(cid);
            }
            nodes[id].children = child_ids;
        }
        id
    }

    let root_id = flatten(
        root_tmp,
        None,
        0,
        "r".to_string(),
        0,
        &mut nodes,
        &mut leaf_ids,
        &mut max_depth,
    );

    // Extract sorted tri_order from packed pairs.
    let tri_order: Vec<u32> = pairs.into_iter().map(key_tri).collect();

    SpatialBvh {
        nodes,
        root_id,
        leaf_ids,
        max_depth,
        tri_order,
        prim_tri_offsets,
    }
}

fn compute_centroids_and_bounds(
    prims: &[BvhPrimRef<'_>],
    offsets: &[u32],
    centroids: &mut [[f32; 3]],
    threads: usize,
) -> Bounds3 {
    let total_tris = centroids.len();
    #[cfg(not(target_arch = "wasm32"))]
    let n_threads = if threads > 0 {
        threads
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    }
    .min(16);
    #[cfg(target_arch = "wasm32")]
    let n_threads = {
        let _ = threads;
        1usize
    };

    if n_threads <= 1 || total_tris < 131_072 {
        let mut b = Bounds3::EMPTY;
        for (p_idx, p) in prims.iter().enumerate() {
            let start = offsets[p_idx] as usize;
            let tri_count = p.indices.len() / 3;
            let out = &mut centroids[start..start + tri_count];
            let pos = p.positions;
            let idx = p.indices;
            for t in 0..tri_count {
                let o = t * 3;
                let p0 = pos[idx[o] as usize];
                let p1 = pos[idx[o + 1] as usize];
                let p2 = pos[idx[o + 2] as usize];
                let c = [
                    (p0[0] + p1[0] + p2[0]) * (1.0 / 3.0),
                    (p0[1] + p1[1] + p2[1]) * (1.0 / 3.0),
                    (p0[2] + p1[2] + p2[2]) * (1.0 / 3.0),
                ];
                out[t] = c;
                b.expand_point(c);
            }
        }
        return b;
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let chunk_tris = (total_tris + n_threads - 1) / n_threads;
        let partial_bounds: Vec<Bounds3> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            let mut base = 0usize;
            for chunk in centroids.chunks_mut(chunk_tris) {
                let chunk_start = base;
                let chunk_len = chunk.len();
                base += chunk_len;
                handles.push(s.spawn(move || {
                    let mut lb = Bounds3::EMPTY;
                    let mut cur = chunk_start;
                    let chunk_end = chunk_start + chunk_len;
                    // Find starting prim via binary search.
                    let mut p_idx = match offsets.binary_search(&(cur as u32)) {
                        Ok(i) => i,
                        Err(i) => i - 1,
                    };
                    while cur < chunk_end && p_idx < prims.len() {
                        let p_start = offsets[p_idx] as usize;
                        let p_end = offsets[p_idx + 1] as usize;
                        let seg_end = chunk_end.min(p_end);
                        let pos = prims[p_idx].positions;
                        let idx = prims[p_idx].indices;
                        for g in cur..seg_end {
                            let lt = g - p_start;
                            let o = lt * 3;
                            let p0 = pos[idx[o] as usize];
                            let p1 = pos[idx[o + 1] as usize];
                            let p2 = pos[idx[o + 2] as usize];
                            let c = [
                                (p0[0] + p1[0] + p2[0]) * (1.0 / 3.0),
                                (p0[1] + p1[1] + p2[1]) * (1.0 / 3.0),
                                (p0[2] + p1[2] + p2[2]) * (1.0 / 3.0),
                            ];
                            chunk[g - chunk_start] = c;
                            lb.expand_point(c);
                        }
                        cur = seg_end;
                        p_idx += 1;
                    }
                    lb
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut g = Bounds3::EMPTY;
        for lb in partial_bounds {
            g = g.union(&lb);
        }
        g
    }
    #[cfg(target_arch = "wasm32")]
    unreachable!()
}

fn compute_morton_pairs(centroids: &[[f32; 3]], bounds: Bounds3, threads: usize) -> Vec<u64> {
    let n = centroids.len();
    let span_x = bounds.max[0] - bounds.min[0];
    let span_y = bounds.max[1] - bounds.min[1];
    let span_z = bounds.max[2] - bounds.min[2];
    let sx = if span_x > 1e-12 { 1023.0 / span_x } else { 0.0 };
    let sy = if span_y > 1e-12 { 1023.0 / span_y } else { 0.0 };
    let sz = if span_z > 1e-12 { 1023.0 / span_z } else { 0.0 };
    let min_x = bounds.min[0];
    let min_y = bounds.min[1];
    let min_z = bounds.min[2];

    let mut pairs = vec![0u64; n];

    #[cfg(not(target_arch = "wasm32"))]
    let n_threads = if threads > 0 {
        threads
    } else {
        std::thread::available_parallelism()
            .map(|x| x.get())
            .unwrap_or(1)
    }
    .min(16);
    #[cfg(target_arch = "wasm32")]
    let n_threads = {
        let _ = threads;
        1usize
    };

    if n_threads <= 1 || n < 131_072 {
        for (i, c) in centroids.iter().enumerate() {
            let ix = ((c[0] - min_x) * sx).clamp(0.0, 1023.0) as u32;
            let iy = ((c[1] - min_y) * sy).clamp(0.0, 1023.0) as u32;
            let iz = ((c[2] - min_z) * sz).clamp(0.0, 1023.0) as u32;
            pairs[i] = pack_key(morton_code_30(ix, iy, iz), i as u32);
        }
        return pairs;
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let chunk_size = (n + n_threads - 1) / n_threads;
        std::thread::scope(|s| {
            let mut base = 0usize;
            for (c_chunk, p_chunk) in centroids.chunks(chunk_size).zip(pairs.chunks_mut(chunk_size)) {
                let start = base;
                base += c_chunk.len();
                s.spawn(move || {
                    for (j, c) in c_chunk.iter().enumerate() {
                        let ix = ((c[0] - min_x) * sx).clamp(0.0, 1023.0) as u32;
                        let iy = ((c[1] - min_y) * sy).clamp(0.0, 1023.0) as u32;
                        let iz = ((c[2] - min_z) * sz).clamp(0.0, 1023.0) as u32;
                        p_chunk[j] = pack_key(morton_code_30(ix, iy, iz), (start + j) as u32);
                    }
                });
            }
        });
    }

    pairs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_radix_sort_morton_exact() {
        let n = 200_000usize;
        let mut pairs = Vec::with_capacity(n);
        let mut x = 0x1234_5678u32;
        for i in 0..n as u32 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let code = x & 0x3fff_ffff;
            pairs.push(pack_key(code, i));
        }
        let sorted = radix_sort_morton_pairs(pairs, 4);
        assert_eq!(sorted.len(), n);
        for w in sorted.windows(2) {
            assert!(key_code(w[0]) <= key_code(w[1]));
        }
        // Verify exact permutation of 0..n
        let mut seen = vec![false; n];
        for k in sorted {
            let t = key_tri(k) as usize;
            assert!(!seen[t]);
            seen[t] = true;
        }
    }

    #[test]
    fn test_zup_box_rotation() {
        // Y-up box: x in [1, 3], y in [2, 6], z in [-5, -1]
        // Z-up: (x, -z, y) -> x in [1, 3], y_zup in [1, 5], z_zup in [2, 6]
        // Centers: (2, 3, 4), Half-extents: (1, 2, 2) + pad
        let b = Bounds3 {
            min: [1.0, 2.0, -5.0],
            max: [3.0, 6.0, -1.0],
        };
        let bx = b.to_zup_box(0.0);
        assert!((bx[0] - 2.0).abs() < 1e-6);
        assert!((bx[1] - 3.0).abs() < 1e-6);
        assert!((bx[2] - 4.0).abs() < 1e-6);
        assert!((bx[3] - 1.0).abs() < 1e-4);
        assert!((bx[7] - 2.0).abs() < 1e-4);
        assert!((bx[11] - 2.0).abs() < 1e-4);
    }

    #[test]
    fn test_bvh_partition_covers_all_tris() {
        // 100x100 grid = 20,000 tris
        let mut pos = Vec::new();
        let mut idx = Vec::new();
        for y in 0..=100 {
            for x in 0..=100 {
                pos.push([x as f32, 0.0, y as f32]);
            }
        }
        for y in 0..100u32 {
            for x in 0..100u32 {
                let v0 = y * 101 + x;
                let v1 = v0 + 1;
                let v2 = v0 + 101;
                let v3 = v2 + 1;
                idx.extend_from_slice(&[v0, v1, v2, v1, v3, v2]);
            }
        }
        let bvh = build_spatial_bvh(
            &[BvhPrimRef {
                positions: &pos,
                indices: &idx,
            }],
            BvhOptions {
                max_leaf_triangles: 2500,
                branch_factor: 4,
                ..Default::default()
            },
        );
        assert!(bvh.leaf_ids.len() >= 8);
        let covered: usize = bvh
            .leaf_ids
            .iter()
            .map(|&id| bvh.nodes[id].end - bvh.nodes[id].start)
            .sum();
        assert_eq!(covered, 20_000);
        for &id in &bvh.leaf_ids {
            assert!(bvh.nodes[id].end - bvh.nodes[id].start <= 2500);
        }
    }
}
