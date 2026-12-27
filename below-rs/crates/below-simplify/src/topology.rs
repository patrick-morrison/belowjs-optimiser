//! Position hashing/remapping, wedge linkage, canonical CSR edge adjacency,
//! and vertex border/seam/complex/locked classification.

pub const EMPTY: u32 = u32::MAX;

/// Vertex topological classification (in canonical position space).
pub const KIND_MANIFOLD: u8 = 0;
pub const KIND_BORDER: u8 = 1;
pub const KIND_SEAM: u8 = 2;
pub const KIND_COMPLEX: u8 = 3;
pub const KIND_LOCKED: u8 = 4;

/// Allowed collapse transition table `CAN_COLLAPSE[src_kind][dst_kind]` (strict mode).
pub const CAN_COLLAPSE_STRICT: [[bool; 5]; 5] = [
    [true, true, true, true, true],
    [false, true, false, false, true],
    [false, false, true, false, true],
    [false, false, false, false, false],
    [false, false, false, false, false],
];

/// Allowed collapse transition table `CAN_COLLAPSE[src_kind][dst_kind]` (permissive mode).
pub const CAN_COLLAPSE_PERMISSIVE: [[bool; 5]; 5] = [
    [true, true, true, true, true],
    [false, true, false, true, true],
    [false, false, true, true, true],
    [false, false, false, true, true],
    [false, false, false, false, false],
];

#[inline(always)]
pub fn canonical_f32_bits(v: f32) -> u32 {
    let b = v.to_bits();
    if b == 0x8000_0000 { 0 } else { b }
}

#[inline(always)]
pub fn hash_pos(p: [f32; 3]) -> u32 {
    let x = canonical_f32_bits(p[0]);
    let y = canonical_f32_bits(p[1]);
    let z = canonical_f32_bits(p[2]);
    let mut h = x.wrapping_mul(0x7383_1247) ^ y.wrapping_mul(0x1934_9663) ^ z.wrapping_mul(0x8349_2791);
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^ (h >> 16)
}

#[inline(always)]
pub fn pos_eq(a: [f32; 3], b: [f32; 3]) -> bool {
    canonical_f32_bits(a[0]) == canonical_f32_bits(b[0])
        && canonical_f32_bits(a[1]) == canonical_f32_bits(b[1])
        && canonical_f32_bits(a[2]) == canonical_f32_bits(b[2])
}

/// Build `remap` (vertex -> canonical vertex ID at same 3D position),
/// `wedge` (circular singly-linked list of all vertices sharing that 3D position),
/// and `has_seams` (whether any duplicate 3D positions exist).
pub fn build_position_remap(positions: &[[f32; 3]], threads: usize) -> (Vec<u32>, Vec<u32>, bool) {
    let n = positions.len();
    if n == 0 {
        return (Vec::new(), Vec::new(), false);
    }

    #[cfg(not(target_arch = "wasm32"))]
    if threads > 1 && n >= 400_000 {
        return build_position_remap_parallel(positions, threads);
    }
    let _ = threads;

    let mut table_size = 16usize;
    while table_size < n * 2 {
        table_size <<= 1;
    }
    let mask = table_size - 1;
    let mut table = vec![0u32; table_size];
    let mut remap = vec![0u32; n];
    let mut wedge = vec![0u32; n];
    let mut has_seams = false;

    for i in 0..n {
        let p = positions[i];
        let mut slot = (hash_pos(p) as usize) & mask;
        loop {
            let entry = table[slot];
            if entry == 0 {
                table[slot] = (i as u32) + 1;
                remap[i] = i as u32;
                wedge[i] = i as u32;
                break;
            }
            let canon = entry - 1;
            if pos_eq(positions[canon as usize], p) {
                remap[i] = canon;
                wedge[i] = wedge[canon as usize];
                wedge[canon as usize] = i as u32;
                has_seams = true;
                break;
            }
            slot = (slot + 1) & mask;
        }
    }

    (remap, wedge, has_seams)
}

#[cfg(not(target_arch = "wasm32"))]
fn build_position_remap_parallel(positions: &[[f32; 3]], threads: usize) -> (Vec<u32>, Vec<u32>, bool) {
    const BUCKETS: usize = 64;
    const SHIFT: u32 = 26;
    let n = positions.len();
    let num_threads = threads.min(8).max(1);
    let chunk_size = (n + num_threads - 1) / num_threads;

    let mut hashes = vec![0u32; n];
    let mut thread_counts = vec![[0u32; BUCKETS]; num_threads];

    std::thread::scope(|s| {
        let mut h_rest = hashes.as_mut_slice();
        for (tid, counts) in thread_counts.iter_mut().enumerate() {
            let start = tid * chunk_size;
            if start >= n {
                break;
            }
            let len = (n - start).min(chunk_size);
            let (h_chunk, tail) = h_rest.split_at_mut(len);
            h_rest = tail;
            let pos_chunk = &positions[start..start + len];
            s.spawn(move || {
                for i in 0..len {
                    let h = hash_pos(pos_chunk[i]);
                    h_chunk[i] = h;
                    counts[(h >> SHIFT) as usize] += 1;
                }
            });
        }
    });

    let mut bucket_offsets = [0usize; BUCKETS + 1];
    let mut cursor = 0usize;
    for b in 0..BUCKETS {
        bucket_offsets[b] = cursor;
        for tid in 0..num_threads {
            cursor += thread_counts[tid][b] as usize;
        }
    }
    bucket_offsets[BUCKETS] = cursor;

    let mut bucketed_ids = vec![0u32; n];
    let mut cur = bucket_offsets;
    for i in 0..n {
        let b = (hashes[i] >> SHIFT) as usize;
        let dst = cur[b];
        cur[b] = dst + 1;
        bucketed_ids[dst] = i as u32;
    }

    let mut dup_lists: Vec<Vec<(u32, u32)>> = vec![Vec::new(); BUCKETS];
    let buckets_per_thread = (BUCKETS + num_threads - 1) / num_threads;

    std::thread::scope(|s| {
        let mut dup_rest = dup_lists.as_mut_slice();
        for tid in 0..num_threads {
            let b_start = tid * buckets_per_thread;
            if b_start >= BUCKETS {
                break;
            }
            let b_len = (BUCKETS - b_start).min(buckets_per_thread);
            let (dup_slice, tail) = dup_rest.split_at_mut(b_len);
            dup_rest = tail;
            let b_ids = &bucketed_ids;
            let h_ref = &hashes;
            s.spawn(move || {
                let mut table: Vec<u32> = Vec::new();
                for local_b in 0..b_len {
                    let b = b_start + local_b;
                    let start = bucket_offsets[b];
                    let end = bucket_offsets[b + 1];
                    let count = end - start;
                    if count <= 1 {
                        continue;
                    }
                    let mut tsize = 16usize;
                    while tsize < count * 2 {
                        tsize <<= 1;
                    }
                    table.clear();
                    table.resize(tsize, 0);
                    let mask = tsize - 1;
                    let dups = &mut dup_slice[local_b];

                    for &v in &b_ids[start..end] {
                        let p = positions[v as usize];
                        let mut slot = (h_ref[v as usize] as usize) & mask;
                        loop {
                            let entry = table[slot];
                            if entry == 0 {
                                table[slot] = v + 1;
                                break;
                            }
                            let canon = entry - 1;
                            if pos_eq(positions[canon as usize], p) {
                                dups.push((v, canon));
                                break;
                            }
                            slot = (slot + 1) & mask;
                        }
                    }
                }
            });
        }
    });

    let mut remap: Vec<u32> = (0..n as u32).collect();
    let mut wedge: Vec<u32> = (0..n as u32).collect();
    let mut has_seams = false;
    for dups in &dup_lists {
        if !dups.is_empty() {
            has_seams = true;
        }
        for &(v, canon) in dups {
            remap[v as usize] = canon;
            wedge[v as usize] = wedge[canon as usize];
            wedge[canon as usize] = v;
        }
    }

    (remap, wedge, has_seams)
}

/// Compact 8-byte half-edge entry storing **CANONICAL** vertex IDs `(next, prev)`
/// (`remap[v1]`, `remap[v2]`) for a triangle `(v0, v1, v2)` indexed by `remap[v0]`.
/// Storing canonical IDs directly eliminates ALL `remap[]` random DRAM lookups inside
/// `classify_vertices`, `score_range`, `check_flips_and_count_removed`, and `count_canon_edge`!
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct HalfEdge {
    pub next: u32,
    pub prev: u32,
}

/// CSR edge adjacency indexed by canonical vertex ID (`remap[v]`).
pub struct EdgeAdjacency {
    pub offsets: Vec<u32>,
    pub data: Vec<HalfEdge>,
    /// Position in `indices` of the corner behind each `data` entry. It gives back the exact
    /// vertices (not just canonical ones) around a texture seam. Empty when there are no seams.
    pub corners: Vec<u32>,
}

impl EdgeAdjacency {
    pub fn new(vertex_count: usize, max_indices: usize) -> Self {
        Self {
            offsets: vec![0u32; vertex_count + 1],
            data: Vec::with_capacity(max_indices),
            corners: Vec::new(),
        }
    }

    /// Rebuild canonical CSR adjacency from active `indices`.
    pub fn rebuild(&mut self, indices: &[u32], remap: &[u32], vertex_count: usize, has_seams: bool) {
        self.offsets.clear();
        self.offsets.resize(vertex_count + 1, 0);

        if !has_seams {
            for tri in indices.chunks_exact(3) {
                self.offsets[tri[0] as usize + 1] += 1;
                self.offsets[tri[1] as usize + 1] += 1;
                self.offsets[tri[2] as usize + 1] += 1;
            }
        } else {
            for tri in indices.chunks_exact(3) {
                let r0 = remap[tri[0] as usize] as usize;
                let r1 = remap[tri[1] as usize] as usize;
                let r2 = remap[tri[2] as usize] as usize;
                self.offsets[r0 + 1] += 1;
                self.offsets[r1 + 1] += 1;
                self.offsets[r2 + 1] += 1;
            }
        }

        let mut sum = 0u32;
        for o in self.offsets.iter_mut() {
            sum += *o;
            *o = sum;
        }
        let total = sum as usize;
        self.data.clear();
        self.data.resize(total, HalfEdge { next: 0, prev: 0 });

        if !has_seams {
            for tri in indices.chunks_exact(3) {
                let v0 = tri[0];
                let v1 = tri[1];
                let v2 = tri[2];

                let p0 = self.offsets[v0 as usize] as usize;
                self.offsets[v0 as usize] = (p0 + 1) as u32;
                self.data[p0] = HalfEdge { next: v1, prev: v2 };

                let p1 = self.offsets[v1 as usize] as usize;
                self.offsets[v1 as usize] = (p1 + 1) as u32;
                self.data[p1] = HalfEdge { next: v2, prev: v0 };

                let p2 = self.offsets[v2 as usize] as usize;
                self.offsets[v2 as usize] = (p2 + 1) as u32;
                self.data[p2] = HalfEdge { next: v0, prev: v1 };
            }
        } else {
            self.corners.clear();
            self.corners.resize(total, 0);
            for (t, tri) in indices.chunks_exact(3).enumerate() {
                let first = (t * 3) as u32;
                let r0 = remap[tri[0] as usize];
                let r1 = remap[tri[1] as usize];
                let r2 = remap[tri[2] as usize];

                let p0 = self.offsets[r0 as usize] as usize;
                self.offsets[r0 as usize] = (p0 + 1) as u32;
                self.data[p0] = HalfEdge { next: r1, prev: r2 };
                self.corners[p0] = first;

                let p1 = self.offsets[r1 as usize] as usize;
                self.offsets[r1 as usize] = (p1 + 1) as u32;
                self.data[p1] = HalfEdge { next: r2, prev: r0 };
                self.corners[p1] = first + 1;

                let p2 = self.offsets[r2 as usize] as usize;
                self.offsets[r2 as usize] = (p2 + 1) as u32;
                self.data[p2] = HalfEdge { next: r0, prev: r1 };
                self.corners[p2] = first + 2;
            }
        }

        for i in (1..=vertex_count).rev() {
            self.offsets[i] = self.offsets[i - 1];
        }
        self.offsets[0] = 0;
    }

    #[inline(always)]
    pub fn slice(&self, canon_v: usize) -> &[HalfEdge] {
        let start = self.offsets[canon_v] as usize;
        let end = self.offsets[canon_v + 1] as usize;
        &self.data[start..end]
    }

    /// Corners matching [`Self::slice`]. Only call this on a mesh with seams.
    #[inline(always)]
    pub fn corner_slice(&self, canon_v: usize) -> &[u32] {
        let start = self.offsets[canon_v] as usize;
        let end = self.offsets[canon_v + 1] as usize;
        &self.corners[start..end]
    }
}

/// Count outgoing and incoming canonical edges to `b_canon` in `a`'s canonical adjacency slice.
/// Zero random DRAM reads — operates purely on the contiguous L1 slice!
#[inline(always)]
pub fn count_canon_edge(edges: &[HalfEdge], b_canon: u32) -> (u32, u32) {
    let mut out_c = 0u32;
    let mut in_c = 0u32;
    for e in edges {
        if e.next == b_canon {
            out_c += 1;
        }
        if e.prev == b_canon {
            in_c += 1;
        }
    }
    (out_c, in_c)
}

/// Classify a range of canonical vertices `[start..end]` into `out_kind`.
/// Zero `remap[]` lookups inside the edge loops because `adj` stores canonical IDs directly!
#[allow(clippy::too_many_arguments)]
fn classify_range(
    start: usize,
    end: usize,
    adj: &EdgeAdjacency,
    remap: &[u32],
    wedge: &[u32],
    vertex_lock: Option<&[u8]>,
    lock_border: bool,
    permissive: bool,
    has_seams: bool,
    out_kind: &mut [u8],
) {
    for a in start..end {
        let local_idx = a - start;
        if has_seams && remap[a] != a as u32 {
            continue;
        }
        let edges = adj.slice(a);
        let deg = edges.len();
        if deg == 0 {
            out_kind[local_idx] = KIND_LOCKED;
            continue;
        }

        if let Some(locks) = vertex_lock {
            let mut locked = false;
            let mut w = a as u32;
            loop {
                if locks[w as usize] != 0 {
                    locked = true;
                    break;
                }
                w = wedge[w as usize];
                if w == a as u32 {
                    break;
                }
            }
            if locked {
                out_kind[local_idx] = KIND_LOCKED;
                continue;
            }
        }

        let mut open_out = 0u32;
        let mut open_in = 0u32;
        let mut non_manifold = false;

        if deg <= 48 {
            let mut matched_prev = 0u32;
            for i in 0..deg {
                let nb = edges[i].next;
                let mut oc = 0u32;
                let mut ic = 0u32;
                let mut dup_before = false;
                for j in 0..deg {
                    let ej = edges[j];
                    if ej.next == nb {
                        if j < i {
                            dup_before = true;
                            break;
                        }
                        oc += 1;
                    }
                    if ej.prev == nb {
                        ic += 1;
                    }
                }
                if dup_before {
                    continue;
                }
                if oc > 1 || ic > 1 {
                    non_manifold = true;
                } else if oc == 1 && ic == 1 {
                    matched_prev += 1;
                } else if oc == 1 && ic == 0 {
                    open_out += 1;
                }
            }

            if !non_manifold && matched_prev as usize != deg {
                for i in 0..deg {
                    let pb = edges[i].prev;
                    let mut oc = 0u32;
                    let mut ic = 0u32;
                    let mut dup_before = false;
                    for j in 0..deg {
                        let ej = edges[j];
                        if ej.prev == pb {
                            if j < i {
                                dup_before = true;
                                break;
                            }
                            ic += 1;
                        }
                        if ej.next == pb {
                            oc += 1;
                        }
                    }
                    if dup_before {
                        continue;
                    }
                    if ic > 1 || oc > 1 {
                        non_manifold = true;
                    } else if ic == 1 && oc == 0 {
                        open_in += 1;
                    }
                }
            }
        } else {
            let mut nexts: Vec<u32> = edges.iter().map(|e| e.next).collect();
            let mut prevs: Vec<u32> = edges.iter().map(|e| e.prev).collect();
            nexts.sort_unstable();
            prevs.sort_unstable();
            for w in nexts.windows(2) {
                if w[0] == w[1] {
                    non_manifold = true;
                    break;
                }
            }
            if !non_manifold {
                for w in prevs.windows(2) {
                    if w[0] == w[1] {
                        non_manifold = true;
                        break;
                    }
                }
            }
            let (mut i, mut j) = (0, 0);
            while i < nexts.len() && j < prevs.len() {
                if nexts[i] == prevs[j] {
                    i += 1;
                    j += 1;
                } else if nexts[i] < prevs[j] {
                    open_out += 1;
                    i += 1;
                } else {
                    open_in += 1;
                    j += 1;
                }
            }
            open_out += (nexts.len() - i) as u32;
            open_in += (prevs.len() - j) as u32;
        }

        let is_border = open_out > 0 || open_in > 0;
        let is_seam = has_seams && wedge[a] != a as u32;

        out_kind[local_idx] = if non_manifold {
            if is_border && lock_border {
                KIND_LOCKED
            } else if permissive {
                KIND_COMPLEX
            } else {
                KIND_LOCKED
            }
        } else if is_border {
            if lock_border {
                KIND_LOCKED
            } else if open_out == 1 && open_in == 1 && !is_seam {
                KIND_BORDER
            } else {
                KIND_LOCKED
            }
        } else if is_seam {
            KIND_SEAM
        } else {
            KIND_MANIFOLD
        };
    }
}

#[allow(clippy::too_many_arguments)]
pub fn classify_vertices(
    adj: &EdgeAdjacency,
    remap: &[u32],
    wedge: &[u32],
    vertex_lock: Option<&[u8]>,
    lock_border: bool,
    permissive: bool,
    has_seams: bool,
    threads: usize,
) -> Vec<u8> {
    let n = remap.len();
    let mut kind = vec![KIND_MANIFOLD; n];

    #[cfg(not(target_arch = "wasm32"))]
    if threads > 1 && n >= 200_000 {
        let num_t = threads.min(8);
        let chunk = (n + num_t - 1) / num_t;
        std::thread::scope(|s| {
            let mut rest = kind.as_mut_slice();
            for tid in 0..num_t {
                let start = tid * chunk;
                if start >= n {
                    break;
                }
                let len = (n - start).min(chunk);
                let (slice, tail) = rest.split_at_mut(len);
                rest = tail;
                s.spawn(move || {
                    classify_range(
                        start,
                        start + len,
                        adj,
                        remap,
                        wedge,
                        vertex_lock,
                        lock_border,
                        permissive,
                        has_seams,
                        slice,
                    );
                });
            }
        });
    } else {
        classify_range(
            0,
            n,
            adj,
            remap,
            wedge,
            vertex_lock,
            lock_border,
            permissive,
            has_seams,
            &mut kind,
        );
    }

    #[cfg(target_arch = "wasm32")]
    {
        let _ = threads;
        classify_range(
            0,
            n,
            adj,
            remap,
            wedge,
            vertex_lock,
            lock_border,
            permissive,
            has_seams,
            &mut kind,
        );
    }

    if has_seams {
        for i in 0..n {
            kind[i] = kind[remap[i] as usize];
        }
    }

    kind
}

/// Count open boundary edges after welding by exact 3D position (matches `test/simplify.test.mjs`).
pub fn open_edge_count(positions: &[[f32; 3]], indices: &[u32]) -> usize {
    if positions.is_empty() || indices.len() < 3 {
        return 0;
    }
    let (remap, _, _) = build_position_remap(positions, 1);
    let num_tris = indices.len() / 3;
    let mut edges: Vec<u64> = Vec::with_capacity(num_tris * 3);
    for tri in indices.chunks_exact(3) {
        let v = [
            remap[tri[0] as usize],
            remap[tri[1] as usize],
            remap[tri[2] as usize],
        ];
        if v[0] == v[1] || v[1] == v[2] || v[2] == v[0] {
            continue;
        }
        for e in 0..3 {
            let a = v[e];
            let b = v[(e + 1) % 3];
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            edges.push(((lo as u64) << 32) | (hi as u64));
        }
    }
    edges.sort_unstable();
    let mut open = 0usize;
    let mut i = 0;
    while i < edges.len() {
        let mut j = i + 1;
        while j < edges.len() && edges[j] == edges[i] {
            j += 1;
        }
        if j - i == 1 {
            open += 1;
        }
        i = j;
    }
    open
}

/// Count triangles whose vertices span more than one `page_id`.
pub fn cross_page_count(page_ids: &[u32], indices: &[u32]) -> usize {
    let mut count = 0usize;
    for tri in indices.chunks_exact(3) {
        let p0 = page_ids[tri[0] as usize];
        if page_ids[tri[1] as usize] != p0 || page_ids[tri[2] as usize] != p0 {
            count += 1;
        }
    }
    count
}
