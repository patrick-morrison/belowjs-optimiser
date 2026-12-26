//! Fast `O(F)` half-edge CornerTable for Draco Edgebreaker encoding & decoding.
//!
//! Orientation convention (exact match to Google Draco `CornerTable`):
//! For CCW triangle face `f` with corners `(c0 = 3*f, c1 = 3*f+1, c2 = 3*f+2)`:
//! - `next(c)`: cyclic next corner in face (`c0 -> c1 -> c2 -> c0`) (bottom-left from tip `c`)
//! - `prev(c)`: cyclic previous corner in face (`c0 -> c2 -> c1 -> c0`) (bottom-right from tip `c`)
//! - `opposite(c)`: corner opposite to `c` across edge `(next(c), prev(c))` (`INVALID` if boundary)
//! - `left(c) = opposite(prev(c))` (across left edge `(c, next(c))`)
//! - `right(c) = opposite(next(c))` (across right edge `(prev(c), c)`)
//! - `swing_left(c) = prev(opposite(prev(c)))`
//! - `swing_right(c) = next(opposite(next(c)))`

pub const INVALID: u32 = u32::MAX;

#[derive(Debug, Clone)]
pub struct CornerTable {
    pub num_faces: usize,
    pub num_vertices: usize,
    /// `corner_to_vertex[c]` = vertex ID (`0..num_vertices`) or `INVALID`.
    pub corner_to_vertex: Vec<u32>,
    /// `opposite_corners[c]` = opposite corner ID or `INVALID` if boundary edge.
    pub opposite_corners: Vec<u32>,
    /// One representative corner per vertex (`INVALID` if isolated/unused).
    pub vertex_corners: Vec<u32>,
    /// Whether vertex `v` lies on a mesh boundary.
    pub is_vertex_boundary: Vec<bool>,
}

#[inline(always)]
pub fn next(c: u32) -> u32 {
    if c == INVALID {
        return INVALID;
    }
    if c % 3 == 2 {
        c - 2
    } else {
        c + 1
    }
}

#[inline(always)]
pub fn prev(c: u32) -> u32 {
    if c == INVALID {
        return INVALID;
    }
    if c % 3 == 0 {
        c + 2
    } else {
        c - 1
    }
}

#[inline(always)]
pub fn face_of(c: u32) -> usize {
    (c / 3) as usize
}

impl CornerTable {
    /// Allocate an empty corner table with `num_faces` faces (all corners `INVALID`),
    /// used by the Edgebreaker decoder as it constructs triangles on the fly.
    pub fn with_faces(num_faces: usize, max_vertices: usize) -> Self {
        let num_corners = num_faces * 3;
        Self {
            num_faces,
            num_vertices: 0,
            corner_to_vertex: vec![INVALID; num_corners],
            opposite_corners: vec![INVALID; num_corners],
            vertex_corners: Vec::with_capacity(max_vertices),
            is_vertex_boundary: Vec::new(),
        }
    }

    #[inline(always)]
    pub fn num_corners(&self) -> usize {
        self.num_faces * 3
    }

    #[inline(always)]
    pub fn vertex(&self, c: u32) -> u32 {
        if c == INVALID {
            INVALID
        } else {
            self.corner_to_vertex[c as usize]
        }
    }

    #[inline(always)]
    pub fn opposite(&self, c: u32) -> u32 {
        if c == INVALID {
            INVALID
        } else {
            self.opposite_corners[c as usize]
        }
    }

    #[inline(always)]
    pub fn set_opposite(&mut self, c0: u32, c1: u32) {
        self.opposite_corners[c0 as usize] = c1;
        self.opposite_corners[c1 as usize] = c0;
    }

    #[inline(always)]
    pub fn left(&self, c: u32) -> u32 {
        self.opposite(prev(c))
    }

    #[inline(always)]
    pub fn right(&self, c: u32) -> u32 {
        self.opposite(next(c))
    }

    #[inline(always)]
    pub fn swing_left(&self, c: u32) -> u32 {
        prev(self.opposite(prev(c)))
    }

    #[inline(always)]
    pub fn swing_right(&self, c: u32) -> u32 {
        next(self.opposite(next(c)))
    }

    /// Build a manifold CornerTable in `O(F)` time from triangle `indices` (`3 * num_faces`).
    ///
    /// - Non-manifold edges (> 2 incident faces or same-direction duplicate half-edges) are
    ///   left unglued (boundary edges) so the corner table is strictly 2-manifold.
    /// - Non-manifold (pinch) vertices with multiple disconnected triangle fans are split
    ///   into separate corner-table vertices; returns `(CornerTable, ct_vertex_to_orig_point)`
    ///   so attributes can be mapped cleanly without losing any faces.
    pub fn from_indices(num_points: u32, indices: &[u32]) -> (Self, Vec<u32>) {
        let num_faces = indices.len() / 3;
        let num_corners = num_faces * 3;
        let npts = num_points as usize;

        let corner_to_vertex = indices.to_vec();
        let mut opposite_corners = vec![INVALID; num_corners];

        // 1. O(F) CSR bucket by undirected edge min vertex: `min_v = min(v_a, v_b)`
        // For corner `c`, the edge opposite to `c` runs from `next(c)` to `prev(c)`:
        // directed half-edge is `(v_next -> v_prev)`.
        let mut counts = vec![0u32; npts + 1];
        for f in 0..num_faces {
            let base = f * 3;
            let v0 = corner_to_vertex[base] as usize;
            let v1 = corner_to_vertex[base + 1] as usize;
            let v2 = corner_to_vertex[base + 2] as usize;
            // Skip degenerate faces in edge pairing
            if v0 == v1 || v1 == v2 || v2 == v0 {
                continue;
            }
            counts[v1.min(v2) + 1] += 1;
            counts[v2.min(v0) + 1] += 1;
            counts[v0.min(v1) + 1] += 1;
        }
        // Prefix sum
        for i in 1..=npts {
            counts[i] += counts[i - 1];
        }
        let total_he = counts[npts] as usize;
        // Pack `(other_v, corner_id_with_dir_bit)` into CSR arrays
        // dir_bit = 1 if v_next < v_prev, 0 if v_next > v_prev
        let mut he_other = vec![0u32; total_he];
        let mut he_corner = vec![0u32; total_he];
        let mut write_pos = counts[..npts].to_vec();

        for f in 0..num_faces {
            let base = f * 3;
            let vs = [
                corner_to_vertex[base],
                corner_to_vertex[base + 1],
                corner_to_vertex[base + 2],
            ];
            if vs[0] == vs[1] || vs[1] == vs[2] || vs[2] == vs[0] {
                continue;
            }
            for k in 0..3 {
                let c = (base + k) as u32;
                let va = vs[(k + 1) % 3];
                let vb = vs[(k + 2) % 3];
                let (lo, hi, dir) = if va < vb { (va, vb, 1u32) } else { (vb, va, 0u32) };
                let idx = write_pos[lo as usize] as usize;
                write_pos[lo as usize] += 1;
                he_other[idx] = hi;
                he_corner[idx] = (c << 1) | dir;
            }
        }

        // Pair opposing half-edges within each bucket.
        // Typical vertex degree is ~6, so bucket size is tiny (3..12).
        for lo in 0..npts {
            let start = counts[lo] as usize;
            let end = counts[lo + 1] as usize;
            if end - start <= 1 {
                continue;
            }
            // Fast path for small buckets (<= 32): simple scan, checking multiplicity == 2
            // to avoid gluing non-manifold edges (edges shared by >= 3 faces)!
            for i in start..end {
                let hi = he_other[i];
                if hi == INVALID {
                    continue;
                }
                let ci_tagged = he_corner[i];
                let mut match_idx = usize::MAX;
                let mut count_same_edge = 1u32;
                for j in (i + 1)..end {
                    if he_other[j] == hi {
                        count_same_edge += 1;
                        if count_same_edge == 2 && ((ci_tagged ^ he_corner[j]) & 1) == 1 {
                            match_idx = j;
                        }
                        // Mark visited so we don't re-process this edge
                        he_other[j] = INVALID;
                    }
                }
                he_other[i] = INVALID;
                // Only glue strictly manifold edges (exactly 2 faces, opposite winding!)
                if count_same_edge == 2 && match_idx != usize::MAX {
                    let c0 = ci_tagged >> 1;
                    let c1 = he_corner[match_idx] >> 1;
                    opposite_corners[c0 as usize] = c1;
                    opposite_corners[c1 as usize] = c0;
                }
            }
        }

        // 2. Detect and split non-manifold (pinch) vertices so every vertex has a single
        //    connected fan of triangles (required by Edgebreaker!), and compact out any
        //    unreferenced vertices so every corner-table vertex `0..num_vertices` is used.
        let mut corner_visited = vec![false; num_corners];
        let mut ct_to_orig: Vec<u32> = Vec::with_capacity(npts);
        let mut vertex_corners: Vec<u32> = Vec::with_capacity(npts);
        let mut is_vertex_boundary: Vec<bool> = Vec::with_capacity(npts);

        let mut ct = Self {
            num_faces,
            num_vertices: 0,
            corner_to_vertex,
            opposite_corners,
            vertex_corners: Vec::new(),
            is_vertex_boundary: Vec::new(),
        };

        for c in 0..num_corners as u32 {
            if corner_visited[c as usize] {
                continue;
            }
            let orig_v = ct.corner_to_vertex[c as usize];
            // Swing right to find the rightmost boundary of this fan (or loop back to c)
            let mut cur = c;
            let mut hit_boundary = false;
            loop {
                let sr = ct.swing_right(cur);
                if sr == INVALID {
                    hit_boundary = true;
                    break;
                }
                if sr == c {
                    break;
                }
                cur = sr;
            }

            let assigned_v = ct_to_orig.len() as u32;
            ct_to_orig.push(orig_v);
            vertex_corners.push(cur);
            is_vertex_boundary.push(hit_boundary);

            // Now swing left across the entire fan, marking corners visited & setting assigned_v
            let start_c = cur;
            loop {
                corner_visited[cur as usize] = true;
                ct.corner_to_vertex[cur as usize] = assigned_v;
                let sl = ct.swing_left(cur);
                if sl == INVALID {
                    is_vertex_boundary[assigned_v as usize] = true;
                    break;
                }
                if sl == start_c {
                    break;
                }
                cur = sl;
            }
        }

        ct.num_vertices = ct_to_orig.len();
        ct.vertex_corners = vertex_corners;
        ct.is_vertex_boundary = is_vertex_boundary;
        (ct, ct_to_orig)
    }

    /// Recompute `vertex_corners` and `is_vertex_boundary` after decoder builds connectivity.
    pub fn recompute_vertex_info(&mut self, num_vertices: usize) {
        self.num_vertices = num_vertices;
        self.vertex_corners = vec![INVALID; num_vertices];
        self.is_vertex_boundary = vec![false; num_vertices];
        for c in 0..self.num_corners() as u32 {
            let v = self.corner_to_vertex[c as usize];
            if v == INVALID {
                continue;
            }
            let vi = v as usize;
            if self.vertex_corners[vi] == INVALID {
                self.vertex_corners[vi] = c;
            }
            // A corner is on boundary if either incident edge has no opposite
            if self.opposite(next(c)) == INVALID || self.opposite(prev(c)) == INVALID {
                self.is_vertex_boundary[vi] = true;
                // Prefer leftmost/rightmost boundary corner as representative
                if self.swing_right(c) == INVALID {
                    self.vertex_corners[vi] = c;
                }
            }
        }
    }
}
