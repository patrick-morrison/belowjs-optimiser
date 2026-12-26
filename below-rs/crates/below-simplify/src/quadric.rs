//! Garland-Heckbert symmetric 4x4 position quadrics and Hoppe compact attribute gradients.

/// Symmetric 4x4 error quadric stored in 11 floats (44 bytes), representing:
///   E(x, y, z) = a00*x^2 + a11*y^2 + a22*z^2
///              + 2*(a01*x*y + a02*x*z + a12*y*z + b0*x + b1*y + b2*z)
///              + c
/// plus accumulated area weight `w` for normalizing squared error to mean squared distance.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct Quadric {
    pub a00: f32,
    pub a11: f32,
    pub a22: f32,
    pub a01: f32,
    pub a02: f32,
    pub a12: f32,
    pub b0: f32,
    pub b1: f32,
    pub b2: f32,
    pub c: f32,
    pub w: f32,
}

/// Compact 4-float linear gradient accumulator for one scalar vertex attribute (e.g. U or V).
/// Represents `sum(area_t * [gx', gy', gz', gw'])` where `g' = weight * grad(attr)` and
/// `gw' = weight * (attr0 - grad(attr) . p0)`.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct AttrGrad {
    pub gx: f32,
    pub gy: f32,
    pub gz: f32,
    pub gw: f32,
}

/// Per-wedge UV attribute gradient state (2 gradients + per-wedge accumulated area weight).
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct UvQuadric {
    pub u: AttrGrad,
    pub v: AttrGrad,
    pub w: f32,
}

impl Quadric {
    #[inline(always)]
    pub const fn zero() -> Self {
        Self {
            a00: 0.0,
            a11: 0.0,
            a22: 0.0,
            a01: 0.0,
            a02: 0.0,
            a12: 0.0,
            b0: 0.0,
            b1: 0.0,
            b2: 0.0,
            c: 0.0,
            w: 0.0,
        }
    }

    #[inline(always)]
    pub fn add_assign(&mut self, other: &Quadric) {
        self.a00 += other.a00;
        self.a11 += other.a11;
        self.a22 += other.a22;
        self.a01 += other.a01;
        self.a02 += other.a02;
        self.a12 += other.a12;
        self.b0 += other.b0;
        self.b1 += other.b1;
        self.b2 += other.b2;
        self.c += other.c;
        self.w += other.w;
    }

    /// Construct a quadric from a single plane `a*x + b*y + c*z + d = 0` weighted by `w_plane`.
    #[inline(always)]
    pub fn from_plane(a: f64, b: f64, c: f64, d: f64, w_plane: f64, w_norm: f64) -> Self {
        let aw = a * w_plane;
        let bw = b * w_plane;
        let cw = c * w_plane;
        let dw = d * w_plane;
        Self {
            a00: (aw * a) as f32,
            a11: (bw * b) as f32,
            a22: (cw * c) as f32,
            a01: (aw * b) as f32,
            a02: (aw * c) as f32,
            a12: (bw * c) as f32,
            b0: (aw * d) as f32,
            b1: (bw * d) as f32,
            b2: (cw * d) as f32,
            c: (dw * d) as f32,
            w: w_norm as f32,
        }
    }

    /// Add a plane `a*x + b*y + c*z + d = 0` weighted by `w_plane`, optionally adding `w_norm` to `self.w`.
    #[inline(always)]
    pub fn add_plane(&mut self, a: f64, b: f64, c: f64, d: f64, w_plane: f64, w_norm: f64) {
        let aw = a * w_plane;
        let bw = b * w_plane;
        let cw = c * w_plane;
        let dw = d * w_plane;

        self.a00 += (aw * a) as f32;
        self.a11 += (bw * b) as f32;
        self.a22 += (cw * c) as f32;
        self.a01 += (aw * b) as f32;
        self.a02 += (aw * c) as f32;
        self.a12 += (bw * c) as f32;
        self.b0 += (aw * d) as f32;
        self.b1 += (bw * d) as f32;
        self.b2 += (cw * d) as f32;
        self.c += (dw * d) as f32;
        self.w += w_norm as f32;
    }

    /// Add quadratic position terms of a linear attribute gradient `(g'.p + gw')^2 * w_tri`
    /// directly into the 4x4 position quadric (without changing `self.w`).
    #[inline(always)]
    pub fn add_grad_outer(&mut self, gx: f64, gy: f64, gz: f64, gw: f64, w_tri: f64) {
        self.add_plane(gx, gy, gz, gw, w_tri, 0.0);
    }

    /// Evaluate the unnormalized quadratic form `v^T Q v` at normalized position `p = [x, y, z]`.
    #[inline(always)]
    pub fn eval_raw(&self, p: [f32; 3]) -> f32 {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            self.eval_raw_wasm_simd(p)
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            let x = p[0];
            let y = p[1];
            let z = p[2];

            let diag = self.a00.mul_add(
                x * x,
                self.a11.mul_add(y * y, self.a22.mul_add(z * z, self.c)),
            );
            let off = self.a01.mul_add(
                x * y,
                self.a02.mul_add(
                    x * z,
                    self.a12.mul_add(
                        y * z,
                        self.b0.mul_add(x, self.b1.mul_add(y, self.b2 * z)),
                    ),
                ),
            );
            off.mul_add(2.0, diag)
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline(always)]
    fn eval_raw_wasm_simd(&self, p: [f32; 3]) -> f32 {
        use core::arch::wasm32::*;
        let x = p[0];
        let y = p[1];
        let z = p[2];
        // Vectorize 4+4+2 terms with f32x4
        let q0 = f32x4(self.a00, self.a11, self.a22, self.c);
        let v0 = f32x4(x * x, y * y, z * z, 1.0);
        let p0 = f32x4_mul(q0, v0);

        let q1 = f32x4(self.a01, self.a02, self.a12, self.b0);
        let v1 = f32x4(x * y, x * z, y * z, x);
        let p1 = f32x4_mul(q1, v1);

        let s1 = f32x4_add(p1, p1);
        let sum4 = f32x4_add(p0, s1);
        let lane0 = f32x4_extract_lane::<0>(sum4);
        let lane1 = f32x4_extract_lane::<1>(sum4);
        let lane2 = f32x4_extract_lane::<2>(sum4);
        let lane3 = f32x4_extract_lane::<3>(sum4);
        (lane0 + lane1) + (lane2 + lane3) + 2.0 * (self.b1 * y + self.b2 * z)
    }

    /// Evaluate normalized squared geometric error `max(0, v^T Q v) / w`.
    #[allow(dead_code)]
    #[inline(always)]
    pub fn eval_error(&self, p: [f32; 3]) -> f32 {
        let r = self.eval_raw(p);
        let s = if self.w > 1e-20 { r / self.w } else { 0.0 };
        if s > 0.0 { s } else { 0.0 }
    }
}

impl AttrGrad {
    #[inline(always)]
    pub fn from_scaled(g: [f64; 4], w_tri: f64) -> Self {
        Self {
            gx: (g[0] * w_tri) as f32,
            gy: (g[1] * w_tri) as f32,
            gz: (g[2] * w_tri) as f32,
            gw: (g[3] * w_tri) as f32,
        }
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub fn add_scaled(&mut self, gx: f64, gy: f64, gz: f64, gw: f64, w_tri: f64) {
        self.gx += (gx * w_tri) as f32;
        self.gy += (gy * w_tri) as f32;
        self.gz += (gz * w_tri) as f32;
        self.gw += (gw * w_tri) as f32;
    }

    #[inline(always)]
    pub fn add_assign(&mut self, other: &AttrGrad) {
        self.gx += other.gx;
        self.gy += other.gy;
        self.gz += other.gz;
        self.gw += other.gw;
    }

    #[inline(always)]
    pub fn dot_pos(&self, p: [f32; 3]) -> f32 {
        self.gx.mul_add(p[0], self.gy.mul_add(p[1], self.gz.mul_add(p[2], self.gw)))
    }
}

impl UvQuadric {
    #[inline(always)]
    pub fn add_assign(&mut self, other: &UvQuadric) {
        self.u.add_assign(&other.u);
        self.v.add_assign(&other.v);
        self.w += other.w;
    }

    /// Evaluate the linear + quadratic destination-attribute contribution for this wedge
    /// collapsing to position `p` with target shifted UV `(au_w, av_w)` where `au_w = weight * u_dst`.
    /// Must be added to `Quadric::eval_raw(p)` before dividing by `Q.w`.
    #[inline(always)]
    pub fn eval_attr_terms(&self, p: [f32; 3], au_w: f32, av_w: f32) -> f32 {
        let du = self.u.dot_pos(p);
        let dv = self.v.dot_pos(p);
        let eu = au_w * au_w.mul_add(self.w, -2.0 * du);
        let ev = av_w * av_w.mul_add(self.w, -2.0 * dv);
        eu + ev
    }
}

/// Compute triangle face plane `(nx, ny, nz, d)` and area weight `w_tri` in f64 for full
/// numerical stability on high-density photogrammetry meshes (e.g. 20M tris).
/// Returns `Some((nx, ny, nz, d, area))` or `None` if degenerate.
#[inline(always)]
pub fn triangle_plane(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
) -> Option<(f64, f64, f64, f64, f64)> {
    let e1x = p1[0] as f64 - p0[0] as f64;
    let e1y = p1[1] as f64 - p0[1] as f64;
    let e1z = p1[2] as f64 - p0[2] as f64;

    let e2x = p2[0] as f64 - p0[0] as f64;
    let e2y = p2[1] as f64 - p0[1] as f64;
    let e2z = p2[2] as f64 - p0[2] as f64;

    let nx = e1y * e2z - e1z * e2y;
    let ny = e1z * e2x - e1x * e2z;
    let nz = e1x * e2y - e1y * e2x;

    let len2 = nx * nx + ny * ny + nz * nz;
    if len2 <= 1e-36 {
        return None;
    }
    let len = len2.sqrt();
    let inv = 1.0 / len;
    let unx = nx * inv;
    let uny = ny * inv;
    let unz = nz * inv;
    let d = -(unx * p0[0] as f64 + uny * p0[1] as f64 + unz * p0[2] as f64);
    // Area = 0.5 * len; weighting by sqrt(area) or area (meshoptimizer uses area = len * 0.5,
    // wait: using area directly makes E/w exact area-weighted mean squared plane distance!).
    Some((unx, uny, unz, d, 0.5 * len))
}

/// Compute perpendicular edge-preservation plane for border/seam edge `(p0, p1)` on triangle `(p0, p1, p2)`.
/// Returns `Some((ox, oy, oz, d, edge_weight_val))` where `edge_weight_val = edge_len * edge_len * weight`.
#[inline(always)]
pub fn triangle_edge_plane(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    weight: f64,
) -> Option<(f64, f64, f64, f64, f64)> {
    let ex = p1[0] as f64 - p0[0] as f64;
    let ey = p1[1] as f64 - p0[1] as f64;
    let ez = p1[2] as f64 - p0[2] as f64;
    let elen2 = ex * ex + ey * ey + ez * ez;
    if elen2 <= 1e-36 {
        return None;
    }

    let e2x = p2[0] as f64 - p0[0] as f64;
    let e2y = p2[1] as f64 - p0[1] as f64;
    let e2z = p2[2] as f64 - p0[2] as f64;

    // Face normal n = e1 x e2
    let nx = ey * e2z - ez * e2y;
    let ny = ez * e2x - ex * e2z;
    let nz = ex * e2y - ey * e2x;

    // Plane perpendicular to both face normal and edge: o = e1 x n
    let ox = ey * nz - ez * ny;
    let oy = ez * nx - ex * nz;
    let oz = ex * ny - ey * nx;
    let olen2 = ox * ox + oy * oy + oz * oz;
    if olen2 <= 1e-36 {
        return None;
    }
    let inv = 1.0 / olen2.sqrt();
    let uox = ox * inv;
    let uoy = oy * inv;
    let uoz = oz * inv;
    let d = -(uox * p0[0] as f64 + uoy * p0[1] as f64 + uoz * p0[2] as f64);
    // Scale weight by elen2 (same dimension as triangle area!) so edge penalty stays scale-invariant.
    Some((uox, uoy, uoz, d, elen2 * weight))
}

/// Compute tangent-plane linear gradients for `(u, v)` on triangle `(p0, p1, p2)` scaled by `uv_weight`.
/// Returns `Some(((gux, guy, guz, guw), (gvx, gvy, gvz, gvw)))` or `None` if triangle is degenerate.
#[inline(always)]
pub fn triangle_uv_gradients(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    uv0: [f32; 2],
    uv1: [f32; 2],
    uv2: [f32; 2],
    uv_weight: f64,
) -> Option<([f64; 4], [f64; 4])> {
    let e1x = p1[0] as f64 - p0[0] as f64;
    let e1y = p1[1] as f64 - p0[1] as f64;
    let e1z = p1[2] as f64 - p0[2] as f64;

    let e2x = p2[0] as f64 - p0[0] as f64;
    let e2y = p2[1] as f64 - p0[1] as f64;
    let e2z = p2[2] as f64 - p0[2] as f64;

    let nx = e1y * e2z - e1z * e2y;
    let ny = e1z * e2x - e1x * e2z;
    let nz = e1x * e2y - e1y * e2x;

    let area2 = nx * nx + ny * ny + nz * nz;
    if area2 <= 1e-36 {
        return None;
    }
    let inv_area2 = uv_weight / area2;

    // t1 = e2 x n, t2 = n x e1  =>  t1 . e1 = |n|^2, t2 . e2 = |n|^2
    let t1x = e2y * nz - e2z * ny;
    let t1y = e2z * nx - e2x * nz;
    let t1z = e2x * ny - e2y * nx;

    let t2x = ny * e1z - nz * e1y;
    let t2y = nz * e1x - nx * e1z;
    let t2z = nx * e1y - ny * e1x;

    let u0 = uv0[0] as f64;
    let du1 = uv1[0] as f64 - u0;
    let du2 = uv2[0] as f64 - u0;
    let gux = (du1 * t1x + du2 * t2x) * inv_area2;
    let guy = (du1 * t1y + du2 * t2y) * inv_area2;
    let guz = (du1 * t1z + du2 * t2z) * inv_area2;
    let guw = u0 * uv_weight - (gux * p0[0] as f64 + guy * p0[1] as f64 + guz * p0[2] as f64);

    let v0 = uv0[1] as f64;
    let dv1 = uv1[1] as f64 - v0;
    let dv2 = uv2[1] as f64 - v0;
    let gvx = (dv1 * t1x + dv2 * t2x) * inv_area2;
    let gvy = (dv1 * t1y + dv2 * t2y) * inv_area2;
    let gvz = (dv1 * t1z + dv2 * t2z) * inv_area2;
    let gvw = v0 * uv_weight - (gvx * p0[0] as f64 + gvy * p0[1] as f64 + gvz * p0[2] as f64);

    // Guard against huge gradients on extreme sliver triangles exploding quadric precision
    let gmax = gux
        .abs()
        .max(guy.abs())
        .max(guz.abs())
        .max(gvx.abs())
        .max(gvy.abs())
        .max(gvz.abs());
    if !gmax.is_finite() || gmax > 1e6 {
        return None;
    }

    Some(([gux, guy, guz, guw], [gvx, gvy, gvz, gvw]))
}
