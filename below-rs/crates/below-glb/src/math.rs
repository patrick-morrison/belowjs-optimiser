//! 4x4 column-major matrix math (f64 precision for node hierarchy composition).

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mat4(pub [f64; 16]);

impl Mat4 {
    pub const IDENTITY: Mat4 = Mat4([
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]);

    #[inline]
    pub fn is_identity(&self) -> bool {
        let m = &self.0;
        (m[0] - 1.0).abs() < 1e-12
            && m[1].abs() < 1e-12
            && m[2].abs() < 1e-12
            && m[3].abs() < 1e-12
            && m[4].abs() < 1e-12
            && (m[5] - 1.0).abs() < 1e-12
            && m[6].abs() < 1e-12
            && m[7].abs() < 1e-12
            && m[8].abs() < 1e-12
            && m[9].abs() < 1e-12
            && (m[10] - 1.0).abs() < 1e-12
            && m[11].abs() < 1e-12
            && m[12].abs() < 1e-12
            && m[13].abs() < 1e-12
            && m[14].abs() < 1e-12
            && (m[15] - 1.0).abs() < 1e-12
    }

    /// Compose T * R * S in column-major order (glTF 2.0 spec).
    pub fn from_trs(t: [f64; 3], q: [f64; 4], s: [f64; 3]) -> Mat4 {
        let [qx, qy, qz, qw] = q;
        let x2 = qx + qx;
        let y2 = qy + qy;
        let z2 = qz + qz;
        let xx = qx * x2;
        let xy = qx * y2;
        let xz = qx * z2;
        let yy = qy * y2;
        let yz = qy * z2;
        let zz = qz * z2;
        let wx = qw * x2;
        let wy = qw * y2;
        let wz = qw * z2;

        Mat4([
            (1.0 - (yy + zz)) * s[0],
            (xy + wz) * s[0],
            (xz - wy) * s[0],
            0.0,
            (xy - wz) * s[1],
            (1.0 - (xx + zz)) * s[1],
            (yz + wx) * s[1],
            0.0,
            (xz + wy) * s[2],
            (yz - wx) * s[2],
            (1.0 - (xx + yy)) * s[2],
            0.0,
            t[0],
            t[1],
            t[2],
            1.0,
        ])
    }

    /// Column-major matrix multiplication: self * rhs.
    #[inline]
    pub fn mul(&self, rhs: &Mat4) -> Mat4 {
        let a = &self.0;
        let b = &rhs.0;
        let mut out = [0.0f64; 16];
        for col in 0..4 {
            let b0 = b[col * 4];
            let b1 = b[col * 4 + 1];
            let b2 = b[col * 4 + 2];
            let b3 = b[col * 4 + 3];
            out[col * 4] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
            out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
            out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
            out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
        }
        Mat4(out)
    }

    #[inline]
    pub fn transform_point(&self, p: [f32; 3]) -> [f32; 3] {
        let m = &self.0;
        let x = p[0] as f64;
        let y = p[1] as f64;
        let z = p[2] as f64;
        [
            (m[0] * x + m[4] * y + m[8] * z + m[12]) as f32,
            (m[1] * x + m[5] * y + m[9] * z + m[13]) as f32,
            (m[2] * x + m[6] * y + m[10] * z + m[14]) as f32,
        ]
    }

    /// Determinant of the upper-left 3x3 submatrix.
    #[inline]
    pub fn det3(&self) -> f64 {
        let m = &self.0;
        m[0] * (m[5] * m[10] - m[9] * m[6])
            - m[4] * (m[1] * m[10] - m[9] * m[2])
            + m[8] * (m[1] * m[6] - m[5] * m[2])
    }

    /// Inverse-transpose of upper-left 3x3 submatrix (stored as 3 columns of 3 f64) for transforming normals.
    pub fn normal_matrix(&self) -> [f64; 9] {
        let m = &self.0;
        // Upper 3x3 columns: c0=(m0,m1,m2), c1=(m4,m5,m6), c2=(m8,m9,m10)
        // Cofactor matrix of M is det(M) * (M^-1)^T.
        let c00 = m[5] * m[10] - m[9] * m[6];
        let c01 = -(m[4] * m[10] - m[8] * m[6]);
        let c02 = m[4] * m[9] - m[8] * m[5];

        let c10 = -(m[1] * m[10] - m[9] * m[2]);
        let c11 = m[0] * m[10] - m[8] * m[2];
        let c12 = -(m[0] * m[9] - m[8] * m[1]);

        let c20 = m[1] * m[6] - m[5] * m[2];
        let c21 = -(m[0] * m[6] - m[4] * m[2]);
        let c22 = m[0] * m[5] - m[4] * m[1];

        let det = m[0] * c00 + m[1] * c01 + m[2] * c02;
        let inv_det = if det.abs() > 1e-20 { 1.0 / det } else { 1.0 };
        // Column-major normal matrix = cofactor * inv_det (Wait: (M^-1)^T has col 0 = [c00, c10, c20] * inv_det? Let's verify!)
        // M_ij where row=i, col=j: m[j*4 + i].
        // Cofactor C_ij = (-1)^(i+j) det(minor(i, j)):
        // C_00 = +(M_11 M_22 - M_12 M_21) = m[5]*m[10] - m[9]*m[6] = c00
        // C_01 = -(M_10 M_22 - M_12 M_20) = -(m[1]*m[10] - m[9]*m[2]) = c10
        // C_02 = +(M_10 M_21 - M_11 M_20) = m[1]*m[6] - m[5]*m[2] = c20
        // C_10 = -(M_01 M_22 - M_02 M_21) = -(m[4]*m[10] - m[8]*m[6]) = c01
        // C_11 = +(M_00 M_22 - M_02 M_20) = m[0]*m[10] - m[8]*m[2] = c11
        // C_12 = -(M_00 M_21 - M_01 M_20) = -(m[0]*m[6] - m[4]*m[2]) = c21
        // C_20 = +(M_01 M_12 - M_02 M_11) = m[4]*m[9] - m[8]*m[5] = c02
        // C_21 = -(M_00 M_12 - M_02 M_10) = -(m[0]*m[9] - m[8]*m[1]) = c12
        // C_22 = +(M_00 M_11 - M_01 M_10) = m[0]*m[5] - m[4]*m[1] = c22
        // (M^-1)^T has entry (i, j) = C_ij / det.
        // Stored column-major: col 0 = [C_00, C_10, C_20], col 1 = [C_01, C_11, C_21], col 2 = [C_02, C_12, C_22].
        [
            c00 * inv_det,
            c01 * inv_det,
            c02 * inv_det,
            c10 * inv_det,
            c11 * inv_det,
            c12 * inv_det,
            c20 * inv_det,
            c21 * inv_det,
            c22 * inv_det,
        ]
    }

    #[inline]
    pub fn transform_normal(nm: &[f64; 9], n: [f32; 3]) -> [f32; 3] {
        let x = n[0] as f64;
        let y = n[1] as f64;
        let z = n[2] as f64;
        let rx = nm[0] * x + nm[3] * y + nm[6] * z;
        let ry = nm[1] * x + nm[4] * y + nm[7] * z;
        let rz = nm[2] * x + nm[5] * y + nm[8] * z;
        let len = (rx * rx + ry * ry + rz * rz).sqrt();
        if len > 1e-12 {
            [(rx / len) as f32, (ry / len) as f32, (rz / len) as f32]
        } else {
            [0.0, 1.0, 0.0]
        }
    }
}
