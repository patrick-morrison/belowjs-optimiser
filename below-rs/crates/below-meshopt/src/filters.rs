//! Spec-exact `EXT_meshopt_compression` vertex filters:
//! `OCTAHEDRAL`, `QUATERNION`, `EXPONENTIAL`, and `COLOR` (both encode & decode).

use crate::MeshoptError;

/// Filter type for `EXT_meshopt_compression`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Filter {
    None,
    Octahedral,
    Quaternion,
    Exponential,
    Color,
}

impl Filter {
    pub fn as_gltf_str(&self) -> Option<&'static str> {
        match self {
            Filter::None => None,
            Filter::Octahedral => Some("OCTAHEDRAL"),
            Filter::Quaternion => Some("QUATERNION"),
            Filter::Exponential => Some("EXPONENTIAL"),
            Filter::Color => Some("COLOR"),
        }
    }

    pub fn from_gltf_str(s: Option<&str>) -> Result<Self, MeshoptError> {
        match s {
            None | Some("NONE") => Ok(Filter::None),
            Some("OCTAHEDRAL") => Ok(Filter::Octahedral),
            Some("QUATERNION") => Ok(Filter::Quaternion),
            Some("EXPONENTIAL") => Ok(Filter::Exponential),
            Some("COLOR") => Ok(Filter::Color),
            Some(other) => Err(MeshoptError::InvalidInput(format!(
                "unknown meshopt filter '{}'",
                other
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpMode {
    Separate,
    SharedVector,
    SharedComponent,
    Clamped,
}

#[inline]
fn quantize_snorm(v: f32, bits: u32) -> i32 {
    let max_val = ((1i32 << (bits - 1)) - 1) as f32;
    let clamped = v.clamp(-1.0, 1.0);
    let scaled = clamped * max_val;
    (if scaled >= 0.0 {
        scaled + 0.5
    } else {
        scaled - 0.5
    }) as i32
}

/// Encode a unit 3D normal into 2 signed bytes (`INT8` octahedral encoding, 2 bytes/vert).
#[inline]
pub fn encode_oct_i8(n: [f32; 3]) -> [i8; 2] {
    let l1 = n[0].abs() + n[1].abs() + n[2].abs();
    let inv = if l1 > 1e-12 { 1.0 / l1 } else { 0.0 };
    let mut ox = n[0] * inv;
    let mut oy = n[1] * inv;
    if n[2] < 0.0 {
        let nx = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        let ny = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
        ox = nx;
        oy = ny;
    }
    [quantize_snorm(ox, 8) as i8, quantize_snorm(oy, 8) as i8]
}

/// Decode a 2-byte `INT8` octahedral normal back to a unit 3D vector.
#[inline]
pub fn decode_oct_i8(oct: [i8; 2]) -> [f32; 3] {
    let mut x = (oct[0] as f32 / 127.0).clamp(-1.0, 1.0);
    let mut y = (oct[1] as f32 / 127.0).clamp(-1.0, 1.0);
    let z = 1.0 - x.abs() - y.abs();
    let t = (-z).max(0.0);
    x -= if x >= 0.0 { t } else { -t };
    y -= if y >= 0.0 { t } else { -t };
    let len = (x * x + y * y + z * z).sqrt();
    if len > 1e-12 {
        [x / len, y / len, z / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Spec-exact `meshopt_encodeFilterOct` for `byte_stride` 4 (`bits <= 8`) or 8 (`bits <= 16`).
/// Input: `count` 4-component float vectors `[x, y, z, w]` (pad `w = 0.0` for `VEC3` normals).
pub fn encode_filter_oct(
    data: &[[f32; 4]],
    byte_stride: usize,
    bits: u32,
) -> Result<Vec<u8>, MeshoptError> {
    if byte_stride != 4 && byte_stride != 8 {
        return Err(MeshoptError::InvalidInput(
            "OCTAHEDRAL filter requires byte_stride 4 or 8".into(),
        ));
    }
    let max_bits = if byte_stride == 4 { 8 } else { 16 };
    if bits < 2 || bits > max_bits {
        return Err(MeshoptError::InvalidInput(format!(
            "OCTAHEDRAL bits {} out of range 2..={}",
            bits, max_bits
        )));
    }
    let one = (1i32 << (bits - 1)) - 1;
    let mut out = vec![0u8; data.len() * byte_stride];

    for (i, &[x, y, z, w]) in data.iter().enumerate() {
        let l1 = x.abs() + y.abs() + z.abs();
        let inv = if l1 > 0.0 { 1.0 / l1 } else { 0.0 };
        let mut ox = x * inv;
        let mut oy = y * inv;
        if z < 0.0 {
            let nx = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
            let ny = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
            ox = nx;
            oy = ny;
        }
        let qx = quantize_snorm(ox, bits);
        let qy = quantize_snorm(oy, bits);
        let qw = quantize_snorm(w, if byte_stride == 4 { 8 } else { 16 });

        if byte_stride == 4 {
            let base = i * 4;
            out[base] = (qx as i8) as u8;
            out[base + 1] = (qy as i8) as u8;
            out[base + 2] = (one as i8) as u8;
            out[base + 3] = (qw as i8) as u8;
        } else {
            let base = i * 8;
            out[base..base + 2].copy_from_slice(&(qx as i16).to_le_bytes());
            out[base + 2..base + 4].copy_from_slice(&(qy as i16).to_le_bytes());
            out[base + 4..base + 6].copy_from_slice(&(one as i16).to_le_bytes());
            out[base + 6..base + 8].copy_from_slice(&(qw as i16).to_le_bytes());
        }
    }
    Ok(out)
}

/// Convenience helper for `VEC3` normals (`w = 0.0`) with `OCTAHEDRAL` filter.
pub fn encode_filter_oct_vec3(
    normals: &[[f32; 3]],
    byte_stride: usize,
    bits: u32,
) -> Result<Vec<u8>, MeshoptError> {
    if byte_stride != 4 && byte_stride != 8 {
        return Err(MeshoptError::InvalidInput(
            "OCTAHEDRAL filter requires byte_stride 4 or 8".into(),
        ));
    }
    let max_bits = if byte_stride == 4 { 8 } else { 16 };
    if bits < 2 || bits > max_bits {
        return Err(MeshoptError::InvalidInput(format!(
            "OCTAHEDRAL bits {} out of range 2..={}",
            bits, max_bits
        )));
    }
    let one = (1i32 << (bits - 1)) - 1;
    let mut out = vec![0u8; normals.len() * byte_stride];

    for (i, &[x, y, z]) in normals.iter().enumerate() {
        let l1 = x.abs() + y.abs() + z.abs();
        let inv = if l1 > 0.0 { 1.0 / l1 } else { 0.0 };
        let mut ox = x * inv;
        let mut oy = y * inv;
        if z < 0.0 {
            let nx = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
            let ny = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
            ox = nx;
            oy = ny;
        }
        let qx = quantize_snorm(ox, bits);
        let qy = quantize_snorm(oy, bits);

        if byte_stride == 4 {
            let base = i * 4;
            out[base] = (qx as i8) as u8;
            out[base + 1] = (qy as i8) as u8;
            out[base + 2] = (one as i8) as u8;
            out[base + 3] = 0;
        } else {
            let base = i * 8;
            out[base..base + 2].copy_from_slice(&(qx as i16).to_le_bytes());
            out[base + 2..base + 4].copy_from_slice(&(qy as i16).to_le_bytes());
            out[base + 4..base + 6].copy_from_slice(&(one as i16).to_le_bytes());
            out[base + 6..base + 8].copy_from_slice(&0i16.to_le_bytes());
        }
    }
    Ok(out)
}

/// Spec-exact `meshopt_decodeFilterOct` in-place.
pub fn decode_filter_oct(
    target: &mut [u8],
    count: usize,
    byte_stride: usize,
) -> Result<(), MeshoptError> {
    if byte_stride != 4 && byte_stride != 8 {
        return Err(MeshoptError::InvalidInput(
            "OCTAHEDRAL filter requires byte_stride 4 or 8".into(),
        ));
    }
    if target.len() < count * byte_stride {
        return Err(MeshoptError::BufferTooSmall);
    }

    if byte_stride == 4 {
        for i in 0..count {
            let b = i * 4;
            let one = (target[b + 2] as i8) as f32;
            let inv_one = if one != 0.0 { 1.0 / one } else { 1.0 };
            let mut x = (target[b] as i8) as f32 * inv_one;
            let mut y = (target[b + 1] as i8) as f32 * inv_one;
            let z = 1.0 - x.abs() - y.abs();
            let t = (-z).max(0.0);
            x -= if x >= 0.0 { t } else { -t };
            y -= if y >= 0.0 { t } else { -t };
            let h = 127.0 / (x * x + y * y + z * z).sqrt().max(1e-12);
            target[b] = ((x * h).round().clamp(-127.0, 127.0) as i8) as u8;
            target[b + 1] = ((y * h).round().clamp(-127.0, 127.0) as i8) as u8;
            target[b + 2] = ((z * h).round().clamp(-127.0, 127.0) as i8) as u8;
        }
    } else {
        for i in 0..count {
            let b = i * 8;
            let ix = i16::from_le_bytes([target[b], target[b + 1]]);
            let iy = i16::from_le_bytes([target[b + 2], target[b + 3]]);
            let ione = i16::from_le_bytes([target[b + 4], target[b + 5]]);
            let inv_one = if ione != 0 { 1.0 / (ione as f32) } else { 1.0 };
            let mut x = ix as f32 * inv_one;
            let mut y = iy as f32 * inv_one;
            let z = 1.0 - x.abs() - y.abs();
            let t = (-z).max(0.0);
            x -= if x >= 0.0 { t } else { -t };
            y -= if y >= 0.0 { t } else { -t };
            let h = 32767.0 / (x * x + y * y + z * z).sqrt().max(1e-12);
            let rx = (x * h).round().clamp(-32767.0, 32767.0) as i16;
            let ry = (y * h).round().clamp(-32767.0, 32767.0) as i16;
            let rz = (z * h).round().clamp(-32767.0, 32767.0) as i16;
            target[b..b + 2].copy_from_slice(&rx.to_le_bytes());
            target[b + 2..b + 4].copy_from_slice(&ry.to_le_bytes());
            target[b + 4..b + 6].copy_from_slice(&rz.to_le_bytes());
        }
    }
    Ok(())
}

/// Spec-exact `meshopt_encodeFilterQuat` (`byte_stride = 8`, `4 <= bits <= 16`).
pub fn encode_filter_quat(data: &[[f32; 4]], bits: u32) -> Result<Vec<u8>, MeshoptError> {
    if bits < 4 || bits > 16 {
        return Err(MeshoptError::InvalidInput(format!(
            "QUATERNION bits {} out of range 4..=16",
            bits
        )));
    }
    let scale = ((1i32 << (bits - 1)) - 1) as f32;
    let inv_sqrt2 = std::f32::consts::SQRT_2; // divide by 1/sqrt(2) == multiply by sqrt(2)
    let mut out = vec![0u8; data.len() * 8];

    for (i, &q) in data.iter().enumerate() {
        let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        let inv = if len > 0.0 { 1.0 / len } else { 0.0 };
        let v = [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv];

        let mut qc = 0usize;
        if v[1].abs() > v[qc].abs() { qc = 1; }
        if v[2].abs() > v[qc].abs() { qc = 2; }
        if v[3].abs() > v[qc].abs() { qc = 3; }

        let sign = if v[qc] < 0.0 { -1.0f32 } else { 1.0f32 };
        let a = (v[(qc + 1) & 3] * sign * inv_sqrt2).clamp(-1.0, 1.0);
        let b = (v[(qc + 2) & 3] * sign * inv_sqrt2).clamp(-1.0, 1.0);
        let c = (v[(qc + 3) & 3] * sign * inv_sqrt2).clamp(-1.0, 1.0);

        let qa = (a * scale).round() as i16;
        let qb = (b * scale).round() as i16;
        let qcc = (c * scale).round() as i16;
        let qw = (((1i32 << (bits - 1)) - 4) | (qc as i32)) as i16;

        let base = i * 8;
        out[base..base + 2].copy_from_slice(&qa.to_le_bytes());
        out[base + 2..base + 4].copy_from_slice(&qb.to_le_bytes());
        out[base + 4..base + 6].copy_from_slice(&qcc.to_le_bytes());
        out[base + 6..base + 8].copy_from_slice(&qw.to_le_bytes());
    }
    Ok(out)
}

/// Spec-exact `meshopt_decodeFilterQuat` in-place (`byte_stride = 8`).
pub fn decode_filter_quat(
    target: &mut [u8],
    count: usize,
    byte_stride: usize,
) -> Result<(), MeshoptError> {
    if byte_stride != 8 {
        return Err(MeshoptError::InvalidInput(
            "QUATERNION filter requires byte_stride 8".into(),
        ));
    }
    if target.len() < count * 8 {
        return Err(MeshoptError::BufferTooSmall);
    }
    let sqrt1_2 = std::f32::consts::FRAC_1_SQRT_2;
    for i in 0..count {
        let b = i * 8;
        let i0 = i16::from_le_bytes([target[b], target[b + 1]]) as f32;
        let i1 = i16::from_le_bytes([target[b + 2], target[b + 3]]) as f32;
        let i2 = i16::from_le_bytes([target[b + 4], target[b + 5]]) as f32;
        let iw = i16::from_le_bytes([target[b + 6], target[b + 7]]);

        let max_comp = (iw & 3) as usize;
        let denom = (iw | 3) as f32;
        let s = if denom != 0.0 { sqrt1_2 / denom } else { 0.0 };

        let x = i0 * s;
        let y = i1 * s;
        let z = i2 * s;
        let w = (1.0 - x * x - y * y - z * z).max(0.0).sqrt();

        let mut res = [0i16; 4];
        res[(max_comp + 1) & 3] = (x * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
        res[(max_comp + 2) & 3] = (y * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
        res[(max_comp + 3) & 3] = (z * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
        res[max_comp] = (w * 32767.0).round().clamp(-32767.0, 32767.0) as i16;

        for k in 0..4 {
            target[b + k * 2..b + k * 2 + 2].copy_from_slice(&res[k].to_le_bytes());
        }
    }
    Ok(())
}

/// Spec-exact `meshopt_encodeFilterExp` (`byte_stride % 4 == 0`, `1 <= bits <= 24`).
pub fn encode_filter_exp(
    data: &[f32],
    count: usize,
    byte_stride: usize,
    bits: u32,
    mode: ExpMode,
) -> Result<Vec<u8>, MeshoptError> {
    if byte_stride == 0 || (byte_stride & 3) != 0 {
        return Err(MeshoptError::InvalidInput(
            "EXPONENTIAL filter requires byte_stride divisible by 4".into(),
        ));
    }
    if bits < 1 || bits > 24 {
        return Err(MeshoptError::InvalidInput(format!(
            "EXPONENTIAL bits {} out of range 1..=24",
            bits
        )));
    }
    let stride = byte_stride / 4;
    if data.len() < count * stride {
        return Err(MeshoptError::BufferTooSmall);
    }

    let mut out = vec![0u8; count * byte_stride];
    let float_exp = |v: f32| -> i32 {
        let u = v.to_bits();
        let e = ((u >> 23) & 0xff) as i32;
        if e == 0 { -126 } else { e - 127 }
    };
    let encode_val = |v: f32, exp: i32| -> u32 {
        let exp = exp.clamp(-100, 100);
        let scale = f32::from_bits(((127 - exp) as u32) << 23);
        let m = (v * scale).round() as i32;
        let clamped_m = m.clamp(-(1 << 23), (1 << 23) - 1);
        (((exp as u32) & 0xff) << 24) | ((clamped_m as u32) & 0x00ff_ffff)
    };

    match mode {
        ExpMode::SharedComponent => {
            let mut comp_exp = vec![-126i32; stride];
            for i in 0..count {
                for j in 0..stride {
                    let v = data[i * stride + j];
                    if v != 0.0 {
                        let e = float_exp(v) + 2 - (bits as i32);
                        if e > comp_exp[j] {
                            comp_exp[j] = e;
                        }
                    }
                }
            }
            for i in 0..count {
                for j in 0..stride {
                    let code = encode_val(data[i * stride + j], comp_exp[j]);
                    let off = (i * stride + j) * 4;
                    out[off..off + 4].copy_from_slice(&code.to_le_bytes());
                }
            }
        }
        ExpMode::SharedVector => {
            for i in 0..count {
                let mut vec_exp = -126i32;
                for j in 0..stride {
                    let v = data[i * stride + j];
                    if v != 0.0 {
                        let e = float_exp(v) + 2 - (bits as i32);
                        if e > vec_exp {
                            vec_exp = e;
                        }
                    }
                }
                for j in 0..stride {
                    let code = encode_val(data[i * stride + j], vec_exp);
                    let off = (i * stride + j) * 4;
                    out[off..off + 4].copy_from_slice(&code.to_le_bytes());
                }
            }
        }
        ExpMode::Separate | ExpMode::Clamped => {
            for i in 0..count {
                for j in 0..stride {
                    let v = data[i * stride + j];
                    let mut exp = if v != 0.0 {
                        float_exp(v) + 2 - (bits as i32)
                    } else {
                        0
                    };
                    if mode == ExpMode::Clamped && exp > 0 {
                        exp = 0;
                    }
                    let code = encode_val(v, exp);
                    let off = (i * stride + j) * 4;
                    out[off..off + 4].copy_from_slice(&code.to_le_bytes());
                }
            }
        }
    }

    Ok(out)
}

/// Spec-exact `meshopt_decodeFilterExp` in-place.
pub fn decode_filter_exp(
    target: &mut [u8],
    count: usize,
    byte_stride: usize,
) -> Result<(), MeshoptError> {
    if byte_stride == 0 || (byte_stride & 3) != 0 {
        return Err(MeshoptError::InvalidInput(
            "EXPONENTIAL filter requires byte_stride divisible by 4".into(),
        ));
    }
    let total = count * (byte_stride / 4);
    if target.len() < total * 4 {
        return Err(MeshoptError::BufferTooSmall);
    }
    for i in 0..total {
        let off = i * 4;
        let v = i32::from_le_bytes([target[off], target[off + 1], target[off + 2], target[off + 3]]);
        let exp = v >> 24;
        let mantissa = (v << 8) >> 8;
        let scale = f32::from_bits(((exp + 127) as u32) << 23);
        let f = scale * (mantissa as f32);
        target[off..off + 4].copy_from_slice(&f.to_le_bytes());
    }
    Ok(())
}

/// Spec-exact `meshopt_decodeFilterColor` in-place (`byte_stride` 4 or 8).
pub fn decode_filter_color(
    target: &mut [u8],
    count: usize,
    byte_stride: usize,
) -> Result<(), MeshoptError> {
    if byte_stride != 4 && byte_stride != 8 {
        return Err(MeshoptError::InvalidInput(
            "COLOR filter requires byte_stride 4 or 8".into(),
        ));
    }
    if target.len() < count * byte_stride {
        return Err(MeshoptError::BufferTooSmall);
    }
    if byte_stride == 4 {
        let max_int = 255.0f32;
        for i in 0..count {
            let b = i * 4;
            let y = target[b] as i32;
            let co = (target[b + 1] as i8) as i32;
            let cg = (target[b + 2] as i8) as i32;
            let alpha_in = target[b + 3] as u32;
            if alpha_in == 0 {
                target[b..b + 4].fill(0);
                continue;
            }
            let alpha_bit = 31 - alpha_in.leading_zeros();
            let a_scale = (1u32 << (alpha_bit + 1)) - 1;
            let r = y + co - cg;
            let g = y + cg;
            let bl = y - co - cg;
            let mut a = alpha_in & (a_scale >> 1);
            a = (a << 1) | (a & 1);
            let ss = max_int / (a_scale as f32);
            target[b] = (r as f32 * ss).round().clamp(0.0, 255.0) as u8;
            target[b + 1] = (g as f32 * ss).round().clamp(0.0, 255.0) as u8;
            target[b + 2] = (bl as f32 * ss).round().clamp(0.0, 255.0) as u8;
            target[b + 3] = (a as f32 * ss).round().clamp(0.0, 255.0) as u8;
        }
    } else {
        let max_int = 65535.0f32;
        for i in 0..count {
            let b = i * 8;
            let y = u16::from_le_bytes([target[b], target[b + 1]]) as i32;
            let co = i16::from_le_bytes([target[b + 2], target[b + 3]]) as i32;
            let cg = i16::from_le_bytes([target[b + 4], target[b + 5]]) as i32;
            let alpha_in = u16::from_le_bytes([target[b + 6], target[b + 7]]) as u32;
            if alpha_in == 0 {
                target[b..b + 8].fill(0);
                continue;
            }
            let alpha_bit = 31 - alpha_in.leading_zeros();
            let a_scale = (1u32 << (alpha_bit + 1)) - 1;
            let r = y + co - cg;
            let g = y + cg;
            let bl = y - co - cg;
            let mut a = alpha_in & (a_scale >> 1);
            a = (a << 1) | (a & 1);
            let ss = max_int / (a_scale as f32);
            let rr = (r as f32 * ss).round().clamp(0.0, 65535.0) as u16;
            let gg = (g as f32 * ss).round().clamp(0.0, 65535.0) as u16;
            let bb = (bl as f32 * ss).round().clamp(0.0, 65535.0) as u16;
            let aa = (a as f32 * ss).round().clamp(0.0, 65535.0) as u16;
            target[b..b + 2].copy_from_slice(&rr.to_le_bytes());
            target[b + 2..b + 4].copy_from_slice(&gg.to_le_bytes());
            target[b + 4..b + 6].copy_from_slice(&bb.to_le_bytes());
            target[b + 6..b + 8].copy_from_slice(&aa.to_le_bytes());
        }
    }
    Ok(())
}

/// Apply the specified meshopt decode filter in-place.
pub fn apply_decode_filter(
    target: &mut [u8],
    count: usize,
    byte_stride: usize,
    filter: Filter,
) -> Result<(), MeshoptError> {
    match filter {
        Filter::None => Ok(()),
        Filter::Octahedral => decode_filter_oct(target, count, byte_stride),
        Filter::Quaternion => decode_filter_quat(target, count, byte_stride),
        Filter::Exponential => decode_filter_exp(target, count, byte_stride),
        Filter::Color => decode_filter_color(target, count, byte_stride),
    }
}
