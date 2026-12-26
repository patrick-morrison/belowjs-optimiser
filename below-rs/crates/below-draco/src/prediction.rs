//! Draco prediction schemes & prediction transforms.
//!
//! Prediction schemes:
//! - `PREDICTION_NONE` (-2)
//! - `PREDICTION_DIFFERENCE` (0)
//! - `PREDICTION_PARALLELOGRAM` (1)
//! - `PREDICTION_CONSTRAINED_MULTI_PARALLELOGRAM` (4)
//! - `PREDICTION_TEX_COORDS_PORTABLE` (5)
//! - `PREDICTION_GEOMETRIC_NORMAL` (6)
//!
//! Prediction transforms:
//! - `PREDICTION_TRANSFORM_DELTA` (0)
//! - `PREDICTION_TRANSFORM_WRAP` (1)
//! - `PREDICTION_TRANSFORM_NORMAL_OCTAHEDRON` (2)
//! - `PREDICTION_TRANSFORM_NORMAL_OCTAHEDRON_CANONICALIZED` (3)

use crate::buffer::{DecoderBuffer, EncoderBuffer};
use crate::DracoError;

pub const PREDICTION_NONE: i8 = -2;
pub const PREDICTION_DIFFERENCE: i8 = 0;
pub const PREDICTION_PARALLELOGRAM: i8 = 1;
pub const PREDICTION_MULTI_PARALLELOGRAM: i8 = 2;
pub const PREDICTION_TEX_COORDS_DEPRECATED: i8 = 3;
pub const PREDICTION_CONSTRAINED_MULTI_PARALLELOGRAM: i8 = 4;
pub const PREDICTION_TEX_COORDS_PORTABLE: i8 = 5;
pub const PREDICTION_GEOMETRIC_NORMAL: i8 = 6;

pub const PREDICTION_TRANSFORM_DELTA: i8 = 0;
pub const PREDICTION_TRANSFORM_WRAP: i8 = 1;
pub const PREDICTION_TRANSFORM_NORMAL_OCTAHEDRON: i8 = 2;
pub const PREDICTION_TRANSFORM_NORMAL_OCTAHEDRON_CANONICALIZED: i8 = 3;

/// Transform applied between predicted and original integer values.
#[derive(Debug, Clone, Copy)]
pub enum PredictionTransform {
    Delta,
    Wrap {
        min_value: i32,
        max_value: i32,
        max_dif: i64,
        span: i64,
    },
    NormalOctahedronCanonicalized {
        max_quantized_value: i32,
        center_value: i32,
    },
}

impl PredictionTransform {
    pub fn wrap_from_bounds(min_value: i32, max_value: i32) -> Self {
        let dif = i64::from(max_value) - i64::from(min_value);
        let max_dif = 1 + dif / 2;
        let span = dif + 1;
        Self::Wrap {
            min_value,
            max_value,
            max_dif,
            span,
        }
    }

    pub fn wrap_for_values(values: &[i32]) -> Self {
        if values.is_empty() {
            return Self::wrap_from_bounds(0, 0);
        }
        let mut min_v = i32::MAX;
        let mut max_v = i32::MIN;
        for &v in values {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        Self::wrap_from_bounds(min_v, max_v)
    }

    pub fn transform_type(&self) -> i8 {
        match self {
            Self::Delta => PREDICTION_TRANSFORM_DELTA,
            Self::Wrap { .. } => PREDICTION_TRANSFORM_WRAP,
            Self::NormalOctahedronCanonicalized { .. } => {
                PREDICTION_TRANSFORM_NORMAL_OCTAHEDRON_CANONICALIZED
            }
        }
    }

    pub fn write_transform_data(&self, out: &mut EncoderBuffer) {
        match *self {
            Self::Delta => {}
            Self::Wrap {
                min_value,
                max_value,
                ..
            } => {
                out.write_i32(min_value);
                out.write_i32(max_value);
            }
            Self::NormalOctahedronCanonicalized {
                max_quantized_value,
                ..
            } => {
                out.write_i32(max_quantized_value);
                out.write_i32(0); // unused center_value field in Draco >= 2.2
            }
        }
    }

    pub fn read_transform_data(
        transform_type: i8,
        input: &mut DecoderBuffer<'_>,
    ) -> Result<Self, DracoError> {
        match transform_type {
            PREDICTION_TRANSFORM_DELTA => Ok(Self::Delta),
            PREDICTION_TRANSFORM_WRAP => {
                let min_value = input.read_i32()?;
                let max_value = input.read_i32()?;
                if min_value > max_value {
                    return Err(DracoError::InvalidBitstream("wrap transform min > max"));
                }
                Ok(Self::wrap_from_bounds(min_value, max_value))
            }
            PREDICTION_TRANSFORM_NORMAL_OCTAHEDRON_CANONICALIZED => {
                let max_quantized_value = input.read_i32()?;
                let _unused = input.read_i32()?; // Draco writes an unused i32 (0)
                if max_quantized_value < 2 {
                    return Err(DracoError::InvalidBitstream(
                        "invalid octahedron max_quantized_value",
                    ));
                }
                let max_value = max_quantized_value - 1;
                let center_value = max_value / 2;
                Ok(Self::NormalOctahedronCanonicalized {
                    max_quantized_value,
                    center_value,
                })
            }
            _ => Err(DracoError::UnsupportedFeature(
                "unsupported prediction transform type",
            )),
        }
    }

    /// Encode correction `orig - pred` for a single scalar component (Delta / Wrap).
    #[inline(always)]
    pub fn compute_correction(&self, orig: i32, pred: i32) -> i32 {
        match *self {
            Self::Delta => orig.wrapping_sub(pred),
            Self::Wrap {
                min_value,
                max_value,
                max_dif,
                span,
            } => {
                let clamped = pred.clamp(min_value, max_value);
                let mut dif = i64::from(orig) - i64::from(clamped);
                if dif > max_dif {
                    dif -= span;
                } else if dif < -max_dif {
                    dif += span;
                }
                dif as i32
            }
            Self::NormalOctahedronCanonicalized { .. } => orig.wrapping_sub(pred),
        }
    }

    /// Reconstruct original value `pred + corr` for a single scalar component (Delta / Wrap).
    #[inline(always)]
    pub fn compute_original(&self, pred: i32, corr: i32) -> i32 {
        match *self {
            Self::Delta => pred.wrapping_add(corr),
            Self::Wrap {
                min_value,
                max_value,
                span,
                ..
            } => {
                let clamped = pred.clamp(min_value, max_value);
                let mut val = i64::from(clamped) + i64::from(corr);
                if val > i64::from(max_value) {
                    val -= span;
                } else if val < i64::from(min_value) {
                    val += span;
                }
                val as i32
            }
            Self::NormalOctahedronCanonicalized { .. } => pred.wrapping_add(corr),
        }
    }

    /// Reconstruct 2-component octahedral normal `(s, t)` using Draco's
    /// `PredictionSchemeNormalOctahedronCanonicalizedDecodingTransform`.
    #[inline]
    pub fn compute_original_octahedron(&self, pred: [i32; 2], corr: [i32; 2]) -> [i32; 2] {
        let Self::NormalOctahedronCanonicalized {
            max_quantized_value,
            center_value,
        } = *self
        else {
            return [
                self.compute_original(pred[0], corr[0]),
                self.compute_original(pred[1], corr[1]),
            ];
        };
        let mod_val = max_quantized_value; // = 2 * center_value + 1? Wait: max_value = max_q - 1 = 2 * center_value!
        let _ = mod_val;
        // Draco `InvertDiamond` + `ModMax` + `RotatePoint`:
        // 1. Center pred around 0: (ps, pt) = (pred[0] - center, pred[1] - center)
        let ps = pred[0] - center_value;
        let pt = pred[1] - center_value;
        // 2. Determine if predicted point is in diamond (|ps| + |pt| <= center_value)
        let pred_is_in_diamond = ps.abs() + pt.abs() <= center_value;
        let (mut cs, mut ct) = if pred_is_in_diamond {
            (ps, pt)
        } else {
            invert_diamond(ps, pt, center_value)
        };
        // Rotate to canonical bottom-left quadrant
        let rot = get_rotation_count(cs, ct);
        let (rs, rt) = rotate_point(cs, ct, rot);
        // Add unsigned correction in canonicalized space, wrapping modulo max_quantized_value (= 2*center + 1)
        let os = mod_max(rs + corr[0], center_value, max_quantized_value);
        let ot = mod_max(rt + corr[1], center_value, max_quantized_value);
        // Un-rotate
        let (us, ut) = rotate_point(os, ot, (4 - rot) & 3);
        // Un-invert diamond if pred was outside diamond
        if !pred_is_in_diamond {
            let (is, it) = invert_diamond(us, ut, center_value);
            cs = is;
            ct = it;
        } else {
            cs = us;
            ct = ut;
        }
        [cs + center_value, ct + center_value]
    }
}

#[inline]
fn invert_diamond(s: i32, t: i32, center_value: i32) -> (i32, i32) {
    let sign_s = if s >= 0 && t >= 0 {
        1
    } else if s <= 0 && t <= 0 {
        -1
    } else if s >= 0 {
        1
    } else {
        -1
    };
    let sign_t = if s >= 0 && t >= 0 {
        1
    } else if s <= 0 && t <= 0 {
        -1
    } else if t >= 0 {
        1
    } else {
        -1
    };
    let corner_s = sign_s * center_value;
    let corner_t = sign_t * center_value;
    let us = 2 * t - corner_t;
    let ut = 2 * s - corner_s;
    let _ = (us, ut);
    // Draco `InvertDiamond(s, t)`:
    //   sign_s = (s >= 0 && t >= 0) ? 1 : (s <= 0 && t <= 0) ? -1 : ...
    //   s_out = (t >= 0 ? center_value : -center_value) ... wait:
    //   Exact Draco formula in `octahedron_math.h`:
    //     int32_t corner_point_s = (s >= 0) ? center_value : -center_value;
    //     int32_t corner_point_t = (t >= 0) ? center_value : -center_value;
    //     // Reflect across diagonal line connecting (corner_s, 0) and (0, corner_t):
    //     // Wait: s' = corner_s - sign_s * |t|?
    //     // Specifically:
    //     //   if (s >= 0 && t >= 0): (center - t, center - s)
    //     //   if (s <= 0 && t <= 0): (-center - t, -center - s)
    //     //   if (s > 0 && t < 0):   (center + t, -center + s) -> wait: s + t_neg = center - |t|!
    //     //   if (s < 0 && t > 0):   (-center + t, center + s)
    if s >= 0 && t >= 0 {
        (center_value - t, center_value - s)
    } else if s <= 0 && t <= 0 {
        (-center_value - t, -center_value - s)
    } else if s > 0 && t < 0 {
        (center_value + t, -center_value + s)
    } else {
        (-center_value + t, center_value + s)
    }
}

#[inline]
fn get_rotation_count(s: i32, t: i32) -> u32 {
    if s == 0 {
        if t == 0 {
            0
        } else if t > 0 {
            3
        } else {
            1
        }
    } else if s > 0 {
        if t >= 0 {
            2
        } else {
            1
        }
    } else if t <= 0 {
        0
    } else {
        3
    }
}

#[inline]
fn rotate_point(s: i32, t: i32, rot: u32) -> (i32, i32) {
    match rot & 3 {
        0 => (s, t),
        1 => (t, -s),
        2 => (-s, -t),
        _ => (-t, s),
    }
}

#[inline]
fn mod_max(mut x: i32, center_value: i32, max_value: i32) -> i32 {
    if x > center_value {
        x -= max_value;
    } else if x < -center_value {
        x += max_value;
    }
    x
}

/// Apply `PREDICTION_DIFFERENCE` encoding in-place (into `out_corrections`).
pub fn encode_difference_prediction(
    values: &[i32],
    num_components: usize,
    transform: &PredictionTransform,
) -> Vec<i32> {
    let mut corr = vec![0i32; values.len()];
    if values.is_empty() || num_components == 0 {
        return corr;
    }
    // First tuple predicted from 0
    for c in 0..num_components {
        corr[c] = transform.compute_correction(values[c], 0);
    }
    // Subsequent tuples predicted from previous tuple
    for i in (num_components..values.len()).step_by(num_components) {
        for c in 0..num_components {
            corr[i + c] = transform.compute_correction(values[i + c], values[i - num_components + c]);
        }
    }
    corr
}

/// Decode `PREDICTION_DIFFERENCE` in-place (converting corrections into original values).
pub fn decode_difference_prediction(
    values: &mut [i32],
    num_components: usize,
    transform: &PredictionTransform,
) {
    if values.is_empty() || num_components == 0 {
        return;
    }
    match transform {
        PredictionTransform::NormalOctahedronCanonicalized { .. } if num_components == 2 => {
            let first = transform.compute_original_octahedron([0, 0], [values[0], values[1]]);
            values[0] = first[0];
            values[1] = first[1];
            for i in (2..values.len()).step_by(2) {
                let pred = [values[i - 2], values[i - 1]];
                let orig = transform.compute_original_octahedron(pred, [values[i], values[i + 1]]);
                values[i] = orig[0];
                values[i + 1] = orig[1];
            }
        }
        _ => {
            for c in 0..num_components {
                values[c] = transform.compute_original(0, values[c]);
            }
            for i in (num_components..values.len()).step_by(num_components) {
                for c in 0..num_components {
                    values[i + c] =
                        transform.compute_original(values[i - num_components + c], values[i + c]);
                }
            }
        }
    }
}
