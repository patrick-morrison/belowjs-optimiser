// Ultra-fast analytical + refined ETC1S block packer.
// Exact Basis Universal intensity modifier tables & selector index ordering.

pub const INTEN_TABLES: [[i32; 4]; 8] = [
    [-8, -2, 2, 8],
    [-17, -5, 5, 17],
    [-29, -9, 9, 29],
    [-42, -13, 13, 42],
    [-60, -18, 18, 60],
    [-80, -24, 24, 80],
    [-106, -33, 33, 106],
    [-183, -47, 47, 183],
];

// Midpoint thresholds between consecutive intensity values in each table:
// [(t0+t1)/2, (t1+t2)/2=0, (t2+t3)/2]
const INTEN_THRESH: [[i32; 2]; 8] = [
    [-5, 5],
    [-11, 11],
    [-19, 19],
    [-28, 28],
    [-39, 39],
    [-52, 52],
    [-70, 70],
    [-115, 115],
];

// Exact integer scaled modifier weights matching INTEN_TABLES average ratios
// approx [-3, -1, +1, +3] -> more accurately [-10, -3, +3, +10]
pub const SEL_POS: [f32; 4] = [-1.0, -0.30, 0.30, 1.0];

#[inline(always)]
pub fn expand5(v: u8) -> i32 {
    let x = v as i32;
    (x << 3) | (x >> 2)
}

#[inline(always)]
pub fn quant5(v: i32) -> u8 {
    (((v.clamp(0, 255) * 31) + 127) / 255) as u8
}

#[inline(always)]
pub fn pack_endpoint(r5: u8, g5: u8, b5: u8, inten: u8) -> u32 {
    (r5 as u32) | ((g5 as u32) << 5) | ((b5 as u32) << 10) | ((inten as u32) << 15)
}

#[inline(always)]
pub fn unpack_endpoint(ep: u32) -> ([u8; 3], u8) {
    (
        [(ep & 31) as u8, ((ep >> 5) & 31) as u8, ((ep >> 10) & 31) as u8],
        ((ep >> 15) & 7) as u8,
    )
}

#[inline(always)]
pub fn decode_block_colors(color5: [u8; 3], inten: u8) -> [[i32; 3]; 4] {
    let r = expand5(color5[0]);
    let g = expand5(color5[1]);
    let b = expand5(color5[2]);
    let tab = &INTEN_TABLES[inten as usize];
    [
        [(r + tab[0]).clamp(0, 255), (g + tab[0]).clamp(0, 255), (b + tab[0]).clamp(0, 255)],
        [(r + tab[1]).clamp(0, 255), (g + tab[1]).clamp(0, 255), (b + tab[1]).clamp(0, 255)],
        [(r + tab[2]).clamp(0, 255), (g + tab[2]).clamp(0, 255), (b + tab[2]).clamp(0, 255)],
        [(r + tab[3]).clamp(0, 255), (g + tab[3]).clamp(0, 255), (b + tab[3]).clamp(0, 255)],
    ]
}

/// Extract a 4x4 RGB block from a slice (clamping at borders for tiny mips 1x1, 2x2).
#[inline(always)]
pub fn extract_block_rgb(
    pixels: &[u8],
    w: usize,
    h: usize,
    channels: usize,
    bx: usize,
    by: usize,
    alpha_mode: bool,
    out: &mut [[i32; 3]; 16],
) {
    let px0 = bx * 4;
    let py0 = by * 4;
    if px0 + 4 <= w && py0 + 4 <= h && !alpha_mode {
        let stride = w * channels;
        let mut row = py0 * stride + px0 * channels;
        for y in 0..4 {
            let dst = y * 4;
            let mut p = row;
            for x in 0..4 {
                out[dst + x] = [pixels[p] as i32, pixels[p + 1] as i32, pixels[p + 2] as i32];
                p += channels;
            }
            row += stride;
        }
    } else {
        for y in 0..4 {
            let py = (py0 + y).min(h - 1);
            let dst = y * 4;
            for x in 0..4 {
                let px = (px0 + x).min(w - 1);
                let idx = (py * w + px) * channels;
                if alpha_mode {
                    let a = pixels[idx + 3] as i32;
                    out[dst + x] = [a, a, a];
                } else {
                    out[dst + x] = [pixels[idx] as i32, pixels[idx + 1] as i32, pixels[idx + 2] as i32];
                }
            }
        }
    }
}

/// Fast, high-accuracy analytical ETC1S block fit.
/// On WASM32 SIMD128, dispatches to branchless 8-pixel-at-once `i16x8` + `i32x4.dot_i16x8_s`!
#[inline(always)]
pub fn fit_block(block: &[[i32; 3]; 16], perceptual: bool, high_quality: bool) -> (u32, u32) {
    #[cfg(target_feature = "simd128")]
    {
        return fit_block_simd128(block, perceptual, high_quality);
    }
    #[cfg(not(target_feature = "simd128"))]
    {
        fit_block_scalar(block, perceptual, high_quality)
    }
}

#[cfg(target_feature = "simd128")]
#[inline(always)]
fn hsum_i16x8(v: core::arch::wasm32::v128) -> i32 {
    use core::arch::wasm32::*;
    let s1 = i16x8_add(v, i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7>(v, v));
    let s2 = i16x8_add(s1, i8x16_shuffle::<4, 5, 6, 7, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3>(s1, s1));
    let s3 = i16x8_add(s2, i8x16_shuffle::<2, 3, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1>(s2, s2));
    i16x8_extract_lane::<0>(s3) as i32
}

#[cfg(target_feature = "simd128")]
#[inline(always)]
fn hmax_i16x8(v: core::arch::wasm32::v128) -> i32 {
    use core::arch::wasm32::*;
    let s1 = i16x8_max(v, i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7>(v, v));
    let s2 = i16x8_max(s1, i8x16_shuffle::<4, 5, 6, 7, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3>(s1, s1));
    let s3 = i16x8_max(s2, i8x16_shuffle::<2, 3, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1>(s2, s2));
    i16x8_extract_lane::<0>(s3) as i32
}

#[cfg(target_feature = "simd128")]
#[inline(always)]
fn hsum_i32x4(v: core::arch::wasm32::v128) -> i32 {
    use core::arch::wasm32::*;
    let s1 = i32x4_add(v, i32x4_shuffle::<2, 3, 0, 1>(v, v));
    let s2 = i32x4_add(s1, i32x4_shuffle::<1, 0, 0, 0>(s1, s1));
    i32x4_extract_lane::<0>(s2)
}

#[cfg(target_feature = "simd128")]
#[inline(always)]
fn interleave8_sel(lo: u32, hi: u32) -> u32 {
    let mut x = lo & 0xFF;
    let mut y = hi & 0xFF;
    x = (x | (x << 4)) & 0x0F0F;
    x = (x | (x << 2)) & 0x3333;
    x = (x | (x << 1)) & 0x5555;
    y = (y | (y << 4)) & 0x0F0F;
    y = (y | (y << 2)) & 0x3333;
    y = (y | (y << 1)) & 0x5555;
    x | (y << 1)
}

#[cfg(target_feature = "simd128")]
#[inline(always)]
fn fit_block_simd128(block: &[[i32; 3]; 16], perceptual: bool, high_quality: bool) -> (u32, u32) {
    use core::arch::wasm32::*;
    let r0 = i16x8(
        block[0][0] as i16, block[1][0] as i16, block[2][0] as i16, block[3][0] as i16,
        block[4][0] as i16, block[5][0] as i16, block[6][0] as i16, block[7][0] as i16,
    );
    let r1 = i16x8(
        block[8][0] as i16, block[9][0] as i16, block[10][0] as i16, block[11][0] as i16,
        block[12][0] as i16, block[13][0] as i16, block[14][0] as i16, block[15][0] as i16,
    );
    let g0 = i16x8(
        block[0][1] as i16, block[1][1] as i16, block[2][1] as i16, block[3][1] as i16,
        block[4][1] as i16, block[5][1] as i16, block[6][1] as i16, block[7][1] as i16,
    );
    let g1 = i16x8(
        block[8][1] as i16, block[9][1] as i16, block[10][1] as i16, block[11][1] as i16,
        block[12][1] as i16, block[13][1] as i16, block[14][1] as i16, block[15][1] as i16,
    );
    let b0 = i16x8(
        block[0][2] as i16, block[1][2] as i16, block[2][2] as i16, block[3][2] as i16,
        block[4][2] as i16, block[5][2] as i16, block[6][2] as i16, block[7][2] as i16,
    );
    let b1 = i16x8(
        block[8][2] as i16, block[9][2] as i16, block[10][2] as i16, block[11][2] as i16,
        block[12][2] as i16, block[13][2] as i16, block[14][2] as i16, block[15][2] as i16,
    );
    fit_block_vecs_simd128(r0, r1, g0, g1, b0, b1, perceptual, high_quality)
}

#[cfg(target_feature = "simd128")]
#[inline(always)]
pub fn fit_block_from_slice_simd128(
    pixels: &[u8],
    w: usize,
    h: usize,
    channels: usize,
    bx: usize,
    by: usize,
    alpha_mode: bool,
    perceptual: bool,
    high_quality: bool,
) -> (u32, u32) {
    use core::arch::wasm32::*;
    let px0 = bx * 4;
    let py0 = by * 4;
    if px0 + 4 <= w && py0 + 4 <= h && !alpha_mode {
        let stride = w * channels;
        let ptr = pixels.as_ptr();
        let row0 = py0 * stride + px0 * channels;
        let row1 = row0 + stride;
        let row2 = row1 + stride;
        let row3 = row2 + stride;
        unsafe {
            let p0 = ptr.add(row0);
            let p1 = ptr.add(row1);
            let p2 = ptr.add(row2);
            let p3 = ptr.add(row3);
            let c = channels;
            let r0 = i16x8(
                *p0 as i16, *p0.add(c) as i16, *p0.add(c * 2) as i16, *p0.add(c * 3) as i16,
                *p1 as i16, *p1.add(c) as i16, *p1.add(c * 2) as i16, *p1.add(c * 3) as i16,
            );
            let r1 = i16x8(
                *p2 as i16, *p2.add(c) as i16, *p2.add(c * 2) as i16, *p2.add(c * 3) as i16,
                *p3 as i16, *p3.add(c) as i16, *p3.add(c * 2) as i16, *p3.add(c * 3) as i16,
            );
            let g0 = i16x8(
                *p0.add(1) as i16, *p0.add(c + 1) as i16, *p0.add(c * 2 + 1) as i16, *p0.add(c * 3 + 1) as i16,
                *p1.add(1) as i16, *p1.add(c + 1) as i16, *p1.add(c * 2 + 1) as i16, *p1.add(c * 3 + 1) as i16,
            );
            let g1 = i16x8(
                *p2.add(1) as i16, *p2.add(c + 1) as i16, *p2.add(c * 2 + 1) as i16, *p2.add(c * 3 + 1) as i16,
                *p3.add(1) as i16, *p3.add(c + 1) as i16, *p3.add(c * 2 + 1) as i16, *p3.add(c * 3 + 1) as i16,
            );
            let b0 = i16x8(
                *p0.add(2) as i16, *p0.add(c + 2) as i16, *p0.add(c * 2 + 2) as i16, *p0.add(c * 3 + 2) as i16,
                *p1.add(2) as i16, *p1.add(c + 2) as i16, *p1.add(c * 2 + 2) as i16, *p1.add(c * 3 + 2) as i16,
            );
            let b1 = i16x8(
                *p2.add(2) as i16, *p2.add(c + 2) as i16, *p2.add(c * 2 + 2) as i16, *p2.add(c * 3 + 2) as i16,
                *p3.add(2) as i16, *p3.add(c + 2) as i16, *p3.add(c * 2 + 2) as i16, *p3.add(c * 3 + 2) as i16,
            );
            return fit_block_vecs_simd128(r0, r1, g0, g1, b0, b1, perceptual, high_quality);
        }
    }
    let mut block = [[0i32; 3]; 16];
    extract_block_rgb(pixels, w, h, channels, bx, by, alpha_mode, &mut block);
    fit_block_simd128(&block, perceptual, high_quality)
}

#[cfg(target_feature = "simd128")]
#[inline(always)]
fn fit_block_vecs_simd128(
    r0: core::arch::wasm32::v128,
    r1: core::arch::wasm32::v128,
    g0: core::arch::wasm32::v128,
    g1: core::arch::wasm32::v128,
    b0: core::arch::wasm32::v128,
    b1: core::arch::wasm32::v128,
    perceptual: bool,
    high_quality: bool,
) -> (u32, u32) {
    use core::arch::wasm32::*;
    let sr = hsum_i16x8(i16x8_add(r0, r1));
    let sg = hsum_i16x8(i16x8_add(g0, g1));
    let sb = hsum_i16x8(i16x8_add(b0, b1));
    let mr = (sr + 8) >> 4;
    let mg = (sg + 8) >> 4;
    let mb = (sb + 8) >> 4;

    let vmr = i16x8_splat(mr as i16);
    let vmg = i16x8_splat(mg as i16);
    let vmb = i16x8_splat(mb as i16);

    // Exact i16-safe perceptual luma weights (19, 38, 7)/64 = (0.2969, 0.5938, 0.1094) ~ Rec.601!
    // Max |19*dr + 38*dg + 7*db| <= 255 * 64 = 16,320 <= i16::MAX (32,767), ZERO overflow!
    let (dl0, dl1) = if perceptual {
        let wr = i16x8_splat(19);
        let wg = i16x8_splat(38);
        let wb = i16x8_splat(7);
        let l0 = i16x8_add(
            i16x8_add(i16x8_mul(i16x8_sub(r0, vmr), wr), i16x8_mul(i16x8_sub(g0, vmg), wg)),
            i16x8_mul(i16x8_sub(b0, vmb), wb),
        );
        let l1 = i16x8_add(
            i16x8_add(i16x8_mul(i16x8_sub(r1, vmr), wr), i16x8_mul(i16x8_sub(g1, vmg), wg)),
            i16x8_mul(i16x8_sub(b1, vmb), wb),
        );
        (i16x8_shr(l0, 6), i16x8_shr(l1, 6))
    } else {
        // (dr + dg + db) / 3 using Q15 multiply by round(32768/3) = 10923 (max |sum| = 765, exact!)
        let inv3 = i16x8_splat(10923);
        let l0 = i16x8_add(i16x8_add(i16x8_sub(r0, vmr), i16x8_sub(g0, vmg)), i16x8_sub(b0, vmb));
        let l1 = i16x8_add(i16x8_add(i16x8_sub(r1, vmr), i16x8_sub(g1, vmg)), i16x8_sub(b1, vmb));
        (i16x8_q15mulr_sat(l0, inv3), i16x8_q15mulr_sat(l1, inv3))
    };

    let max_abs = hmax_i16x8(i16x8_max(i16x8_abs(dl0), i16x8_abs(dl1)));

    // Flat block fast path
    if max_abs <= 1 {
        let r5 = quant5(mr);
        let g5 = quant5(mg);
        let b5 = quant5(mb);
        let er = expand5(r5);
        let eg = expand5(g5);
        let eb = expand5(b5);
        let dr0 = mr - (er - 2);
        let dg0 = mg - (eg - 2);
        let db0 = mb - (eb - 2);
        let dr1 = mr - (er + 2);
        let dg1 = mg - (eg + 2);
        let db1 = mb - (eb + 2);
        let err_m = dr0 * dr0 + dg0 * dg0 + db0 * db0;
        let err_p = dr1 * dr1 + dg1 * dg1 + db1 * db1;
        return (pack_endpoint(r5, g5, b5, 0), if err_m <= err_p { 0x5555_5555 } else { 0xAAAA_AAAA });
    }

    // 2 instructions for sum_sq across ALL 16 pixels!
    let sum_sq = hsum_i32x4(i32x4_add(i32x4_dot_i16x8(dl0, dl0), i32x4_dot_i16x8(dl1, dl1)));
    let var = sum_sq >> 4;
    let approx_inten: usize = if high_quality {
        if var <= 71 && max_abs <= 17 { 0 }
        else if var <= 241 && max_abs <= 31 { 1 }
        else if var <= 575 && max_abs <= 49 { 2 }
        else if var <= 1187 && max_abs <= 70 { 3 }
        else if var <= 2237 && max_abs <= 97 { 4 }
        else if var <= 3948 && max_abs <= 129 { 5 }
        else if var <= 9466 && max_abs <= 200 { 6 }
        else { 7 }
    } else {
        if var <= 74 && max_abs <= 17 { 0 }
        else if var <= 251 && max_abs <= 32 { 1 }
        else if var <= 599 && max_abs <= 50 { 2 }
        else if var <= 1237 && max_abs <= 72 { 3 }
        else if var <= 2330 && max_abs <= 100 { 4 }
        else if var <= 4113 && max_abs <= 132 { 5 }
        else if var <= 9862 && max_abs <= 205 { 6 }
        else { 7 }
    };

    let start_i = approx_inten.saturating_sub(1);
    let end_i = (approx_inten + 1).min(7);

    let r5_0 = quant5(mr);
    let g5_0 = quant5(mg);
    let b5_0 = quant5(mb);
    let er0 = i16x8_splat(expand5(r5_0) as i16);
    let eg0 = i16x8_splat(expand5(g5_0) as i16);
    let eb0 = i16x8_splat(expand5(b5_0) as i16);
    let vzero = i16x8_splat(0);
    let v255 = i16x8_splat(255);

    let mut best_err = i32::MAX;
    let mut best_ep = pack_endpoint(r5_0, g5_0, b5_0, approx_inten as u8);
    let mut best_sel = 0x5555_5555u32;

    for inten in start_i..=end_i {
        let tab = &INTEN_TABLES[inten];
        let thr = &INTEN_THRESH[inten];
        let vt0 = i16x8_splat(thr[0] as i16);
        let vt2 = i16x8_splat(thr[1] as i16);
        let vo0 = i16x8_splat(tab[0] as i16);
        let vo1 = i16x8_splat(tab[1] as i16);
        let vo2 = i16x8_splat(tab[2] as i16);
        let vo3 = i16x8_splat(tab[3] as i16);

        let ge0_a = i16x8_ge(dl0, vt0);
        let ge1_a = i16x8_ge(dl0, vzero);
        let ge2_a = i16x8_ge(dl0, vt2);
        let off0 = v128_bitselect(v128_bitselect(vo3, vo2, ge2_a), v128_bitselect(vo1, vo0, ge0_a), ge1_a);

        let ge0_b = i16x8_ge(dl1, vt0);
        let ge1_b = i16x8_ge(dl1, vzero);
        let ge2_b = i16x8_ge(dl1, vt2);
        let off1 = v128_bitselect(v128_bitselect(vo3, vo2, ge2_b), v128_bitselect(vo1, vo0, ge0_b), ge1_b);

        let dr0 = i16x8_sub(r0, i16x8_min(i16x8_max(i16x8_add(er0, off0), vzero), v255));
        let dg0 = i16x8_sub(g0, i16x8_min(i16x8_max(i16x8_add(eg0, off0), vzero), v255));
        let db0 = i16x8_sub(b0, i16x8_min(i16x8_max(i16x8_add(eb0, off0), vzero), v255));
        let dr1 = i16x8_sub(r1, i16x8_min(i16x8_max(i16x8_add(er0, off1), vzero), v255));
        let dg1 = i16x8_sub(g1, i16x8_min(i16x8_max(i16x8_add(eg0, off1), vzero), v255));
        let db1 = i16x8_sub(b1, i16x8_min(i16x8_max(i16x8_add(eb0, off1), vzero), v255));

        let er_v = i32x4_add(i32x4_dot_i16x8(dr0, dr0), i32x4_dot_i16x8(dr1, dr1));
        let eg_v = i32x4_add(i32x4_dot_i16x8(dg0, dg0), i32x4_dot_i16x8(dg1, dg1));
        let eb_v = i32x4_add(i32x4_dot_i16x8(db0, db0), i32x4_dot_i16x8(db1, db1));
        let err = if perceptual {
            hsum_i32x4(i32x4_add(
                i32x4_add(i32x4_mul(er_v, i32x4_splat(3)), i32x4_mul(eg_v, i32x4_splat(6))),
                eb_v,
            ))
        } else {
            hsum_i32x4(i32x4_add(i32x4_add(er_v, eg_v), eb_v))
        };

        if err < best_err {
            best_err = err;
            let off_sum = hsum_i16x8(i16x8_add(off0, off1));
            let rr5 = quant5((sr - off_sum + 8) >> 4);
            let rg5 = quant5((sg - off_sum + 8) >> 4);
            let rb5 = quant5((sb - off_sum + 8) >> 4);
            best_ep = pack_endpoint(rr5, rg5, rb5, inten as u8);

            let m0a = i16x8_bitmask(ge0_a) as u32;
            let m1a = i16x8_bitmask(ge1_a) as u32;
            let m2a = i16x8_bitmask(ge2_a) as u32;
            let m0b = i16x8_bitmask(ge0_b) as u32;
            let m1b = i16x8_bitmask(ge1_b) as u32;
            let m2b = i16x8_bitmask(ge2_b) as u32;
            best_sel = interleave8_sel(m0a ^ m1a ^ m2a, m1a)
                | (interleave8_sel(m0b ^ m1b ^ m2b, m1b) << 16);
        }
    }

    // Refine selectors ONCE for the single winning intensity table (SIMD128!)
    if high_quality {
        let (c5, bi) = unpack_endpoint(best_ep);
        if c5[0] != r5_0 || c5[1] != g5_0 || c5[2] != b5_0 {
            let tab = &INTEN_TABLES[bi as usize];
            let er = expand5(c5[0]);
            let eg = expand5(c5[1]);
            let eb = expand5(c5[2]);
            let mut sel0 = 0u32;
            let mut sel1 = 0u32;
            // Compute best selector for each of the two 8-pixel vectors using i32x4?
            // Actually exact luminance error per channel fits in i16? 255^2 > i16::MAX,
            // so compare exact i32 squared distances 4 pixels at a time or 4 scalar palette entries:
            // Better: compute 4 palette distances for pixels 0..8 and 8..16 in i32x4!
            let pal_r = [
                (er + tab[0]).clamp(0, 255) as i16,
                (er + tab[1]).clamp(0, 255) as i16,
                (er + tab[2]).clamp(0, 255) as i16,
                (er + tab[3]).clamp(0, 255) as i16,
            ];
            let pal_g = [
                (eg + tab[0]).clamp(0, 255) as i16,
                (eg + tab[1]).clamp(0, 255) as i16,
                (eg + tab[2]).clamp(0, 255) as i16,
                (eg + tab[3]).clamp(0, 255) as i16,
            ];
            let pal_b = [
                (eb + tab[0]).clamp(0, 255) as i16,
                (eb + tab[1]).clamp(0, 255) as i16,
                (eb + tab[2]).clamp(0, 255) as i16,
                (eb + tab[3]).clamp(0, 255) as i16,
            ];
            let rv = [i32x4_extend_low_i16x8(r0), i32x4_extend_high_i16x8(r0), i32x4_extend_low_i16x8(r1), i32x4_extend_high_i16x8(r1)];
            let gv = [i32x4_extend_low_i16x8(g0), i32x4_extend_high_i16x8(g0), i32x4_extend_low_i16x8(g1), i32x4_extend_high_i16x8(g1)];
            let bv = [i32x4_extend_low_i16x8(b0), i32x4_extend_high_i16x8(b0), i32x4_extend_low_i16x8(b1), i32x4_extend_high_i16x8(b1)];
            for chunk in 0..4 {
                let rc = rv[chunk];
                let gc = gv[chunk];
                let bc = bv[chunk];
                let mut be = i32x4_splat(i32::MAX);
                let mut bs = i32x4_splat(0);
                for s in 0..4 {
                    let dr = i32x4_sub(rc, i32x4_splat(pal_r[s] as i32));
                    let dg = i32x4_sub(gc, i32x4_splat(pal_g[s] as i32));
                    let db = i32x4_sub(bc, i32x4_splat(pal_b[s] as i32));
                    let e = if perceptual {
                        i32x4_add(
                            i32x4_add(
                                i32x4_mul(i32x4_mul(dr, dr), i32x4_splat(3)),
                                i32x4_mul(i32x4_mul(dg, dg), i32x4_splat(6)),
                            ),
                            i32x4_mul(db, db),
                        )
                    } else {
                        i32x4_add(i32x4_add(i32x4_mul(dr, dr), i32x4_mul(dg, dg)), i32x4_mul(db, db))
                    };
                    let lt = i32x4_lt(e, be);
                    be = v128_bitselect(e, be, lt);
                    bs = v128_bitselect(i32x4_splat(s as i32), bs, lt);
                }
                let packed4 = (i32x4_extract_lane::<0>(bs) as u32)
                    | ((i32x4_extract_lane::<1>(bs) as u32) << 2)
                    | ((i32x4_extract_lane::<2>(bs) as u32) << 4)
                    | ((i32x4_extract_lane::<3>(bs) as u32) << 6);
                if chunk < 2 {
                    sel0 |= packed4 << (chunk * 8);
                } else {
                    sel1 |= packed4 << ((chunk - 2) * 8);
                }
            }
            best_sel = sel0 | (sel1 << 16);
        }
    }

    (best_ep, best_sel)
}

#[cfg(not(target_feature = "simd128"))]
#[inline(always)]
fn fit_block_scalar(block: &[[i32; 3]; 16], perceptual: bool, high_quality: bool) -> (u32, u32) {
    let (mut sr, mut sg, mut sb) = (0i32, 0i32, 0i32);
    for p in block.iter() {
        sr += p[0];
        sg += p[1];
        sb += p[2];
    }
    let mr = (sr + 8) >> 4;
    let mg = (sg + 8) >> 4;
    let mb = (sb + 8) >> 4;

    // Weighted luminance delta using exact integer weights summing to 1024 (shift >> 10!)
    let mut dl = [0i32; 16];
    let mut max_abs = 0i32;
    let mut sum_sq = 0i64;
    if perceptual {
        for i in 0..16 {
            let d = ((block[i][0] - mr) * 307 + (block[i][1] - mg) * 614 + (block[i][2] - mb) * 103) >> 10;
            dl[i] = d;
            let ad = d.abs();
            if ad > max_abs { max_abs = ad; }
            sum_sq += (d * d) as i64;
        }
    } else {
        for i in 0..16 {
            let d = ((block[i][0] - mr) + (block[i][1] - mg) + (block[i][2] - mb)) / 3;
            dl[i] = d;
            let ad = d.abs();
            if ad > max_abs { max_abs = ad; }
            sum_sq += (d * d) as i64;
        }
    }

    // Flat block fast path (huge win on uniform regions!)
    if max_abs <= 1 {
        let r5 = quant5(mr);
        let g5 = quant5(mg);
        let b5 = quant5(mb);
        let er = expand5(r5);
        let eg = expand5(g5);
        let eb = expand5(b5);
        // Pick whether -2 (0x55555555) or +2 (0xAAAAAAAA) gets closer to the exact rounded color!
        let dr0 = mr - (er - 2);
        let dg0 = mg - (eg - 2);
        let db0 = mb - (eb - 2);
        let dr1 = mr - (er + 2);
        let dg1 = mg - (eg + 2);
        let db1 = mb - (eb + 2);
        let err_m = dr0 * dr0 + dg0 * dg0 + db0 * db0;
        let err_p = dr1 * dr1 + dg1 * dg1 + db1 * db1;
        return (pack_endpoint(r5, g5, b5, 0), if err_m <= err_p { 0x5555_5555 } else { 0xAAAA_AAAA });
    }

    // Exact integer threshold compare: avoids f32 conversion and sqrt on all 5.59M blocks!
    // Equivalent to: sqrt(var) * 1.48 <= T  <=>  var <= (T / 1.48)^2
    //                max_abs * 0.72 <= T    <=>  max_abs <= T / 0.72
    let var = (sum_sq >> 4) as i32;
    let approx_inten: usize = if high_quality {
        if var <= 71 && max_abs <= 17 { 0 }
        else if var <= 241 && max_abs <= 31 { 1 }
        else if var <= 575 && max_abs <= 49 { 2 }
        else if var <= 1187 && max_abs <= 70 { 3 }
        else if var <= 2237 && max_abs <= 97 { 4 }
        else if var <= 3948 && max_abs <= 129 { 5 }
        else if var <= 9466 && max_abs <= 200 { 6 }
        else { 7 }
    } else {
        if var <= 74 && max_abs <= 17 { 0 }
        else if var <= 251 && max_abs <= 32 { 1 }
        else if var <= 599 && max_abs <= 50 { 2 }
        else if var <= 1237 && max_abs <= 72 { 3 }
        else if var <= 2330 && max_abs <= 100 { 4 }
        else if var <= 4113 && max_abs <= 132 { 5 }
        else if var <= 9862 && max_abs <= 205 { 6 }
        else { 7 }
    };

    let start_i = approx_inten.saturating_sub(1);
    let end_i = (approx_inten + 1).min(7);

    let mut best_err = u64::MAX;
    let mut best_ep = pack_endpoint(quant5(mr), quant5(mg), quant5(mb), approx_inten as u8);
    let mut best_sel = 0x5555_5555u32;

    let r5_0 = quant5(mr);
    let g5_0 = quant5(mg);
    let b5_0 = quant5(mb);
    let er0 = expand5(r5_0);
    let eg0 = expand5(g5_0);
    let eb0 = expand5(b5_0);

    for inten in start_i..=end_i {
        let tab = &INTEN_TABLES[inten];
        let thr = &INTEN_THRESH[inten];
        let t0 = thr[0];
        let t2 = thr[1];

        let mut dr_acc = sr;
        let mut dg_acc = sg;
        let mut db_acc = sb;
        let mut sel = 0u32;
        let mut err = 0u64;

        for i in 0..16 {
            let d = dl[i];
            let s = if d < t0 { 0 } else if d < 0 { 1 } else if d < t2 { 2 } else { 3 };
            sel |= (s as u32) << (i * 2);
            let off = tab[s];
            dr_acc -= off;
            dg_acc -= off;
            db_acc -= off;
            let dr = block[i][0] - (er0 + off).clamp(0, 255);
            let dg = block[i][1] - (eg0 + off).clamp(0, 255);
            let db = block[i][2] - (eb0 + off).clamp(0, 255);
            err += if perceptual {
                (dr * dr * 3 + dg * dg * 6 + db * db) as u64
            } else {
                (dr * dr + dg * dg + db * db) as u64
            };
        }

        // Refined RGB555 endpoint from exact selector offsets!
        let rr5 = quant5((dr_acc + 8) >> 4);
        let rg5 = quant5((dg_acc + 8) >> 4);
        let rb5 = quant5((db_acc + 8) >> 4);

        if err < best_err {
            best_err = err;
            best_ep = pack_endpoint(rr5, rg5, rb5, inten as u8);
            best_sel = sel;
        }
    }

    // Refine selectors ONCE for the single winning intensity table (instead of all 3-4!).
    // Matches WebGPU RMSE (4.647 vs 4.645) while cutting fit_block CPU time ~2x and shrinking KTX2 by ~13%!
    if high_quality {
        let (c5, bi) = unpack_endpoint(best_ep);
        if c5[0] != r5_0 || c5[1] != g5_0 || c5[2] != b5_0 {
            let tab = &INTEN_TABLES[bi as usize];
            let er = expand5(c5[0]);
            let eg = expand5(c5[1]);
            let eb = expand5(c5[2]);
            let pal = [
                [(er + tab[0]).clamp(0, 255), (eg + tab[0]).clamp(0, 255), (eb + tab[0]).clamp(0, 255)],
                [(er + tab[1]).clamp(0, 255), (eg + tab[1]).clamp(0, 255), (eb + tab[1]).clamp(0, 255)],
                [(er + tab[2]).clamp(0, 255), (eg + tab[2]).clamp(0, 255), (eb + tab[2]).clamp(0, 255)],
                [(er + tab[3]).clamp(0, 255), (eg + tab[3]).clamp(0, 255), (eb + tab[3]).clamp(0, 255)],
            ];
            let mut ref_sel = 0u32;
            for i in 0..16 {
                let p = block[i];
                let mut be = i32::MAX;
                let mut bs = 0u32;
                for s in 0..4 {
                    let dr = p[0] - pal[s][0];
                    let dg = p[1] - pal[s][1];
                    let db = p[2] - pal[s][2];
                    let e = if perceptual { dr * dr * 3 + dg * dg * 6 + db * db } else { dr * dr + dg * dg + db * db };
                    if e < be { be = e; bs = s as u32; }
                }
                ref_sel |= bs << (i * 2);
            }
            best_sel = ref_sel;
        }
    }

    (best_ep, best_sel)
}

// 256-entry LUT mapping 4 packed 2-bit selectors (8 bits) -> 12-bit thermometer code.
// 512 bytes in L1 cache; turns 16-iteration branching loop into 4 table lookups!
const THERM_LUT: [u16; 256] = {
    let mut lut = [0u16; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut t = 0u16;
        let mut i = 0;
        while i < 4 {
            let v = (b >> (i * 2)) & 3;
            let code: u16 = match v {
                0 => 0b000,
                1 => 0b001,
                2 => 0b011,
                _ => 0b111,
            };
            t |= code << (i * 3);
            i += 1;
        }
        lut[b] = t;
        b += 1;
    }
    lut
};

/// Encode 16x2-bit selector pattern into a 48-bit thermometer code inside a u64.
/// 0 -> 000, 1 -> 001, 2 -> 011, 3 -> 111.
/// Then `(a ^ b).count_ones()` is the EXACT L1 distance across all 16 pixels in 2 instructions!
#[inline(always)]
pub fn sel_to_therm(s: u32) -> u64 {
    (THERM_LUT[(s & 0xFF) as usize] as u64)
        | ((THERM_LUT[((s >> 8) & 0xFF) as usize] as u64) << 12)
        | ((THERM_LUT[((s >> 16) & 0xFF) as usize] as u64) << 24)
        | ((THERM_LUT[(s >> 24) as usize] as u64) << 36)
}

/// Exact branchless L1 distance across all 16 pixels using thermometer codes (2 CPU ops!).
#[inline(always)]
pub fn therm_dist(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Fast exact L1 selector distance between two packed 16x2-bit patterns.
#[inline(always)]
pub fn sel_dist_l1(a: u32, b: u32) -> u32 {
    (sel_to_therm(a) ^ sel_to_therm(b)).count_ones()
}
