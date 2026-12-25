// Ultra-fast sRGB<->Linear LUT 2x2 box mipmap generator.
// Keeps memory minimal: only RGB (3 bytes/px) or RGBA (4 bytes/px).

pub struct MipLevel {
    pub width: u32,
    pub height: u32,
    /// Tightly packed RGB8 (3 bytes/px) when opaque, or RGBA8 (4 bytes/px) when has_alpha.
    pub pixels: Vec<u8>,
}

#[inline]
fn build_srgb_to_linear_lut() -> [u16; 256] {
    let mut lut = [0u16; 256];
    for i in 0..256 {
        let s = i as f64 / 255.0;
        let lin = if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        };
        // Scale to 0..=16380 so 4*val <= 65520 fits in u16 and (sum + 8) >> 4 maps directly to 0..=4095!
        lut[i] = (lin * 16380.0).round().clamp(0.0, 16380.0) as u16;
    }
    lut
}

#[inline]
fn build_linear_to_srgb_lut() -> Vec<u8> {
    let mut lut = vec![0u8; 4096];
    for i in 0..4096 {
        let lin = i as f64 / 4095.0;
        let s = if lin <= 0.0031308 {
            lin * 12.92
        } else {
            1.055 * lin.powf(1.0 / 2.4) - 0.055
        };
        lut[i] = (s * 255.0).round().clamp(0.0, 255.0) as u8;
    }
    lut
}

pub fn mip_count(w: u32, h: u32) -> usize {
    let m = w.max(h).max(1);
    (32 - m.leading_zeros()) as usize
}

/// Downsamples `dst_rows` rows into `dst` (row-major, tightly packed `dw * dst_rows * channels`).
/// Used both by `downsample_2x` and by cache-hot 4-row-band fused streaming!
#[inline]
pub fn downsample_rows(
    src: &[u8],
    sw: usize,
    sh: usize,
    dst: &mut [u8],
    dw: usize,
    dst_rows: usize,
    channels: usize,
    is_srgb: bool,
    s2l: &[u16; 256],
    l2s: &[u8],
) {
    let even_w = (sw & 1) == 0 && dw * 2 == sw;
    if is_srgb && channels == 3 {
        let src_stride = sw * 3;
        let dst_stride = dw * 3;
        for y in 0..dst_rows {
            let r0 = (y * 2).min(sh - 1) * src_stride;
            let r1 = (y * 2 + 1).min(sh - 1) * src_stride;
            let doff = y * dst_stride;
            if even_w {
                for x in 0..dw {
                    let s0 = r0 + x * 6;
                    let s1 = r1 + x * 6;
                    let r = (s2l[src[s0] as usize] as u32
                        + s2l[src[s0 + 3] as usize] as u32
                        + s2l[src[s1] as usize] as u32
                        + s2l[src[s1 + 3] as usize] as u32
                        + 8)
                        >> 4;
                    let g = (s2l[src[s0 + 1] as usize] as u32
                        + s2l[src[s0 + 4] as usize] as u32
                        + s2l[src[s1 + 1] as usize] as u32
                        + s2l[src[s1 + 4] as usize] as u32
                        + 8)
                        >> 4;
                    let b = (s2l[src[s0 + 2] as usize] as u32
                        + s2l[src[s0 + 5] as usize] as u32
                        + s2l[src[s1 + 2] as usize] as u32
                        + s2l[src[s1 + 5] as usize] as u32
                        + 8)
                        >> 4;
                    let o = doff + x * 3;
                    dst[o] = l2s[r as usize];
                    dst[o + 1] = l2s[g as usize];
                    dst[o + 2] = l2s[b as usize];
                }
            } else {
                for x in 0..dw {
                    let sx0 = (x * 2).min(sw - 1) * 3;
                    let sx1 = (x * 2 + 1).min(sw - 1) * 3;
                    let r = (s2l[src[r0 + sx0] as usize] as u32
                        + s2l[src[r0 + sx1] as usize] as u32
                        + s2l[src[r1 + sx0] as usize] as u32
                        + s2l[src[r1 + sx1] as usize] as u32
                        + 8)
                        >> 4;
                    let g = (s2l[src[r0 + sx0 + 1] as usize] as u32
                        + s2l[src[r0 + sx1 + 1] as usize] as u32
                        + s2l[src[r1 + sx0 + 1] as usize] as u32
                        + s2l[src[r1 + sx1 + 1] as usize] as u32
                        + 8)
                        >> 4;
                    let b = (s2l[src[r0 + sx0 + 2] as usize] as u32
                        + s2l[src[r0 + sx1 + 2] as usize] as u32
                        + s2l[src[r1 + sx0 + 2] as usize] as u32
                        + s2l[src[r1 + sx1 + 2] as usize] as u32
                        + 8)
                        >> 4;
                    let o = doff + x * 3;
                    dst[o] = l2s[r as usize];
                    dst[o + 1] = l2s[g as usize];
                    dst[o + 2] = l2s[b as usize];
                }
            }
        }
    } else if !is_srgb && channels == 3 {
        let src_stride = sw * 3;
        let dst_stride = dw * 3;
        for y in 0..dst_rows {
            let r0 = (y * 2).min(sh - 1) * src_stride;
            let r1 = (y * 2 + 1).min(sh - 1) * src_stride;
            let doff = y * dst_stride;
            if even_w {
                for x in 0..dw {
                    let s0 = r0 + x * 6;
                    let s1 = r1 + x * 6;
                    let o = doff + x * 3;
                    dst[o] = ((src[s0] as u32 + src[s0 + 3] as u32 + src[s1] as u32 + src[s1 + 3] as u32 + 2) >> 2) as u8;
                    dst[o + 1] = ((src[s0 + 1] as u32 + src[s0 + 4] as u32 + src[s1 + 1] as u32 + src[s1 + 4] as u32 + 2) >> 2) as u8;
                    dst[o + 2] = ((src[s0 + 2] as u32 + src[s0 + 5] as u32 + src[s1 + 2] as u32 + src[s1 + 5] as u32 + 2) >> 2) as u8;
                }
            } else {
                for x in 0..dw {
                    let sx0 = (x * 2).min(sw - 1) * 3;
                    let sx1 = (x * 2 + 1).min(sw - 1) * 3;
                    let o = doff + x * 3;
                    dst[o] = ((src[r0 + sx0] as u32 + src[r0 + sx1] as u32 + src[r1 + sx0] as u32 + src[r1 + sx1] as u32 + 2) >> 2) as u8;
                    dst[o + 1] = ((src[r0 + sx0 + 1] as u32 + src[r0 + sx1 + 1] as u32 + src[r1 + sx0 + 1] as u32 + src[r1 + sx1 + 1] as u32 + 2) >> 2) as u8;
                    dst[o + 2] = ((src[r0 + sx0 + 2] as u32 + src[r0 + sx1 + 2] as u32 + src[r1 + sx0 + 2] as u32 + src[r1 + sx1 + 2] as u32 + 2) >> 2) as u8;
                }
            }
        }
    } else {
        // RGBA8 (channels == 4)
        let src_stride = sw * 4;
        let dst_stride = dw * 4;
        for y in 0..dst_rows {
            let r0 = (y * 2).min(sh - 1) * src_stride;
            let r1 = (y * 2 + 1).min(sh - 1) * src_stride;
            let doff = y * dst_stride;
            if even_w && is_srgb {
                for x in 0..dw {
                    let s0 = r0 + x * 8;
                    let s1 = r1 + x * 8;
                    let r = (s2l[src[s0] as usize] as u32
                        + s2l[src[s0 + 4] as usize] as u32
                        + s2l[src[s1] as usize] as u32
                        + s2l[src[s1 + 4] as usize] as u32
                        + 8)
                        >> 4;
                    let g = (s2l[src[s0 + 1] as usize] as u32
                        + s2l[src[s0 + 5] as usize] as u32
                        + s2l[src[s1 + 1] as usize] as u32
                        + s2l[src[s1 + 5] as usize] as u32
                        + 8)
                        >> 4;
                    let b = (s2l[src[s0 + 2] as usize] as u32
                        + s2l[src[s0 + 6] as usize] as u32
                        + s2l[src[s1 + 2] as usize] as u32
                        + s2l[src[s1 + 6] as usize] as u32
                        + 8)
                        >> 4;
                    let a = (src[s0 + 3] as u32 + src[s0 + 7] as u32 + src[s1 + 3] as u32 + src[s1 + 7] as u32 + 2) >> 2;
                    let o = doff + x * 4;
                    dst[o] = l2s[r as usize];
                    dst[o + 1] = l2s[g as usize];
                    dst[o + 2] = l2s[b as usize];
                    dst[o + 3] = a as u8;
                }
            } else if even_w {
                for x in 0..dw {
                    let s0 = r0 + x * 8;
                    let s1 = r1 + x * 8;
                    let o = doff + x * 4;
                    dst[o] = ((src[s0] as u32 + src[s0 + 4] as u32 + src[s1] as u32 + src[s1 + 4] as u32 + 2) >> 2) as u8;
                    dst[o + 1] = ((src[s0 + 1] as u32 + src[s0 + 5] as u32 + src[s1 + 1] as u32 + src[s1 + 5] as u32 + 2) >> 2) as u8;
                    dst[o + 2] = ((src[s0 + 2] as u32 + src[s0 + 6] as u32 + src[s1 + 2] as u32 + src[s1 + 6] as u32 + 2) >> 2) as u8;
                    dst[o + 3] = ((src[s0 + 3] as u32 + src[s0 + 7] as u32 + src[s1 + 3] as u32 + src[s1 + 7] as u32 + 2) >> 2) as u8;
                }
            } else {
                for x in 0..dw {
                    let sx0 = (x * 2).min(sw - 1) * 4;
                    let sx1 = (x * 2 + 1).min(sw - 1) * 4;
                    let o = doff + x * 4;
                    if is_srgb {
                        let r = (s2l[src[r0 + sx0] as usize] as u32
                            + s2l[src[r0 + sx1] as usize] as u32
                            + s2l[src[r1 + sx0] as usize] as u32
                            + s2l[src[r1 + sx1] as usize] as u32
                            + 8)
                            >> 4;
                        let g = (s2l[src[r0 + sx0 + 1] as usize] as u32
                            + s2l[src[r0 + sx1 + 1] as usize] as u32
                            + s2l[src[r1 + sx0 + 1] as usize] as u32
                            + s2l[src[r1 + sx1 + 1] as usize] as u32
                            + 8)
                            >> 4;
                        let b = (s2l[src[r0 + sx0 + 2] as usize] as u32
                            + s2l[src[r0 + sx1 + 2] as usize] as u32
                            + s2l[src[r1 + sx0 + 2] as usize] as u32
                            + s2l[src[r1 + sx1 + 2] as usize] as u32
                            + 8)
                            >> 4;
                        let a = (src[r0 + sx0 + 3] as u32
                            + src[r0 + sx1 + 3] as u32
                            + src[r1 + sx0 + 3] as u32
                            + src[r1 + sx1 + 3] as u32
                            + 2)
                            >> 2;
                        dst[o] = l2s[r as usize];
                        dst[o + 1] = l2s[g as usize];
                        dst[o + 2] = l2s[b as usize];
                        dst[o + 3] = a as u8;
                    } else {
                        for c in 0..4 {
                            dst[o + c] = ((src[r0 + sx0 + c] as u32
                                + src[r0 + sx1 + c] as u32
                                + src[r1 + sx0 + c] as u32
                                + src[r1 + sx1 + c] as u32
                                + 2)
                                >> 2) as u8;
                        }
                    }
                }
            }
        }
    }
}

/// Generates one mip level down from `src` (RGB8 or RGBA8).
pub fn downsample_2x(
    src: &[u8],
    sw: u32,
    sh: u32,
    channels: usize,
    is_srgb: bool,
    s2l: &[u16; 256],
    l2s: &[u8],
) -> MipLevel {
    let dw = (sw / 2).max(1);
    let dh = (sh / 2).max(1);
    let mut dst = vec![0u8; (dw as usize) * (dh as usize) * channels];
    downsample_rows(src, sw as usize, sh as usize, &mut dst, dw as usize, dh as usize, channels, is_srgb, s2l, l2s);
    MipLevel { width: dw, height: dh, pixels: dst }
}

pub fn make_luts() -> ([u16; 256], Vec<u8>) {
    (build_srgb_to_linear_lut(), build_linear_to_srgb_lut())
}
