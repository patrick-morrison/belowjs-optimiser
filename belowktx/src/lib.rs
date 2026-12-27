pub mod basislz;
pub mod cluster;
pub mod decode;
pub mod etc1s;
pub mod huffman;
pub mod ktx2;
pub mod mipmap;

use basislz::{encode_basislz_inplace, SliceDesc};
use cluster::{cluster_endpoints, cluster_selectors};
use etc1s::{extract_block_rgb, fit_block};
use ktx2::write_ktx2_etc1s;
use mipmap::{downsample_2x, make_luts, mip_count};

pub struct EncodeOptions {
    pub is_srgb: bool,
    pub quality: u32,        // 1..=255
    pub max_endpoints: u32,  // 0 = auto from quality
    pub max_selectors: u32,  // 0 = auto from quality
    pub effort: u32,         // 0 = turbo, 1 = balanced (default), 2 = high quality
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self { is_srgb: true, quality: 64, max_endpoints: 0, max_selectors: 0, effort: 1 }
    }
}

pub struct EncodeStats {
    pub mip_ms: f64,
    pub fit_ms: f64,
    pub ep_cluster_ms: f64,
    pub sel_cluster_ms: f64,
    pub basislz_ms: f64,
    pub ktx2_ms: f64,
    pub num_levels: usize,
    pub total_blocks: usize,
    pub num_endpoints: usize,
    pub num_selectors: usize,
    pub has_alpha: bool,
}

fn auto_codebook_sizes(quality: u32, total_blocks: usize) -> (usize, usize) {
    let q = (quality.clamp(1, 255) as f32) / 255.0;
    let total_texels = (total_blocks as f32) * 16.0;
    let ep_max = ((total_texels / 14.0) as usize).clamp(32, 16128);
    let sel_max = ((total_texels / 16.0) as usize).clamp(16, 16128);
    let ep = if q < 0.5 {
        let t = q * 2.0;
        (64.0 + (6000.0 - 64.0) * (t * t)).round() as usize
    } else {
        let t = (q - 0.5) * 2.0;
        (6000.0 + (16128.0 - 6000.0) * t).round() as usize
    };
    let sel = if q < 0.5 {
        let t = q * 2.0;
        (32.0 + (1800.0 - 32.0) * (t * t)).round() as usize
    } else {
        let t = (q - 0.5) * 2.0;
        (1800.0 + (16128.0 - 1800.0) * t).round() as usize
    };
    (ep.min(ep_max).max(32), sel.min(sel_max).min(1024).max(16))
}

#[cfg(target_arch = "wasm32")]
fn now_ms() -> f64 { 0.0 }
#[cfg(not(target_arch = "wasm32"))]
fn now_ms() -> f64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64() * 1000.0).unwrap_or(0.0)
}

/// Core encoder operating on tightly packed RGB8 (`channels=3`) or RGBA8 (`channels=4`).
pub fn encode_pixels_to_ktx2(
    pixels_in: &[u8],
    width: u32,
    height: u32,
    channels: usize,
    opts: &EncodeOptions,
) -> Result<(Vec<u8>, EncodeStats), String> {
    if width == 0 || height == 0 {
        return Err("Invalid zero dimensions.".into());
    }
    if (width % 4) != 0 || (height % 4) != 0 {
        return Err(format!("Dimensions must be divisible by 4 ({width}x{height})."));
    }
    if channels != 3 && channels != 4 {
        return Err(format!("Unsupported channel count: {channels}."));
    }
    let expected = (width as usize) * (height as usize) * channels;
    if pixels_in.len() != expected {
        return Err(format!("Expected {expected} bytes, got {}.", pixels_in.len()));
    }

    let mut has_alpha = false;
    if channels == 4 {
        let mut i = 3;
        while i < pixels_in.len() {
            if pixels_in[i] != 255 {
                has_alpha = true;
                break;
            }
            i += 4;
        }
    }

    let num_levels = mip_count(width, height);
    let mut slices: Vec<SliceDesc> = Vec::with_capacity(num_levels * if has_alpha { 2 } else { 1 });
    let mut total_rgb_blocks = 0usize;
    let (mut lw, mut lh) = (width, height);
    for _ in 0..num_levels {
        let bx = ((lw + 3) / 4) as usize;
        let by = ((lh + 3) / 4) as usize;
        slices.push(SliceDesc { num_blocks_x: bx, num_blocks_y: by, first_block: total_rgb_blocks });
        total_rgb_blocks += bx * by;
        lw = (lw / 2).max(1);
        lh = (lh / 2).max(1);
    }
    if has_alpha {
        for li in 0..num_levels {
            let s = &slices[li];
            slices.push(SliceDesc {
                num_blocks_x: s.num_blocks_x,
                num_blocks_y: s.num_blocks_y,
                first_block: total_rgb_blocks + s.first_block,
            });
        }
    }
    let total_blocks = if has_alpha { total_rgb_blocks * 2 } else { total_rgb_blocks };

    let mut block_eps: Vec<u32> = vec![0u32; total_blocks];
    let mut block_sels: Vec<u32> = vec![0u32; total_blocks];

    let (s2l, l2s) = make_luts();
    let mut mip_ms = 0.0;
    let mut fit_ms = 0.0;
    let high_q = opts.effort >= 1;

    let mut cur_buf: Option<Vec<u8>> = None;
    let mut cur_ch = channels;
    let (mut cw, mut ch) = (width, height);
    let mut block = [[0i32; 3]; 16];

    for li in 0..num_levels {
        let pixels: &[u8] = match cur_buf.as_deref() {
            Some(b) => b,
            None => pixels_in,
        };
        let s = &slices[li];
        let tf0 = now_ms();
        for by in 0..s.num_blocks_y {
            let row_base = s.first_block + by * s.num_blocks_x;
            for bx in 0..s.num_blocks_x {
                extract_block_rgb(pixels, cw as usize, ch as usize, cur_ch, bx, by, false, &mut block);
                let (ep, sel) = fit_block(&block, opts.is_srgb, high_q);
                block_eps[row_base + bx] = ep;
                block_sels[row_base + bx] = sel;
            }
        }
        if has_alpha {
            let sa = &slices[num_levels + li];
            for by in 0..sa.num_blocks_y {
                let row_base = sa.first_block + by * sa.num_blocks_x;
                for bx in 0..sa.num_blocks_x {
                    extract_block_rgb(pixels, cw as usize, ch as usize, cur_ch, bx, by, true, &mut block);
                    let (ep, sel) = fit_block(&block, false, high_q);
                    block_eps[row_base + bx] = ep;
                    block_sels[row_base + bx] = sel;
                }
            }
        }
        fit_ms += now_ms() - tf0;

        if li + 1 < num_levels {
            let tm0 = now_ms();
            let next = downsample_2x(pixels, cw, ch, cur_ch, opts.is_srgb, &s2l, &l2s);
            cw = next.width;
            ch = next.height;
            cur_buf = Some(next.pixels);
            mip_ms += now_ms() - tm0;
        }
        let _ = cur_ch;
        cur_ch = cur_ch;
    }
    drop(cur_buf);

    encode_from_fitted_blocks(
        width,
        height,
        num_levels,
        has_alpha,
        slices,
        block_eps,
        block_sels,
        opts,
        mip_ms,
        fit_ms,
    )
}

pub fn encode_rgba_to_ktx2(
    rgba: &[u8],
    width: u32,
    height: u32,
    opts: &EncodeOptions,
) -> Result<(Vec<u8>, EncodeStats), String> {
    encode_pixels_to_ktx2(rgba, width, height, 4, opts)
}

/// Shared tail: takes already-fitted `(ep, sel)` block arrays (from CPU OR WebGPU compute shader!)
/// and completes clustering + BasisLZ + KTX2 packaging in milliseconds.
pub fn encode_from_fitted_blocks(
    width: u32,
    height: u32,
    num_levels: usize,
    has_alpha: bool,
    slices: Vec<SliceDesc>,
    block_eps: Vec<u32>,
    block_sels: Vec<u32>,
    opts: &EncodeOptions,
    mip_ms: f64,
    fit_ms: f64,
) -> Result<(Vec<u8>, EncodeStats), String> {
    let total_blocks = block_eps.len();
    let total_rgb_blocks = if has_alpha { total_blocks / 2 } else { total_blocks };
    let (auto_ep, auto_sel) = auto_codebook_sizes(opts.quality, total_rgb_blocks);
    let max_ep = if opts.max_endpoints > 0 { opts.max_endpoints as usize } else { auto_ep };
    let max_sel = if opts.max_selectors > 0 { opts.max_selectors as usize } else { auto_sel };

    let te0 = now_ms();
    let lloyd = if opts.effort >= 2 { 4 } else if opts.effort == 1 { 2 } else { 0 };
    let (ep_cb, mut block_ep_idx) = cluster_endpoints(&block_eps, max_ep, opts.is_srgb, lloyd);
    let ep_cluster_ms = now_ms() - te0;

    let ts0 = now_ms();
    let (sel_cb, mut block_sel_idx) = cluster_selectors(&block_sels, &block_eps, max_sel);
    drop(block_eps);
    drop(block_sels);
    let sel_cluster_ms = now_ms() - ts0;

    let tb0 = now_ms();
    let encoded = encode_basislz_inplace(&slices, &ep_cb, &sel_cb, &mut block_ep_idx, &mut block_sel_idx);
    drop(block_ep_idx);
    drop(block_sel_idx);
    let basislz_ms = now_ms() - tb0;

    let tk0 = now_ms();
    let ktx2 = write_ktx2_etc1s(
        width,
        height,
        num_levels,
        opts.is_srgb,
        has_alpha,
        ep_cb.len() as u16,
        sel_cb.len() as u16,
        &encoded,
    );
    let ktx2_ms = now_ms() - tk0;

    Ok((
        ktx2,
        EncodeStats {
            mip_ms,
            fit_ms,
            ep_cluster_ms,
            sel_cluster_ms,
            basislz_ms,
            ktx2_ms,
            num_levels,
            total_blocks,
            num_endpoints: ep_cb.len(),
            num_selectors: sel_cb.len(),
            has_alpha,
        },
    ))
}

#[cfg(target_arch = "wasm32")]
mod wasm_api {
    use super::*;
    use std::cell::RefCell;

    struct StreamState {
        width: u32,
        height: u32,
        channels: usize,
        is_srgb: bool,
        has_alpha: bool,
        num_levels: usize,
        total_rgb: usize,
        slices: Vec<SliceDesc>,
        block_eps: Vec<u32>,
        block_sels: Vec<u32>,
        mip1: Vec<u8>,
        mip1_w: u32,
        mip1_h: u32,
        s2l: [u16; 256],
        l2s: Vec<u8>,
    }

    thread_local! {
        static OUT_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
        static LAST_ERR: RefCell<String> = const { RefCell::new(String::new()) };
        static LAST_META: RefCell<[u32; 4]> = const { RefCell::new([0; 4]) };
        static STREAM: RefCell<Option<StreamState>> = const { RefCell::new(None) };
        static GPU_EP_CB: RefCell<Vec<cluster::EndpointEntry>> = const { RefCell::new(Vec::new()) };
        static GPU_SEL_CB: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
    }

    /// Begin strip-streaming encode: NEVER allocates full level-0 (256 MiB @ 8K) in WASM!
    #[no_mangle]
    pub extern "C" fn bk_stream_begin(
        width: u32,
        height: u32,
        channels: u32,
        is_srgb: u32,
        has_alpha: u32,
    ) -> i32 {
        if width == 0 || height == 0 || (width % 4) != 0 || (height % 4) != 0 {
            LAST_ERR.with(|s| *s.borrow_mut() = format!("Dimensions must be divisible by 4 ({width}x{height})."));
            return -1;
        }
        let ch = channels as usize;
        if ch != 3 && ch != 4 {
            LAST_ERR.with(|s| *s.borrow_mut() = format!("Unsupported channel count: {ch}."));
            return -1;
        }
        let alpha = has_alpha != 0 && ch == 4;
        let num_levels = mip_count(width, height);
        let mut slices = Vec::with_capacity(num_levels * if alpha { 2 } else { 1 });
        let mut total_rgb = 0usize;
        let (mut lw, mut lh) = (width, height);
        for _ in 0..num_levels {
            let bx = ((lw + 3) / 4) as usize;
            let by = ((lh + 3) / 4) as usize;
            slices.push(SliceDesc { num_blocks_x: bx, num_blocks_y: by, first_block: total_rgb });
            total_rgb += bx * by;
            lw = (lw / 2).max(1);
            lh = (lh / 2).max(1);
        }
        if alpha {
            for li in 0..num_levels {
                let s = &slices[li];
                slices.push(SliceDesc {
                    num_blocks_x: s.num_blocks_x,
                    num_blocks_y: s.num_blocks_y,
                    first_block: total_rgb + s.first_block,
                });
            }
        }
        let total_blocks = if alpha { total_rgb * 2 } else { total_rgb };
        let mip1_w = (width / 2).max(1);
        let mip1_h = (height / 2).max(1);
        let mip1_len = if num_levels > 1 { (mip1_w as usize) * (mip1_h as usize) * ch } else { 0 };
        let (s2l, l2s) = make_luts();
        STREAM.with(|slot| {
            *slot.borrow_mut() = Some(StreamState {
                width,
                height,
                channels: ch,
                is_srgb: is_srgb != 0,
                has_alpha: alpha,
                num_levels,
                total_rgb,
                slices,
                block_eps: vec![0u32; total_blocks],
                block_sels: vec![0u32; total_blocks],
                mip1: vec![0u8; mip1_len],
                mip1_w,
                mip1_h,
                s2l,
                l2s,
            });
        });
        0
    }

    /// Feed a horizontal strip of level-0 pixels starting at row `y0` (must be multiple of 4).
    /// Accepts `src_channels` == 4 directly when `st.channels == 3` so JS/WebKit skips its slow
    /// scalar RGBA->RGB repack loop and uses fast native `TypedArray.set()` memcpy!
    #[no_mangle]
    pub extern "C" fn bk_stream_strip_rgba(
        ptr: *const u8,
        len: usize,
        y0: u32,
        strip_h: u32,
        effort: u32,
    ) -> i32 {
        stream_strip_impl(ptr, len, 4, y0, strip_h, effort)
    }

    #[no_mangle]
    pub extern "C" fn bk_stream_strip(
        ptr: *const u8,
        len: usize,
        y0: u32,
        strip_h: u32,
        effort: u32,
    ) -> i32 {
        stream_strip_impl(ptr, len, 0, y0, strip_h, effort)
    }

    fn stream_strip_impl(
        ptr: *const u8,
        len: usize,
        src_channels_override: usize,
        y0: u32,
        strip_h: u32,
        effort: u32,
    ) -> i32 {
        let pixels = unsafe { std::slice::from_raw_parts(ptr, len) };
        STREAM.with(|slot| {
            let mut guard = slot.borrow_mut();
            let Some(st) = guard.as_mut() else {
                LAST_ERR.with(|s| *s.borrow_mut() = "Stream not initialized.".into());
                return -1;
            };
            let w = st.width as usize;
            let src_ch = if src_channels_override != 0 { src_channels_override } else { st.channels };
            let mip_ch = st.channels;
            let sh = strip_h as usize;
            if len != w * sh * src_ch || (y0 % 4) != 0 || ((strip_h % 4) != 0 && y0 + strip_h != st.height) {
                LAST_ERR.with(|s| *s.borrow_mut() = "Invalid stream strip dimensions.".into());
                return -1;
            }
            let by0 = (y0 / 4) as usize;
            let bx_n = st.slices[0].num_blocks_x;
            let by_n = ((sh + 3) / 4) as usize;
            let high_q = effort >= 1;
            let has_mip1 = st.num_levels > 1;
            let dw = st.mip1_w as usize;
            let dy0 = (y0 / 2) as usize;

            // Process 4-row block bands: keeps source pixels hot in L1/L2 cache for BOTH
            // ETC1S fit AND 2x downsample (ZERO extra full-strip buffer allocation!).
            for lby in 0..by_n {
                let row_base = (by0 + lby) * bx_n;
                let src_y = lby * 4;
                let src_rows = (sh - src_y).min(4);
                let band_src = &pixels[src_y * w * src_ch..(src_y + src_rows) * w * src_ch];

                #[cfg(target_feature = "simd128")]
                {
                    for bx in 0..bx_n {
                        let (ep, sel) = etc1s::fit_block_from_slice_simd128(
                            band_src, w, src_rows, src_ch, bx, 0, false, st.is_srgb, high_q,
                        );
                        st.block_eps[row_base + bx] = ep;
                        st.block_sels[row_base + bx] = sel;
                    }
                    if st.has_alpha {
                        let alpha_base = st.total_rgb + (by0 + lby) * bx_n;
                        for bx in 0..bx_n {
                            let (ep, sel) = etc1s::fit_block_from_slice_simd128(
                                band_src, w, src_rows, src_ch, bx, 0, true, false, high_q,
                            );
                            st.block_eps[alpha_base + bx] = ep;
                            st.block_sels[alpha_base + bx] = sel;
                        }
                    }
                }
                #[cfg(not(target_feature = "simd128"))]
                {
                    let mut block = [[0i32; 3]; 16];
                    for bx in 0..bx_n {
                        extract_block_rgb(band_src, w, src_rows, src_ch, bx, 0, false, &mut block);
                        let (ep, sel) = fit_block(&block, st.is_srgb, high_q);
                        st.block_eps[row_base + bx] = ep;
                        st.block_sels[row_base + bx] = sel;
                    }
                    if st.has_alpha {
                        let alpha_base = st.total_rgb + (by0 + lby) * bx_n;
                        for bx in 0..bx_n {
                            extract_block_rgb(band_src, w, src_rows, src_ch, bx, 0, true, &mut block);
                            let (ep, sel) = fit_block(&block, false, high_q);
                            st.block_eps[alpha_base + bx] = ep;
                            st.block_sels[alpha_base + bx] = sel;
                        }
                    }
                }
                if has_mip1 {
                    let dst_y = dy0 + lby * 2;
                    let dst_rows = (src_rows / 2).min(st.mip1_h as usize - dst_y);
                    if dst_rows > 0 {
                        let dst_off = dst_y * dw * mip_ch;
                        let dst_len = dst_rows * dw * mip_ch;
                        if src_ch == 4 && mip_ch == 3 {
                            mipmap::downsample_rows_rgba_to_rgb(
                                band_src,
                                w,
                                src_rows,
                                &mut st.mip1[dst_off..dst_off + dst_len],
                                dw,
                                dst_rows,
                                st.is_srgb,
                                &st.s2l,
                                &st.l2s,
                            );
                        } else {
                            mipmap::downsample_rows(
                                band_src,
                                w,
                                src_rows,
                                &mut st.mip1[dst_off..dst_off + dst_len],
                                dw,
                                dst_rows,
                                mip_ch,
                                st.is_srgb,
                                &st.s2l,
                                &st.l2s,
                            );
                        }
                    }
                }
            }
            0
        })
    }

    /// Finish remaining mip levels (from `mip1` down to 1x1) + cluster + BasisLZ + KTX2!
    #[no_mangle]
    pub extern "C" fn bk_stream_finish(quality: u32, effort: u32) -> i32 {
        let Some(mut st) = STREAM.with(|slot| slot.borrow_mut().take()) else {
            LAST_ERR.with(|s| *s.borrow_mut() = "Stream not initialized.".into());
            return -1;
        };
        let high_q = effort >= 1;
        let mut cur_buf = if st.num_levels > 1 { Some(std::mem::take(&mut st.mip1)) } else { None };
        let (mut cw, mut ch_h) = (st.mip1_w, st.mip1_h);

        for li in 1..st.num_levels {
            let pixels = cur_buf.as_deref().unwrap();
            let s = &st.slices[li];
            #[cfg(target_feature = "simd128")]
            {
                for by in 0..s.num_blocks_y {
                    let row_base = s.first_block + by * s.num_blocks_x;
                    for bx in 0..s.num_blocks_x {
                        let (ep, sel) = etc1s::fit_block_from_slice_simd128(
                            pixels, cw as usize, ch_h as usize, st.channels, bx, by, false, st.is_srgb, high_q,
                        );
                        st.block_eps[row_base + bx] = ep;
                        st.block_sels[row_base + bx] = sel;
                    }
                }
                if st.has_alpha {
                    let sa = &st.slices[st.num_levels + li];
                    for by in 0..sa.num_blocks_y {
                        let row_base = sa.first_block + by * sa.num_blocks_x;
                        for bx in 0..sa.num_blocks_x {
                            let (ep, sel) = etc1s::fit_block_from_slice_simd128(
                                pixels, cw as usize, ch_h as usize, st.channels, bx, by, true, false, high_q,
                            );
                            st.block_eps[row_base + bx] = ep;
                            st.block_sels[row_base + bx] = sel;
                        }
                    }
                }
            }
            #[cfg(not(target_feature = "simd128"))]
            {
                let mut block = [[0i32; 3]; 16];
                for by in 0..s.num_blocks_y {
                    let row_base = s.first_block + by * s.num_blocks_x;
                    for bx in 0..s.num_blocks_x {
                        extract_block_rgb(pixels, cw as usize, ch_h as usize, st.channels, bx, by, false, &mut block);
                        let (ep, sel) = fit_block(&block, st.is_srgb, high_q);
                        st.block_eps[row_base + bx] = ep;
                        st.block_sels[row_base + bx] = sel;
                    }
                }
                if st.has_alpha {
                    let sa = &st.slices[st.num_levels + li];
                    for by in 0..sa.num_blocks_y {
                        let row_base = sa.first_block + by * sa.num_blocks_x;
                        for bx in 0..sa.num_blocks_x {
                            extract_block_rgb(pixels, cw as usize, ch_h as usize, st.channels, bx, by, true, &mut block);
                            let (ep, sel) = fit_block(&block, false, high_q);
                            st.block_eps[row_base + bx] = ep;
                            st.block_sels[row_base + bx] = sel;
                        }
                    }
                }
            }
            if li + 1 < st.num_levels {
                let next = downsample_2x(pixels, cw, ch_h, st.channels, st.is_srgb, &st.s2l, &st.l2s);
                cw = next.width;
                ch_h = next.height;
                cur_buf = Some(next.pixels);
            }
        }
        drop(cur_buf);

        let opts = EncodeOptions { is_srgb: st.is_srgb, quality, max_endpoints: 0, max_selectors: 0, effort };
        run_encode(encode_from_fitted_blocks(
            st.width, st.height, st.num_levels, st.has_alpha, st.slices, st.block_eps, st.block_sels, &opts, 0.0, 0.0
        ))
    }

    #[no_mangle]
    pub extern "C" fn bk_alloc(len: usize) -> *mut u8 {
        let mut v = Vec::<u8>::with_capacity(len);
        let p = v.as_mut_ptr();
        std::mem::forget(v);
        p
    }

    #[no_mangle]
    pub extern "C" fn bk_dealloc(ptr: *mut u8, len: usize) {
        if !ptr.is_null() && len > 0 {
            unsafe { drop(Vec::from_raw_parts(ptr, 0, len)); }
        }
    }

    #[no_mangle]
    pub extern "C" fn bk_encode_rgba(
        ptr: *const u8,
        len: usize,
        width: u32,
        height: u32,
        is_srgb: u32,
        quality: u32,
        effort: u32,
        max_endpoints: u32,
        max_selectors: u32,
    ) -> i32 {
        let rgba = unsafe { std::slice::from_raw_parts(ptr, len) };
        let opts = EncodeOptions { is_srgb: is_srgb != 0, quality, max_endpoints, max_selectors, effort };
        run_encode(encode_pixels_to_ktx2(rgba, width, height, 4, &opts))
    }

    #[no_mangle]
    pub extern "C" fn bk_encode_rgb(
        ptr: *const u8,
        len: usize,
        width: u32,
        height: u32,
        is_srgb: u32,
        quality: u32,
        effort: u32,
        max_endpoints: u32,
        max_selectors: u32,
    ) -> i32 {
        let rgb = unsafe { std::slice::from_raw_parts(ptr, len) };
        let opts = EncodeOptions { is_srgb: is_srgb != 0, quality, max_endpoints, max_selectors, effort };
        run_encode(encode_pixels_to_ktx2(rgb, width, height, 3, &opts))
    }

    /// GPU fast-path step 1: build endpoint codebook from GPU 262,144-entry histogram (1 MiB)
    /// and write flat 262,144-entry `u16` lookup table (512 KiB) to `lut_out_ptr`.
    #[no_mangle]
    pub extern "C" fn bk_ep_build_from_hist(
        hist_ptr: *const u32,
        is_srgb: u32,
        quality: u32,
        effort: u32,
        total_rgb_blocks: usize,
        lut_out_ptr: *mut u16,
    ) -> u32 {
        let hist = unsafe { std::slice::from_raw_parts(hist_ptr, 1 << 18) };
        let lut_out = unsafe { std::slice::from_raw_parts_mut(lut_out_ptr, 1 << 18) };
        let (auto_ep, _) = auto_codebook_sizes(quality, total_rgb_blocks);
        let lloyd = if effort >= 2 { 4 } else if effort == 1 { 2 } else { 0 };
        let cb = cluster::build_endpoint_codebook_from_hist(hist, auto_ep, is_srgb != 0, lloyd, lut_out);
        let len = cb.len() as u32;
        GPU_EP_CB.with(|c| *c.borrow_mut() = cb);
        len
    }

    /// GPU fast-path step 2: build selector codebook from GPU stratified `(ep, sel)` sample!
    /// Writes sorted selector `u32` entries to `cb_out_ptr` (up to 1024 entries).
    #[no_mangle]
    pub extern "C" fn bk_sel_build_from_sample(
        ep_sample_ptr: *const u32,
        sel_sample_ptr: *const u32,
        sample_len: usize,
        quality: u32,
        total_rgb_blocks: usize,
        cb_out_ptr: *mut u32,
    ) -> u32 {
        let s_eps = unsafe { std::slice::from_raw_parts(ep_sample_ptr, sample_len) };
        let s_sels = unsafe { std::slice::from_raw_parts(sel_sample_ptr, sample_len) };
        let (_, auto_sel) = auto_codebook_sizes(quality, total_rgb_blocks);
        let cb = cluster::build_selector_codebook_from_sample(s_eps, s_sels, auto_sel);
        let len = cb.len();
        unsafe {
            std::ptr::copy_nonoverlapping(cb.as_ptr(), cb_out_ptr, len);
        }
        GPU_SEL_CB.with(|c| *c.borrow_mut() = cb);
        len as u32
    }

    /// GPU fast-path step 3: take zero-copy ownership of GPU-assigned `u16` endpoint & selector
    /// indices (half the memory of `bk_encode_blocks`!), run BasisLZ + KTX2 packaging!
    #[no_mangle]
    pub extern "C" fn bk_encode_indices(
        ep_idx_ptr: *mut u16,
        sel_idx_ptr: *mut u16,
        total_blocks: usize,
        width: u32,
        height: u32,
        is_srgb: u32,
        has_alpha: u32,
    ) -> i32 {
        let alpha = has_alpha != 0;
        let num_levels = mip_count(width, height);
        let mut slices = Vec::with_capacity(num_levels * if alpha { 2 } else { 1 });
        let mut total_rgb = 0usize;
        let (mut lw, mut lh) = (width, height);
        for _ in 0..num_levels {
            let bx = ((lw + 3) / 4) as usize;
            let by = ((lh + 3) / 4) as usize;
            slices.push(SliceDesc { num_blocks_x: bx, num_blocks_y: by, first_block: total_rgb });
            total_rgb += bx * by;
            lw = (lw / 2).max(1);
            lh = (lh / 2).max(1);
        }
        if alpha {
            for li in 0..num_levels {
                let s = &slices[li];
                slices.push(SliceDesc {
                    num_blocks_x: s.num_blocks_x,
                    num_blocks_y: s.num_blocks_y,
                    first_block: total_rgb + s.first_block,
                });
            }
        }
        let expected = if alpha { total_rgb * 2 } else { total_rgb };
        if total_blocks != expected {
            LAST_ERR.with(|s| *s.borrow_mut() = format!("Index count mismatch: got {total_blocks}, expected {expected}."));
            return -1;
        }
        // Zero-copy ownership transfer! Rust frees both buffers when returning.
        let mut block_ep_idx = unsafe { Vec::from_raw_parts(ep_idx_ptr, total_blocks, total_blocks) };
        let mut block_sel_idx = unsafe { Vec::from_raw_parts(sel_idx_ptr, total_blocks, total_blocks) };
        let ep_cb = GPU_EP_CB.with(|c| std::mem::take(&mut *c.borrow_mut()));
        let sel_cb = GPU_SEL_CB.with(|c| std::mem::take(&mut *c.borrow_mut()));
        if ep_cb.is_empty() || sel_cb.is_empty() {
            LAST_ERR.with(|s| *s.borrow_mut() = "GPU codebooks not initialized.".into());
            return -1;
        }
        let encoded = encode_basislz_inplace(&slices, &ep_cb, &sel_cb, &mut block_ep_idx, &mut block_sel_idx);
        drop(block_ep_idx);
        drop(block_sel_idx);
        let ktx2 = write_ktx2_etc1s(
            width,
            height,
            num_levels,
            is_srgb != 0,
            alpha,
            ep_cb.len() as u16,
            sel_cb.len() as u16,
            &encoded,
        );
        LAST_META.with(|m| {
            *m.borrow_mut() = [
                num_levels as u32,
                ep_cb.len() as u32,
                sel_cb.len() as u32,
                if alpha { 1 } else { 0 },
            ];
        });
        OUT_BUF.with(|b| *b.borrow_mut() = ktx2);
        0
    }

    /// Encode straight from WebGPU-computed `(ep, sel)` u32 arrays!
    #[no_mangle]
    pub extern "C" fn bk_encode_blocks(
        ep_ptr: *const u32,
        sel_ptr: *const u32,
        total_blocks: usize,
        width: u32,
        height: u32,
        is_srgb: u32,
        has_alpha: u32,
        quality: u32,
        effort: u32,
    ) -> i32 {
        let alpha = has_alpha != 0;
        let num_levels = mip_count(width, height);
        let mut slices = Vec::with_capacity(num_levels * if alpha { 2 } else { 1 });
        let mut total_rgb = 0usize;
        let (mut lw, mut lh) = (width, height);
        for _ in 0..num_levels {
            let bx = ((lw + 3) / 4) as usize;
            let by = ((lh + 3) / 4) as usize;
            slices.push(SliceDesc { num_blocks_x: bx, num_blocks_y: by, first_block: total_rgb });
            total_rgb += bx * by;
            lw = (lw / 2).max(1);
            lh = (lh / 2).max(1);
        }
        if alpha {
            for li in 0..num_levels {
                let s = &slices[li];
                slices.push(SliceDesc {
                    num_blocks_x: s.num_blocks_x,
                    num_blocks_y: s.num_blocks_y,
                    first_block: total_rgb + s.first_block,
                });
            }
        }
        let expected = if alpha { total_rgb * 2 } else { total_rgb };
        if total_blocks != expected {
            LAST_ERR.with(|s| *s.borrow_mut() = format!("Block count mismatch: got {total_blocks}, expected {expected}."));
            return -1;
        }
        // Zero-copy ownership transfer! Caller MUST NOT call bk_dealloc on these pointers.
        let eps = unsafe { Vec::from_raw_parts(ep_ptr as *mut u32, total_blocks, total_blocks) };
        let sels = unsafe { Vec::from_raw_parts(sel_ptr as *mut u32, total_blocks, total_blocks) };
        let opts = EncodeOptions { is_srgb: is_srgb != 0, quality, max_endpoints: 0, max_selectors: 0, effort };
        run_encode(encode_from_fitted_blocks(width, height, num_levels, alpha, slices, eps, sels, &opts, 0.0, 0.0))
    }

    fn run_encode(res: Result<(Vec<u8>, EncodeStats), String>) -> i32 {
        match res {
            Ok((ktx2, st)) => {
                LAST_META.with(|m| {
                    *m.borrow_mut() = [
                        st.num_levels as u32,
                        st.num_endpoints as u32,
                        st.num_selectors as u32,
                        if st.has_alpha { 1 } else { 0 },
                    ];
                });
                OUT_BUF.with(|b| *b.borrow_mut() = ktx2);
                0
            }
            Err(e) => {
                LAST_ERR.with(|s| *s.borrow_mut() = e);
                -1
            }
        }
    }

    #[no_mangle]
    pub extern "C" fn bk_out_ptr() -> *const u8 { OUT_BUF.with(|b| b.borrow().as_ptr()) }
    #[no_mangle]
    pub extern "C" fn bk_out_len() -> usize { OUT_BUF.with(|b| b.borrow().len()) }
    #[no_mangle]
    pub extern "C" fn bk_clear_out() {
        OUT_BUF.with(|b| {
            let mut v = b.borrow_mut();
            v.clear();
            v.shrink_to_fit();
        });
    }
    #[no_mangle]
    pub extern "C" fn bk_meta(idx: u32) -> u32 {
        LAST_META.with(|m| m.borrow().get(idx as usize).copied().unwrap_or(0))
    }
    #[no_mangle]
    pub extern "C" fn bk_err_ptr() -> *const u8 { LAST_ERR.with(|s| s.borrow().as_ptr()) }
    #[no_mangle]
    pub extern "C" fn bk_err_len() -> usize { LAST_ERR.with(|s| s.borrow().len()) }
}
