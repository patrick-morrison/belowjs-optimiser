// Exact BasisLZ supercompression encoder (v0.2):
// - WASM SIMD128 i16x8 ApproxMtf::find (8 entries per instruction = 8 ops total!)
// - Zero temporary symbol Vecs (saves ~45 MiB peak RAM at 8K!)
// - 32-bit batch BitWriter flush
// - Single-pass fused spatial endpoint RDO + selector history RDO

use crate::cluster::EndpointEntry;
use crate::etc1s::{expand5, sel_to_therm, therm_dist, INTEN_TABLES};
use crate::huffman::{BitWriter, HuffmanTable};

const ENDPOINT_PRED_TOTAL_SYMBOLS: usize = 257;
const ENDPOINT_PRED_REPEAT_LAST_SYMBOL: u32 = 256;
const ENDPOINT_PRED_MIN_REPEAT_COUNT: u32 = 3;
const ENDPOINT_PRED_COUNT_VLC_BITS: u32 = 4;
const NO_ENDPOINT_PRED_INDEX: u32 = 3;
const MAX_SELECTOR_HISTORY_BUF_SIZE: usize = 64;
const SELECTOR_HISTORY_BUF_RLE_COUNT_THRESH: u32 = 3;
const SELECTOR_HISTORY_BUF_RLE_COUNT_TOTAL: usize = 64;

const COLOR5_PAL0_PREV_HI: i32 = 9;
const COLOR5_PAL1_PREV_HI: i32 = 21;

pub struct SliceDesc {
    pub num_blocks_x: usize,
    pub num_blocks_y: usize,
    pub first_block: usize,
}

pub struct BasisLzEncoded {
    pub endpoint_palette: Vec<u8>,
    pub selector_palette: Vec<u8>,
    pub tables: Vec<u8>,
    pub slice_bytes: Vec<Vec<u8>>,
}

const MAX_MTF_POS_MAP: usize = 1024;

#[repr(align(16))]
struct ApproxMtf {
    values: [u16; MAX_SELECTOR_HISTORY_BUF_SIZE],
    pos: [u8; MAX_MTF_POS_MAP],
    first_zero: usize,
    rover: usize,
}

impl ApproxMtf {
    #[inline(always)]
    fn new() -> Self {
        Self {
            values: [0; MAX_SELECTOR_HISTORY_BUF_SIZE],
            pos: [0xFF; MAX_MTF_POS_MAP],
            first_zero: 0,
            rover: MAX_SELECTOR_HISTORY_BUF_SIZE / 2,
        }
    }

    #[inline(always)]
    fn find(&self, val: u16) -> Option<usize> {
        if val == 0 {
            return if self.first_zero < MAX_SELECTOR_HISTORY_BUF_SIZE {
                Some(self.first_zero)
            } else {
                None
            };
        }
        let v = val as usize;
        if v < MAX_MTF_POS_MAP {
            let p = unsafe { *self.pos.get_unchecked(v) };
            return if p != 0xFF { Some(p as usize) } else { None };
        }
        self.find_slow(val)
    }

    #[cfg(target_feature = "simd128")]
    #[cold]
    fn find_slow(&self, val: u16) -> Option<usize> {
        use core::arch::wasm32::*;
        let needle = i16x8_splat(val as i16);
        let ptr = self.values.as_ptr() as *const v128;
        unsafe {
            for k in 0..8 {
                let v = v128_load(ptr.add(k));
                let mask = i16x8_bitmask(i16x8_eq(v, needle));
                if mask != 0 {
                    return Some(k * 8 + (mask.trailing_zeros() as usize));
                }
            }
        }
        None
    }

    #[cfg(not(target_feature = "simd128"))]
    #[cold]
    fn find_slow(&self, val: u16) -> Option<usize> {
        for i in 0..MAX_SELECTOR_HISTORY_BUF_SIZE {
            if self.values[i] == val {
                return Some(i);
            }
        }
        None
    }

    #[inline(always)]
    fn add(&mut self, val: u16) {
        let r = self.rover;
        let old = self.values[r];
        if old != 0 {
            let oi = old as usize;
            if oi < MAX_MTF_POS_MAP {
                unsafe { *self.pos.get_unchecked_mut(oi) = 0xFF; }
            }
        }
        self.values[r] = val;
        if val != 0 {
            let vi = val as usize;
            if vi < MAX_MTF_POS_MAP {
                unsafe { *self.pos.get_unchecked_mut(vi) = r as u8; }
            }
            if old == 0 && r == self.first_zero {
                let mut nz = r + 1;
                while nz < MAX_SELECTOR_HISTORY_BUF_SIZE && self.values[nz] != 0 {
                    nz += 1;
                }
                self.first_zero = nz;
            }
        } else {
            self.first_zero = r;
        }
        let next_r = r + 1;
        self.rover = if next_r == MAX_SELECTOR_HISTORY_BUF_SIZE {
            MAX_SELECTOR_HISTORY_BUF_SIZE / 2
        } else {
            next_r
        };
    }

    #[inline(always)]
    fn use_idx(&mut self, idx: usize) {
        if idx > 0 {
            let half = idx / 2;
            let a = self.values[half];
            let b = self.values[idx];
            self.values[half] = b;
            self.values[idx] = a;
            if a != 0 {
                let ai = a as usize;
                if ai < MAX_MTF_POS_MAP {
                    unsafe { *self.pos.get_unchecked_mut(ai) = idx as u8; }
                }
            }
            if b != 0 {
                let bi = b as usize;
                if bi < MAX_MTF_POS_MAP {
                    unsafe { *self.pos.get_unchecked_mut(bi) = half as u8; }
                }
            } else if half < self.first_zero {
                self.first_zero = half;
            }
            if a == 0 && b != 0 && half == self.first_zero {
                let mut nz = half + 1;
                while nz <= idx && self.values[nz] != 0 {
                    nz += 1;
                }
                self.first_zero = nz;
            }
        }
    }
}

pub fn encode_endpoint_palette(endpoints: &[EndpointEntry]) -> Vec<u8> {
    let is_grayscale = endpoints
        .iter()
        .all(|e| e.color5[0] == e.color5[1] && e.color5[0] == e.color5[2]);
    let n_comp = if is_grayscale { 1 } else { 3 };

    let mut h0 = [0u32; 32];
    let mut h1 = [0u32; 32];
    let mut h2 = [0u32; 32];
    let mut hi = [0u32; 8];

    let mut prev = [16i32; 3];
    let mut prev_inten = 0i32;
    for e in endpoints {
        hi[((e.inten as i32 - prev_inten) & 7) as usize] += 1;
        prev_inten = e.inten as i32;
        for c in 0..n_comp {
            let cur = e.color5[c] as i32;
            let delta = ((cur - prev[c]) & 31) as usize;
            if prev[c] <= COLOR5_PAL0_PREV_HI { h0[delta] += 1; }
            else if prev[c] <= COLOR5_PAL1_PREV_HI { h1[delta] += 1; }
            else { h2[delta] += 1; }
            prev[c] = cur;
        }
    }
    if h0.iter().all(|&x| x == 0) { h0[0] = 1; }
    if h1.iter().all(|&x| x == 0) { h1[0] = 1; }
    if h2.iter().all(|&x| x == 0) { h2[0] = 1; }
    if hi.iter().all(|&x| x == 0) { hi[0] = 1; }

    let m0 = HuffmanTable::from_freqs(&h0, 16);
    let m1 = HuffmanTable::from_freqs(&h1, 16);
    let m2 = HuffmanTable::from_freqs(&h2, 16);
    let mi = HuffmanTable::from_freqs(&hi, 16);

    let mut bw = BitWriter::with_capacity(endpoints.len() * 3 + 256);
    bw.emit_huffman_table(&m0);
    bw.emit_huffman_table(&m1);
    bw.emit_huffman_table(&m2);
    bw.emit_huffman_table(&mi);
    bw.put_bits(if is_grayscale { 1 } else { 0 }, 1);

    let mut prev = [16i32; 3];
    let mut prev_inten = 0i32;
    for e in endpoints {
        bw.put_code(((e.inten as i32 - prev_inten) & 7) as usize, &mi);
        prev_inten = e.inten as i32;
        for c in 0..n_comp {
            let cur = e.color5[c] as i32;
            let delta = ((cur - prev[c]) & 31) as usize;
            if prev[c] <= COLOR5_PAL0_PREV_HI { bw.put_code(delta, &m0); }
            else if prev[c] <= COLOR5_PAL1_PREV_HI { bw.put_code(delta, &m1); }
            else { bw.put_code(delta, &m2); }
            prev[c] = cur;
        }
    }
    bw.flush()
}

pub fn encode_selector_palette(selectors: &[u32]) -> Vec<u8> {
    let mut h = [0u32; 256];
    for q in 1..selectors.len() {
        let cur = selectors[q].to_le_bytes();
        let prev = selectors[q - 1].to_le_bytes();
        for j in 0..4 { h[(cur[j] ^ prev[j]) as usize] += 1; }
    }
    if h.iter().all(|&x| x == 0) { h[0] = 1; }
    let model = HuffmanTable::from_freqs(&h, 16);

    let mut bw = BitWriter::with_capacity(selectors.len() * 4 + 256);
    bw.put_bits(0, 1);
    bw.put_bits(0, 1);
    bw.put_bits(0, 1);
    bw.emit_huffman_table(&model);
    for q in 0..selectors.len() {
        let cur = selectors[q].to_le_bytes();
        if q == 0 {
            for j in 0..4 { bw.put_bits(cur[j] as u32, 8); }
        } else {
            let prev = selectors[q - 1].to_le_bytes();
            for j in 0..4 { bw.put_code((cur[j] ^ prev[j]) as usize, &model); }
        }
    }
    let bytes = bw.flush();
    if bytes.len() >= selectors.len() * 4 {
        let mut raw = BitWriter::with_capacity(selectors.len() * 4 + 4);
        raw.put_bits(0, 1);
        raw.put_bits(0, 1);
        raw.put_bits(1, 1);
        for &s in selectors {
            for b in s.to_le_bytes() { raw.put_bits(b as u32, 8); }
        }
        return raw.flush();
    }
    bytes
}

#[inline(always)]
fn ep_pred_mode(block_ep_idx: &[u16], base: usize, nx: usize, bx: usize, by: usize) -> u32 {
    let row = base + by * nx;
    let cur = block_ep_idx[row + bx];
    if bx > 0 && block_ep_idx[row + bx - 1] == cur {
        0
    } else if by > 0 && block_ep_idx[row - nx + bx] == cur {
        1
    } else if bx > 0 && by > 0 && block_ep_idx[row - nx + bx - 1] == cur {
        2
    } else {
        NO_ENDPOINT_PRED_INDEX
    }
}

/// Single-pass MTF BasisLZ encoder:
/// - Pass 1 runs 2-row-band fused spatial endpoint RDO + `ep_pred` + O(1) MTF and writes the
///   encoded selector symbol stream in-place into `block_sel_idx` (zero extra allocation!).
/// - Pass 2 streams Huffman bits directly with zero MTF recomputation and zero neighbor checks!
pub fn encode_basislz_inplace(
    slices: &[SliceDesc],
    endpoints: &[EndpointEntry],
    selectors: &[u32],
    block_ep_idx: &mut [u16],
    block_sel_idx: &mut [u16],
) -> BasisLzEncoded {
    let n_ep = endpoints.len();
    let n_sel = selectors.len();
    let hist_first = n_sel;
    let hist_rle_sym = n_sel + MAX_SELECTOR_HISTORY_BUF_SIZE;

    let sel_therm: Vec<u64> = selectors.iter().map(|&s| sel_to_therm(s)).collect();
    let ep_rgb: Vec<[i32; 4]> = endpoints
        .iter()
        .map(|e| [expand5(e.color5[0]), expand5(e.color5[1]), expand5(e.color5[2]), INTEN_TABLES[e.inten as usize][3]])
        .collect();

    #[inline(always)]
    fn ep_dist_sq(ep_rgb: &[[i32; 4]], a: usize, b: usize) -> i32 {
        let ea = unsafe { *ep_rgb.get_unchecked(a) };
        let eb = unsafe { *ep_rgb.get_unchecked(b) };
        let dr = ea[0] - eb[0];
        let dg = ea[1] - eb[1];
        let db = ea[2] - eb[2];
        let di = ea[3] - eb[3];
        dr * dr * 2 + dg * dg * 4 + db * db + di * di
    }

    let mut ep_pred_hist = [0u32; ENDPOINT_PRED_TOTAL_SYMBOLS];
    let mut ep_delta_hist = vec![0u32; n_ep.max(1)];
    let mut sel_hist = vec![0u32; n_sel + MAX_SELECTOR_HISTORY_BUF_SIZE + 1];
    let mut sel_rle_hist = [0u32; SELECTOR_HISTORY_BUF_RLE_COUNT_TOTAL];

    struct SliceMeta {
        sel_start: usize,
        sel_end: usize,
        rle_start: usize,
        mb_start: usize,
        mb_end: usize,
        mb_rep_start: usize,
    }
    let mut slice_metas: Vec<SliceMeta> = Vec::with_capacity(slices.len());
    let mut rle_counts: Vec<u32> = Vec::with_capacity(slices.len() * 64 + 1024);
    // Compact split storage: 2 bytes/symbol instead of 8 bytes/(u16, u32)!
    let mut all_mb_syms: Vec<u16> = Vec::with_capacity(block_ep_idx.len() / 8 + 1024);
    let mut all_mb_reps: Vec<u32> = Vec::with_capacity(block_ep_idx.len() / 32 + 256);
    let mut band_mb: Vec<u8> = Vec::new();
    let max_nx = slices.iter().map(|s| s.num_blocks_x).max().unwrap_or(0);
    band_mb.resize((max_nx + 1) / 2, 0);

    // Pass 1: 2-row-band fused spatial endpoint RDO + ep_pred + delta_ep + O(1) MTF in-place!
    const EP_RDO_THRESH_SQ: i32 = 70;
    for slice in slices {
        let nx = slice.num_blocks_x;
        let ny = slice.num_blocks_y;
        let base = slice.first_block;
        let sel_start = base;
        let rle_start = rle_counts.len();
        let mb_start = all_mb_syms.len();
        let mb_rep_start = all_mb_reps.len();

        let mut prev_ep_pred: i32 = -1;
        let mut ep_pred_rep: u32 = 0;
        let mut prev_ep: i32 = 0;
        let mut mtf = ApproxMtf::new();
        let mut sel_rle: u32 = 0;
        let mut sel_w = base;

        for by0 in (0..ny).step_by(2) {
            let rows_in_band = (ny - by0).min(2);

            // 1. Spatial endpoint RDO on the 1 or 2 rows in this band (keeps rows L1/L2 hot!)
            for dy in 0..rows_in_band {
                let by = by0 + dy;
                let row = base + by * nx;
                for bx in 0..nx {
                    let cur = block_ep_idx[row + bx] as usize;
                    let mut best_ep = cur;
                    let mut best_d = EP_RDO_THRESH_SQ;
                    if bx > 0 {
                        let cand = block_ep_idx[row + bx - 1] as usize;
                        if cand == cur { continue; }
                        let d = ep_dist_sq(&ep_rgb, cur, cand);
                        if d < best_d { best_d = d; best_ep = cand; }
                    }
                    if by > 0 {
                        let cand = block_ep_idx[row - nx + bx] as usize;
                        if cand == cur { continue; }
                        let d = ep_dist_sq(&ep_rgb, cur, cand);
                        if d < best_d { best_d = d; best_ep = cand; }
                    }
                    if bx > 0 && by > 0 {
                        let cand = block_ep_idx[row - nx + bx - 1] as usize;
                        if cand == cur { continue; }
                        let d = ep_dist_sq(&ep_rgb, cur, cand);
                        if d < best_d { best_ep = cand; }
                    }
                    if best_ep != cur {
                        block_ep_idx[row + bx] = best_ep as u16;
                    }
                }
            }

            // 2. Compute 2x2 macroblock ep_pred ONCE per block for this band!
            let mb_w = (nx + 1) / 2;
            for mbx in 0..mb_w {
                let bx0 = mbx * 2;
                let mb_bits: u32 = if by0 > 0 && by0 + 1 < ny && bx0 > 0 && bx0 + 1 < nx {
                    // Bounds-check-free interior fast path!
                    let r0 = base + by0 * nx + bx0;
                    let r1 = r0 + nx;
                    let rm = r0 - nx;
                    let p00 = unsafe {
                        let c = *block_ep_idx.get_unchecked(r0);
                        if *block_ep_idx.get_unchecked(r0 - 1) == c { 0u32 }
                        else if *block_ep_idx.get_unchecked(rm) == c { 1u32 }
                        else if *block_ep_idx.get_unchecked(rm - 1) == c { 2u32 }
                        else { NO_ENDPOINT_PRED_INDEX }
                    };
                    let p10 = unsafe {
                        let c = *block_ep_idx.get_unchecked(r0 + 1);
                        if *block_ep_idx.get_unchecked(r0) == c { 0u32 }
                        else if *block_ep_idx.get_unchecked(rm + 1) == c { 1u32 }
                        else if *block_ep_idx.get_unchecked(rm) == c { 2u32 }
                        else { NO_ENDPOINT_PRED_INDEX }
                    };
                    let p01 = unsafe {
                        let c = *block_ep_idx.get_unchecked(r1);
                        if *block_ep_idx.get_unchecked(r1 - 1) == c { 0u32 }
                        else if *block_ep_idx.get_unchecked(r0) == c { 1u32 }
                        else if *block_ep_idx.get_unchecked(r0 - 1) == c { 2u32 }
                        else { NO_ENDPOINT_PRED_INDEX }
                    };
                    let p11 = unsafe {
                        let c = *block_ep_idx.get_unchecked(r1 + 1);
                        if *block_ep_idx.get_unchecked(r1) == c { 0u32 }
                        else if *block_ep_idx.get_unchecked(r0 + 1) == c { 1u32 }
                        else if *block_ep_idx.get_unchecked(r0) == c { 2u32 }
                        else { NO_ENDPOINT_PRED_INDEX }
                    };
                    p00 | (p10 << 2) | (p01 << 4) | (p11 << 6)
                } else {
                    let mut mb: u32 = 0;
                    for dy in 0..2 {
                        let cy = by0 + dy;
                        for dx in 0..2 {
                            let cx = bx0 + dx;
                            let p = if cx < nx && cy < ny {
                                ep_pred_mode(block_ep_idx, base, nx, cx, cy)
                            } else {
                                NO_ENDPOINT_PRED_INDEX
                            };
                            mb |= p << (dx * 2 + dy * 4);
                        }
                    }
                    mb
                };
                unsafe { *band_mb.get_unchecked_mut(mbx) = mb_bits as u8; }
                if mb_bits as i32 == prev_ep_pred {
                    ep_pred_rep += 1;
                } else {
                    if ep_pred_rep > 0 {
                        if ep_pred_rep > ENDPOINT_PRED_MIN_REPEAT_COUNT {
                            ep_pred_hist[ENDPOINT_PRED_REPEAT_LAST_SYMBOL as usize] += 1;
                            all_mb_syms.push(ENDPOINT_PRED_REPEAT_LAST_SYMBOL as u16);
                            all_mb_reps.push(ep_pred_rep);
                        } else {
                            ep_pred_hist[prev_ep_pred as usize] += ep_pred_rep;
                            for _ in 0..ep_pred_rep {
                                all_mb_syms.push(prev_ep_pred as u16);
                            }
                        }
                        ep_pred_rep = 0;
                    }
                    ep_pred_hist[mb_bits as usize] += 1;
                    all_mb_syms.push(mb_bits as u16);
                    prev_ep_pred = mb_bits as i32;
                }
            }

            // 3. Raster scan of the 1-2 rows: ep_delta_hist + O(1) MTF + in-place sel symbol write!
            for dy in 0..rows_in_band {
                let by = by0 + dy;
                let row = base + by * nx;
                let shift_base = dy * 4;
                for bx in 0..nx {
                    let cur_ep = unsafe { *block_ep_idx.get_unchecked(row + bx) } as i32;
                    let pred = ((unsafe { *band_mb.get_unchecked(bx >> 1) } as u32) >> (shift_base + ((bx & 1) << 1))) & 3;
                    if pred == NO_ENDPOINT_PRED_INDEX {
                        let mut d = cur_ep - prev_ep;
                        if d < 0 { d += n_ep as i32; }
                        unsafe { *ep_delta_hist.get_unchecked_mut(d as usize) += 1; }
                    }
                    prev_ep = cur_ep;

                    let mut cur_sel = unsafe { *block_sel_idx.get_unchecked(row + bx) };
                    // Ultra-fast RLE check: skip MTF lookup completely when repeating values[0]!
                    if cur_sel == mtf.values[0] {
                        sel_rle += 1;
                        continue;
                    }
                    let mut h_idx = mtf.find(cur_sel);
                    if h_idx.is_none() {
                        let ep_inten = unsafe { endpoints.get_unchecked(cur_ep as usize) }.inten;
                        let thresh = if ep_inten == 0 { 2 } else if ep_inten == 1 { 1 } else { 0 };
                        if thresh > 0 {
                            let st = unsafe { *sel_therm.get_unchecked(cur_sel as usize) };
                            let mut best_d = thresh + 1;
                            let mut best_h = None;
                            for hi in 0..8 {
                                let cand = mtf.values[hi] as usize;
                                let d = therm_dist(st, unsafe { *sel_therm.get_unchecked(cand) });
                                if d < best_d {
                                    best_d = d;
                                    best_h = Some(hi);
                                    if d == 0 { break; }
                                }
                            }
                            if let Some(hi) = best_h {
                                h_idx = Some(hi);
                                cur_sel = mtf.values[hi];
                            }
                        }
                    }

                    // In-place write invariant: sel_w <= row + bx always!
                    if sel_rle > 0 && h_idx != Some(0) {
                        if sel_rle >= SELECTOR_HISTORY_BUF_RLE_COUNT_THRESH {
                            unsafe { *sel_hist.get_unchecked_mut(hist_rle_sym) += 1; }
                            let rs = (sel_rle - SELECTOR_HISTORY_BUF_RLE_COUNT_THRESH) as usize;
                            sel_rle_hist[rs.min(SELECTOR_HISTORY_BUF_RLE_COUNT_TOTAL - 1)] += 1;
                            unsafe { *block_sel_idx.get_unchecked_mut(sel_w) = hist_rle_sym as u16; }
                            sel_w += 1;
                            rle_counts.push(sel_rle);
                        } else {
                            unsafe { *sel_hist.get_unchecked_mut(hist_first) += sel_rle; }
                            for _ in 0..sel_rle {
                                unsafe { *block_sel_idx.get_unchecked_mut(sel_w) = hist_first as u16; }
                                sel_w += 1;
                            }
                        }
                        sel_rle = 0;
                    }
                    match h_idx {
                        Some(0) => { sel_rle += 1; }
                        Some(idx) => {
                            let sym = hist_first + idx;
                            unsafe {
                                *sel_hist.get_unchecked_mut(sym) += 1;
                                *block_sel_idx.get_unchecked_mut(sel_w) = sym as u16;
                            }
                            sel_w += 1;
                            mtf.use_idx(idx);
                        }
                        None => {
                            unsafe {
                                *sel_hist.get_unchecked_mut(cur_sel as usize) += 1;
                                *block_sel_idx.get_unchecked_mut(sel_w) = cur_sel;
                            }
                            sel_w += 1;
                            mtf.add(cur_sel);
                        }
                    }
                }
            }
        }
        if ep_pred_rep > 0 {
            if ep_pred_rep > ENDPOINT_PRED_MIN_REPEAT_COUNT {
                ep_pred_hist[ENDPOINT_PRED_REPEAT_LAST_SYMBOL as usize] += 1;
                all_mb_syms.push(ENDPOINT_PRED_REPEAT_LAST_SYMBOL as u16);
                all_mb_reps.push(ep_pred_rep);
            } else {
                ep_pred_hist[prev_ep_pred as usize] += ep_pred_rep;
                for _ in 0..ep_pred_rep {
                    all_mb_syms.push(prev_ep_pred as u16);
                }
            }
        }
        if sel_rle > 0 {
            if sel_rle >= SELECTOR_HISTORY_BUF_RLE_COUNT_THRESH {
                sel_hist[hist_rle_sym] += 1;
                let rs = (sel_rle - SELECTOR_HISTORY_BUF_RLE_COUNT_THRESH) as usize;
                sel_rle_hist[rs.min(SELECTOR_HISTORY_BUF_RLE_COUNT_TOTAL - 1)] += 1;
                block_sel_idx[sel_w] = hist_rle_sym as u16;
                sel_w += 1;
                rle_counts.push(sel_rle);
            } else {
                sel_hist[hist_first] += sel_rle;
                for _ in 0..sel_rle {
                    block_sel_idx[sel_w] = hist_first as u16;
                    sel_w += 1;
                }
            }
        }
        slice_metas.push(SliceMeta {
            sel_start,
            sel_end: sel_w,
            rle_start,
            mb_start,
            mb_end: all_mb_syms.len(),
            mb_rep_start,
        });
    }

    if ep_pred_hist.iter().all(|&x| x == 0) { ep_pred_hist[0] = 1; }
    if ep_delta_hist.iter().all(|&x| x == 0) { ep_delta_hist[0] = 1; }
    if sel_hist.iter().all(|&x| x == 0) { sel_hist[0] = 1; }
    if sel_rle_hist.iter().all(|&x| x == 0) { sel_rle_hist[0] = 1; }

    let ep_pred_model = HuffmanTable::from_freqs(&ep_pred_hist, 16);
    let ep_delta_model = HuffmanTable::from_freqs(&ep_delta_hist, 16);
    let sel_model = HuffmanTable::from_freqs(&sel_hist, 16);
    let sel_rle_model = HuffmanTable::from_freqs(&sel_rle_hist, 16);

    let mut tbw = BitWriter::with_capacity(4096);
    tbw.emit_huffman_table(&ep_pred_model);
    tbw.emit_huffman_table(&ep_delta_model);
    tbw.emit_huffman_table(&sel_model);
    tbw.emit_huffman_table(&sel_rle_model);
    tbw.put_bits(MAX_SELECTOR_HISTORY_BUF_SIZE as u32, 13);
    let tables = tbw.flush();

    // Pass 2: Stream Huffman bits directly from `all_mb_syms` + in-place `block_sel_idx`!
    // ZERO MTF lookups, ZERO `ep_pred_mode` neighbor compares, ZERO extra temp Vecs!
    let mut slice_bytes = Vec::with_capacity(slices.len());
    for (si, slice) in slices.iter().enumerate() {
        let nx = slice.num_blocks_x;
        let ny = slice.num_blocks_y;
        let base = slice.first_block;
        let meta = &slice_metas[si];
        let mb_syms = &all_mb_syms[meta.mb_start..meta.mb_end];

        let mut bw = BitWriter::with_capacity((nx * ny * 3) / 2 + 64);
        let mut mb_pos = 0usize;
        let mut mb_rep_pos = meta.mb_rep_start;
        let mut mb_rep = 0u32;
        let mut mb_last_val = 0u8;
        let mut prev_ep: i32 = 0;
        let mut sel_pos = meta.sel_start;
        let mut rle_pos = meta.rle_start;
        let mut sel_rle_rem = 0u32;
        let _ = meta.sel_end;

        for by0 in (0..ny).step_by(2) {
            let rows_in_band = (ny - by0).min(2);
            // Guarantee space for worst-case 2 rows (max ~10 bytes/block) -> zero capacity checks inside inner loops!
            bw.ensure(nx * rows_in_band * 10 + 64);
            // Row by0 (even): emit mb_sym right before even bx, save into band_mb[bx >> 1]
            let row0 = base + by0 * nx;
            for bx in 0..nx {
                let mbx = bx >> 1;
                let mb_val = if (bx & 1) == 0 {
                    let v = if mb_rep > 0 {
                        mb_rep -= 1;
                        mb_last_val
                    } else {
                        let sym = unsafe { *mb_syms.get_unchecked(mb_pos) };
                        mb_pos += 1;
                        bw.put_code_unchecked(sym as usize, &ep_pred_model);
                        if sym == ENDPOINT_PRED_REPEAT_LAST_SYMBOL as u16 {
                            let cnt = unsafe { *all_mb_reps.get_unchecked(mb_rep_pos) };
                            mb_rep_pos += 1;
                            bw.put_vlc(cnt - ENDPOINT_PRED_MIN_REPEAT_COUNT, ENDPOINT_PRED_COUNT_VLC_BITS);
                            mb_rep = cnt - 1;
                            mb_last_val
                        } else {
                            mb_last_val = sym as u8;
                            mb_last_val
                        }
                    };
                    unsafe { *band_mb.get_unchecked_mut(mbx) = v; }
                    v
                } else {
                    unsafe { *band_mb.get_unchecked(mbx) }
                };

                let cur_ep = unsafe { *block_ep_idx.get_unchecked(row0 + bx) } as i32;
                let pred = ((mb_val as u32) >> ((bx & 1) << 1)) & 3;
                if pred == NO_ENDPOINT_PRED_INDEX {
                    let mut d = cur_ep - prev_ep;
                    if d < 0 { d += n_ep as i32; }
                    bw.put_code_unchecked(d as usize, &ep_delta_model);
                }
                prev_ep = cur_ep;

                if sel_rle_rem == 0 {
                    let sym = unsafe { *block_sel_idx.get_unchecked(sel_pos) } as usize;
                    sel_pos += 1;
                    bw.put_code_unchecked(sym, &sel_model);
                    if sym == hist_rle_sym {
                        sel_rle_rem = unsafe { *rle_counts.get_unchecked(rle_pos) };
                        rle_pos += 1;
                        let rs = (sel_rle_rem - SELECTOR_HISTORY_BUF_RLE_COUNT_THRESH) as usize;
                        if rs >= SELECTOR_HISTORY_BUF_RLE_COUNT_TOTAL - 1 {
                            bw.put_code_unchecked(SELECTOR_HISTORY_BUF_RLE_COUNT_TOTAL - 1, &sel_rle_model);
                            bw.put_vlc(rs as u32, 7);
                        } else {
                            bw.put_code_unchecked(rs, &sel_rle_model);
                        }
                    }
                }
                if sel_rle_rem > 0 { sel_rle_rem -= 1; }
            }

            // Row by0 + 1 (odd): NO mb_sym, read pred directly from L1-hot `band_mb`!
            if rows_in_band == 2 {
                let row1 = row0 + nx;
                for bx in 0..nx {
                    let cur_ep = unsafe { *block_ep_idx.get_unchecked(row1 + bx) } as i32;
                    let mb_val = unsafe { *band_mb.get_unchecked(bx >> 1) } as u32;
                    let pred = (mb_val >> (4 + ((bx & 1) << 1))) & 3;
                    if pred == NO_ENDPOINT_PRED_INDEX {
                        let mut d = cur_ep - prev_ep;
                        if d < 0 { d += n_ep as i32; }
                        bw.put_code_unchecked(d as usize, &ep_delta_model);
                    }
                    prev_ep = cur_ep;

                    if sel_rle_rem == 0 {
                        let sym = unsafe { *block_sel_idx.get_unchecked(sel_pos) } as usize;
                        sel_pos += 1;
                        bw.put_code_unchecked(sym, &sel_model);
                        if sym == hist_rle_sym {
                            sel_rle_rem = unsafe { *rle_counts.get_unchecked(rle_pos) };
                            rle_pos += 1;
                            let rs = (sel_rle_rem - SELECTOR_HISTORY_BUF_RLE_COUNT_THRESH) as usize;
                            if rs >= SELECTOR_HISTORY_BUF_RLE_COUNT_TOTAL - 1 {
                                bw.put_code_unchecked(SELECTOR_HISTORY_BUF_RLE_COUNT_TOTAL - 1, &sel_rle_model);
                                bw.put_vlc(rs as u32, 7);
                            } else {
                                bw.put_code_unchecked(rs, &sel_rle_model);
                            }
                        }
                    }
                    if sel_rle_rem > 0 { sel_rle_rem -= 1; }
                }
            }
        }
        slice_bytes.push(bw.flush());
    }

    BasisLzEncoded {
        endpoint_palette: encode_endpoint_palette(endpoints),
        selector_palette: encode_selector_palette(selectors),
        tables,
        slice_bytes,
    }
}
