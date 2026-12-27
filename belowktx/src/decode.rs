//! Shrinks KTX2 textures that are already encoded: by dropping their largest mipmap levels where
//! there are smaller ones to use, or by decoding ETC1S (BasisLZ) back to pixels where there are not.

use crate::etc1s::{expand5, INTEN_TABLES};
use crate::huffman::{
    BIG_REPEAT_CODE, BIG_ZERO_RUN_CODE, SMALL_REPEAT_CODE, SMALL_ZERO_RUN_CODE,
    SORTED_CODELENGTH_CODES, TOTAL_CODELENGTH_CODES,
};
use crate::ktx2::KTX2_MAGIC;

const BASIS_LZ: u32 = 1;
const MAX_DECODED_SIDE: u32 = 32768;

fn u32_at(b: &[u8], at: usize) -> Result<u32, String> {
    let s = b.get(at..at + 4).ok_or("KTX2 file is cut short")?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn u64_at(b: &[u8], at: usize) -> Result<usize, String> {
    Ok((u32_at(b, at)? as u64 | (u32_at(b, at + 4)? as u64) << 32) as usize)
}

fn section(b: &[u8], offset: usize, len: usize) -> Result<&[u8], String> {
    offset
        .checked_add(len)
        .and_then(|end| b.get(offset..end))
        .ok_or_else(|| "KTX2 file is cut short".to_string())
}

/// A plain 2D KTX2 texture. Cube maps, arrays and volumes are refused.
pub struct Ktx2<'a> {
    bytes: &'a [u8],
    pub width: u32,
    pub height: u32,
    pub levels: usize,
    scheme: u32,
    sgd: &'a [u8],
}

impl<'a> Ktx2<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, String> {
        if !bytes.starts_with(&KTX2_MAGIC) {
            return Err("Not a KTX2 file".into());
        }
        let (width, height) = (u32_at(bytes, 20)?, u32_at(bytes, 24)?);
        if width == 0 || height == 0 || u32_at(bytes, 28)? > 0 || u32_at(bytes, 32)? > 1 || u32_at(bytes, 36)? != 1 {
            return Err("Only plain 2D KTX2 textures are supported".into());
        }
        let levels = u32_at(bytes, 40)?.max(1) as usize;
        if levels > 32 {
            return Err("KTX2 file has too many levels".into());
        }
        Ok(Self {
            bytes,
            width,
            height,
            levels,
            scheme: u32_at(bytes, 44)?,
            sgd: section(bytes, u64_at(bytes, 64)?, u64_at(bytes, 72)?)?,
        })
    }

    fn level(&self, i: usize) -> Result<&'a [u8], String> {
        section(self.bytes, u64_at(self.bytes, 80 + i * 24)?, u64_at(self.bytes, 88 + i * 24)?)
    }

    /// How many of the largest levels to drop so that neither side is above `max`. `None` if the
    /// file has no level that fits, or it would not start on whole 4x4 blocks, as glTF requires.
    pub fn levels_above(&self, max: u32) -> Option<usize> {
        (0..self.levels).find(|&k| {
            let (w, h) = (self.width >> k, self.height >> k);
            w <= max && h <= max && w > 0 && h > 0 && w % 4 == 0 && h % 4 == 0
        })
    }

    /// The same texture without its `drop` largest levels. Nothing is encoded again.
    pub fn without_top_levels(&self, drop: usize) -> Result<Vec<u8>, String> {
        if drop >= self.levels {
            return Err("No KTX2 level left to keep".into());
        }
        let b = self.bytes;
        let kept = self.levels - drop;
        let dfd = section(b, u32_at(b, 48)? as usize, u32_at(b, 52)? as usize)?;
        let kvd = section(b, u32_at(b, 56)? as usize, u32_at(b, 60)? as usize)?;
        let mut sgd = self.sgd.to_vec();
        if self.scheme == BASIS_LZ {
            // One 20-byte entry a level follows the 20-byte header; the palettes are shared.
            if sgd.len() < 20 + self.levels * 20 {
                return Err("KTX2 file is cut short".into());
            }
            sgd.drain(20..20 + drop * 20);
        }

        let mut out = b[..48].to_vec();
        out[20..24].copy_from_slice(&(self.width >> drop).max(1).to_le_bytes());
        out[24..28].copy_from_slice(&(self.height >> drop).max(1).to_le_bytes());
        out[40..44].copy_from_slice(&(kept as u32).to_le_bytes());
        out.resize(80 + kept * 24, 0);
        let place = |out: &mut Vec<u8>, data: &[u8], align: usize, entry: usize, wide: bool| {
            if data.is_empty() {
                return;
            }
            out.resize(out.len().next_multiple_of(align), 0);
            let at = out.len();
            if wide {
                out[entry..entry + 8].copy_from_slice(&(at as u64).to_le_bytes());
                out[entry + 8..entry + 16].copy_from_slice(&(data.len() as u64).to_le_bytes());
            } else {
                out[entry..entry + 4].copy_from_slice(&(at as u32).to_le_bytes());
                out[entry + 4..entry + 8].copy_from_slice(&(data.len() as u32).to_le_bytes());
            }
            out.extend_from_slice(data);
        };
        place(&mut out, dfd, 4, 48, false);
        place(&mut out, kvd, 4, 56, false);
        place(&mut out, &sgd, 8, 64, true);
        let align = if self.scheme == 0 { 16 } else { 1 };
        for i in (0..kept).rev() {
            place(&mut out, self.level(drop + i)?, align, 80 + i * 24, true);
            let uncompressed = section(b, 96 + (drop + i) * 24, 8)?;
            out[96 + i * 24..104 + i * 24].copy_from_slice(uncompressed);
        }
        Ok(out)
    }

    /// Decode the largest level of an ETC1S texture to RGB, or RGBA if it has alpha.
    /// Returns the number of channels with the pixels.
    pub fn decode_etc1s(&self) -> Result<(usize, Vec<u8>), String> {
        if self.scheme != BASIS_LZ {
            return Err("Only ETC1S KTX2 textures can be decoded".into());
        }
        if self.width.max(self.height) > MAX_DECODED_SIDE {
            return Err(format!("{}x{} is too large to decode", self.width, self.height));
        }
        let sgd = self.sgd;
        let word = |at| u32_at(sgd, at).map(|v| v as usize);
        let counts = u32_at(sgd, 0)?;
        let (n_endpoints, n_selectors) = ((counts & 0xffff) as usize, (counts >> 16) as usize);
        let (ep_len, sel_len, tab_len) = (word(4)?, word(8)?, word(12)?);
        let start = 20 + self.levels * 20;
        let endpoints = read_endpoints(section(sgd, start, ep_len)?, n_endpoints)?;
        let selectors = read_selectors(section(sgd, start + ep_len, sel_len)?, n_selectors)?;
        let models = Models::read(section(sgd, start + ep_len + sel_len, tab_len)?)?;
        let level = self.level(0)?;
        let colour = section(level, word(24)?, word(28)?)?;
        let alpha = section(level, word(32)?, word(36)?)?;

        let (w, h) = (self.width as usize, self.height as usize);
        let ch = if alpha.is_empty() { 3 } else { 4 };
        let mut pixels = vec![0u8; w * h * ch];
        let mut paint = |bx: usize, by: usize, ep: usize, sel: usize, is_alpha: bool| {
            let (base, inten) = endpoints[ep];
            let shades = INTEN_TABLES[inten as usize].map(|d| base.map(|c| (expand5(c) + d).clamp(0, 255) as u8));
            for y in 0..4.min(h - by * 4) {
                let row = selectors[sel][y];
                for x in 0..4.min(w - bx * 4) {
                    let shade = shades[(row >> (x * 2) & 3) as usize];
                    let at = ((by * 4 + y) * w + bx * 4 + x) * ch;
                    if is_alpha {
                        pixels[at + 3] = shade[1];
                    } else {
                        pixels[at..at + 3].copy_from_slice(&shade);
                    }
                }
            }
        };
        let blocks = (w.div_ceil(4), h.div_ceil(4));
        models.read_slice(colour, blocks, n_endpoints, n_selectors, |x, y, e, s| paint(x, y, e, s, false))?;
        if ch == 4 {
            models.read_slice(alpha, blocks, n_endpoints, n_selectors, |x, y, e, s| paint(x, y, e, s, true))?;
        }
        Ok((ch, pixels))
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, buf: 0, bits: 0 }
    }

    /// Make at least `n` (up to 16) bits available. Past the end the stream reads as zeros.
    #[inline(always)]
    fn fill(&mut self, n: u32) {
        while self.bits < n {
            self.buf |= (*self.data.get(self.pos).unwrap_or(&0) as u64) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
    }

    #[inline(always)]
    fn take(&mut self, n: u32) -> u32 {
        self.fill(n);
        let v = (self.buf & ((1 << n) - 1)) as u32;
        self.buf >>= n;
        self.bits -= n;
        v
    }

    fn vlc(&mut self, chunk: u32) -> Result<u32, String> {
        let mut v = 0u32;
        let mut shift = 0;
        loop {
            let part = self.take(chunk + 1);
            v |= (part & ((1 << chunk) - 1)) << shift;
            shift += chunk;
            if part >> chunk == 0 {
                return Ok(v);
            }
            if shift > 24 {
                return Err("KTX2 texture data is damaged".into());
            }
        }
    }
}

/// Every possible run of `max_len` bits, mapped to `symbol << 8 | code length`.
struct Codes {
    lookup: Vec<u32>,
    max_len: u32,
}

impl Codes {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let max_len = lengths.iter().copied().max().unwrap_or(0) as u32;
        let mut lookup = vec![0u32; 1 << max_len];
        let mut code = 0u32;
        for len in 1..=max_len {
            for (symbol, _) in lengths.iter().enumerate().filter(|(_, &l)| l as u32 == len) {
                if code >> len != 0 {
                    return Err("KTX2 texture data is damaged".into());
                }
                let first = (code.reverse_bits() >> (32 - len)) as usize;
                for slot in lookup[first..].iter_mut().step_by(1 << len) {
                    *slot = (symbol as u32) << 8 | len;
                }
                code += 1;
            }
            code <<= 1;
        }
        Ok(Self { lookup, max_len })
    }

    fn read(r: &mut BitReader) -> Result<Self, String> {
        let total = r.take(14) as usize;
        let mut kinds = [0u8; TOTAL_CODELENGTH_CODES];
        if total > 0 {
            let n = r.take(5) as usize;
            for &i in SORTED_CODELENGTH_CODES.get(..n).ok_or("KTX2 texture data is damaged")? {
                kinds[i] = r.take(3) as u8;
            }
        }
        let kinds = Self::from_lengths(&kinds)?;
        let mut lengths: Vec<u8> = Vec::with_capacity(total);
        while lengths.len() < total {
            let kind = kinds.next(r)? as u16;
            let last = lengths.last().copied().unwrap_or(0);
            let (value, count) = match kind {
                SMALL_ZERO_RUN_CODE => (0, r.take(3) + 3),
                BIG_ZERO_RUN_CODE => (0, r.take(7) + 11),
                SMALL_REPEAT_CODE => (last, r.take(2) + 3),
                BIG_REPEAT_CODE => (last, r.take(7) + 7),
                len => (len as u8, 1),
            };
            lengths.resize(lengths.len() + count as usize, value);
        }
        Self::from_lengths(&lengths)
    }

    #[inline(always)]
    fn next(&self, r: &mut BitReader) -> Result<usize, String> {
        r.fill(self.max_len);
        let entry = self.lookup[(r.buf & ((1 << self.max_len) - 1)) as usize];
        if entry == 0 || r.pos > r.data.len() + 8 {
            return Err("KTX2 texture data is damaged".into());
        }
        r.take(entry & 0xff);
        Ok((entry >> 8) as usize)
    }
}

fn read_endpoints(data: &[u8], count: usize) -> Result<Vec<([u8; 3], u8)>, String> {
    let mut r = BitReader::new(data);
    let colour = [Codes::read(&mut r)?, Codes::read(&mut r)?, Codes::read(&mut r)?];
    let intensity = Codes::read(&mut r)?;
    let channels = if r.take(1) == 1 { 1 } else { 3 };
    let (mut c, mut inten) = ([16u8; 3], 0u8);
    (0..count)
        .map(|_| {
            inten = (inten + intensity.next(&mut r)? as u8) & 7;
            for v in &mut c[..channels] {
                let model = &colour[usize::from(*v > 9) + usize::from(*v > 21)];
                *v = (*v + model.next(&mut r)? as u8) & 31;
            }
            if channels == 1 {
                c = [c[0]; 3];
            }
            Ok((c, inten))
        })
        .collect()
}

/// Four rows a selector, two bits a pixel.
fn read_selectors(data: &[u8], count: usize) -> Result<Vec<[u8; 4]>, String> {
    let mut r = BitReader::new(data);
    if r.take(2) != 0 {
        return Err("KTX2 texture uses an old selector palette".into());
    }
    let deltas = if r.take(1) == 1 { None } else { Some(Codes::read(&mut r)?) };
    let mut rows = [0u8; 4];
    (0..count)
        .map(|i| {
            for row in &mut rows {
                *row = match &deltas {
                    Some(codes) if i > 0 => *row ^ codes.next(&mut r)? as u8,
                    _ => r.take(8) as u8,
                };
            }
            Ok(rows)
        })
        .collect()
}

struct Models {
    prediction: Codes,
    endpoint_delta: Codes,
    selector: Codes,
    run_length: Codes,
    history: usize,
}

impl Models {
    fn read(data: &[u8]) -> Result<Self, String> {
        let mut r = BitReader::new(data);
        Ok(Self {
            prediction: Codes::read(&mut r)?,
            endpoint_delta: Codes::read(&mut r)?,
            selector: Codes::read(&mut r)?,
            run_length: Codes::read(&mut r)?,
            history: r.take(13) as usize,
        })
    }

    /// Calls `block(x, y, endpoint, selector)` for each 4x4 block in reading order.
    fn read_slice(
        &self,
        data: &[u8],
        (nx, ny): (usize, usize),
        n_endpoints: usize,
        n_selectors: usize,
        mut block: impl FnMut(usize, usize, usize, usize),
    ) -> Result<(), String> {
        let damaged = || "KTX2 texture data is damaged".to_string();
        let mut r = BitReader::new(data);
        let mut predictions = vec![0usize; nx.div_ceil(2)];
        let (mut prediction, mut prediction_repeats) = (0usize, 0u32);
        let mut above = vec![0usize; nx];
        let mut endpoint = 0usize;
        let mut recent = vec![0usize; self.history];
        let (mut rover, mut selector_repeats) = (self.history / 2, 0u32);

        for y in 0..ny {
            let mut above_left = 0;
            for x in 0..nx {
                // Each 2x2 group of blocks shares one symbol saying where their endpoints come from.
                if y % 2 == 0 && x % 2 == 0 {
                    if prediction_repeats > 0 {
                        prediction_repeats -= 1;
                    } else {
                        match self.prediction.next(&mut r)? {
                            256 => prediction_repeats = r.vlc(4)? + 2,
                            p => prediction = p,
                        }
                    }
                    predictions[x / 2] = prediction;
                }
                let from_above = above[x];
                endpoint = match predictions[x / 2] >> ((x % 2) * 2 + (y % 2) * 4) & 3 {
                    0 if x > 0 => endpoint,
                    1 if y > 0 => from_above,
                    2 if x > 0 && y > 0 => above_left,
                    3 => (endpoint + self.endpoint_delta.next(&mut r)?) % n_endpoints.max(1),
                    _ => return Err(damaged()),
                };
                above_left = from_above;
                above[x] = endpoint;

                let symbol = if selector_repeats > 0 {
                    selector_repeats -= 1;
                    n_selectors
                } else {
                    let symbol = self.selector.next(&mut r)?;
                    if symbol == n_selectors + self.history {
                        selector_repeats = match self.run_length.next(&mut r)? {
                            63 => r.vlc(7)? + 2,
                            n => n as u32 + 2,
                        };
                        n_selectors
                    } else {
                        symbol
                    }
                };
                let selector = if symbol >= n_selectors {
                    let i = symbol - n_selectors;
                    let found = *recent.get(i).ok_or_else(damaged)?;
                    recent.swap(i / 2, i);
                    found
                } else {
                    if let Some(slot) = recent.get_mut(rover) {
                        *slot = symbol;
                    }
                    rover += 1;
                    if rover >= self.history {
                        rover = self.history / 2;
                    }
                    symbol
                };
                if endpoint >= n_endpoints || selector >= n_selectors {
                    return Err(damaged());
                }
                block(x, y, endpoint, selector);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{encode_pixels_to_ktx2, EncodeOptions};

    /// Smooth colour with a few sharp edges, so that the encoder uses every kind of symbol.
    fn picture(w: usize, h: usize, ch: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(w * h * ch);
        for y in 0..h {
            for x in 0..w {
                let edge = if (x / 24 + y / 40) % 3 == 0 { 90 } else { 0 };
                let px = [(x * 160 / w + edge) as u8, (y * 160 / h + edge) as u8, 60 + edge as u8, (255 - x * 200 / w) as u8];
                out.extend_from_slice(&px[..ch]);
            }
        }
        out
    }

    fn encoded(w: usize, h: usize, ch: usize) -> (Vec<u8>, Vec<u8>) {
        let px = picture(w, h, ch);
        let opts = EncodeOptions { is_srgb: true, quality: 200, effort: 1, ..Default::default() };
        let ktx = encode_pixels_to_ktx2(&px, w as u32, h as u32, ch, &opts).unwrap().0;
        (px, ktx)
    }

    #[test]
    fn decoding_gives_back_the_picture() {
        for ch in [3, 4] {
            let (px, ktx) = encoded(256, 128, ch);
            let (channels, out) = Ktx2::parse(&ktx).unwrap().decode_etc1s().unwrap();
            assert_eq!((channels, out.len()), (ch, px.len()));
            for c in 0..ch {
                let off: u32 = (c..px.len()).step_by(ch).map(|i| px[i].abs_diff(out[i]) as u32).sum();
                let mean = off as f32 / (256.0 * 128.0);
                assert!(mean < 6.0, "channel {c} of {ch} is {mean} off on average");
            }
        }
    }

    #[test]
    fn dropping_levels_keeps_the_smaller_ones() {
        let (px, ktx) = encoded(256, 128, 3);
        let full = Ktx2::parse(&ktx).unwrap();
        assert_eq!(full.levels_above(4096), Some(0));
        assert_eq!(full.levels_above(100), Some(2));
        assert_eq!(full.levels_above(3), None);

        let bytes = full.without_top_levels(2).unwrap();
        let small = Ktx2::parse(&bytes).unwrap();
        assert_eq!((small.width, small.height, small.levels), (64, 32, full.levels - 2));
        for i in 0..small.levels {
            assert_eq!(small.level(i).unwrap(), full.level(i + 2).unwrap());
        }
        let (_, shrunk) = small.decode_etc1s().unwrap();
        let mut off = 0;
        for (i, &v) in shrunk.iter().enumerate() {
            let (x, y, c) = (i / 3 % 64 * 4, i / 3 / 64 * 4, i % 3);
            let sum: u32 = (0..16).map(|k| px[((y + k / 4) * 256 + x + k % 4) * 3 + c] as u32).sum();
            off += (sum / 16).abs_diff(v as u32);
        }
        let mean = off as f32 / shrunk.len() as f32;
        assert!(mean < 8.0, "{mean} off on average");
    }

    #[test]
    fn damaged_files_are_refused_without_crashing() {
        let (_, ktx) = encoded(64, 64, 4);
        for cut in (0..ktx.len()).step_by(7) {
            if let Ok(k) = Ktx2::parse(&ktx[..cut]) {
                let _ = k.without_top_levels(1);
                assert!(k.decode_etc1s().is_err());
            }
        }
        let mut seed = 1u32;
        for _ in 0..4000 {
            let mut bad = ktx.clone();
            for _ in 0..3 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let at = 20 + (seed >> 8) as usize % (bad.len() - 20);
                bad[at] = seed as u8;
            }
            if let Ok(k) = Ktx2::parse(&bad) {
                let _ = k.decode_etc1s();
                let _ = k.without_top_levels(1);
            }
        }
    }
}
