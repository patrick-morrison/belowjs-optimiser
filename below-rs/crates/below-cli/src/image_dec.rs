//! Pure-Rust PNG (RFC 1950/1951 DEFLATE) and JPEG (Baseline + Progressive DCT) image decoder for
//! `below-cli` -> `belowktx` multi-threaded KTX2 encoding. WebP is read by the `image-webp` crate.

/// Decoded tightly-packed 8-bit RGB (`channels == 3`) or RGBA (`channels == 4`) image.
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub channels: usize,
    pub pixels: Vec<u8>,
}

/// Detect image MIME type from leading magic bytes.
pub fn detect_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 12 {
        if bytes.starts_with(&[0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a]) {
            return Some("image/ktx2");
        }
        if &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
            return Some("image/webp");
        }
    }
    if bytes.len() >= 8 && bytes.starts_with(&[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]) {
        return Some("image/png");
    }
    if bytes.len() >= 3 && bytes[0] == 0xff && bytes[1] == 0xd8 && bytes[2] == 0xff {
        return Some("image/jpeg");
    }
    None
}

/// Decode a PNG, JPEG or WebP byte buffer into tightly-packed RGB8 or RGBA8 pixels.
pub fn decode_image(bytes: &[u8]) -> Result<DecodedImage, String> {
    match detect_mime(bytes) {
        Some("image/png") => decode_png(bytes),
        Some("image/jpeg") => decode_jpeg(bytes),
        Some("image/webp") => decode_webp(bytes),
        Some(other) => Err(format!("Unsupported image format for decode: {other}")),
        None => Err("Unrecognized image magic bytes".into()),
    }
}

fn decode_webp(bytes: &[u8]) -> Result<DecodedImage, String> {
    let fail = |e| format!("Couldn't read WebP image: {e}");
    let mut decoder = image_webp::WebPDecoder::new(std::io::Cursor::new(bytes)).map_err(fail)?;
    let (width, height) = decoder.dimensions();
    let size = decoder.output_buffer_size().ok_or("WebP image is too large")?;
    let mut pixels = vec![0u8; size];
    decoder.read_image(&mut pixels).map_err(fail)?;
    Ok(DecodedImage {
        width,
        height,
        channels: if decoder.has_alpha() { 4 } else { 3 },
        pixels,
    })
}

/// The size to encode an image at: neither side above `max`, same proportions, and both sides
/// divisible by 4 as KTX2 textures need.
pub fn fitted_size(width: u32, height: u32, max: u32) -> (u32, u32) {
    let max = (max / 4).max(1) * 4;
    let longest = width.max(height);
    if longest <= max {
        return (width.next_multiple_of(4).min(max), height.next_multiple_of(4).min(max));
    }
    let fit = |side: u32| {
        let scaled = side as f64 * max as f64 / longest as f64;
        (((scaled / 4.0).round() as u32) * 4).clamp(4, max)
    };
    (fit(width), fit(height))
}

/// Which source pixels each output pixel covers, and by how much. The weights add up to 1.
fn coverage(from: usize, to: usize) -> Vec<(usize, Vec<f32>)> {
    let step = from as f64 / to as f64;
    (0..to)
        .map(|i| {
            // Stretching has no area to average, so it blends the two nearest pixels.
            let centre = (i as f64 + 0.5) * step;
            let half = (step / 2.0).max(0.5);
            let (lo, hi) = ((centre - half).max(0.0), (centre + half).min(from as f64));
            let first = lo.floor() as usize;
            let last = (hi.ceil() as usize).min(from).max(first + 1);
            let weights = (first..last)
                .map(|k| (((k + 1) as f64).min(hi) - (k as f64).max(lo)).max(0.0) / (hi - lo))
                .map(|w| w as f32)
                .collect();
            (first, weights)
        })
        .collect()
}

/// Resize by averaging the area each new pixel covers. Colour is averaged as light, so that fine
/// bright and dark detail keeps its brightness.
pub fn resize(img: DecodedImage, width: u32, height: u32, is_srgb: bool) -> DecodedImage {
    if (width, height) == (img.width, img.height) {
        return img;
    }
    let ch = img.channels;
    let (sw, tw) = (img.width as usize, width as usize);
    let columns = coverage(sw, tw);
    let rows = coverage(img.height as usize, height as usize);

    let to_light: Vec<f32> = (0..256)
        .map(|v| {
            let s = v as f32 / 255.0;
            if !is_srgb {
                s
            } else if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        })
        .collect();
    const STEPS: f32 = 65535.0;
    let from_light: Vec<u8> = (0..=STEPS as u32)
        .map(|v| {
            let l = v as f32 / STEPS;
            let s = if !is_srgb {
                l
            } else if l <= 0.0031308 {
                l * 12.92
            } else {
                1.055 * l.powf(1.0 / 2.4) - 0.055
            };
            (s * 255.0 + 0.5) as u8
        })
        .collect();

    // Rows shared by two output rows are narrowed once and kept.
    let mut narrowed: std::collections::VecDeque<(usize, Vec<f32>)> = Default::default();
    let narrow = |y: usize| -> Vec<f32> {
        let src = &img.pixels[y * sw * ch..(y + 1) * sw * ch];
        let mut out = vec![0f32; tw * ch];
        for (x, (first, weights)) in columns.iter().enumerate() {
            for (k, w) in weights.iter().enumerate() {
                for c in 0..ch {
                    let v = src[(first + k) * ch + c];
                    out[x * ch + c] += w * if c == 3 { v as f32 / 255.0 } else { to_light[v as usize] };
                }
            }
        }
        out
    };
    let mut pixels = Vec::with_capacity(tw * height as usize * ch);
    let mut sum = vec![0f32; tw * ch];
    for (first, weights) in &rows {
        while narrowed.front().is_some_and(|(y, _)| y < first) {
            narrowed.pop_front();
        }
        sum.fill(0.0);
        for (k, w) in weights.iter().enumerate() {
            if narrowed.len() <= k {
                narrowed.push_back((first + k, narrow(first + k)));
            }
            for (s, v) in sum.iter_mut().zip(&narrowed[k].1) {
                *s += w * v;
            }
        }
        for (i, &v) in sum.iter().enumerate() {
            pixels.push(if i % ch == 3 {
                (v * 255.0 + 0.5) as u8
            } else {
                from_light[(v * STEPS + 0.5).min(STEPS) as usize]
            });
        }
    }
    DecodedImage { width, height, channels: ch, pixels }
}

// ===========================================================================
// PNG Decoder (RFC 1950 zlib + RFC 1951 DEFLATE + PNG unfilter)
// ===========================================================================

const FAST_BITS: usize = 9;
const FAST_MASK: usize = (1 << FAST_BITS) - 1;

struct HuffTable {
    fast: Vec<u16>, // (len << 12) | sym, or 0 if > FAST_BITS
    max_code: [i32; 17],
    val_offset: [i32; 17],
    values: Vec<u16>,
    max_bits: usize,
}

impl HuffTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u32; 17];
        let mut max_bits = 0usize;
        for &l in lengths {
            if l > 15 {
                return Err(format!("Invalid deflate Huffman code length {l}"));
            }
            if l > 0 {
                counts[l as usize] += 1;
                if l as usize > max_bits {
                    max_bits = l as usize;
                }
            }
        }
        if max_bits == 0 {
            return Ok(Self {
                fast: vec![0; 1 << FAST_BITS],
                max_code: [-1; 17],
                val_offset: [0; 17],
                values: Vec::new(),
                max_bits: 0,
            });
        }

        let mut next_code = [0u32; 17];
        let mut code = 0u32;
        for bits in 1..=15 {
            code = (code + counts[bits - 1]) << 1;
            next_code[bits] = code;
        }

        let mut max_code = [-1i32; 17];
        let mut val_offset = [0i32; 17];
        let mut sorted_offsets = [0usize; 17];
        let mut total = 0usize;
        for bits in 1..=15 {
            sorted_offsets[bits] = total;
            if counts[bits] > 0 {
                val_offset[bits] = (total as i32) - (next_code[bits] as i32);
                max_code[bits] = (next_code[bits] + counts[bits] - 1) as i32;
            }
            total += counts[bits] as usize;
        }

        let mut values = vec![0u16; total];
        let mut fast = vec![0u16; 1 << FAST_BITS];

        for (sym, &l) in lengths.iter().enumerate() {
            if l == 0 {
                continue;
            }
            let bits = l as usize;
            let c = next_code[bits];
            next_code[bits] += 1;
            let idx = sorted_offsets[bits];
            sorted_offsets[bits] += 1;
            values[idx] = sym as u16;

            if bits <= FAST_BITS {
                let rev = reverse_bits(c, bits) as usize;
                let entry = ((bits as u16) << 12) | (sym as u16);
                let step = 1usize << bits;
                let mut k = rev;
                while k < fast.len() {
                    fast[k] = entry;
                    k += step;
                }
            }
        }

        Ok(Self {
            fast,
            max_code,
            val_offset,
            values,
            max_bits,
        })
    }
}

#[inline]
fn reverse_bits(mut v: u32, bits: usize) -> u32 {
    let mut r = 0u32;
    for _ in 0..bits {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    r
}

struct BitReaderLsb<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReaderLsb<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits: 0,
        }
    }

    #[inline]
    fn fill(&mut self) {
        while self.bits <= 56 && self.pos < self.data.len() {
            self.buf |= (self.data[self.pos] as u64) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        if self.bits < n {
            self.fill();
        }
        let v = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.bits = self.bits.saturating_sub(n);
        v
    }

    #[inline]
    fn align_byte(&mut self) {
        let drop = self.bits & 7;
        self.buf >>= drop;
        self.bits -= drop;
    }

    #[inline]
    fn read_u16_aligned(&mut self) -> Result<u16, String> {
        self.align_byte();
        let lo = self.read_bits(8);
        let hi = self.read_bits(8);
        Ok((lo | (hi << 8)) as u16)
    }

    #[inline]
    fn decode_huff(&mut self, table: &HuffTable) -> Result<u16, String> {
        if self.bits < 16 {
            self.fill();
        }
        let peek = (self.buf as usize) & FAST_MASK;
        let entry = table.fast[peek];
        if entry != 0 {
            let len = (entry >> 12) as u32;
            self.buf >>= len;
            self.bits = self.bits.saturating_sub(len);
            return Ok(entry & 0x0fff);
        }

        let mut code = 0i32;
        for bits in 1..=table.max_bits {
            if self.bits == 0 {
                self.fill();
            }
            code = (code << 1) | ((self.buf & 1) as i32);
            self.buf >>= 1;
            self.bits = self.bits.saturating_sub(1);
            if code <= table.max_code[bits] {
                let idx = (code + table.val_offset[bits]) as usize;
                return Ok(table.values[idx]);
            }
        }
        Err("Invalid deflate Huffman code".into())
    }
}

fn inflate_zlib(zlib: &[u8], expected_out: usize) -> Result<Vec<u8>, String> {
    if zlib.len() < 6 {
        return Err("Zlib stream too short".into());
    }
    let cmf = zlib[0];
    let flg = zlib[1];
    if (cmf & 0x0f) != 8 {
        return Err(format!("Unsupported zlib compression method {}", cmf & 0x0f));
    }
    if (((cmf as u16) << 8) | (flg as u16)) % 31 != 0 {
        return Err("Invalid zlib header check".into());
    }
    let start = if (flg & 0x20) != 0 { 6 } else { 2 };
    let mut br = BitReaderLsb::new(&zlib[start..]);
    let mut out = Vec::with_capacity(expected_out);

    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    loop {
        let bfinal = br.read_bits(1);
        let btype = br.read_bits(2);
        match btype {
            0 => {
                // Stored block
                let len = br.read_u16_aligned()? as usize;
                let nlen = br.read_u16_aligned()? as usize;
                if (len ^ 0xffff) != nlen {
                    return Err("Corrupt stored deflate block length".into());
                }
                // Drain remaining full bytes from bit buffer first, then slice directly.
                let mut left = len;
                while br.bits >= 8 && left > 0 {
                    out.push(br.read_bits(8) as u8);
                    left -= 1;
                }
                if br.pos + left > br.data.len() {
                    return Err("Truncated stored deflate block".into());
                }
                out.extend_from_slice(&br.data[br.pos..br.pos + left]);
                br.pos += left;
            }
            1 | 2 => {
                let (lit_table, dist_table) = if btype == 1 {
                    let mut lit_lens = [0u8; 288];
                    lit_lens[0..144].fill(8);
                    lit_lens[144..256].fill(9);
                    lit_lens[256..280].fill(7);
                    lit_lens[280..288].fill(8);
                    let dist_lens = [5u8; 32];
                    (
                        HuffTable::from_lengths(&lit_lens)?,
                        HuffTable::from_lengths(&dist_lens)?,
                    )
                } else {
                    let hlit = br.read_bits(5) as usize + 257;
                    let hdist = br.read_bits(5) as usize + 1;
                    let hclen = br.read_bits(4) as usize + 4;
                    let mut cl_lens = [0u8; 19];
                    for i in 0..hclen {
                        cl_lens[CL_ORDER[i]] = br.read_bits(3) as u8;
                    }
                    let cl_table = HuffTable::from_lengths(&cl_lens)?;
                    let total_lens = hlit + hdist;
                    let mut all_lens = vec![0u8; total_lens];
                    let mut idx = 0usize;
                    while idx < total_lens {
                        let sym = br.decode_huff(&cl_table)?;
                        match sym {
                            0..=15 => {
                                all_lens[idx] = sym as u8;
                                idx += 1;
                            }
                            16 => {
                                if idx == 0 {
                                    return Err("Invalid repeat code 16 at start".into());
                                }
                                let rep = br.read_bits(2) as usize + 3;
                                let prev = all_lens[idx - 1];
                                if idx + rep > total_lens {
                                    return Err("Code length repeat overflow".into());
                                }
                                all_lens[idx..idx + rep].fill(prev);
                                idx += rep;
                            }
                            17 => {
                                let rep = br.read_bits(3) as usize + 3;
                                if idx + rep > total_lens {
                                    return Err("Code length zero repeat overflow".into());
                                }
                                idx += rep;
                            }
                            18 => {
                                let rep = br.read_bits(7) as usize + 11;
                                if idx + rep > total_lens {
                                    return Err("Code length zero repeat overflow".into());
                                }
                                idx += rep;
                            }
                            _ => return Err("Invalid code length symbol".into()),
                        }
                    }
                    (
                        HuffTable::from_lengths(&all_lens[..hlit])?,
                        HuffTable::from_lengths(&all_lens[hlit..])?,
                    )
                };

                loop {
                    let sym = br.decode_huff(&lit_table)?;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let l_idx = (sym - 257) as usize;
                        if l_idx >= 29 {
                            return Err(format!("Invalid deflate length symbol {sym}"));
                        }
                        let length = LEN_BASE[l_idx] as usize + br.read_bits(LEN_EXTRA[l_idx]) as usize;
                        let d_sym = br.decode_huff(&dist_table)? as usize;
                        if d_sym >= 30 {
                            return Err(format!("Invalid deflate distance symbol {d_sym}"));
                        }
                        let dist = DIST_BASE[d_sym] as usize + br.read_bits(DIST_EXTRA[d_sym]) as usize;
                        if dist > out.len() {
                            return Err("Deflate distance exceeds output buffer".into());
                        }
                        let start_idx = out.len() - dist;
                        if dist >= length {
                            out.extend_from_within(start_idx..start_idx + length);
                        } else if dist == 1 {
                            let b = out[start_idx];
                            out.resize(out.len() + length, b);
                        } else {
                            out.reserve(length);
                            for k in 0..length {
                                let b = out[start_idx + k];
                                out.push(b);
                            }
                        }
                    }
                }
            }
            _ => return Err("Invalid deflate block type 3".into()),
        }
        if bfinal != 0 {
            break;
        }
    }

    Ok(out)
}

#[inline]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let a = a as i32;
    let b = b as i32;
    let c = c as i32;
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

fn unfilter_scanlines(raw: &[u8], width: usize, height: usize, bpp: usize) -> Result<Vec<u8>, String> {
    let stride = width * bpp;
    let expected = height * (1 + stride);
    if raw.len() < expected {
        return Err(format!("Truncated PNG scanlines: got {}, need {expected}", raw.len()));
    }
    let mut out = vec![0u8; height * stride];
    for y in 0..height {
        let f = raw[y * (1 + stride)];
        let src = &raw[y * (1 + stride) + 1..y * (1 + stride) + 1 + stride];
        let row_start = y * stride;
        match f {
            0 => out[row_start..row_start + stride].copy_from_slice(src),
            1 => {
                for x in 0..stride {
                    let left = if x >= bpp { out[row_start + x - bpp] } else { 0 };
                    out[row_start + x] = src[x].wrapping_add(left);
                }
            }
            2 => {
                if y == 0 {
                    out[row_start..row_start + stride].copy_from_slice(src);
                } else {
                    let prev_start = (y - 1) * stride;
                    for x in 0..stride {
                        out[row_start + x] = src[x].wrapping_add(out[prev_start + x]);
                    }
                }
            }
            3 => {
                for x in 0..stride {
                    let left = if x >= bpp { out[row_start + x - bpp] as u16 } else { 0 };
                    let up = if y > 0 { out[(y - 1) * stride + x] as u16 } else { 0 };
                    out[row_start + x] = src[x].wrapping_add(((left + up) >> 1) as u8);
                }
            }
            4 => {
                for x in 0..stride {
                    let left = if x >= bpp { out[row_start + x - bpp] } else { 0 };
                    let up = if y > 0 { out[(y - 1) * stride + x] } else { 0 };
                    let ul = if y > 0 && x >= bpp {
                        out[(y - 1) * stride + x - bpp]
                    } else {
                        0
                    };
                    out[row_start + x] = src[x].wrapping_add(paeth(left, up, ul));
                }
            }
            _ => return Err(format!("Invalid PNG filter type {f} on row {y}")),
        }
    }
    Ok(out)
}

pub fn decode_png(bytes: &[u8]) -> Result<DecodedImage, String> {
    if bytes.len() < 33 || !bytes.starts_with(&[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]) {
        return Err("Invalid PNG signature".into());
    }

    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut palette: Vec<u8> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    let mut idat: Vec<u8> = Vec::new();

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]) as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start + len;
        if data_end + 4 > bytes.len() {
            return Err("Truncated PNG chunk".into());
        }
        let data = &bytes[data_start..data_end];
        match ctype {
            b"IHDR" => {
                if len < 13 {
                    return Err("Invalid PNG IHDR length".into());
                }
                width = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
                height = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
                bit_depth = data[8];
                color_type = data[9];
                interlace = data[12];
            }
            b"PLTE" => palette.extend_from_slice(data),
            b"tRNS" => trns.extend_from_slice(data),
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => break,
            _ => {}
        }
        pos = data_end + 4;
    }

    if width == 0 || height == 0 {
        return Err("PNG missing IHDR or zero dimensions".into());
    }
    if bit_depth != 8 && bit_depth != 16 {
        return Err(format!("Unsupported PNG bit depth {bit_depth}"));
    }
    if interlace != 0 {
        return Err("Interlaced (Adam7) PNG not supported yet".into());
    }

    let raw_ch = match color_type {
        0 => 1usize,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => return Err(format!("Unsupported PNG color type {color_type}")),
    };
    let bytes_per_sample = (bit_depth / 8) as usize;
    let bpp = raw_ch * bytes_per_sample;
    let expected = (height as usize) * (1 + (width as usize) * bpp);
    let raw = inflate_zlib(&idat, expected)?;
    let unfiltered = unfilter_scanlines(&raw, width as usize, height as usize, bpp)?;

    let pixel_count = (width as usize) * (height as usize);
    let (out_ch, pixels) = match (color_type, bit_depth) {
        (2, 8) => (3, unfiltered),
        (6, 8) => (4, unfiltered),
        (2, 16) => {
            let mut out = Vec::with_capacity(pixel_count * 3);
            for i in 0..pixel_count * 3 {
                out.push(unfiltered[i * 2]);
            }
            (3, out)
        }
        (6, 16) => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for i in 0..pixel_count * 4 {
                out.push(unfiltered[i * 2]);
            }
            (4, out)
        }
        (0, 8) => {
            let mut out = Vec::with_capacity(pixel_count * 3);
            for &g in &unfiltered {
                out.extend_from_slice(&[g, g, g]);
            }
            (3, out)
        }
        (0, 16) => {
            let mut out = Vec::with_capacity(pixel_count * 3);
            for i in 0..pixel_count {
                let g = unfiltered[i * 2];
                out.extend_from_slice(&[g, g, g]);
            }
            (3, out)
        }
        (4, 8) => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for i in 0..pixel_count {
                let g = unfiltered[i * 2];
                let a = unfiltered[i * 2 + 1];
                out.extend_from_slice(&[g, g, g, a]);
            }
            (4, out)
        }
        (4, 16) => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for i in 0..pixel_count {
                let g = unfiltered[i * 4];
                let a = unfiltered[i * 4 + 2];
                out.extend_from_slice(&[g, g, g, a]);
            }
            (4, out)
        }
        (3, 8) => {
            let has_alpha = !trns.is_empty();
            let ch = if has_alpha { 4 } else { 3 };
            let mut out = Vec::with_capacity(pixel_count * ch);
            for &idx in &unfiltered {
                let pi = (idx as usize) * 3;
                if pi + 3 > palette.len() {
                    return Err("PNG palette index out of range".into());
                }
                out.push(palette[pi]);
                out.push(palette[pi + 1]);
                out.push(palette[pi + 2]);
                if has_alpha {
                    out.push(trns.get(idx as usize).copied().unwrap_or(255));
                }
            }
            (ch, out)
        }
        _ => return Err(format!("Unsupported PNG color_type={color_type} bit_depth={bit_depth}")),
    };

    Ok(DecodedImage {
        width,
        height,
        channels: out_ch,
        pixels,
    })
}

// ===========================================================================
// JPEG Decoder (Baseline SOF0, Extended SOF1, Progressive SOF2)
// ===========================================================================

const ZIGZAG: [usize; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

#[derive(Clone)]
struct JpegHuff {
    fast_sym: [u8; 256],
    fast_len: [u8; 256],
    max_code: [i32; 17],
    val_offset: [i32; 17],
    values: Vec<u8>,
}

impl JpegHuff {
    fn build(bits: &[u8; 16], vals: &[u8]) -> Self {
        let mut max_code = [-1i32; 17];
        let mut val_offset = [0i32; 17];
        let mut fast_sym = [0u8; 256];
        let mut fast_len = [0u8; 256];

        let mut code = 0i32;
        let mut k = 0usize;
        for len in 1..=16usize {
            let cnt = bits[len - 1] as usize;
            if cnt > 0 {
                val_offset[len] = (k as i32) - code;
                max_code[len] = code + (cnt as i32) - 1;
                if len <= 8 {
                    let shift = 8 - len;
                    for j in 0..cnt {
                        let sym = vals[k + j];
                        let base = ((code + j as i32) as usize) << shift;
                        let fill = 1usize << shift;
                        for f in 0..fill {
                            fast_sym[base + f] = sym;
                            fast_len[base + f] = len as u8;
                        }
                    }
                }
                code += cnt as i32;
                k += cnt;
            }
            code <<= 1;
        }

        Self {
            fast_sym,
            fast_len,
            max_code,
            val_offset,
            values: vals.to_vec(),
        }
    }
}

struct JpegBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
    marker: u8,
}

impl<'a> JpegBitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            buf: 0,
            bits: 0,
            marker: 0,
        }
    }

    #[inline]
    fn fill(&mut self) {
        while self.bits <= 56 {
            if self.marker != 0 || self.pos >= self.data.len() {
                self.buf <<= 8;
                self.bits += 8;
                continue;
            }
            let b = self.data[self.pos];
            self.pos += 1;
            if b == 0xff {
                while self.pos < self.data.len() && self.data[self.pos] == 0xff {
                    self.pos += 1;
                }
                if self.pos >= self.data.len() {
                    self.marker = 0xd9;
                    self.buf <<= 8;
                    self.bits += 8;
                    continue;
                }
                let next = self.data[self.pos];
                self.pos += 1;
                if next == 0x00 {
                    self.buf = (self.buf << 8) | 0xff;
                    self.bits += 8;
                } else {
                    self.marker = next;
                    self.buf <<= 8;
                    self.bits += 8;
                }
            } else {
                self.buf = (self.buf << 8) | (b as u64);
                self.bits += 8;
            }
        }
    }

    #[inline]
    fn peek_bits(&mut self, n: u32) -> u32 {
        if self.bits < n {
            self.fill();
        }
        ((self.buf >> (self.bits - n)) & ((1u64 << n) - 1)) as u32
    }

    #[inline]
    fn consume(&mut self, n: u32) {
        self.bits -= n;
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek_bits(n);
        self.consume(n);
        v
    }

    #[inline]
    fn decode_huff(&mut self, h: &JpegHuff) -> Result<u8, String> {
        if self.bits < 16 {
            self.fill();
        }
        let top8 = ((self.buf >> (self.bits - 8)) & 0xff) as usize;
        let fl = h.fast_len[top8];
        if fl != 0 {
            self.bits -= fl as u32;
            return Ok(h.fast_sym[top8]);
        }
        let mut code = 0i32;
        for len in 1..=16usize {
            let bit = ((self.buf >> (self.bits - 1)) & 1) as i32;
            self.bits -= 1;
            code = (code << 1) | bit;
            if code <= h.max_code[len] {
                let idx = (code + h.val_offset[len]) as usize;
                return Ok(h.values[idx]);
            }
        }
        Err("Invalid JPEG Huffman code".into())
    }

    #[inline]
    fn receive_extend(&mut self, n: u32) -> i32 {
        if n == 0 {
            return 0;
        }
        let v = self.read_bits(n) as i32;
        let vt = 1i32 << (n - 1);
        if v < vt {
            v + (-1i32 << n) + 1
        } else {
            v
        }
    }

    fn consume_restart_marker(&mut self) {
        self.bits = 0;
        self.buf = 0;
        if self.marker >= 0xd0 && self.marker <= 0xd7 {
            self.marker = 0;
            return;
        }
        while self.pos + 1 < self.data.len() {
            if self.data[self.pos] == 0xff {
                let m = self.data[self.pos + 1];
                if m == 0xff {
                    self.pos += 1;
                    continue;
                }
                if m >= 0xd0 && m <= 0xd7 {
                    self.pos += 2;
                    return;
                }
                break;
            }
            self.pos += 1;
        }
    }

    fn finish_scan_pos(&self) -> usize {
        if self.marker != 0 && self.pos >= 2 {
            self.pos - 2
        } else {
            self.pos
        }
    }
}

/// Fast integer 8x8 IDCT (classic stb_image / Loeffler-Ligtenberg-Moschytz fixed-point algorithm).
#[inline]
fn idct_8x8(block: &[i32; 64], out: &mut [u8; 64]) {
    #[inline]
    fn clamp_u8(v: i32) -> u8 {
        if v <= 0 { 0 } else if v >= 255 { 255 } else { v as u8 }
    }
    const F2F: fn(f64) -> i32 = |x| (x * 4096.0 + 0.5) as i32;
    let c1 = F2F(0.541_196_100);
    let c2 = F2F(-1.847_759_065);
    let c3 = F2F(0.765_366_865);
    let c4 = F2F(1.175_875_602);
    let c5 = F2F(0.298_631_336);
    let c6 = F2F(2.053_119_869);
    let c7 = F2F(3.072_711_026);
    let c8 = F2F(1.501_321_110);
    let c9 = F2F(-0.899_976_223);
    let c10 = F2F(-2.562_915_447);
    let c11 = F2F(-1.961_570_560);
    let c12 = F2F(-0.390_180_644);

    let mut tmp = [0i32; 64];

    // Columns
    for i in 0..8 {
        let d0 = block[i];
        let d1 = block[8 + i];
        let d2 = block[16 + i];
        let d3 = block[24 + i];
        let d4 = block[32 + i];
        let d5 = block[40 + i];
        let d6 = block[48 + i];
        let d7 = block[56 + i];

        if d1 == 0 && d2 == 0 && d3 == 0 && d4 == 0 && d5 == 0 && d6 == 0 && d7 == 0 {
            let dc = d0 << 2;
            tmp[i] = dc;
            tmp[8 + i] = dc;
            tmp[16 + i] = dc;
            tmp[24 + i] = dc;
            tmp[32 + i] = dc;
            tmp[40 + i] = dc;
            tmp[48 + i] = dc;
            tmp[56 + i] = dc;
            continue;
        }

        let p1 = (d2 + d6) * c1;
        let t2 = p1 + d6 * c2;
        let t3 = p1 + d2 * c3;
        let t0 = (d0 + d4) << 12;
        let t1 = (d0 - d4) << 12;
        let x0 = t0 + t3 + 512;
        let x3 = t0 - t3 + 512;
        let x1 = t1 + t2 + 512;
        let x2 = t1 - t2 + 512;

        let p1 = d7 + d1;
        let p2 = d5 + d3;
        let p3 = d7 + d3;
        let p4 = d5 + d1;
        let p5 = (p3 + p4) * c4;
        let t0 = d7 * c5;
        let t1 = d5 * c6;
        let t2 = d3 * c7;
        let t3 = d1 * c8;
        let p1 = p1 * c9;
        let p2 = p2 * c10;
        let p3 = p3 * c11 + p5;
        let p4 = p4 * c12 + p5;
        let t0 = t0 + p1 + p3;
        let t1 = t1 + p2 + p4;
        let t2 = t2 + p2 + p3;
        let t3 = t3 + p1 + p4;

        tmp[i] = (x0 + t3) >> 10;
        tmp[56 + i] = (x0 - t3) >> 10;
        tmp[8 + i] = (x1 + t2) >> 10;
        tmp[48 + i] = (x1 - t2) >> 10;
        tmp[16 + i] = (x2 + t1) >> 10;
        tmp[40 + i] = (x2 - t1) >> 10;
        tmp[24 + i] = (x3 + t0) >> 10;
        tmp[32 + i] = (x3 - t0) >> 10;
    }

    // Rows
    for i in 0..8 {
        let r = i * 8;
        let d0 = tmp[r];
        let d1 = tmp[r + 1];
        let d2 = tmp[r + 2];
        let d3 = tmp[r + 3];
        let d4 = tmp[r + 4];
        let d5 = tmp[r + 5];
        let d6 = tmp[r + 6];
        let d7 = tmp[r + 7];

        let p1 = (d2 + d6) * c1;
        let t2 = p1 + d6 * c2;
        let t3 = p1 + d2 * c3;
        let t0 = (d0 + d4) << 12;
        let t1 = (d0 - d4) << 12;
        let x0 = t0 + t3 + 65536 + (128 << 17);
        let x3 = t0 - t3 + 65536 + (128 << 17);
        let x1 = t1 + t2 + 65536 + (128 << 17);
        let x2 = t1 - t2 + 65536 + (128 << 17);

        let p1 = d7 + d1;
        let p2 = d5 + d3;
        let p3 = d7 + d3;
        let p4 = d5 + d1;
        let p5 = (p3 + p4) * c4;
        let t0 = d7 * c5;
        let t1 = d5 * c6;
        let t2 = d3 * c7;
        let t3 = d1 * c8;
        let p1 = p1 * c9;
        let p2 = p2 * c10;
        let p3 = p3 * c11 + p5;
        let p4 = p4 * c12 + p5;
        let t0 = t0 + p1 + p3;
        let t1 = t1 + p2 + p4;
        let t2 = t2 + p2 + p3;
        let t3 = t3 + p1 + p4;

        out[r] = clamp_u8((x0 + t3) >> 17);
        out[r + 7] = clamp_u8((x0 - t3) >> 17);
        out[r + 1] = clamp_u8((x1 + t2) >> 17);
        out[r + 6] = clamp_u8((x1 - t2) >> 17);
        out[r + 2] = clamp_u8((x2 + t1) >> 17);
        out[r + 5] = clamp_u8((x2 - t1) >> 17);
        out[r + 3] = clamp_u8((x3 + t0) >> 17);
        out[r + 4] = clamp_u8((x3 - t0) >> 17);
    }
}

#[derive(Clone)]
struct JpegComp {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    dc_table: usize,
    ac_table: usize,
    blocks_w: usize,
    blocks_h: usize,
    coeffs: Vec<[i16; 64]>,
    plane: Vec<u8>,
    plane_w: usize,
    plane_h: usize,
}

pub fn decode_jpeg(bytes: &[u8]) -> Result<DecodedImage, String> {
    if bytes.len() < 4 || bytes[0] != 0xff || bytes[1] != 0xd8 {
        return Err("Invalid JPEG SOI marker".into());
    }

    let mut pos = 2usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut progressive = false;
    let mut restart_interval = 0usize;
    let mut qtables: [Option<[u16; 64]>; 4] = [None, None, None, None];
    let mut dc_huff: [Option<JpegHuff>; 4] = [None, None, None, None];
    let mut ac_huff: [Option<JpegHuff>; 4] = [None, None, None, None];
    let mut comps: Vec<JpegComp> = Vec::new();
    let mut max_h = 1usize;
    let mut max_v = 1usize;
    let mut mcu_w = 0usize;
    let mut mcu_h = 0usize;
    let mut decoded_baseline = false;

    while pos + 2 <= bytes.len() {
        while pos < bytes.len() && bytes[pos] != 0xff {
            pos += 1;
        }
        while pos < bytes.len() && bytes[pos] == 0xff {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;

        if marker == 0xd9 {
            break; // EOI
        }
        if marker == 0x00 || (marker >= 0xd0 && marker <= 0xd8) || marker == 0x01 {
            continue;
        }
        if pos + 2 > bytes.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > bytes.len() {
            return Err(format!("Truncated JPEG segment 0x{marker:02x}"));
        }
        let seg = &bytes[pos + 2..pos + seg_len];
        pos += seg_len;

        match marker {
            0xdb => {
                // DQT
                let mut p = 0;
                while p < seg.len() {
                    let pq = (seg[p] >> 4) as usize;
                    let tq = (seg[p] & 0x0f) as usize;
                    p += 1;
                    if tq >= 4 {
                        return Err("Invalid JPEG DQT index".into());
                    }
                    let mut qt = [0u16; 64];
                    if pq == 0 {
                        if p + 64 > seg.len() {
                            return Err("Truncated 8-bit DQT".into());
                        }
                        for i in 0..64 {
                            qt[ZIGZAG[i]] = seg[p + i] as u16;
                        }
                        p += 64;
                    } else {
                        if p + 128 > seg.len() {
                            return Err("Truncated 16-bit DQT".into());
                        }
                        for i in 0..64 {
                            qt[ZIGZAG[i]] = u16::from_be_bytes([seg[p + i * 2], seg[p + i * 2 + 1]]);
                        }
                        p += 128;
                    }
                    qtables[tq] = Some(qt);
                }
            }
            0xc4 => {
                // DHT
                let mut p = 0;
                while p + 17 <= seg.len() {
                    let tc = (seg[p] >> 4) as usize;
                    let th = (seg[p] & 0x0f) as usize;
                    p += 1;
                    if th >= 4 {
                        return Err("Invalid JPEG DHT index".into());
                    }
                    let mut bits = [0u8; 16];
                    bits.copy_from_slice(&seg[p..p + 16]);
                    p += 16;
                    let total: usize = bits.iter().map(|&x| x as usize).sum();
                    if p + total > seg.len() {
                        return Err("Truncated DHT values".into());
                    }
                    let table = JpegHuff::build(&bits, &seg[p..p + total]);
                    p += total;
                    if tc == 0 {
                        dc_huff[th] = Some(table);
                    } else {
                        ac_huff[th] = Some(table);
                    }
                }
            }
            0xdd => {
                // DRI
                if seg.len() >= 2 {
                    restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as usize;
                }
            }
            0xc0 | 0xc1 | 0xc2 => {
                // SOF0 / SOF1 / SOF2
                progressive = marker == 0xc2;
                let precision = seg[0];
                if precision != 8 {
                    return Err(format!("Unsupported JPEG precision {precision}"));
                }
                height = u16::from_be_bytes([seg[1], seg[2]]) as usize;
                width = u16::from_be_bytes([seg[3], seg[4]]) as usize;
                let nf = seg[5] as usize;
                if nf != 1 && nf != 3 {
                    return Err(format!("Unsupported JPEG component count {nf}"));
                }
                comps.clear();
                max_h = 1;
                max_v = 1;
                for i in 0..nf {
                    let o = 6 + i * 3;
                    let id = seg[o];
                    let h = (seg[o + 1] >> 4) as usize;
                    let v = (seg[o + 1] & 0x0f) as usize;
                    let tq = seg[o + 2] as usize;
                    max_h = max_h.max(h);
                    max_v = max_v.max(v);
                    comps.push(JpegComp {
                        id,
                        h,
                        v,
                        tq,
                        dc_table: 0,
                        ac_table: 0,
                        blocks_w: 0,
                        blocks_h: 0,
                        coeffs: Vec::new(),
                        plane: Vec::new(),
                        plane_w: 0,
                        plane_h: 0,
                    });
                }
                mcu_w = (width + max_h * 8 - 1) / (max_h * 8);
                mcu_h = (height + max_v * 8 - 1) / (max_v * 8);
                for c in &mut comps {
                    c.blocks_w = mcu_w * c.h;
                    c.blocks_h = mcu_h * c.v;
                    c.plane_w = c.blocks_w * 8;
                    c.plane_h = c.blocks_h * 8;
                    if progressive {
                        c.coeffs = vec![[0i16; 64]; c.blocks_w * c.blocks_h];
                    } else {
                        c.plane = vec![0u8; c.plane_w * c.plane_h];
                    }
                }
            }
            0xda => {
                // SOS
                if comps.is_empty() {
                    return Err("JPEG SOS before SOF".into());
                }
                let ns = seg[0] as usize;
                let mut scan_comps = Vec::with_capacity(ns);
                for i in 0..ns {
                    let cs = seg[1 + i * 2];
                    let td_ta = seg[2 + i * 2];
                    let idx = comps
                        .iter()
                        .position(|c| c.id == cs)
                        .ok_or("JPEG SOS component ID not found in SOF")?;
                    comps[idx].dc_table = (td_ta >> 4) as usize;
                    comps[idx].ac_table = (td_ta & 0x0f) as usize;
                    scan_comps.push(idx);
                }
                let ss = seg[1 + ns * 2] as usize;
                let se = seg[2 + ns * 2] as usize;
                let ah = (seg[3 + ns * 2] >> 4) as u32;
                let al = (seg[3 + ns * 2] & 0x0f) as u32;

                let mut br = JpegBitReader::new(bytes, pos);
                if !progressive {
                    decode_baseline_scan(
                        &mut br,
                        &mut comps,
                        &scan_comps,
                        &qtables,
                        &dc_huff,
                        &ac_huff,
                        mcu_w,
                        mcu_h,
                        restart_interval,
                    )?;
                    decoded_baseline = true;
                } else {
                    decode_progressive_scan(
                        &mut br,
                        &mut comps,
                        &scan_comps,
                        &dc_huff,
                        &ac_huff,
                        mcu_w,
                        mcu_h,
                        restart_interval,
                        ss,
                        se,
                        ah,
                        al,
                    )?;
                }
                pos = br.finish_scan_pos();
            }
            _ => {}
        }
    }

    if width == 0 || height == 0 || comps.is_empty() {
        return Err("JPEG missing frame data".into());
    }

    if progressive {
        // Dequantize + IDCT all coefficient blocks into component planes.
        for c in &mut comps {
            let qt = qtables[c.tq].ok_or("Missing JPEG quantization table")?;
            c.plane = vec![0u8; c.plane_w * c.plane_h];
            let mut block = [0i32; 64];
            let mut pix = [0u8; 64];
            for by in 0..c.blocks_h {
                for bx in 0..c.blocks_w {
                    let coef = &c.coeffs[by * c.blocks_w + bx];
                    for k in 0..64 {
                        block[k] = (coef[k] as i32) * (qt[k] as i32);
                    }
                    idct_8x8(&block, &mut pix);
                    for py in 0..8 {
                        let dst = (by * 8 + py) * c.plane_w + bx * 8;
                        c.plane[dst..dst + 8].copy_from_slice(&pix[py * 8..py * 8 + 8]);
                    }
                }
            }
        }
    } else if !decoded_baseline {
        return Err("JPEG contained no scan data".into());
    }

    // Convert YCbCr (or grayscale) to tightly-packed RGB8.
    let mut pixels = vec![0u8; width * height * 3];
    if comps.len() == 1 {
        let c0 = &comps[0];
        for y in 0..height {
            let row = y * c0.plane_w;
            let dst = y * width * 3;
            for x in 0..width {
                let g = c0.plane[row + x];
                pixels[dst + x * 3] = g;
                pixels[dst + x * 3 + 1] = g;
                pixels[dst + x * 3 + 2] = g;
            }
        }
    } else {
        let cy = &comps[0];
        let ccb = &comps[1];
        let ccr = &comps[2];
        let same_res = cy.h == ccb.h && cy.v == ccb.v && cy.h == ccr.h && cy.v == ccr.v;
        let is_420 = cy.h == 2 && cy.v == 2 && ccb.h == 1 && ccb.v == 1 && ccr.h == 1 && ccr.v == 1;
        let is_422 = cy.h == 2 && cy.v == 1 && ccb.h == 1 && ccb.v == 1 && ccr.h == 1 && ccr.v == 1;

        #[inline]
        fn ycbcr_to_rgb(y: i32, cb: i32, cr: i32) -> (u8, u8, u8) {
            let cb = cb - 128;
            let cr = cr - 128;
            let r = y + ((91881 * cr + 32768) >> 16);
            let g = y - ((22554 * cb + 46802 * cr - 32768) >> 16);
            let b = y + ((116130 * cb + 32768) >> 16);
            (
                r.clamp(0, 255) as u8,
                g.clamp(0, 255) as u8,
                b.clamp(0, 255) as u8,
            )
        }

        if same_res {
            for y in 0..height {
                let r_y = y * cy.plane_w;
                let r_c = y * ccb.plane_w;
                let dst = y * width * 3;
                for x in 0..width {
                    let (r, g, b) = ycbcr_to_rgb(
                        cy.plane[r_y + x] as i32,
                        ccb.plane[r_c + x] as i32,
                        ccr.plane[r_c + x] as i32,
                    );
                    pixels[dst + x * 3] = r;
                    pixels[dst + x * 3 + 1] = g;
                    pixels[dst + x * 3 + 2] = b;
                }
            }
        } else if is_420 {
            for y in 0..height {
                let r_y = y * cy.plane_w;
                let r_c = (y >> 1) * ccb.plane_w;
                let dst = y * width * 3;
                for x in 0..width {
                    let cx = x >> 1;
                    let (r, g, b) = ycbcr_to_rgb(
                        cy.plane[r_y + x] as i32,
                        ccb.plane[r_c + cx] as i32,
                        ccr.plane[r_c + cx] as i32,
                    );
                    pixels[dst + x * 3] = r;
                    pixels[dst + x * 3 + 1] = g;
                    pixels[dst + x * 3 + 2] = b;
                }
            }
        } else if is_422 {
            for y in 0..height {
                let r_y = y * cy.plane_w;
                let r_c = y * ccb.plane_w;
                let dst = y * width * 3;
                for x in 0..width {
                    let cx = x >> 1;
                    let (r, g, b) = ycbcr_to_rgb(
                        cy.plane[r_y + x] as i32,
                        ccb.plane[r_c + cx] as i32,
                        ccr.plane[r_c + cx] as i32,
                    );
                    pixels[dst + x * 3] = r;
                    pixels[dst + x * 3 + 1] = g;
                    pixels[dst + x * 3 + 2] = b;
                }
            }
        } else {
            for y in 0..height {
                let dst = y * width * 3;
                let yy = (y * cy.v) / max_v;
                let cby = (y * ccb.v) / max_v;
                let cry = (y * ccr.v) / max_v;
                for x in 0..width {
                    let yx = (x * cy.h) / max_h;
                    let cbx = (x * ccb.h) / max_h;
                    let crx = (x * ccr.h) / max_h;
                    let (r, g, b) = ycbcr_to_rgb(
                        cy.plane[yy * cy.plane_w + yx] as i32,
                        ccb.plane[cby * ccb.plane_w + cbx] as i32,
                        ccr.plane[cry * ccr.plane_w + crx] as i32,
                    );
                    pixels[dst + x * 3] = r;
                    pixels[dst + x * 3 + 1] = g;
                    pixels[dst + x * 3 + 2] = b;
                }
            }
        }
    }

    Ok(DecodedImage {
        width: width as u32,
        height: height as u32,
        channels: 3,
        pixels,
    })
}

#[allow(clippy::too_many_arguments)]
fn decode_baseline_scan(
    br: &mut JpegBitReader<'_>,
    comps: &mut [JpegComp],
    scan_comps: &[usize],
    qtables: &[Option<[u16; 64]>; 4],
    dc_huff: &[Option<JpegHuff>; 4],
    ac_huff: &[Option<JpegHuff>; 4],
    mcu_w: usize,
    mcu_h: usize,
    restart_interval: usize,
) -> Result<(), String> {
    let mut dc_pred = [0i32; 4];
    let mut mcu_todo = restart_interval;
    let mut block = [0i32; 64];
    let mut pix = [0u8; 64];

    let (loops_w, loops_h, interleaved) = if scan_comps.len() == 1 {
        let c = &comps[scan_comps[0]];
        (c.blocks_w, c.blocks_h, false)
    } else {
        (mcu_w, mcu_h, true)
    };

    for my in 0..loops_h {
        for mx in 0..loops_w {
            for &ci in scan_comps {
                let c = &mut comps[ci];
                let qt = qtables[c.tq].ok_or("Missing DQT")?;
                let dc_t = dc_huff[c.dc_table].as_ref().ok_or("Missing DC DHT")?;
                let ac_t = ac_huff[c.ac_table].as_ref().ok_or("Missing AC DHT")?;
                let vh = if interleaved { c.v } else { 1 };
                let hh = if interleaved { c.h } else { 1 };
                for bv in 0..vh {
                    for bh in 0..hh {
                        block.fill(0);
                        let s = br.decode_huff(dc_t)?;
                        let diff = br.receive_extend(s as u32);
                        dc_pred[ci] += diff;
                        block[0] = dc_pred[ci] * (qt[0] as i32);

                        let mut k = 1usize;
                        while k < 64 {
                            let rs = br.decode_huff(ac_t)?;
                            let r = (rs >> 4) as usize;
                            let s = (rs & 0x0f) as u32;
                            if s == 0 {
                                if r == 15 {
                                    k += 16;
                                } else {
                                    break;
                                }
                            } else {
                                k += r;
                                if k >= 64 {
                                    break;
                                }
                                let v = br.receive_extend(s);
                                let zz = ZIGZAG[k];
                                block[zz] = v * (qt[zz] as i32);
                                k += 1;
                            }
                        }

                        idct_8x8(&block, &mut pix);
                        let bx = if interleaved { mx * c.h + bh } else { mx };
                        let by = if interleaved { my * c.v + bv } else { my };
                        if bx < c.blocks_w && by < c.blocks_h {
                            for py in 0..8 {
                                let dst = (by * 8 + py) * c.plane_w + bx * 8;
                                c.plane[dst..dst + 8].copy_from_slice(&pix[py * 8..py * 8 + 8]);
                            }
                        }
                    }
                }
            }
            if restart_interval > 0 {
                mcu_todo -= 1;
                if mcu_todo == 0 {
                    br.consume_restart_marker();
                    dc_pred = [0i32; 4];
                    mcu_todo = restart_interval;
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_progressive_scan(
    br: &mut JpegBitReader<'_>,
    comps: &mut [JpegComp],
    scan_comps: &[usize],
    dc_huff: &[Option<JpegHuff>; 4],
    ac_huff: &[Option<JpegHuff>; 4],
    mcu_w: usize,
    mcu_h: usize,
    restart_interval: usize,
    ss: usize,
    se: usize,
    ah: u32,
    al: u32,
) -> Result<(), String> {
    let mut dc_pred = [0i32; 4];
    let mut eob_run = 0usize;
    let mut mcu_todo = restart_interval;
    let interleaved = scan_comps.len() > 1;
    let (loops_w, loops_h) = if interleaved {
        (mcu_w, mcu_h)
    } else {
        let c = &comps[scan_comps[0]];
        (c.blocks_w, c.blocks_h)
    };

    for my in 0..loops_h {
        for mx in 0..loops_w {
            for &ci in scan_comps {
                let c = &mut comps[ci];
                let vh = if interleaved { c.v } else { 1 };
                let hh = if interleaved { c.h } else { 1 };
                for bv in 0..vh {
                    for bh in 0..hh {
                        let bx = if interleaved { mx * c.h + bh } else { mx };
                        let by = if interleaved { my * c.v + bv } else { my };
                        let coef = &mut c.coeffs[by * c.blocks_w + bx];

                        if ss == 0 {
                            // DC scan
                            if ah == 0 {
                                let dc_t = dc_huff[c.dc_table].as_ref().ok_or("Missing DC DHT")?;
                                let s = br.decode_huff(dc_t)?;
                                let diff = br.receive_extend(s as u32);
                                dc_pred[ci] += diff;
                                coef[0] = (dc_pred[ci] << al) as i16;
                            } else {
                                let bit = br.read_bits(1) as i16;
                                coef[0] |= bit << al;
                            }
                        } else {
                            // AC scan (non-interleaved)
                            let ac_t = ac_huff[c.ac_table].as_ref().ok_or("Missing AC DHT")?;
                            if ah == 0 {
                                if eob_run > 0 {
                                    eob_run -= 1;
                                } else {
                                    let mut k = ss;
                                    while k <= se {
                                        let rs = br.decode_huff(ac_t)?;
                                        let r = (rs >> 4) as usize;
                                        let s = (rs & 0x0f) as u32;
                                        if s == 0 {
                                            if r == 15 {
                                                k += 16;
                                            } else {
                                                eob_run = (1usize << r) + br.read_bits(r as u32) as usize - 1;
                                                break;
                                            }
                                        } else {
                                            k += r;
                                            if k > se {
                                                break;
                                            }
                                            let v = br.receive_extend(s);
                                            coef[ZIGZAG[k]] = (v << al) as i16;
                                            k += 1;
                                        }
                                    }
                                }
                            } else {
                                // AC refinement scan
                                let p1 = (1i16) << al;
                                let m1 = (-1i16) << al;
                                let mut k = ss;
                                if eob_run == 0 {
                                    while k <= se {
                                        let rs = br.decode_huff(ac_t)?;
                                        let mut r = (rs >> 4) as usize;
                                        let s = (rs & 0x0f) as u32;
                                        let mut val = 0i16;
                                        if s != 0 {
                                            val = if br.read_bits(1) != 0 { p1 } else { m1 };
                                        } else if r != 15 {
                                            eob_run = (1usize << r) + br.read_bits(r as u32) as usize;
                                            break;
                                        }
                                        while k <= se {
                                            let zz = ZIGZAG[k];
                                            if coef[zz] != 0 {
                                                if br.read_bits(1) != 0 && (coef[zz] & p1) == 0 {
                                                    if coef[zz] >= 0 {
                                                        coef[zz] += p1;
                                                    } else {
                                                        coef[zz] += m1;
                                                    }
                                                }
                                            } else if r == 0 {
                                                break;
                                            } else {
                                                r -= 1;
                                            }
                                            k += 1;
                                        }
                                        if s != 0 && k <= se {
                                            coef[ZIGZAG[k]] = val;
                                        }
                                        k += 1;
                                    }
                                }
                                if eob_run > 0 {
                                    while k <= se {
                                        let zz = ZIGZAG[k];
                                        if coef[zz] != 0 && br.read_bits(1) != 0 && (coef[zz] & p1) == 0 {
                                            if coef[zz] >= 0 {
                                                coef[zz] += p1;
                                            } else {
                                                coef[zz] += m1;
                                            }
                                        }
                                        k += 1;
                                    }
                                    eob_run -= 1;
                                }
                            }
                        }
                    }
                }
            }
            if restart_interval > 0 {
                mcu_todo -= 1;
                if mcu_todo == 0 {
                    br.consume_restart_marker();
                    dc_pred = [0i32; 4];
                    eob_run = 0;
                    mcu_todo = restart_interval;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod resize_tests {
    use super::*;

    #[test]
    fn sizes_fit_the_limit_in_whole_blocks() {
        assert_eq!(fitted_size(8192, 8192, 4096), (4096, 4096));
        assert_eq!(fitted_size(8192, 2048, 4096), (4096, 1024));
        assert_eq!(fitted_size(5000, 3000, 4096), (4096, 2456));
        assert_eq!(fitted_size(4095, 1021, 4096), (4096, 1024));
        assert_eq!(fitted_size(100_000, 2, 4096), (4096, 4));
        assert_eq!(fitted_size(4100, 4100, 1001), (1000, 1000));
    }

    #[test]
    fn shrinking_keeps_colour_and_position() {
        // Left half one colour, right half fine black and white stripes.
        let (w, h) = (300usize, 100usize);
        let mut pixels = Vec::new();
        for _ in 0..h {
            for x in 0..w {
                let stripe = if x % 2 == 0 { 255 } else { 0 };
                pixels.extend_from_slice(&if x < w / 2 { [200, 100, 50] } else { [stripe; 3] });
            }
        }
        let img = DecodedImage { width: 300, height: 100, channels: 3, pixels };
        let out = resize(img, 100, 32, true);
        assert_eq!(out.pixels.len(), 100 * 32 * 3);
        for y in [0, 15, 31] {
            let at = |x: usize| &out.pixels[(y * 100 + x) * 3..][..3];
            assert_eq!(at(10), [200, 100, 50]);
            // Half the light is a mid grey of 188, not 128. Three stripes to a pixel wobble around it.
            let grey: f32 = (60..90).map(|x| at(x)[0] as f32).sum::<f32>() / 30.0;
            assert!((grey - 186.0).abs() < 6.0, "stripes became {grey}");
        }
    }
}
