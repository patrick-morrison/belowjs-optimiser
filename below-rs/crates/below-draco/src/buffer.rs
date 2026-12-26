//! Byte/bit reader & writer, LEB128 varint coding, and Draco signed-symbol zigzag conversion.

use crate::DracoError;

/// Convert signed i32 to unsigned symbol using Draco's zigzag mapping:
/// `0 -> 0, -1 -> 1, 1 -> 2, -2 -> 3, 2 -> 4, ...`
#[inline(always)]
pub fn signed_to_symbol(val: i32) -> u32 {
    if val >= 0 {
        (val as u32) << 1
    } else {
        ((!val as u32) << 1) | 1
    }
}

/// Convert unsigned symbol back to signed i32 using Draco's zigzag mapping.
#[inline(always)]
pub fn symbol_to_signed(sym: u32) -> i32 {
    let mag = (sym >> 1) as i32;
    if (sym & 1) != 0 {
        -mag - 1
    } else {
        mag
    }
}

/// Returns `floor(log2(v))` for `v > 0`, and `0` for `v == 0`.
#[inline(always)]
pub fn most_significant_bit(v: u32) -> u32 {
    if v == 0 {
        0
    } else {
        31 - v.leading_zeros()
    }
}

/// Growable byte writer with LEB128 varint and LSB-first bit packing helpers.
#[derive(Debug, Default, Clone)]
pub struct EncoderBuffer {
    pub data: Vec<u8>,
    bit_buf: u64,
    bit_count: u32,
}

impl EncoderBuffer {
    pub fn new() -> Self {
        Self {
            data: Vec::new(),
            bit_buf: 0,
            bit_count: 0,
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            data: Vec::with_capacity(cap),
            bit_buf: 0,
            bit_count: 0,
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[inline(always)]
    pub fn write_u8(&mut self, v: u8) {
        self.data.push(v);
    }

    #[inline(always)]
    pub fn write_i8(&mut self, v: i8) {
        self.data.push(v as u8);
    }

    #[inline(always)]
    pub fn write_u16(&mut self, v: u16) {
        self.data.extend_from_slice(&v.to_le_bytes());
    }

    #[inline(always)]
    pub fn write_u32(&mut self, v: u32) {
        self.data.extend_from_slice(&v.to_le_bytes());
    }

    #[inline(always)]
    pub fn write_i32(&mut self, v: i32) {
        self.data.extend_from_slice(&v.to_le_bytes());
    }

    #[inline(always)]
    pub fn write_f32(&mut self, v: f32) {
        self.data.extend_from_slice(&v.to_le_bytes());
    }

    #[inline(always)]
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.data.extend_from_slice(bytes);
    }

    /// LEB128 unsigned varint encoding (matching Draco `EncodeVarintUnsigned`).
    #[inline]
    pub fn write_varint_u32(&mut self, mut val: u32) {
        while val >= 0x80 {
            self.data.push(((val as u8) & 0x7f) | 0x80);
            val >>= 7;
        }
        self.data.push(val as u8);
    }

    /// LEB128 unsigned u64 varint encoding.
    #[inline]
    pub fn write_varint_u64(&mut self, mut val: u64) {
        while val >= 0x80 {
            self.data.push(((val as u8) & 0x7f) | 0x80);
            val >>= 7;
        }
        self.data.push(val as u8);
    }

    /// Start LSB-first bit encoding directly into `self.data`.
    #[inline]
    pub fn start_bit_encoding(&mut self) {
        self.bit_buf = 0;
        self.bit_count = 0;
    }

    /// Write the lowest `nbits` (0..=32) of `val` in LSB-first order.
    #[inline(always)]
    pub fn write_bits(&mut self, val: u32, nbits: u32) {
        if nbits == 0 {
            return;
        }
        let mask = if nbits == 32 {
            u64::from(u32::MAX)
        } else {
            (1u64 << nbits) - 1
        };
        self.bit_buf |= (u64::from(val) & mask) << self.bit_count;
        self.bit_count += nbits;
        while self.bit_count >= 8 {
            self.data.push(self.bit_buf as u8);
            self.bit_buf >>= 8;
            self.bit_count -= 8;
        }
    }

    /// Flush remaining partial byte (zero-padded in upper bits) to byte boundary.
    #[inline]
    pub fn end_bit_encoding(&mut self) {
        if self.bit_count > 0 {
            self.data.push(self.bit_buf as u8);
            self.bit_buf = 0;
            self.bit_count = 0;
        }
    }

    pub fn into_vec(self) -> Vec<u8> {
        self.data
    }
}

/// Zero-copy byte & LSB-first bit reader over a `&[u8]` slice.
#[derive(Debug, Clone)]
pub struct DecoderBuffer<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_count: u32,
}

impl<'a> DecoderBuffer<'a> {
    #[inline]
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    #[inline(always)]
    pub fn pos(&self) -> usize {
        self.pos
    }

    #[inline(always)]
    pub fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    #[inline(always)]
    pub fn remaining_slice(&self) -> &'a [u8] {
        &self.data[self.pos..]
    }

    #[inline]
    pub fn advance(&mut self, n: usize) -> Result<(), DracoError> {
        if self.pos.checked_add(n).map_or(true, |end| end > self.data.len()) {
            return Err(DracoError::UnexpectedEof);
        }
        self.pos += n;
        Ok(())
    }

    #[inline(always)]
    pub fn read_u8(&mut self) -> Result<u8, DracoError> {
        if self.pos >= self.data.len() {
            return Err(DracoError::UnexpectedEof);
        }
        let v = self.data[self.pos];
        self.pos += 1;
        Ok(v)
    }

    #[inline(always)]
    pub fn read_i8(&mut self) -> Result<i8, DracoError> {
        Ok(self.read_u8()? as i8)
    }

    #[inline(always)]
    pub fn read_u16(&mut self) -> Result<u16, DracoError> {
        let bytes = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    #[inline(always)]
    pub fn read_u32(&mut self) -> Result<u32, DracoError> {
        let bytes = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    #[inline(always)]
    pub fn read_i32(&mut self) -> Result<i32, DracoError> {
        Ok(self.read_u32()? as i32)
    }

    #[inline(always)]
    pub fn read_f32(&mut self) -> Result<f32, DracoError> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    #[inline(always)]
    pub fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], DracoError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or(DracoError::UnexpectedEof)?;
        if end > self.data.len() {
            return Err(DracoError::UnexpectedEof);
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    /// LEB128 unsigned varint decoding (`u32`).
    #[inline]
    pub fn read_varint_u32(&mut self) -> Result<u32, DracoError> {
        let mut out = 0u32;
        let mut shift = 0u32;
        loop {
            let b = self.read_u8()?;
            if shift >= 35 {
                return Err(DracoError::InvalidBitstream("varint u32 overflow"));
            }
            out |= u32::from(b & 0x7f) << shift;
            if (b & 0x80) == 0 {
                return Ok(out);
            }
            shift += 7;
        }
    }

    /// LEB128 unsigned varint decoding (`u64`).
    #[inline]
    pub fn read_varint_u64(&mut self) -> Result<u64, DracoError> {
        let mut out = 0u64;
        let mut shift = 0u32;
        loop {
            let b = self.read_u8()?;
            if shift >= 70 {
                return Err(DracoError::InvalidBitstream("varint u64 overflow"));
            }
            out |= u64::from(b & 0x7f) << shift;
            if (b & 0x80) == 0 {
                return Ok(out);
            }
            shift += 7;
        }
    }

    /// Start LSB-first bit decoding. If `decode_size` is true, reads a varint size (in bytes)
    /// and returns it (used by Draco `StartBitDecoding(true)`).
    #[inline]
    pub fn start_bit_decoding(&mut self, decode_size: bool) -> Result<u64, DracoError> {
        self.bit_buf = 0;
        self.bit_count = 0;
        if decode_size {
            self.read_varint_u64()
        } else {
            Ok(0)
        }
    }

    /// Read `nbits` (0..=32) LSB-first bits into a `u32`.
    #[inline(always)]
    pub fn read_bits(&mut self, nbits: u32) -> Result<u32, DracoError> {
        if nbits == 0 {
            return Ok(0);
        }
        if nbits > 32 {
            return Err(DracoError::InvalidBitstream("read_bits > 32"));
        }
        while self.bit_count < nbits {
            if self.pos >= self.data.len() {
                return Err(DracoError::UnexpectedEof);
            }
            self.bit_buf |= u64::from(self.data[self.pos]) << self.bit_count;
            self.pos += 1;
            self.bit_count += 8;
        }
        let mask = if nbits == 32 {
            u64::from(u32::MAX)
        } else {
            (1u64 << nbits) - 1
        };
        let val = (self.bit_buf & mask) as u32;
        self.bit_buf >>= nbits;
        self.bit_count -= nbits;
        Ok(val)
    }

    /// End bit decoding, discarding any remaining padding bits in the current byte.
    #[inline]
    pub fn end_bit_decoding(&mut self) {
        // Put back any whole unread bytes (we only read byte-by-byte on demand,
        // so bit_count is always in 0..8, meaning all whole bytes are still at self.pos!).
        let extra_bytes = (self.bit_count / 8) as usize;
        self.pos -= extra_bytes;
        self.bit_buf = 0;
        self.bit_count = 0;
    }
}
