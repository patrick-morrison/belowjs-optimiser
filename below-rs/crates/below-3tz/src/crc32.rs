//! Hardware-accelerated IEEE 802.3 CRC-32 (polynomial `0xEDB88320`).
//!
//! - ARM64 (`aarch64` with `crc` feature, e.g. Apple Silicon / ARMv8.1+):
//!   uses hardware `std::arch::aarch64::__crc32d` (8 bytes/instruction, 15+ GB/s).
//! - All other architectures (x86_64, `wasm32-simd128`, fallback):
//!   uses compile-time Slicing-by-8 (8 bytes/iteration, 8 KB L1-resident LUT).
//!   (Note: x86_64 SSE4.2 `_mm_crc32_*` computes CRC-32C Castagnoli, NOT IEEE 802.3!)

const fn build_tables() -> [[u32; 256]; 8] {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            if (c & 1) != 0 {
                c = 0xedb8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            k += 1;
        }
        tables[0][i] = c;
        i += 1;
    }
    let mut t = 1usize;
    while t < 8 {
        let mut j = 0usize;
        while j < 256 {
            let prev = tables[t - 1][j];
            tables[t][j] = (prev >> 8) ^ tables[0][(prev & 0xff) as usize];
            j += 1;
        }
        t += 1;
    }
    tables
}

static CRC32_TABLES: [[u32; 256]; 8] = build_tables();

/// Streaming IEEE 802.3 CRC-32 hasher.
#[derive(Clone, Copy, Debug)]
pub struct Crc32Hasher {
    state: u32,
}

impl Default for Crc32Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Crc32Hasher {
    #[inline]
    pub const fn new() -> Self {
        Self { state: 0xffff_ffff }
    }

    #[inline]
    pub fn update(&mut self, data: &[u8]) {
        self.state = crc32_update_raw(self.state, data);
    }

    #[inline]
    pub const fn finalize(self) -> u32 {
        !self.state
    }
}

/// Compute the IEEE 802.3 CRC-32 checksum of `data`.
#[inline]
pub fn crc32(data: &[u8]) -> u32 {
    !crc32_update_raw(0xffff_ffff, data)
}

#[inline]
fn crc32_update_raw(crc: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("crc") {
            // SAFETY: Runtime feature check confirmed ARMv8 CRC32 instructions exist.
            return unsafe { crc32_aarch64_hw(crc, data) };
        }
    }
    crc32_slicing_by_8(crc, data)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32_aarch64_hw(mut crc: u32, data: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32b, __crc32d, __crc32h, __crc32w};

    let mut ptr = data.as_ptr();
    let mut len = data.len();

    // Align to 8 bytes if buffer is large enough to benefit.
    while len >= 1 && (ptr as usize & 7) != 0 {
        crc = __crc32b(crc, *ptr);
        ptr = ptr.add(1);
        len -= 1;
    }

    // Unrolled 32-byte loop (4x __crc32d).
    while len >= 32 {
        let v0 = (ptr as *const u64).read_unaligned().to_le();
        let v1 = (ptr.add(8) as *const u64).read_unaligned().to_le();
        let v2 = (ptr.add(16) as *const u64).read_unaligned().to_le();
        let v3 = (ptr.add(24) as *const u64).read_unaligned().to_le();
        crc = __crc32d(crc, v0);
        crc = __crc32d(crc, v1);
        crc = __crc32d(crc, v2);
        crc = __crc32d(crc, v3);
        ptr = ptr.add(32);
        len -= 32;
    }

    while len >= 8 {
        let v = (ptr as *const u64).read_unaligned().to_le();
        crc = __crc32d(crc, v);
        ptr = ptr.add(8);
        len -= 8;
    }

    if len >= 4 {
        let v = (ptr as *const u32).read_unaligned().to_le();
        crc = __crc32w(crc, v);
        ptr = ptr.add(4);
        len -= 4;
    }

    if len >= 2 {
        let v = (ptr as *const u16).read_unaligned().to_le();
        crc = __crc32h(crc, v);
        ptr = ptr.add(2);
        len -= 2;
    }

    if len == 1 {
        crc = __crc32b(crc, *ptr);
    }

    crc
}

#[inline]
pub fn crc32_slicing_by_8(mut c: u32, data: &[u8]) -> u32 {
    let t0 = &CRC32_TABLES[0];
    let t1 = &CRC32_TABLES[1];
    let t2 = &CRC32_TABLES[2];
    let t3 = &CRC32_TABLES[3];
    let t4 = &CRC32_TABLES[4];
    let t5 = &CRC32_TABLES[5];
    let t6 = &CRC32_TABLES[6];
    let t7 = &CRC32_TABLES[7];

    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        let lo = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) ^ c;
        let hi = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        c = t7[(lo & 0xff) as usize]
            ^ t6[((lo >> 8) & 0xff) as usize]
            ^ t5[((lo >> 16) & 0xff) as usize]
            ^ t4[(lo >> 24) as usize]
            ^ t3[(hi & 0xff) as usize]
            ^ t2[((hi >> 8) & 0xff) as usize]
            ^ t1[((hi >> 16) & 0xff) as usize]
            ^ t0[(hi >> 24) as usize];
    }

    for &b in chunks.remainder() {
        c = t0[((c ^ (b as u32)) & 0xff) as usize] ^ (c >> 8);
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_crc32_known_vectors() {
        assert_eq!(crc32(b""), 0x0000_0000);
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        assert_eq!(crc32(b"The quick brown fox jumps over the lazy dog"), 0x414f_a339);
    }

    #[test]
    fn test_crc32_hw_matches_slicing() {
        let mut buf = vec![0u8; 4099];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(131)) ^ (i >> 3)) as u8;
        }
        for start in 0..16 {
            for len in [0, 1, 2, 3, 7, 8, 9, 15, 16, 31, 32, 33, 100, 1024, buf.len() - start] {
                let slice = &buf[start..start + len];
                let hw = crc32(slice);
                let sw = !crc32_slicing_by_8(0xffff_ffff, slice);
                assert_eq!(hw, sw, "mismatch at start={start} len={len}");
            }
        }
    }
}
