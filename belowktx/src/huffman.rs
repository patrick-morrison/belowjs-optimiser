// Exact BasisLZ canonical Huffman encoder & LSB-first BitWriter.

const MAX_INTERNAL_CODE_SIZE: usize = 32;
pub(crate) const TOTAL_CODELENGTH_CODES: usize = 21;
pub(crate) const SMALL_ZERO_RUN_CODE: u16 = 17;
pub(crate) const BIG_ZERO_RUN_CODE: u16 = 18;
pub(crate) const SMALL_REPEAT_CODE: u16 = 19;
pub(crate) const BIG_REPEAT_CODE: u16 = 20;
pub(crate) const SORTED_CODELENGTH_CODES: [usize; TOTAL_CODELENGTH_CODES] = [
    17, 18, 19, 20, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15, 16,
];

#[derive(Clone, Copy)]
struct SymFreq {
    key: u32,
    sym: u16,
}

// Moffat-Katajainen in-place minimum-redundancy code-length calculation.
// Input `a` must be sorted ascending by `key`.
fn calc_min_redundancy(a: &mut [SymFreq]) {
    let n = a.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        a[0].key = 1;
        return;
    }
    if n == 2 {
        a[0].key = 1;
        a[1].key = 1;
        return;
    }

    a[0].key += a[1].key;
    let mut root: usize = 0;
    let mut leaf: usize = 2;

    for next in 1..(n - 1) {
        if leaf >= n || a[root].key < a[leaf].key {
            a[next].key = a[root].key;
            a[root].key = next as u32;
            root += 1;
        } else {
            a[next].key = a[leaf].key;
            leaf += 1;
        }

        if leaf >= n || (root < next && a[root].key < a[leaf].key) {
            a[next].key += a[root].key;
            a[root].key = next as u32;
            root += 1;
        } else {
            a[next].key += a[leaf].key;
            leaf += 1;
        }
    }

    a[n - 2].key = 0;
    for next in (0..=(n - 3)).rev() {
        a[next].key = a[a[next].key as usize].key + 1;
    }

    let mut avbl: i32 = 1;
    let mut used: i32 = 0;
    let mut dpth: u32 = 0;
    let mut root_i: i32 = n as i32 - 2;
    let mut next_i: i32 = n as i32 - 1;

    while avbl > 0 {
        while root_i >= 0 && a[root_i as usize].key == dpth {
            used += 1;
            root_i -= 1;
        }
        while avbl > used {
            a[next_i as usize].key = dpth;
            next_i -= 1;
            avbl -= 1;
        }
        avbl = 2 * used;
        dpth += 1;
        used = 0;
    }
}

fn enforce_max_code_size(num_codes: &mut [i32; MAX_INTERNAL_CODE_SIZE + 1], total_used: usize, max_code_size: usize) {
    if total_used <= 1 {
        return;
    }
    for i in (max_code_size + 1)..=MAX_INTERNAL_CODE_SIZE {
        num_codes[max_code_size] += num_codes[i];
        num_codes[i] = 0;
    }
    let mut total: u64 = 0;
    for i in (1..=max_code_size).rev() {
        total += (num_codes[i] as u64) << (max_code_size - i);
    }
    let target = 1u64 << max_code_size;
    while total != target {
        num_codes[max_code_size] -= 1;
        for i in (1..max_code_size).rev() {
            if num_codes[i] > 0 {
                num_codes[i] -= 1;
                num_codes[i + 1] += 2;
                break;
            }
        }
        total -= 1;
    }
}

pub struct HuffmanTable {
    pub codes: Vec<u16>,
    pub code_sizes: Vec<u8>,
    /// Packed `(code_size as u32) | ((code as u32) << 8)` for 1-load Huffman emission!
    pub packed: Vec<u32>,
}

impl HuffmanTable {
    pub fn from_freqs(freqs: &[u32], max_code_size: usize) -> Self {
        let num_syms = freqs.len();
        let max_f = freqs.iter().copied().max().unwrap_or(0);
        let mut active: Vec<SymFreq> = Vec::new();
        for (i, &f) in freqs.iter().enumerate() {
            if f > 0 {
                let scaled = if max_f < 65535 {
                    f
                } else {
                    let s = ((f as u64) * 65534 + (max_f as u64) - 1) / (max_f as u64);
                    s.max(1).min(65534) as u32
                };
                active.push(SymFreq { key: scaled, sym: i as u16 });
            }
        }
        if active.is_empty() {
            active.push(SymFreq { key: 1, sym: 0 });
        }
        active.sort_unstable_by_key(|x| (x.key, x.sym));
        let total_used = active.len();
        calc_min_redundancy(&mut active);

        let mut num_codes = [0i32; MAX_INTERNAL_CODE_SIZE + 1];
        for s in &active {
            let l = (s.key as usize).min(MAX_INTERNAL_CODE_SIZE);
            num_codes[l] += 1;
        }
        enforce_max_code_size(&mut num_codes, total_used, max_code_size);

        let mut code_sizes = vec![0u8; num_syms];
        let mut j = total_used;
        for i in 1..=max_code_size {
            for _ in 0..num_codes[i] {
                j -= 1;
                code_sizes[active[j].sym as usize] = i as u8;
            }
        }

        let mut next_code = [0u32; MAX_INTERNAL_CODE_SIZE + 1];
        let mut c = 0u32;
        for i in 2..=max_code_size {
            c = (c + num_codes[i - 1] as u32) << 1;
            next_code[i] = c;
        }

        let mut codes = vec![0u16; num_syms];
        for i in 0..num_syms {
            let cs = code_sizes[i] as usize;
            if cs == 0 {
                continue;
            }
            let mut code = next_code[cs];
            next_code[cs] += 1;
            let mut rev = 0u32;
            for _ in 0..cs {
                rev = (rev << 1) | (code & 1);
                code >>= 1;
            }
            codes[i] = rev as u16;
        }

        let mut packed = vec![0u32; num_syms];
        for i in 0..num_syms {
            packed[i] = (code_sizes[i] as u32) | ((codes[i] as u32) << 8);
        }

        Self { codes, code_sizes, packed }
    }

    #[inline]
    pub fn total_used_codes(&self) -> usize {
        self.code_sizes
            .iter()
            .rposition(|&s| s != 0)
            .map(|i| i + 1)
            .unwrap_or(0)
    }
}

pub struct BitWriter {
    pub bytes: Vec<u8>,
    pos: usize,
    bit_buf: u64,
    bit_count: u32,
}

impl BitWriter {
    pub fn with_capacity(cap: usize) -> Self {
        let bytes = Vec::with_capacity(cap.max(64));
        Self { bytes, pos: 0, bit_buf: 0, bit_count: 0 }
    }

    #[cold]
    fn grow(&mut self) {
        let new_cap = (self.bytes.capacity() * 2).max(self.pos + 64);
        self.bytes.reserve(new_cap - self.bytes.len());
    }

    #[inline(always)]
    pub fn ensure(&mut self, extra: usize) {
        if self.pos + extra > self.bytes.capacity() {
            let new_cap = (self.bytes.capacity() * 2).max(self.pos + extra + 64);
            self.bytes.reserve(new_cap - self.bytes.len());
        }
    }

    #[inline(always)]
    pub fn put_bits(&mut self, bits: u32, num_bits: u32) {
        if num_bits == 0 {
            return;
        }
        self.bit_buf |= (bits as u64) << self.bit_count;
        self.bit_count += num_bits;
        if self.bit_count >= 32 {
            if self.pos + 4 > self.bytes.capacity() {
                self.grow();
            }
            let chunk = (self.bit_buf as u32).to_le();
            unsafe {
                std::ptr::write_unaligned(self.bytes.as_mut_ptr().add(self.pos) as *mut u32, chunk);
            }
            self.pos += 4;
            self.bit_buf >>= 32;
            self.bit_count -= 32;
        }
    }

    /// Hot-path Huffman emission: 1 packed load, zero `num_bits == 0` check, zero capacity branch!
    /// Caller MUST call `ensure(...)` once per row (max 8 bytes/block).
    #[inline(always)]
    pub fn put_code_unchecked(&mut self, sym: usize, tab: &HuffmanTable) {
        let p = unsafe { *tab.packed.get_unchecked(sym) };
        let cs = p & 0xFF;
        let code = p >> 8;
        self.bit_buf |= (code as u64) << self.bit_count;
        self.bit_count += cs;
        if self.bit_count >= 32 {
            let chunk = (self.bit_buf as u32).to_le();
            unsafe {
                std::ptr::write_unaligned(self.bytes.as_mut_ptr().add(self.pos) as *mut u32, chunk);
            }
            self.pos += 4;
            self.bit_buf >>= 32;
            self.bit_count -= 32;
        }
    }

    #[inline(always)]
    pub fn put_code(&mut self, sym: usize, tab: &HuffmanTable) {
        let p = unsafe { *tab.packed.get_unchecked(sym) };
        let cs = p & 0xFF;
        let code = p >> 8;
        self.put_bits(code, cs);
    }

    #[inline]
    pub fn put_vlc(&mut self, mut v: u32, chunk_bits: u32) {
        let chunk_size = 1u32 << chunk_bits;
        let chunk_mask = chunk_size - 1;
        loop {
            let next_v = v >> chunk_bits;
            self.put_bits((v & chunk_mask) | if next_v != 0 { chunk_size } else { 0 }, chunk_bits + 1);
            if next_v == 0 {
                break;
            }
            v = next_v;
        }
    }

    pub fn flush(mut self) -> Vec<u8> {
        if self.pos + 8 > self.bytes.capacity() {
            self.grow();
        }
        unsafe {
            let ptr = self.bytes.as_mut_ptr();
            while self.bit_count > 0 {
                *ptr.add(self.pos) = self.bit_buf as u8;
                self.pos += 1;
                self.bit_buf >>= 8;
                self.bit_count = self.bit_count.saturating_sub(8);
            }
            self.bytes.set_len(self.pos);
        }
        self.bytes
    }

    pub fn emit_huffman_table(&mut self, tab: &HuffmanTable) {
        let total_used = tab.total_used_codes();
        self.put_bits(total_used as u32, 14);
        if total_used == 0 {
            return;
        }

        let mut syms: Vec<u16> = Vec::with_capacity(total_used + 16);
        let mut prev_len: u32 = u32::MAX;
        let mut zero_run: u32 = 0;
        let mut nonzero_run: u32 = 0;

        let end_zero = |syms: &mut Vec<u16>, run: &mut u32| {
            let r = *run;
            if r > 0 {
                if r < 3 {
                    for _ in 0..r { syms.push(0); }
                } else if r <= 10 {
                    syms.push(SMALL_ZERO_RUN_CODE | (((r - 3) as u16) << 6));
                } else {
                    syms.push(BIG_ZERO_RUN_CODE | (((r - 11) as u16) << 6));
                }
            }
            *run = 0;
        };
        let end_nonzero = |syms: &mut Vec<u16>, run: &mut u32, len: u32| {
            let r = *run;
            if r > 0 {
                if r < 3 {
                    for _ in 0..r { syms.push(len as u16); }
                } else if r <= 6 {
                    syms.push(SMALL_REPEAT_CODE | (((r - 3) as u16) << 6));
                } else {
                    syms.push(BIG_REPEAT_CODE | (((r - 7) as u16) << 6));
                }
            }
            *run = 0;
        };

        for i in 0..=total_used {
            let code_len = if i == total_used { 0xFF } else { tab.code_sizes[i] as u32 };
            if code_len != 0 {
                end_zero(&mut syms, &mut zero_run);
                if code_len != prev_len {
                    end_nonzero(&mut syms, &mut nonzero_run, prev_len);
                    if code_len != 0xFF {
                        syms.push(code_len as u16);
                    }
                } else {
                    nonzero_run += 1;
                    if nonzero_run == 134 {
                        end_nonzero(&mut syms, &mut nonzero_run, prev_len);
                    }
                }
            } else {
                end_nonzero(&mut syms, &mut nonzero_run, prev_len);
                zero_run += 1;
                if zero_run == 138 {
                    end_zero(&mut syms, &mut zero_run);
                }
            }
            prev_len = code_len;
        }

        let mut h = [0u32; TOTAL_CODELENGTH_CODES];
        for &s in &syms {
            h[(s & 63) as usize] += 1;
        }
        let ct = HuffmanTable::from_freqs(&h, 7);

        let mut total_cl = TOTAL_CODELENGTH_CODES;
        while total_cl > 0 && ct.code_sizes[SORTED_CODELENGTH_CODES[total_cl - 1]] == 0 {
            total_cl -= 1;
        }
        self.put_bits(total_cl as u32, 5);
        for &idx in &SORTED_CODELENGTH_CODES[..total_cl] {
            self.put_bits(ct.code_sizes[idx] as u32, 3);
        }
        for &s in &syms {
            let l = (s & 63) as u16;
            let e = (s >> 6) as u32;
            self.put_code(l as usize, &ct);
            match l {
                SMALL_ZERO_RUN_CODE => self.put_bits(e, 3),
                BIG_ZERO_RUN_CODE => self.put_bits(e, 7),
                SMALL_REPEAT_CODE => self.put_bits(e, 2),
                BIG_REPEAT_CODE => self.put_bits(e, 7),
                _ => {}
            }
        }
    }
}
