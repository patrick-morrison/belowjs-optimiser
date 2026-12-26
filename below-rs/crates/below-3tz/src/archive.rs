//! OGC 3D Tiles 1.1 Archive (`.3tz`) STORE ZIP writer and seek-based reader.
//!
//! Spec guarantees:
//! - STORE compression (method 0) for every entry
//! - UTF-8 filename flag (`0x0800`), no data descriptors (bit 3 = 0)
//! - Exact IEEE 802.3 CRC-32 and sizes in Local File Header and Central Directory
//! - `tileset.json` placed first at archive root
//! - `@3dtilesIndex1@` placed last, uncompressed, sorted 24-byte records
//!   (`[16B raw MD5][8B LE u64 local header offset]`)
//! - Automatic ZIP64 upgrade when entry/offset/CD >= `0xFFFF_FFFF` or entries >= `0xFFFF`
//! - Parallel hardware-accelerated CRC-32 calculation natively via `std::thread::scope`
//! - Lock-free concurrent `pread` (`FileExt::read_exact_at`) on Unix for parallel `untile`

use std::collections::{HashMap, HashSet};
use std::io::{self, Read, Seek, SeekFrom, Write};
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

use crate::crc32::crc32;
use crate::md5::{compare_md5_index_keys, md5};

pub const TILESET_FILENAME: &str = "tileset.json";
pub const INDEX_FILENAME: &str = "@3dtilesIndex1@";

const SIG_LFH: u32 = 0x0403_4b50;
const SIG_CDH: u32 = 0x0201_4b50;
const SIG_EOCD: u32 = 0x0605_4b50;
const SIG_ZIP64_EOCD: u32 = 0x0606_4b50;
const SIG_ZIP64_LOC: u32 = 0x0706_4b50;

const FLAG_UTF8: u16 = 0x0800;
const DOS_TIME: u16 = 0;
const DOS_DATE: u16 = 0x5421; // Deterministic 2022-01-01

/// Normalize an archive-relative path (POSIX forward slashes, resolve `.` and `..`, strip leading `/`).
pub fn normalize_3tz_path(input: &str) -> String {
    let mut out: Vec<&str> = Vec::new();
    for seg in input.split(|c| c == '/' || c == '\\') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            out.pop();
            continue;
        }
        out.push(seg);
    }
    out.join("/")
}

/// A single archive entry to be written into a `.3tz` container.
pub struct ArchiveEntry<'a> {
    pub path: String,
    pub data: &'a [u8],
}

impl<'a> ArchiveEntry<'a> {
    pub fn new(path: impl Into<String>, data: &'a [u8]) -> Self {
        Self {
            path: path.into(),
            data,
        }
    }
}

/// Options controlling `.3tz` archive emission.
#[derive(Clone, Copy, Debug)]
pub struct ArchiveWriteOptions {
    pub require_tileset_json: bool,
    pub force_zip64: bool,
    pub threads: usize,
}

impl Default for ArchiveWriteOptions {
    fn default() -> Self {
        Self {
            require_tileset_json: true,
            force_zip64: false,
            threads: 0, // 0 = auto
        }
    }
}

/// Summary metadata returned after writing a `.3tz` archive.
#[derive(Clone, Debug)]
pub struct ArchiveWriteStats {
    pub total_bytes: u64,
    pub entry_count: usize,
    pub index_bytes: usize,
    pub is_zip64: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct IndexRecord {
    pub hash: [u8; 16],
    pub offset: u64,
}

/// Build the sorted 24-byte-per-entry `@3dtilesIndex1@` payload.
pub fn build_3tz_index_buffer(mut records: Vec<IndexRecord>) -> Vec<u8> {
    records.sort_unstable_by(|a, b| compare_md5_index_keys(&a.hash, &b.hash));
    let mut out = Vec::with_capacity(records.len() * 24);
    for rec in records {
        out.extend_from_slice(&rec.hash);
        out.extend_from_slice(&rec.offset.to_le_bytes());
    }
    out
}

fn make_zip64_extra(
    uncompressed_size: Option<u64>,
    compressed_size: Option<u64>,
    local_header_offset: Option<u64>,
) -> Vec<u8> {
    let mut payload_len = 0usize;
    if uncompressed_size.is_some() {
        payload_len += 8;
    }
    if compressed_size.is_some() {
        payload_len += 8;
    }
    if local_header_offset.is_some() {
        payload_len += 8;
    }
    if payload_len == 0 {
        return Vec::new();
    }
    let mut extra = Vec::with_capacity(4 + payload_len);
    extra.extend_from_slice(&0x0001u16.to_le_bytes());
    extra.extend_from_slice(&(payload_len as u16).to_le_bytes());
    if let Some(v) = uncompressed_size {
        extra.extend_from_slice(&v.to_le_bytes());
    }
    if let Some(v) = compressed_size {
        extra.extend_from_slice(&v.to_le_bytes());
    }
    if let Some(v) = local_header_offset {
        extra.extend_from_slice(&v.to_le_bytes());
    }
    extra
}

fn build_local_file_header(name_bytes: &[u8], size: u64, crc: u32, need_zip64: bool) -> Vec<u8> {
    let extra = if need_zip64 {
        make_zip64_extra(Some(size), Some(size), None)
    } else {
        Vec::new()
    };
    let mut h = Vec::with_capacity(30 + name_bytes.len() + extra.len());
    h.extend_from_slice(&SIG_LFH.to_le_bytes());
    h.extend_from_slice(&(if need_zip64 { 45u16 } else { 20u16 }).to_le_bytes());
    h.extend_from_slice(&FLAG_UTF8.to_le_bytes());
    h.extend_from_slice(&0u16.to_le_bytes()); // STORE
    h.extend_from_slice(&DOS_TIME.to_le_bytes());
    h.extend_from_slice(&DOS_DATE.to_le_bytes());
    h.extend_from_slice(&crc.to_le_bytes());
    let size32 = if need_zip64 { u32::MAX } else { size as u32 };
    h.extend_from_slice(&size32.to_le_bytes());
    h.extend_from_slice(&size32.to_le_bytes());
    h.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
    h.extend_from_slice(&(extra.len() as u16).to_le_bytes());
    h.extend_from_slice(name_bytes);
    h.extend_from_slice(&extra);
    h
}

struct CdRecord {
    name_bytes: Vec<u8>,
    size: u64,
    crc: u32,
    offset: u64,
}

fn build_central_directory_header(rec: &CdRecord, force_zip64: bool) -> Vec<u8> {
    let need_size64 = force_zip64 || rec.size > u32::MAX as u64;
    let need_off64 = force_zip64 || rec.offset > u32::MAX as u64;
    let need_zip64 = need_size64 || need_off64;
    let extra = if need_zip64 {
        make_zip64_extra(
            if need_size64 { Some(rec.size) } else { None },
            if need_size64 { Some(rec.size) } else { None },
            if need_off64 { Some(rec.offset) } else { None },
        )
    } else {
        Vec::new()
    };
    let mut h = Vec::with_capacity(46 + rec.name_bytes.len() + extra.len());
    h.extend_from_slice(&SIG_CDH.to_le_bytes());
    let ver = if need_zip64 { 45u16 } else { 20u16 };
    h.extend_from_slice(&ver.to_le_bytes()); // version made by
    h.extend_from_slice(&ver.to_le_bytes()); // version needed
    h.extend_from_slice(&FLAG_UTF8.to_le_bytes());
    h.extend_from_slice(&0u16.to_le_bytes()); // STORE
    h.extend_from_slice(&DOS_TIME.to_le_bytes());
    h.extend_from_slice(&DOS_DATE.to_le_bytes());
    h.extend_from_slice(&rec.crc.to_le_bytes());
    let size32 = if need_size64 { u32::MAX } else { rec.size as u32 };
    h.extend_from_slice(&size32.to_le_bytes());
    h.extend_from_slice(&size32.to_le_bytes());
    h.extend_from_slice(&(rec.name_bytes.len() as u16).to_le_bytes());
    h.extend_from_slice(&(extra.len() as u16).to_le_bytes());
    h.extend_from_slice(&0u16.to_le_bytes()); // comment len
    h.extend_from_slice(&0u16.to_le_bytes()); // disk start
    h.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
    h.extend_from_slice(&0u32.to_le_bytes()); // external attrs
    let off32 = if need_off64 { u32::MAX } else { rec.offset as u32 };
    h.extend_from_slice(&off32.to_le_bytes());
    h.extend_from_slice(&rec.name_bytes);
    h.extend_from_slice(&extra);
    h
}

#[cfg(not(target_arch = "wasm32"))]
fn compute_crcs_parallel(items: &[(&str, &[u8])], threads: usize) -> Vec<u32> {
    let total_bytes: usize = items.iter().map(|(_, d)| d.len()).sum();
    let n_threads = if threads > 0 {
        threads
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    }
    .min(items.len().max(1));

    if n_threads <= 1 || total_bytes < 512 * 1024 || items.len() < 2 {
        return items.iter().map(|(_, d)| crc32(d)).collect();
    }

    use std::sync::atomic::{AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    let mut crcs = vec![0u32; items.len()];

    // Partition work dynamically across threads (some entries like 8K KTX2 are much larger than GLBs).
    let results: Vec<Vec<(usize, u32)>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            let next_ref = &next;
            handles.push(s.spawn(move || {
                let mut local = Vec::new();
                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= items.len() {
                        break;
                    }
                    local.push((idx, crc32(items[idx].1)));
                }
                local
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for batch in results {
        for (idx, c) in batch {
            crcs[idx] = c;
        }
    }
    crcs
}

#[cfg(target_arch = "wasm32")]
fn compute_crcs_parallel(items: &[(&str, &[u8])], _threads: usize) -> Vec<u32> {
    items.iter().map(|(_, d)| crc32(d)).collect()
}

/// Stream a complete OGC `.3tz` STORE ZIP archive directly to any `Write` sink.
pub fn write_3tz_to_writer<W: Write>(
    entries: &[ArchiveEntry<'_>],
    writer: &mut W,
    opts: ArchiveWriteOptions,
) -> io::Result<ArchiveWriteStats> {
    let mut seen: HashSet<String> = HashSet::with_capacity(entries.len());
    let mut tileset_entry: Option<(String, &[u8])> = None;
    let mut rest: Vec<(String, &[u8])> = Vec::with_capacity(entries.len());

    for entry in entries {
        let norm = normalize_3tz_path(&entry.path);
        if norm.is_empty() || norm == INDEX_FILENAME {
            continue;
        }
        if !seen.insert(norm.clone()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Duplicate archive entry path: {norm}"),
            ));
        }
        if norm == TILESET_FILENAME {
            tileset_entry = Some((norm, entry.data));
        } else {
            rest.push((norm, entry.data));
        }
    }

    if opts.require_tileset_json && tileset_entry.is_none() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("3TZ archive must contain {TILESET_FILENAME} at root"),
        ));
    }

    let mut ordered_owned: Vec<(String, &[u8])> = Vec::with_capacity(rest.len() + 1);
    if let Some(ts) = tileset_entry {
        ordered_owned.push(ts);
    }
    ordered_owned.extend(rest);

    let ordered_refs: Vec<(&str, &[u8])> = ordered_owned
        .iter()
        .map(|(p, d)| (p.as_str(), *d))
        .collect();
    let crcs = compute_crcs_parallel(&ordered_refs, opts.threads);

    let mut cd_records: Vec<CdRecord> = Vec::with_capacity(ordered_owned.len() + 1);
    let mut index_records: Vec<IndexRecord> = Vec::with_capacity(ordered_owned.len());
    let mut offset: u64 = 0;

    for (i, (path, data)) in ordered_owned.into_iter().enumerate() {
        let name_bytes = path.into_bytes();
        let size = data.len() as u64;
        let crc = crcs[i];
        let need_zip64 = opts.force_zip64 || size > u32::MAX as u64;
        let lfh = build_local_file_header(&name_bytes, size, crc, need_zip64);
        writer.write_all(&lfh)?;
        writer.write_all(data)?;

        let hash = md5(&name_bytes);
        index_records.push(IndexRecord { hash, offset });
        cd_records.push(CdRecord {
            name_bytes,
            size,
            crc,
            offset,
        });
        offset += lfh.len() as u64 + size;
    }

    // Append `@3dtilesIndex1@` as the final entry.
    let index_bytes = build_3tz_index_buffer(index_records);
    let index_name_bytes = INDEX_FILENAME.as_bytes().to_vec();
    let index_size = index_bytes.len() as u64;
    let index_crc = crc32(&index_bytes);
    let index_need_z64 = opts.force_zip64 || index_size > u32::MAX as u64;
    let index_lfh = build_local_file_header(&index_name_bytes, index_size, index_crc, index_need_z64);
    writer.write_all(&index_lfh)?;
    writer.write_all(&index_bytes)?;

    cd_records.push(CdRecord {
        name_bytes: index_name_bytes,
        size: index_size,
        crc: index_crc,
        offset,
    });
    offset += index_lfh.len() as u64 + index_size;

    // Write Central Directory.
    let cd_offset = offset;
    let mut cd_size: u64 = 0;
    for rec in &cd_records {
        let cdh = build_central_directory_header(rec, opts.force_zip64);
        writer.write_all(&cdh)?;
        cd_size += cdh.len() as u64;
    }
    let cd_end_offset = cd_offset + cd_size;

    let total_count = cd_records.len() as u64;
    let need_zip64_eocd = opts.force_zip64
        || total_count > u16::MAX as u64
        || cd_size > u32::MAX as u64
        || cd_offset > u32::MAX as u64
        || cd_records
            .iter()
            .any(|r| r.offset > u32::MAX as u64 || r.size > u32::MAX as u64);

    let mut trailer_bytes: u64 = 0;
    if need_zip64_eocd {
        let mut z64 = [0u8; 56];
        z64[0..4].copy_from_slice(&SIG_ZIP64_EOCD.to_le_bytes());
        z64[4..12].copy_from_slice(&44u64.to_le_bytes());
        z64[12..14].copy_from_slice(&45u16.to_le_bytes());
        z64[14..16].copy_from_slice(&45u16.to_le_bytes());
        z64[16..20].copy_from_slice(&0u32.to_le_bytes());
        z64[20..24].copy_from_slice(&0u32.to_le_bytes());
        z64[24..32].copy_from_slice(&total_count.to_le_bytes());
        z64[32..40].copy_from_slice(&total_count.to_le_bytes());
        z64[40..48].copy_from_slice(&cd_size.to_le_bytes());
        z64[48..56].copy_from_slice(&cd_offset.to_le_bytes());
        writer.write_all(&z64)?;

        let mut loc = [0u8; 20];
        loc[0..4].copy_from_slice(&SIG_ZIP64_LOC.to_le_bytes());
        loc[4..8].copy_from_slice(&0u32.to_le_bytes());
        loc[8..16].copy_from_slice(&cd_end_offset.to_le_bytes());
        loc[16..20].copy_from_slice(&1u32.to_le_bytes());
        writer.write_all(&loc)?;
        trailer_bytes += 76;
    }

    let mut eocd = [0u8; 22];
    eocd[0..4].copy_from_slice(&SIG_EOCD.to_le_bytes());
    let cnt16 = if total_count > u16::MAX as u64 {
        u16::MAX
    } else {
        total_count as u16
    };
    let cds32 = if cd_size > u32::MAX as u64 {
        u32::MAX
    } else {
        cd_size as u32
    };
    let cdo32 = if cd_offset > u32::MAX as u64 {
        u32::MAX
    } else {
        cd_offset as u32
    };
    eocd[8..10].copy_from_slice(&cnt16.to_le_bytes());
    eocd[10..12].copy_from_slice(&cnt16.to_le_bytes());
    eocd[12..16].copy_from_slice(&cds32.to_le_bytes());
    eocd[16..20].copy_from_slice(&cdo32.to_le_bytes());
    writer.write_all(&eocd)?;
    trailer_bytes += 22;

    Ok(ArchiveWriteStats {
        total_bytes: cd_end_offset + trailer_bytes,
        entry_count: cd_records.len(),
        index_bytes: index_bytes.len(),
        is_zip64: need_zip64_eocd,
    })
}

/// Build a `.3tz` archive completely in memory (ideal for WASM and tests).
pub fn build_3tz_bytes(
    entries: &[ArchiveEntry<'_>],
    opts: ArchiveWriteOptions,
) -> io::Result<(Vec<u8>, ArchiveWriteStats)> {
    let approx: usize = entries
        .iter()
        .map(|e| e.data.len() + e.path.len() * 2 + 128)
        .sum::<usize>()
        + 4096;
    let mut out = Vec::with_capacity(approx);
    let stats = write_3tz_to_writer(entries, &mut out, opts)?;
    Ok((out, stats))
}

// ---------------------------------------------------------------------------
// Fast seek-based `.3tz` reader (supports standard ZIP, ZIP64, and @3dtilesIndex1@)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ArchiveEntryMeta {
    pub path: String,
    pub local_offset: u64,
    pub size: u64,
    pub crc32: u32,
    pub method: u16,
    pub flags: u16,
}

fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

/// Parsed Central Directory table for a `.3tz` archive.
#[derive(Clone, Debug)]
pub struct ArchiveDirectory {
    pub entries: HashMap<String, ArchiveEntryMeta>,
    pub order: Vec<String>,
    pub is_zip64: bool,
}

impl ArchiveDirectory {
    /// Parse the Central Directory from any random-access `read_at(offset, len)` closure.
    pub fn parse_with<F>(file_size: u64, mut read_at: F) -> io::Result<Self>
    where
        F: FnMut(u64, usize) -> io::Result<Vec<u8>>,
    {
        if file_size < 22 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid .3tz archive: file too small",
            ));
        }

        let tail_size = file_size.min(65557) as usize;
        let tail_offset = file_size - tail_size as u64;
        let tail = read_at(tail_offset, tail_size)?;

        let mut eocd_pos: Option<usize> = None;
        let mut i = tail.len() - 22;
        loop {
            if read_u32_le(&tail, i) == SIG_EOCD {
                let comment_len = read_u16_le(&tail, i + 20) as usize;
                if i + 22 + comment_len == tail.len() {
                    eocd_pos = Some(i);
                    break;
                }
            }
            if i == 0 {
                break;
            }
            i -= 1;
        }
        let eocd_pos = eocd_pos.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid .3tz archive: missing ZIP EOCD record",
            )
        })?;

        let mut cd_count = read_u16_le(&tail, eocd_pos + 10) as u64;
        let mut cd_size = read_u32_le(&tail, eocd_pos + 12) as u64;
        let mut cd_offset = read_u32_le(&tail, eocd_pos + 16) as u64;
        let mut is_zip64 = false;

        if eocd_pos >= 20 && read_u32_le(&tail, eocd_pos - 20) == SIG_ZIP64_LOC {
            let z64_off = read_u64_le(&tail, eocd_pos - 12);
            let z64 = read_at(z64_off, 56)?;
            if read_u32_le(&z64, 0) != SIG_ZIP64_EOCD {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Invalid ZIP64 .3tz archive: bad ZIP64 EOCD signature",
                ));
            }
            is_zip64 = true;
            cd_count = read_u64_le(&z64, 32);
            cd_size = read_u64_le(&z64, 40);
            cd_offset = read_u64_le(&z64, 48);
        }

        let cd = read_at(cd_offset, cd_size as usize)?;
        let mut entries = HashMap::with_capacity(cd_count as usize);
        let mut order = Vec::with_capacity(cd_count as usize);

        let mut p = 0usize;
        for _ in 0..cd_count {
            if p + 46 > cd.len() || read_u32_le(&cd, p) != SIG_CDH {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Invalid .3tz central directory header at {p}"),
                ));
            }
            let flags = read_u16_le(&cd, p + 8);
            let method = read_u16_le(&cd, p + 10);
            let crc = read_u32_le(&cd, p + 16);
            let _comp_size = read_u32_le(&cd, p + 20) as u64;
            let mut uncomp_size = read_u32_le(&cd, p + 24) as u64;
            let name_len = read_u16_le(&cd, p + 28) as usize;
            let extra_len = read_u16_le(&cd, p + 30) as usize;
            let comment_len = read_u16_le(&cd, p + 32) as usize;
            let mut local_offset = read_u32_le(&cd, p + 42) as u64;

            let name_start = p + 46;
            let extra_start = name_start + name_len;
            let extra_end = extra_start + extra_len;
            if extra_end + comment_len > cd.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Truncated .3tz central directory entry",
                ));
            }

            let raw_name = std::str::from_utf8(&cd[name_start..extra_start]).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "Non-UTF-8 .3tz entry name")
            })?;
            let path = normalize_3tz_path(raw_name);

            // Parse ZIP64 extra field if present.
            let mut ex = extra_start;
            while ex + 4 <= extra_end {
                let tag = read_u16_le(&cd, ex);
                let len = read_u16_le(&cd, ex + 2) as usize;
                ex += 4;
                if tag == 0x0001 && ex + len <= extra_end {
                    let mut q = ex;
                    let q_end = ex + len;
                    if uncomp_size == u32::MAX as u64 && q + 8 <= q_end {
                        uncomp_size = read_u64_le(&cd, q);
                        q += 8;
                    }
                    if _comp_size == u32::MAX as u64 && q + 8 <= q_end {
                        q += 8;
                    }
                    if local_offset == u32::MAX as u64 && q + 8 <= q_end {
                        local_offset = read_u64_le(&cd, q);
                    }
                    break;
                }
                ex += len;
            }

            if method != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Unsupported .3tz compression method {method} for \"{path}\" (3TZ requires STORE method 0)"),
                ));
            }

            order.push(path.clone());
            entries.insert(
                path.clone(),
                ArchiveEntryMeta {
                    path,
                    local_offset,
                    size: uncomp_size,
                    crc32: crc,
                    method,
                    flags,
                },
            );
            p = extra_end + comment_len;
        }

        Ok(Self {
            entries,
            order,
            is_zip64,
        })
    }

    pub fn has_index(&self) -> bool {
        self.entries.contains_key(INDEX_FILENAME)
    }

    pub fn index_is_last(&self) -> bool {
        self.order
            .last()
            .map(|s| s == INDEX_FILENAME)
            .unwrap_or(false)
    }
}

/// In-memory `.3tz` reader (zero copies for payload slices, works in WASM and native).
pub struct MemoryArchiveReader<'a> {
    bytes: &'a [u8],
    pub dir: ArchiveDirectory,
}

impl<'a> MemoryArchiveReader<'a> {
    pub fn open(bytes: &'a [u8]) -> io::Result<Self> {
        let dir = ArchiveDirectory::parse_with(bytes.len() as u64, |off, len| {
            let start = off as usize;
            let end = start.checked_add(len).ok_or_else(|| {
                io::Error::new(io::ErrorKind::UnexpectedEof, "Offset overflow")
            })?;
            if end > bytes.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "Unexpected EOF reading .3tz",
                ));
            }
            Ok(bytes[start..end].to_vec())
        })?;
        Ok(Self { bytes, dir })
    }

    pub fn has(&self, path: &str) -> bool {
        self.dir.entries.contains_key(&normalize_3tz_path(path))
    }

    pub fn read_slice(&self, path: &str) -> io::Result<&'a [u8]> {
        let key = normalize_3tz_path(path);
        let meta = self.dir.entries.get(&key).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("Entry not found in .3tz: {key}"))
        })?;
        self.read_slice_at_offset(meta.local_offset, meta.size as usize)
    }

    fn read_slice_at_offset(&self, local_offset: u64, size: usize) -> io::Result<&'a [u8]> {
        let off = local_offset as usize;
        if off + 30 > self.bytes.len() || read_u32_le(self.bytes, off) != SIG_LFH {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid local file header at offset {local_offset}"),
            ));
        }
        let name_len = read_u16_le(self.bytes, off + 26) as usize;
        let extra_len = read_u16_le(self.bytes, off + 28) as usize;
        let data_off = off + 30 + name_len + extra_len;
        let data_end = data_off + size;
        if data_end > self.bytes.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "Truncated local file payload",
            ));
        }
        Ok(&self.bytes[data_off..data_end])
    }

    /// Look up an entry using binary search over `@3dtilesIndex1@`.
    pub fn lookup_by_index(&self, path: &str) -> io::Result<Option<&'a [u8]>> {
        let raw_index = self.read_slice(INDEX_FILENAME)?;
        if raw_index.len() % 24 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid @3dtilesIndex1@ length",
            ));
        }
        let target = md5(normalize_3tz_path(path).as_bytes());
        let count = raw_index.len() / 24;
        let mut lo = 0usize;
        let mut hi = count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let base = mid * 24;
            let h: &[u8; 16] = raw_index[base..base + 16].try_into().unwrap();
            match compare_md5_index_keys(h, &target) {
                std::cmp::Ordering::Equal => {
                    let local_off = read_u64_le(raw_index, base + 16);
                    let off = local_off as usize;
                    if off + 30 > self.bytes.len() || read_u32_le(self.bytes, off) != SIG_LFH {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "Invalid local file header referenced by @3dtilesIndex1@",
                        ));
                    }
                    let mut comp_size = read_u32_le(self.bytes, off + 18) as u64;
                    let name_len = read_u16_le(self.bytes, off + 26) as usize;
                    let extra_len = read_u16_le(self.bytes, off + 28) as usize;
                    if comp_size == u32::MAX as u64 && extra_len > 0 {
                        let mut ex = off + 30 + name_len;
                        let ex_end = ex + extra_len;
                        while ex + 4 <= ex_end {
                            let tag = read_u16_le(self.bytes, ex);
                            let len = read_u16_le(self.bytes, ex + 2) as usize;
                            ex += 4;
                            if tag == 0x0001 && len >= 16 && ex + len <= ex_end {
                                comp_size = read_u64_le(self.bytes, ex + 8);
                                break;
                            }
                            ex += len;
                        }
                    }
                    return Ok(Some(self.read_slice_at_offset(local_off, comp_size as usize)?));
                }
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        Ok(None)
    }
}

/// Seek-based `.3tz` file reader supporting lock-free concurrent reads across threads on Unix.
#[cfg(not(target_arch = "wasm32"))]
pub struct FileArchiveReader {
    file: std::fs::File,
    #[cfg(not(unix))]
    lock: std::sync::Mutex<()>,
    pub dir: ArchiveDirectory,
}

#[cfg(not(target_arch = "wasm32"))]
impl FileArchiveReader {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = std::fs::File::open(path)?;
        let file_size = file.metadata()?.len();
        let dir = ArchiveDirectory::parse_with(file_size, |off, len| {
            read_exact_at_file(&file, off, len)
        })?;
        Ok(Self {
            file,
            #[cfg(not(unix))]
            lock: std::sync::Mutex::new(()),
            dir,
        })
    }

    pub fn has(&self, rel_path: &str) -> bool {
        self.dir.entries.contains_key(&normalize_3tz_path(rel_path))
    }

    /// Thread-safe seek-based read of a single entry from the `.3tz` archive.
    /// Uses `pread` (`FileExt::read_exact_at`) on Unix — zero lock contention across worker threads!
    pub fn read_entry(&self, rel_path: &str) -> io::Result<Vec<u8>> {
        let key = normalize_3tz_path(rel_path);
        let meta = self.dir.entries.get(&key).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("Entry not found in .3tz: {key}"))
        })?;
        self.read_entry_meta(meta)
    }

    pub fn read_entry_meta(&self, meta: &ArchiveEntryMeta) -> io::Result<Vec<u8>> {
        #[cfg(not(unix))]
        let _guard = self.lock.lock().unwrap();

        let lfh = read_exact_at_file(&self.file, meta.local_offset, 30)?;
        if read_u32_le(&lfh, 0) != SIG_LFH {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid local file header for \"{}\"", meta.path),
            ));
        }
        let name_len = read_u16_le(&lfh, 26) as u64;
        let extra_len = read_u16_le(&lfh, 28) as u64;
        let data_off = meta.local_offset + 30 + name_len + extra_len;
        read_exact_at_file(&self.file, data_off, meta.size as usize)
    }
}

#[cfg(unix)]
fn read_exact_at_file(file: &std::fs::File, offset: u64, len: usize) -> io::Result<Vec<u8>> {
    use std::os::unix::fs::FileExt;
    let mut buf = vec![0u8; len];
    file.read_exact_at(&mut buf, offset)?;
    Ok(buf)
}

#[cfg(all(not(target_arch = "wasm32"), not(unix)))]
fn read_exact_at_file(file: &std::fs::File, offset: u64, len: usize) -> io::Result<Vec<u8>> {
    let mut f = file;
    f.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf)?;
    Ok(buf)
}

/// Generic random-access reader over a `Read + Seek` stream (for custom I/O).
pub struct SeekArchiveReader<R: Read + Seek> {
    inner: R,
    pub dir: ArchiveDirectory,
}

impl<R: Read + Seek> SeekArchiveReader<R> {
    pub fn open(mut inner: R) -> io::Result<Self> {
        let file_size = inner.seek(SeekFrom::End(0))?;
        let dir = ArchiveDirectory::parse_with(file_size, |off, len| {
            inner.seek(SeekFrom::Start(off))?;
            let mut buf = vec![0u8; len];
            inner.read_exact(&mut buf)?;
            Ok(buf)
        })?;
        Ok(Self { inner, dir })
    }

    pub fn read_entry(&mut self, rel_path: &str) -> io::Result<Vec<u8>> {
        let key = normalize_3tz_path(rel_path);
        let meta = self
            .dir
            .entries
            .get(&key)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotFound, format!("Entry not found in .3tz: {key}"))
            })?
            .clone();
        self.inner.seek(SeekFrom::Start(meta.local_offset))?;
        let mut lfh = [0u8; 30];
        self.inner.read_exact(&mut lfh)?;
        if read_u32_le(&lfh, 0) != SIG_LFH {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid local file header for \"{key}\""),
            ));
        }
        let name_len = read_u16_le(&lfh, 26) as u64;
        let extra_len = read_u16_le(&lfh, 28) as u64;
        self.inner
            .seek(SeekFrom::Start(meta.local_offset + 30 + name_len + extra_len))?;
        let mut buf = vec![0u8; meta.size as usize];
        self.inner.read_exact(&mut buf)?;
        Ok(buf)
    }
}

/// Unified read source for `untile`: either a `.3tz` archive file or an unpacked tileset directory.
#[cfg(not(target_arch = "wasm32"))]
pub enum TilesetSource {
    Archive(FileArchiveReader),
    Directory(PathBuf),
}

#[cfg(not(target_arch = "wasm32"))]
impl TilesetSource {
    pub fn open(input_path: impl AsRef<Path>) -> io::Result<(Self, String)> {
        let path = input_path.as_ref();
        let meta = std::fs::metadata(path)?;
        if meta.is_dir() {
            Ok((Self::Directory(path.to_path_buf()), TILESET_FILENAME.to_string()))
        } else if path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("json"))
            .unwrap_or(false)
        {
            let dir = path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(TILESET_FILENAME)
                .to_string();
            Ok((Self::Directory(dir), name))
        } else {
            Ok((Self::Archive(FileArchiveReader::open(path)?), TILESET_FILENAME.to_string()))
        }
    }

    pub fn has(&self, rel_path: &str) -> bool {
        match self {
            Self::Archive(r) => r.has(rel_path),
            Self::Directory(dir) => dir.join(normalize_3tz_path(rel_path)).exists(),
        }
    }

    pub fn read_entry(&self, rel_path: &str) -> io::Result<Vec<u8>> {
        match self {
            Self::Archive(r) => r.read_entry(rel_path),
            Self::Directory(dir) => std::fs::read(dir.join(normalize_3tz_path(rel_path))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize_path() {
        assert_eq!(normalize_3tz_path("./textures\\tex_0.ktx2"), "textures/tex_0.ktx2");
        assert_eq!(normalize_3tz_path("a/b/../c/./d.glb"), "a/c/d.glb");
        assert_eq!(normalize_3tz_path("/tileset.json"), "tileset.json");
    }

    #[test]
    fn test_3tz_roundtrip_standard_and_zip64() {
        let ts = br#"{"asset":{"version":"1.1"}}"#;
        let tile0 = vec![0x42u8; 4096];
        let tex0 = vec![0xabu8; 16384];

        let entries = vec![
            ArchiveEntry::new("r.glb", &tile0),
            ArchiveEntry::new("tileset.json", ts),
            ArchiveEntry::new("textures/tex_0.ktx2", &tex0),
        ];

        for force_zip64 in [false, true] {
            let (bytes, stats) = build_3tz_bytes(
                &entries,
                ArchiveWriteOptions {
                    require_tileset_json: true,
                    force_zip64,
                    threads: 2,
                },
            )
            .unwrap();

            assert_eq!(stats.entry_count, 4); // tileset.json, r.glb, textures/tex_0.ktx2, @3dtilesIndex1@
            assert_eq!(stats.is_zip64, force_zip64);
            assert_eq!(stats.index_bytes, 3 * 24);
            assert_eq!(stats.total_bytes as usize, bytes.len());

            let reader = MemoryArchiveReader::open(&bytes).unwrap();
            assert_eq!(reader.dir.order.first().map(|s| s.as_str()), Some("tileset.json"));
            assert!(reader.dir.index_is_last());
            assert_eq!(reader.dir.is_zip64, force_zip64);

            assert_eq!(reader.read_slice("tileset.json").unwrap(), ts);
            assert_eq!(reader.read_slice("r.glb").unwrap(), &tile0[..]);
            assert_eq!(reader.read_slice("textures/tex_0.ktx2").unwrap(), &tex0[..]);

            // Verify binary search via @3dtilesIndex1@
            assert_eq!(reader.lookup_by_index("tileset.json").unwrap(), Some(&ts[..]));
            assert_eq!(reader.lookup_by_index("r.glb").unwrap(), Some(&tile0[..]));
            assert_eq!(
                reader.lookup_by_index("textures/tex_0.ktx2").unwrap(),
                Some(&tex0[..])
            );
            assert_eq!(reader.lookup_by_index("missing.glb").unwrap(), None);
        }
    }
}
