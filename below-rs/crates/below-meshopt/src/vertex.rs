//! Spec-exact `EXT_meshopt_compression` `ATTRIBUTES` (vertex buffer) encoder & decoder.
//!
//! Supports BOTH version 0 (`0xa0`) and version 1 (`0xa1`) with automatic per-channel
//! delta/zigzag/XOR-rotate selection, control modes 0/1/2/3, and native multi-threaded
//! parallel block encoding via `std::thread::scope`.

use crate::filters::{apply_decode_filter, Filter};
use crate::MeshoptError;

const VERTEX_HEADER_BASE: u8 = 0xa0;
const MAX_BLOCK_SIZE: usize = 8192;
const MAX_BLOCK_ELEMENTS: usize = 256;

#[inline]
fn zigzag8(v: u8) -> u8 {
    let s = v as i8;
    ((s << 1) ^ (s >> 7)) as u8
}

#[inline]
fn dezig8(v: u8) -> u8 {
    ((v >> 1) ^ (0u8.wrapping_sub(v & 1))) as u8
}

#[inline]
fn zigzag16(v: u16) -> u16 {
    let s = v as i16;
    ((s << 1) ^ (s >> 15)) as u16
}

#[inline]
fn dezig16(v: u16) -> u16 {
    (v >> 1) ^ (0u16.wrapping_sub(v & 1))
}

#[inline]
fn max_block_elements(vertex_size: usize) -> usize {
    let mut res = (MAX_BLOCK_SIZE / vertex_size) & !15;
    if res > MAX_BLOCK_ELEMENTS {
        res = MAX_BLOCK_ELEMENTS;
    }
    if res == 0 {
        16
    } else {
        res
    }
}

/// Encode a vertex buffer using `EXT_meshopt_compression` v1 (`0xa1`).
/// `vertex_size` must be a multiple of 4 in `4..=256`.
pub fn encode_vertex_buffer(
    data: &[u8],
    vertex_count: usize,
    vertex_size: usize,
) -> Result<Vec<u8>, MeshoptError> {
    encode_vertex_buffer_version(data, vertex_count, vertex_size, 1)
}

/// Encode a vertex buffer using `EXT_meshopt_compression` version `0` (`0xa0`) or `1` (`0xa1`).
pub fn encode_vertex_buffer_version(
    data: &[u8],
    vertex_count: usize,
    vertex_size: usize,
    version: u8,
) -> Result<Vec<u8>, MeshoptError> {
    if version > 1 {
        return Err(MeshoptError::InvalidInput(format!(
            "unsupported vertex codec version {}",
            version
        )));
    }
    if vertex_size == 0 || vertex_size > 256 || (vertex_size & 3) != 0 {
        return Err(MeshoptError::InvalidInput(format!(
            "vertex_size {} must be a multiple of 4 in 4..=256",
            vertex_size
        )));
    }
    if data.len() < vertex_count * vertex_size {
        return Err(MeshoptError::BufferTooSmall);
    }

    let tail_size = if version == 0 {
        vertex_size
    } else {
        vertex_size + vertex_size / 4
    };
    let tail_size_padded = tail_size.max(if version == 0 { 32 } else { 24 });

    if vertex_count == 0 {
        let mut out = vec![0u8; 1 + tail_size_padded];
        out[0] = VERTEX_HEADER_BASE | version;
        return Ok(out);
    }

    let block_elems = max_block_elements(vertex_size);
    let num_blocks = (vertex_count + block_elems - 1) / block_elems;

    // Select optimal channel mode for each 4-byte group in v1 using the first block as sample
    let mut channels = vec![0u8; vertex_size / 4];
    if version == 1 {
        let sample_count = vertex_count.min(block_elems);
        choose_v1_channels(data, sample_count, vertex_size, &mut channels);
    }

    // Encode blocks (parallelized on native when >= 8 blocks!)
    let mut out = Vec::with_capacity(1 + vertex_count * vertex_size / 2 + tail_size_padded + 64);
    out.push(VERTEX_HEADER_BASE | version);

    #[cfg(not(target_arch = "wasm32"))]
    let parallel_blocks = num_blocks >= 8;
    #[cfg(target_arch = "wasm32")]
    let parallel_blocks = false;

    if parallel_blocks {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let nthreads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(num_blocks);
            let blocks_per_thread = (num_blocks + nthreads - 1) / nthreads;
            let mut thread_chunks: Vec<Vec<u8>> = (0..nthreads).map(|_| Vec::new()).collect();
            let channels_ref = &channels;

            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(nthreads);
                for (tid, chunk) in thread_chunks.iter_mut().enumerate() {
                    let b_start = tid * blocks_per_thread;
                    let b_end = ((tid + 1) * blocks_per_thread).min(num_blocks);
                    if b_start >= b_end {
                        continue;
                    }
                    handles.push(s.spawn(move || {
                        chunk.reserve((b_end - b_start) * block_elems * vertex_size / 2);
                        let mut deltas = vec![0u8; vertex_size * MAX_BLOCK_ELEMENTS];
                        for b in b_start..b_end {
                            let v_start = b * block_elems;
                            let count = (vertex_count - v_start).min(block_elems);
                            let prev = if v_start == 0 {
                                &data[..vertex_size]
                            } else {
                                &data[(v_start - 1) * vertex_size..v_start * vertex_size]
                            };
                            encode_block(
                                &data[v_start * vertex_size..(v_start + count) * vertex_size],
                                prev,
                                count,
                                vertex_size,
                                version,
                                channels_ref,
                                &mut deltas,
                                chunk,
                            );
                        }
                    }));
                }
                for h in handles {
                    h.join().unwrap();
                }
            });

            let total_body: usize = thread_chunks.iter().map(|c| c.len()).sum();
            out.reserve(total_body + tail_size_padded);
            for chunk in thread_chunks {
                out.extend_from_slice(&chunk);
            }
        }
    } else {
        let mut deltas = vec![0u8; vertex_size * MAX_BLOCK_ELEMENTS];
        for b in 0..num_blocks {
            let v_start = b * block_elems;
            let count = (vertex_count - v_start).min(block_elems);
            let prev = if v_start == 0 {
                &data[..vertex_size]
            } else {
                &data[(v_start - 1) * vertex_size..v_start * vertex_size]
            };
            encode_block(
                &data[v_start * vertex_size..(v_start + count) * vertex_size],
                prev,
                count,
                vertex_size,
                version,
                &channels,
                &mut deltas,
                &mut out,
            );
        }
    }

    // Write padded tail: (tail_size_padded - tail_size) zero bytes + initial vertex + (v1 channels)
    let pad = tail_size_padded - tail_size;
    out.resize(out.len() + pad, 0);
    out.extend_from_slice(&data[..vertex_size]);
    if version == 1 {
        out.extend_from_slice(&channels);
    }

    Ok(out)
}

/// Choose optimal v1 channel mode (0 = 1B delta, 1 = 2B delta, 2 = 4B XOR+rot) per 4-byte group.
fn choose_v1_channels(
    data: &[u8],
    sample_count: usize,
    vertex_size: usize,
    channels: &mut [u8],
) {
    let ngroups = vertex_size / 4;
    let mut group_deltas = [0u8; 4 * MAX_BLOCK_ELEMENTS];

    // Candidate channel modes: 1B delta, 2B delta, 4B XOR (rot 0, 8, 16, 24)
    const CANDIDATES: [u8; 6] = [0x00, 0x01, 0x02, 0x82, 0x42, 0xc2];

    for g in 0..ngroups {
        let byte_off = g * 4;
        let mut best_mode = 0u8;
        let mut best_cost = usize::MAX;

        for &cand in &CANDIDATES {
            compute_group_deltas(
                data,
                &data[..vertex_size],
                sample_count,
                vertex_size,
                byte_off,
                cand,
                &mut group_deltas,
            );
            let mut cost = 0usize;
            for b in 0..4 {
                let slice = &group_deltas[b * MAX_BLOCK_ELEMENTS..b * MAX_BLOCK_ELEMENTS + sample_count];
                cost += best_v1_channel_cost(slice, sample_count).1;
            }
            if cost < best_cost {
                best_cost = cost;
                best_mode = cand;
            }
        }
        channels[g] = best_mode;
    }
}

fn compute_group_deltas(
    block: &[u8],
    init_prev: &[u8],
    count: usize,
    vertex_size: usize,
    byte_off: usize,
    channel: u8,
    dst4: &mut [u8; 4 * MAX_BLOCK_ELEMENTS],
) {
    let mode = channel & 3;
    let padded_count = (count + 15) & !15;
    // Zero trailing padding entries in the last 16-element group
    if padded_count > count {
        for b in 0..4 {
            dst4[b * MAX_BLOCK_ELEMENTS + count..b * MAX_BLOCK_ELEMENTS + padded_count].fill(0);
        }
    }

    match mode {
        0 => {
            let mut p0 = init_prev[byte_off];
            let mut p1 = init_prev[byte_off + 1];
            let mut p2 = init_prev[byte_off + 2];
            let mut p3 = init_prev[byte_off + 3];
            for i in 0..count {
                let off = i * vertex_size + byte_off;
                let c0 = block[off];
                let c1 = block[off + 1];
                let c2 = block[off + 2];
                let c3 = block[off + 3];
                dst4[i] = zigzag8(c0.wrapping_sub(p0));
                dst4[MAX_BLOCK_ELEMENTS + i] = zigzag8(c1.wrapping_sub(p1));
                dst4[2 * MAX_BLOCK_ELEMENTS + i] = zigzag8(c2.wrapping_sub(p2));
                dst4[3 * MAX_BLOCK_ELEMENTS + i] = zigzag8(c3.wrapping_sub(p3));
                p0 = c0;
                p1 = c1;
                p2 = c2;
                p3 = c3;
            }
        }
        1 => {
            let mut p0 = u16::from_le_bytes([init_prev[byte_off], init_prev[byte_off + 1]]);
            let mut p1 = u16::from_le_bytes([init_prev[byte_off + 2], init_prev[byte_off + 3]]);
            for i in 0..count {
                let off = i * vertex_size + byte_off;
                let c0 = u16::from_le_bytes([block[off], block[off + 1]]);
                let c1 = u16::from_le_bytes([block[off + 2], block[off + 3]]);
                let d0 = zigzag16(c0.wrapping_sub(p0)).to_le_bytes();
                let d1 = zigzag16(c1.wrapping_sub(p1)).to_le_bytes();
                dst4[i] = d0[0];
                dst4[MAX_BLOCK_ELEMENTS + i] = d0[1];
                dst4[2 * MAX_BLOCK_ELEMENTS + i] = d1[0];
                dst4[3 * MAX_BLOCK_ELEMENTS + i] = d1[1];
                p0 = c0;
                p1 = c1;
            }
        }
        _ => {
            let rot = (channel >> 4) as u32;
            let mut prev = u32::from_le_bytes([
                init_prev[byte_off],
                init_prev[byte_off + 1],
                init_prev[byte_off + 2],
                init_prev[byte_off + 3],
            ]);
            for i in 0..count {
                let off = i * vertex_size + byte_off;
                let curr = u32::from_le_bytes([
                    block[off],
                    block[off + 1],
                    block[off + 2],
                    block[off + 3],
                ]);
                let d = (curr ^ prev).rotate_left(rot).to_le_bytes();
                dst4[i] = d[0];
                dst4[MAX_BLOCK_ELEMENTS + i] = d[1];
                dst4[2 * MAX_BLOCK_ELEMENTS + i] = d[2];
                dst4[3 * MAX_BLOCK_ELEMENTS + i] = d[3];
                prev = curr;
            }
        }
    }
}

#[inline]
fn group_costs(g: &[u8; 16]) -> (usize, usize, usize, usize) {
    let mut nz = 0usize;
    let mut ge3 = 0usize;
    let mut ge15 = 0usize;
    for &d in g {
        nz += (d != 0) as usize;
        ge3 += (d >= 3) as usize;
        ge15 += (d >= 15) as usize;
    }
    let c0 = if nz == 0 { 0 } else { usize::MAX / 4 };
    let c1 = 2 + nz;
    let c2 = 4 + ge3;
    let c4 = 8 + ge15;
    (c0, c1, c2, c4)
}

/// Pick best v1 control mode (`0`, `1`, `2`, `3`) and return `(control_mode, byte_cost)`.
fn best_v1_channel_cost(deltas: &[u8], count: usize) -> (u8, usize) {
    if deltas[..count].iter().all(|&b| b == 0) {
        return (2, 0);
    }
    let group_count = (count + 15) >> 4;
    let header_bytes = (group_count + 3) >> 2;
    let mut cost_ctrl0 = header_bytes; // modes [0, 1, 2, 4]
    let mut cost_ctrl1 = header_bytes; // modes [1, 2, 4, 8]

    for g in 0..group_count {
        let mut grp = [0u8; 16];
        let base = g << 4;
        let len = (count - base).min(16);
        grp[..len].copy_from_slice(&deltas[base..base + len]);
        let (c0, c1, c2, c4) = group_costs(&grp);
        cost_ctrl0 += c0.min(c1).min(c2).min(c4);
        cost_ctrl1 += c1.min(c2).min(c4).min(16);
    }

    let cost_raw = count;
    if cost_raw <= cost_ctrl0 && cost_raw <= cost_ctrl1 {
        (3, cost_raw)
    } else if cost_ctrl0 <= cost_ctrl1 {
        (0, cost_ctrl0)
    } else {
        (1, cost_ctrl1)
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_block(
    block: &[u8],
    init_prev: &[u8],
    count: usize,
    vertex_size: usize,
    version: u8,
    channels: &[u8],
    deltas: &mut [u8],
    out: &mut Vec<u8>,
) {
    let group_count = (count + 15) >> 4;
    let header_bytes = (group_count + 3) >> 2;
    let padded_count = group_count << 4;

    // 1. Compute transposed delta channels
    let ngroups = vertex_size / 4;
    let mut grp4 = [0u8; 4 * MAX_BLOCK_ELEMENTS];
    for g in 0..ngroups {
        let chan = if version == 0 { 0 } else { channels[g] };
        compute_group_deltas(block, init_prev, count, vertex_size, g * 4, chan, &mut grp4);
        for b in 0..4 {
            let byte_idx = g * 4 + b;
            let dst = &mut deltas[byte_idx * MAX_BLOCK_ELEMENTS..byte_idx * MAX_BLOCK_ELEMENTS + padded_count];
            dst.copy_from_slice(&grp4[b * MAX_BLOCK_ELEMENTS..b * MAX_BLOCK_ELEMENTS + padded_count]);
        }
    }

    // 2. Reserve v1 control bytes
    let ctrl_pos = out.len();
    if version == 1 {
        out.resize(ctrl_pos + ngroups, 0);
    }

    // 3. Encode each byte stream
    for byte_idx in 0..vertex_size {
        let ch_deltas = &deltas[byte_idx * MAX_BLOCK_ELEMENTS..byte_idx * MAX_BLOCK_ELEMENTS + padded_count];

        if version == 1 {
            let (ctrl, _) = best_v1_channel_cost(ch_deltas, count);
            out[ctrl_pos + (byte_idx >> 2)] |= ctrl << ((byte_idx & 3) << 1);

            if ctrl == 2 {
                continue;
            }
            if ctrl == 3 {
                out.extend_from_slice(&ch_deltas[..count]);
                continue;
            }

            let hdr_pos = out.len();
            out.resize(hdr_pos + header_bytes, 0);

            for g in 0..group_count {
                let grp: &[u8; 16] = ch_deltas[g * 16..g * 16 + 16].try_into().unwrap();
                let (c0, c1, c2, c4) = group_costs(grp);
                let (mode_idx, mode_bits) = if ctrl == 0 {
                    // [0, 1, 2, 4]
                    if c0 <= c1 && c0 <= c2 && c0 <= c4 {
                        (0u8, 0u8)
                    } else if c1 <= c2 && c1 <= c4 {
                        (1, 1)
                    } else if c2 <= c4 {
                        (2, 2)
                    } else {
                        (3, 4)
                    }
                } else {
                    // [1, 2, 4, 8]
                    if c1 <= c2 && c1 <= c4 && c1 <= 16 {
                        (0u8, 1u8)
                    } else if c2 <= c4 && c2 <= 16 {
                        (1, 2)
                    } else if c4 <= 16 {
                        (2, 4)
                    } else {
                        (3, 8)
                    }
                };
                out[hdr_pos + (g >> 2)] |= mode_idx << ((g & 3) << 1);
                emit_group(grp, mode_bits, out);
            }
        } else {
            // Version 0: header modes [0, 2, 4, 8]
            let hdr_pos = out.len();
            out.resize(hdr_pos + header_bytes, 0);

            for g in 0..group_count {
                let grp: &[u8; 16] = ch_deltas[g * 16..g * 16 + 16].try_into().unwrap();
                let (c0, _, c2, c4) = group_costs(grp);
                let (mode_idx, mode_bits) = if c0 == 0 {
                    (0u8, 0u8)
                } else if c2 <= c4 && c2 <= 16 {
                    (1, 2)
                } else if c4 <= 16 {
                    (2, 4)
                } else {
                    (3, 8)
                };
                out[hdr_pos + (g >> 2)] |= mode_idx << ((g & 3) << 1);
                emit_group(grp, mode_bits, out);
            }
        }
    }
}

#[inline]
fn emit_group(grp: &[u8; 16], mode_bits: u8, out: &mut Vec<u8>) {
    match mode_bits {
        0 => {}
        1 => {
            let mut m0 = 0u8;
            let mut m1 = 0u8;
            for i in 0..8 {
                if grp[i] != 0 {
                    m0 |= 1 << i;
                }
                if grp[8 + i] != 0 {
                    m1 |= 1 << i;
                }
            }
            out.push(m0);
            out.push(m1);
            for &d in grp {
                if d != 0 {
                    out.push(d);
                }
            }
        }
        2 => {
            let base = out.len();
            out.resize(base + 4, 0);
            for i in 0..4 {
                let mut byte = 0u8;
                for k in 0..4 {
                    let d = grp[i * 4 + k];
                    let v = if d < 3 { d } else { 3 };
                    byte |= v << (6 - (k << 1));
                }
                out[base + i] = byte;
            }
            for &d in grp {
                if d >= 3 {
                    out.push(d);
                }
            }
        }
        4 => {
            let base = out.len();
            out.resize(base + 8, 0);
            for i in 0..8 {
                let d0 = grp[i * 2];
                let d1 = grp[i * 2 + 1];
                let n0 = if d0 < 15 { d0 } else { 15 };
                let n1 = if d1 < 15 { d1 } else { 15 };
                out[base + i] = (n0 << 4) | n1;
            }
            for &d in grp {
                if d >= 15 {
                    out.push(d);
                }
            }
        }
        _ => {
            out.extend_from_slice(grp);
        }
    }
}

/// Decode an `EXT_meshopt_compression` vertex buffer (`0xa0` v0 or `0xa1` v1) with optional filter.
pub fn decode_vertex_buffer(
    source: &[u8],
    vertex_count: usize,
    vertex_size: usize,
    filter: Filter,
) -> Result<Vec<u8>, MeshoptError> {
    if vertex_size == 0 || vertex_size > 256 || (vertex_size & 3) != 0 {
        return Err(MeshoptError::InvalidInput(format!(
            "vertex_size {} must be multiple of 4 in 4..=256",
            vertex_size
        )));
    }
    if source.is_empty() {
        return Err(MeshoptError::InvalidStream("empty vertex buffer".into()));
    }
    let hdr = source[0];
    if hdr != 0xa0 && hdr != 0xa1 {
        return Err(MeshoptError::InvalidStream(format!(
            "invalid vertex header 0x{:02x}",
            hdr
        )));
    }
    let version = hdr & 0x0f;
    let tail_size = if version == 0 {
        vertex_size
    } else {
        vertex_size + vertex_size / 4
    };
    let tail_size_padded = tail_size.max(if version == 0 { 32 } else { 24 });
    if source.len() < 1 + tail_size_padded {
        return Err(MeshoptError::InvalidStream("truncated vertex buffer".into()));
    }

    let tail_data_off = source.len() - tail_size;
    let mut temp_data = vec![0u8; vertex_size];
    temp_data.copy_from_slice(&source[tail_data_off..tail_data_off + vertex_size]);
    let channels: &[u8] = if version == 0 {
        &[]
    } else {
        &source[tail_data_off + vertex_size..tail_data_off + tail_size]
    };

    let block_elems = max_block_elements(vertex_size);
    let mut target = vec![0u8; vertex_count * vertex_size];
    let mut deltas = vec![0u8; MAX_BLOCK_ELEMENTS * vertex_size];
    let mut src_off = 1usize;
    let data_end = source.len() - tail_size_padded;

    const HEADER_MODES: [[u8; 4]; 3] = [
        [0, 2, 4, 8], // v0
        [0, 1, 2, 4], // v1 ctrl 0
        [1, 2, 4, 8], // v1 ctrl 1
    ];

    let mut dst_base = 0usize;
    while dst_base < vertex_count {
        let count = (vertex_count - dst_base).min(block_elems);
        let group_count = (count + 15) >> 4;
        let header_bytes = (group_count + 3) >> 2;

        let ctrl_off = src_off;
        if version == 1 {
            src_off += vertex_size / 4;
            if src_off > data_end {
                return Err(MeshoptError::InvalidStream("truncated control bytes".into()));
            }
        }

        for byte in 0..vertex_size {
            let delta_base = byte * MAX_BLOCK_ELEMENTS;
            let ctrl_mode = if version == 0 {
                0u8
            } else {
                (source[ctrl_off + (byte >> 2)] >> ((byte & 3) << 1)) & 3
            };

            if ctrl_mode == 2 {
                deltas[delta_base..delta_base + count].fill(0);
                continue;
            }
            if ctrl_mode == 3 {
                if src_off + count > data_end {
                    return Err(MeshoptError::InvalidStream("truncated raw channel".into()));
                }
                deltas[delta_base..delta_base + count]
                    .copy_from_slice(&source[src_off..src_off + count]);
                src_off += count;
                continue;
            }

            let hdr_off = src_off;
            src_off += header_bytes;
            if src_off > data_end {
                return Err(MeshoptError::InvalidStream("truncated header bytes".into()));
            }

            let mode_table = &HEADER_MODES[if version == 0 { 0 } else { (ctrl_mode + 1) as usize }];

            for g in 0..group_count {
                let mode = (source[hdr_off + (g >> 2)] >> ((g & 3) << 1)) & 3;
                let mode_bits = mode_table[mode as usize];
                let d_off = delta_base + (g << 4);

                match mode_bits {
                    0 => {
                        deltas[d_off..d_off + 16].fill(0);
                    }
                    1 => {
                        if src_off + 2 > data_end {
                            return Err(MeshoptError::InvalidStream("truncated 1-bit group".into()));
                        }
                        let b0 = source[src_off];
                        let b1 = source[src_off + 1];
                        src_off += 2;
                        for m in 0..16 {
                            let mask_byte = if m < 8 { b0 } else { b1 };
                            let bit = (mask_byte >> (m & 7)) & 1;
                            deltas[d_off + m] = if bit != 0 {
                                if src_off >= data_end {
                                    return Err(MeshoptError::InvalidStream("truncated 1-bit escape".into()));
                                }
                                let v = source[src_off];
                                src_off += 1;
                                v
                            } else {
                                0
                            };
                        }
                    }
                    2 => {
                        if src_off + 4 > data_end {
                            return Err(MeshoptError::InvalidStream("truncated 2-bit group".into()));
                        }
                        let sb = src_off;
                        src_off += 4;
                        for m in 0..16 {
                            let shift = 6 - ((m & 3) << 1);
                            let mut d = (source[sb + (m >> 2)] >> shift) & 3;
                            if d == 3 {
                                if src_off >= data_end {
                                    return Err(MeshoptError::InvalidStream("truncated 2-bit escape".into()));
                                }
                                d = source[src_off];
                                src_off += 1;
                            }
                            deltas[d_off + m] = d;
                        }
                    }
                    4 => {
                        if src_off + 8 > data_end {
                            return Err(MeshoptError::InvalidStream("truncated 4-bit group".into()));
                        }
                        let sb = src_off;
                        src_off += 8;
                        for m in 0..16 {
                            let shift = 4 - ((m & 1) << 2);
                            let mut d = (source[sb + (m >> 1)] >> shift) & 0x0f;
                            if d == 0x0f {
                                if src_off >= data_end {
                                    return Err(MeshoptError::InvalidStream("truncated 4-bit escape".into()));
                                }
                                d = source[src_off];
                                src_off += 1;
                            }
                            deltas[d_off + m] = d;
                        }
                    }
                    _ => {
                        if src_off + 16 > data_end {
                            return Err(MeshoptError::InvalidStream("truncated 8-bit group".into()));
                        }
                        deltas[d_off..d_off + 16].copy_from_slice(&source[src_off..src_off + 16]);
                        src_off += 16;
                    }
                }
            }
        }

        // Reconstruct vertex bytes from deltas
        for elem in 0..count {
            let dst_elem = dst_base + elem;
            let dst_off = dst_elem * vertex_size;
            for byte_group in (0..vertex_size).step_by(4) {
                let chan_byte = if version == 0 { 0 } else { channels[byte_group >> 2] };
                let chan_mode = chan_byte & 3;
                match chan_mode {
                    0 => {
                        for b in byte_group..byte_group + 4 {
                            let d = dezig8(deltas[b * MAX_BLOCK_ELEMENTS + elem]);
                            let v = temp_data[b].wrapping_add(d);
                            temp_data[b] = v;
                            target[dst_off + b] = v;
                        }
                    }
                    1 => {
                        for b in (byte_group..byte_group + 4).step_by(2) {
                            let raw_d = (deltas[b * MAX_BLOCK_ELEMENTS + elem] as u16)
                                | ((deltas[(b + 1) * MAX_BLOCK_ELEMENTS + elem] as u16) << 8);
                            let d = dezig16(raw_d);
                            let prev = u16::from_le_bytes([temp_data[b], temp_data[b + 1]]);
                            let val = prev.wrapping_add(d);
                            let bytes = val.to_le_bytes();
                            temp_data[b] = bytes[0];
                            temp_data[b + 1] = bytes[1];
                            target[dst_off + b] = bytes[0];
                            target[dst_off + b + 1] = bytes[1];
                        }
                    }
                    2 => {
                        let b = byte_group;
                        let delta = u32::from_le_bytes([
                            deltas[b * MAX_BLOCK_ELEMENTS + elem],
                            deltas[(b + 1) * MAX_BLOCK_ELEMENTS + elem],
                            deltas[(b + 2) * MAX_BLOCK_ELEMENTS + elem],
                            deltas[(b + 3) * MAX_BLOCK_ELEMENTS + elem],
                        ]);
                        let prev = u32::from_le_bytes([
                            temp_data[b],
                            temp_data[b + 1],
                            temp_data[b + 2],
                            temp_data[b + 3],
                        ]);
                        let rot = (chan_byte >> 4) as u32;
                        let val = prev ^ delta.rotate_right(rot);
                        let bytes = val.to_le_bytes();
                        temp_data[b..b + 4].copy_from_slice(&bytes);
                        target[dst_off + b..dst_off + b + 4].copy_from_slice(&bytes);
                    }
                    _ => {
                        return Err(MeshoptError::InvalidStream(
                            "invalid channel mode 3".into(),
                        ));
                    }
                }
            }
        }

        dst_base += count;
    }

    if src_off != data_end {
        return Err(MeshoptError::InvalidStream(format!(
            "vertex buffer cursor mismatch: {} != {}",
            src_off, data_end
        )));
    }

    apply_decode_filter(&mut target, vertex_count, vertex_size, filter)?;
    Ok(target)
}
