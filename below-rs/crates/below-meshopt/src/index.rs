//! Spec-exact `EXT_meshopt_compression` `TRIANGLES` (`0xe1`) and `INDICES` (`0xd1`)
//! encoder and decoder.

use crate::MeshoptError;

const INDEX_HEADER_V1: u8 = 0xe1;
const SEQUENCE_HEADER_V1: u8 = 0xd1;

/// Standard meshoptimizer `codeaux` 16-byte lookup table.
const CODEAUX_TABLE: [u8; 16] = [
    0x00, 0x76, 0x87, 0x56, 0x67, 0x78, 0xa9, 0x86,
    0x65, 0x89, 0x68, 0x98, 0x01, 0x69, 0x00, 0x00,
];

#[inline]
fn zigzag32(v: u32) -> u32 {
    let s = v as i32;
    ((s << 1) ^ (s >> 31)) as u32
}

#[inline]
fn dezig32(v: u32) -> u32 {
    (v >> 1) ^ (0u32.wrapping_sub(v & 1))
}

#[inline]
fn write_leb128(mut v: u32, out: &mut Vec<u8>) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
            out.push(b);
        } else {
            out.push(b);
            break;
        }
    }
}

#[inline]
fn read_leb128(data: &[u8], off: &mut usize) -> Result<u32, MeshoptError> {
    let mut n = 0u32;
    let mut shift = 0u32;
    loop {
        if *off >= data.len() {
            return Err(MeshoptError::InvalidStream("truncated LEB128".into()));
        }
        let b = data[*off];
        *off += 1;
        n |= ((b & 0x7f) as u32) << shift;
        if b < 0x80 {
            return Ok(n);
        }
        shift += 7;
        if shift >= 35 {
            return Err(MeshoptError::InvalidStream("LEB128 overflow".into()));
        }
    }
}

#[inline]
fn find_codeaux(e: u8) -> Option<u8> {
    for i in 0..14 {
        if CODEAUX_TABLE[i] == e {
            return Some(i as u8);
        }
    }
    None
}

/// Encode triangle indices using spec-exact `EXT_meshopt_compression` `TRIANGLES` (`0xe1`).
/// `indices.len()` MUST be a multiple of 3.
pub fn encode_index_buffer(indices: &[u32]) -> Result<Vec<u8>, MeshoptError> {
    if indices.len() % 3 != 0 {
        return Err(MeshoptError::InvalidInput(
            "TRIANGLES index count must be a multiple of 3".into(),
        ));
    }
    let tri_count = indices.len() / 3;
    let mut codes = Vec::with_capacity(tri_count);
    let mut data = Vec::with_capacity(tri_count);

    let mut edge_fifo: [(u32, u32); 16] = [(0, 0); 16];
    let mut edge_off: usize = 0;
    let mut edge_valid: usize = 0;

    let mut vert_fifo: [u32; 16] = [0; 16];
    let mut vert_off: usize = 0;
    let mut vert_valid: usize = 0;

    let mut next: u32 = 0;
    let mut last: u32 = 0;

    #[inline]
    fn push_edge(fifo: &mut [(u32, u32); 16], off: &mut usize, valid: &mut usize, a: u32, b: u32) {
        fifo[*off] = (a, b);
        *off = (*off + 1) & 15;
        if *valid < 16 {
            *valid += 1;
        }
    }

    #[inline]
    fn push_vert(fifo: &mut [u32; 16], off: &mut usize, valid: &mut usize, v: u32) {
        fifo[*off] = v;
        *off = (*off + 1) & 15;
        if *valid < 16 {
            *valid += 1;
        }
    }

    #[inline]
    fn find_edge(
        fifo: &[(u32, u32); 16],
        off: usize,
        valid: usize,
        a: u32,
        b: u32,
    ) -> Option<usize> {
        let limit = valid.min(15);
        for slot in 0..limit {
            if fifo[(off.wrapping_sub(1 + slot)) & 15] == (a, b) {
                return Some(slot);
            }
        }
        None
    }

    #[inline]
    fn find_vert(
        fifo: &[u32; 16],
        off: usize,
        valid: usize,
        min_slot: usize,
        max_slot_excl: usize,
        v: u32,
    ) -> Option<usize> {
        let limit = valid.min(max_slot_excl);
        for slot in min_slot..limit {
            if fifo[(off.wrapping_sub(1 + slot)) & 15] == v {
                return Some(slot);
            }
        }
        None
    }

    for t in 0..tri_count {
        let mut a = indices[t * 3];
        let mut b = indices[t * 3 + 1];
        let mut c = indices[t * 3 + 2];

        // 1. Check all 3 cyclic rotations against edge FIFO (slots 0..15)
        let mut matched_edge: Option<usize> = None;
        if let Some(slot) = find_edge(&edge_fifo, edge_off, edge_valid, a, b) {
            matched_edge = Some(slot);
        } else if let Some(slot) = find_edge(&edge_fifo, edge_off, edge_valid, b, c) {
            let (na, nb, nc) = (b, c, a);
            a = na;
            b = nb;
            c = nc;
            matched_edge = Some(slot);
        } else if let Some(slot) = find_edge(&edge_fifo, edge_off, edge_valid, c, a) {
            let (na, nb, nc) = (c, a, b);
            a = na;
            b = nb;
            c = nc;
            matched_edge = Some(slot);
        }

        if let Some(edge_slot) = matched_edge {
            let b1: u8 = if c == next {
                next = next.wrapping_add(1);
                push_vert(&mut vert_fifo, &mut vert_off, &mut vert_valid, c);
                0x00
            } else if let Some(vslot) = find_vert(&vert_fifo, vert_off, vert_valid, 1, 13, c) {
                vslot as u8
            } else if c == last.wrapping_sub(1) {
                last = c;
                push_vert(&mut vert_fifo, &mut vert_off, &mut vert_valid, c);
                0x0d
            } else if c == last.wrapping_add(1) {
                last = c;
                push_vert(&mut vert_fifo, &mut vert_off, &mut vert_valid, c);
                0x0e
            } else {
                let d = c.wrapping_sub(last);
                last = c;
                write_leb128(zigzag32(d), &mut data);
                push_vert(&mut vert_fifo, &mut vert_off, &mut vert_valid, c);
                0x0f
            };

            codes.push(((edge_slot as u8) << 4) | b1);
            push_edge(&mut edge_fifo, &mut edge_off, &mut edge_valid, c, b);
            push_edge(&mut edge_fifo, &mut edge_off, &mut edge_valid, a, c);
        } else {
            // 2. No edge match (b0 == 0x0f)
            // Rotate so if any corner equals `next`, it becomes `a`.
            if b == next && a != next {
                let (na, nb, nc) = (b, c, a);
                a = na;
                b = nb;
                c = nc;
            } else if c == next && a != next {
                let (na, nb, nc) = (c, a, b);
                a = na;
                b = nb;
                c = nc;
            }

            // Check restart optimization: (0, 1, 2) when next > 0
            if a == 0 && b == 1 && c == 2 && next > 0 {
                codes.push(0xfe);
                data.push(0x00);
                next = 3;
                push_vert(&mut vert_fifo, &mut vert_off, &mut vert_valid, 0);
                push_vert(&mut vert_fifo, &mut vert_off, &mut vert_valid, 1);
                push_vert(&mut vert_fifo, &mut vert_off, &mut vert_valid, 2);
                push_edge(&mut edge_fifo, &mut edge_off, &mut edge_valid, 1, 0);
                push_edge(&mut edge_fifo, &mut edge_off, &mut edge_valid, 2, 1);
                push_edge(&mut edge_fifo, &mut edge_off, &mut edge_valid, 0, 2);
                continue;
            }

            let a_is_next = a == next;
            let mut cur_next = next;
            if a_is_next {
                cur_next = cur_next.wrapping_add(1);
            }

            let z: u8 = if b == cur_next {
                cur_next = cur_next.wrapping_add(1);
                0x00
            } else if let Some(vslot) = find_vert(&vert_fifo, vert_off, vert_valid, 0, 14, b) {
                (vslot + 1) as u8
            } else {
                0x0f
            };

            let w: u8 = if c == cur_next {
                cur_next = cur_next.wrapping_add(1);
                0x00
            } else if let Some(vslot) = find_vert(&vert_fifo, vert_off, vert_valid, 0, 14, c) {
                (vslot + 1) as u8
            } else {
                0x0f
            };

            let e = (z << 4) | w;

            if a_is_next && z != 0x0f && w != 0x0f {
                if let Some(ci) = find_codeaux(e) {
                    codes.push(0xf0 | ci);
                } else {
                    codes.push(0xfe);
                    data.push(e);
                }
            } else if a_is_next {
                // Note: since z==0x0f or w==0x0f, e != 0x00 so next won't reset
                codes.push(0xfe);
                data.push(e);
                if z == 0x0f {
                    write_leb128(zigzag32(b.wrapping_sub(last)), &mut data);
                    last = b;
                }
                if w == 0x0f {
                    write_leb128(zigzag32(c.wrapping_sub(last)), &mut data);
                    last = c;
                }
            } else {
                // !a_is_next implies a != next, b != next, c != next => z != 0 && w != 0 => e != 0x00
                codes.push(0xff);
                data.push(e);
                write_leb128(zigzag32(a.wrapping_sub(last)), &mut data);
                last = a;
                if z == 0x0f {
                    write_leb128(zigzag32(b.wrapping_sub(last)), &mut data);
                    last = b;
                }
                if w == 0x0f {
                    write_leb128(zigzag32(c.wrapping_sub(last)), &mut data);
                    last = c;
                }
            }

            next = cur_next;
            push_vert(&mut vert_fifo, &mut vert_off, &mut vert_valid, a);
            if z == 0x00 || z == 0x0f {
                push_vert(&mut vert_fifo, &mut vert_off, &mut vert_valid, b);
            }
            if w == 0x00 || w == 0x0f {
                push_vert(&mut vert_fifo, &mut vert_off, &mut vert_valid, c);
            }
            push_edge(&mut edge_fifo, &mut edge_off, &mut edge_valid, b, a);
            push_edge(&mut edge_fifo, &mut edge_off, &mut edge_valid, c, b);
            push_edge(&mut edge_fifo, &mut edge_off, &mut edge_valid, a, c);
        }
    }

    let mut out = Vec::with_capacity(1 + codes.len() + data.len() + 16);
    out.push(INDEX_HEADER_V1);
    out.extend_from_slice(&codes);
    out.extend_from_slice(&data);
    out.extend_from_slice(&CODEAUX_TABLE);
    Ok(out)
}

/// Decode an `EXT_meshopt_compression` `TRIANGLES` buffer (`0xe0` or `0xe1`) into `Vec<u32>`.
pub fn decode_index_buffer(source: &[u8], index_count: usize) -> Result<Vec<u32>, MeshoptError> {
    if index_count % 3 != 0 {
        return Err(MeshoptError::InvalidInput(
            "TRIANGLES index_count must be divisible by 3".into(),
        ));
    }
    let tri_count = index_count / 3;
    if source.len() < 1 + tri_count + 16 {
        return Err(MeshoptError::InvalidStream("truncated index buffer".into()));
    }
    let hdr = source[0];
    if hdr != 0xe0 && hdr != 0xe1 {
        return Err(MeshoptError::InvalidStream(format!(
            "invalid index header 0x{:02x}",
            hdr
        )));
    }
    let version = hdr & 0x0f;

    let mut code_off = 1usize;
    let mut data_off = 1 + tri_count;
    let codeaux_off = source.len() - 16;

    let mut edge_fifo = [0u32; 32];
    let mut edge_off: usize = 0;
    let mut vert_fifo = [0u32; 16];
    let mut vert_off: usize = 0;

    #[inline]
    fn read_ef(fifo: &[u32; 32], off: usize, n: usize) -> u32 {
        fifo[off.wrapping_sub(1 + n) & 31]
    }
    #[inline]
    fn push_ef(fifo: &mut [u32; 32], off: &mut usize, v: u32) {
        fifo[*off] = v;
        *off = (*off + 1) & 31;
    }
    #[inline]
    fn read_vf(fifo: &[u32; 16], off: usize, n: usize) -> u32 {
        fifo[off.wrapping_sub(1 + n) & 15]
    }
    #[inline]
    fn push_vf(fifo: &mut [u32; 16], off: &mut usize, v: u32) {
        fifo[*off] = v;
        *off = (*off + 1) & 15;
    }

    let mut next: u32 = 0;
    let mut last: u32 = 0;
    let mut out = Vec::with_capacity(index_count);

    for _ in 0..tri_count {
        let code = source[code_off];
        code_off += 1;
        let b0 = (code >> 4) as usize;
        let b1 = (code & 0x0f) as usize;

        if b0 < 15 {
            let a = read_ef(&edge_fifo, edge_off, (b0 << 1) + 0);
            let b = read_ef(&edge_fifo, edge_off, (b0 << 1) + 1);
            let c = if b1 == 0 {
                let v = next;
                next = next.wrapping_add(1);
                push_vf(&mut vert_fifo, &mut vert_off, v);
                v
            } else if b1 < 13 {
                read_vf(&vert_fifo, vert_off, b1)
            } else if b1 == 13 {
                last = last.wrapping_sub(1);
                push_vf(&mut vert_fifo, &mut vert_off, last);
                last
            } else if b1 == 14 {
                last = last.wrapping_add(1);
                push_vf(&mut vert_fifo, &mut vert_off, last);
                last
            } else {
                let v = read_leb128(&source[..codeaux_off], &mut data_off)?;
                last = last.wrapping_add(dezig32(v));
                push_vf(&mut vert_fifo, &mut vert_off, last);
                last
            };

            push_ef(&mut edge_fifo, &mut edge_off, b);
            push_ef(&mut edge_fifo, &mut edge_off, c);
            push_ef(&mut edge_fifo, &mut edge_off, c);
            push_ef(&mut edge_fifo, &mut edge_off, a);

            out.push(a);
            out.push(b);
            out.push(c);
        } else {
            let (a, b, c);
            if b1 < 14 {
                let e = source[codeaux_off + b1];
                let z = (e >> 4) as usize;
                let w = (e & 0x0f) as usize;

                a = next;
                next = next.wrapping_add(1);
                b = if z == 0 {
                    let v = next;
                    next = next.wrapping_add(1);
                    v
                } else {
                    read_vf(&vert_fifo, vert_off, z - 1)
                };
                c = if w == 0 {
                    let v = next;
                    next = next.wrapping_add(1);
                    v
                } else {
                    read_vf(&vert_fifo, vert_off, w - 1)
                };

                push_vf(&mut vert_fifo, &mut vert_off, a);
                if z == 0 {
                    push_vf(&mut vert_fifo, &mut vert_off, b);
                }
                if w == 0 {
                    push_vf(&mut vert_fifo, &mut vert_off, c);
                }
            } else {
                if data_off >= codeaux_off {
                    return Err(MeshoptError::InvalidStream("truncated extra code".into()));
                }
                let e = source[data_off];
                data_off += 1;
                if e == 0x00 && version >= 1 {
                    next = 0;
                }
                let z = (e >> 4) as usize;
                let w = (e & 0x0f) as usize;

                a = if b1 == 14 {
                    let v = next;
                    next = next.wrapping_add(1);
                    v
                } else {
                    let v = read_leb128(&source[..codeaux_off], &mut data_off)?;
                    last = last.wrapping_add(dezig32(v));
                    last
                };
                b = if z == 0 {
                    let v = next;
                    next = next.wrapping_add(1);
                    v
                } else if z == 15 {
                    let v = read_leb128(&source[..codeaux_off], &mut data_off)?;
                    last = last.wrapping_add(dezig32(v));
                    last
                } else {
                    read_vf(&vert_fifo, vert_off, z - 1)
                };
                c = if w == 0 {
                    let v = next;
                    next = next.wrapping_add(1);
                    v
                } else if w == 15 {
                    let v = read_leb128(&source[..codeaux_off], &mut data_off)?;
                    last = last.wrapping_add(dezig32(v));
                    last
                } else {
                    read_vf(&vert_fifo, vert_off, w - 1)
                };

                push_vf(&mut vert_fifo, &mut vert_off, a);
                if z == 0 || z == 15 {
                    push_vf(&mut vert_fifo, &mut vert_off, b);
                }
                if w == 0 || w == 15 {
                    push_vf(&mut vert_fifo, &mut vert_off, c);
                }
            }

            if version >= 1 {
                push_ef(&mut edge_fifo, &mut edge_off, a);
                push_ef(&mut edge_fifo, &mut edge_off, b);
            }
            push_ef(&mut edge_fifo, &mut edge_off, b);
            push_ef(&mut edge_fifo, &mut edge_off, c);
            push_ef(&mut edge_fifo, &mut edge_off, c);
            push_ef(&mut edge_fifo, &mut edge_off, a);

            out.push(a);
            out.push(b);
            out.push(c);
        }
    }

    if data_off != codeaux_off {
        return Err(MeshoptError::InvalidStream(format!(
            "index buffer cursor mismatch: {} != {}",
            data_off, codeaux_off
        )));
    }

    Ok(out)
}

/// Decode `TRIANGLES` buffer directly into raw bytes (`byte_stride` 2 for `u16`, 4 for `u32`).
pub fn decode_index_buffer_bytes(
    source: &[u8],
    index_count: usize,
    byte_stride: usize,
) -> Result<Vec<u8>, MeshoptError> {
    let indices = decode_index_buffer(source, index_count)?;
    indices_to_bytes(&indices, byte_stride)
}

/// Encode an index sequence (`EXT_meshopt_compression` `INDICES`, header `0xd1`).
pub fn encode_index_sequence(indices: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + indices.len() * 2 + 4);
    out.push(SEQUENCE_HEADER_V1);

    let mut last = [0u32; 2];
    let mut current = 0usize;

    for &idx in indices {
        let d0 = idx.wrapping_sub(last[0]);
        let d1 = idx.wrapping_sub(last[1]);
        let z0 = zigzag32(d0);
        let z1 = zigzag32(d1);

        let b = if z0 <= z1 { 0usize } else { 1usize };
        let z = if b == 0 { z0 } else { z1 };
        let _ = current;
        current = b;
        last[b] = idx;

        let v = (z << 1) | (b as u32);
        write_leb128(v, &mut out);
    }

    // 4-byte zero tail required by meshopt decoder
    out.extend_from_slice(&[0u8; 4]);
    out
}

/// Decode an `EXT_meshopt_compression` `INDICES` sequence (`0xd1`).
pub fn decode_index_sequence(source: &[u8], index_count: usize) -> Result<Vec<u32>, MeshoptError> {
    if source.len() < 5 {
        return Err(MeshoptError::InvalidStream("truncated index sequence".into()));
    }
    if source[0] != SEQUENCE_HEADER_V1 {
        return Err(MeshoptError::InvalidStream(format!(
            "invalid index sequence header 0x{:02x}",
            source[0]
        )));
    }
    let data_end = source.len() - 4;
    let mut off = 1usize;
    let mut last = [0u32; 2];
    let mut out = Vec::with_capacity(index_count);

    for _ in 0..index_count {
        let v = read_leb128(&source[..data_end], &mut off)?;
        let b = (v & 1) as usize;
        let delta = dezig32(v >> 1);
        last[b] = last[b].wrapping_add(delta);
        out.push(last[b]);
    }
    Ok(out)
}

pub fn decode_index_sequence_bytes(
    source: &[u8],
    index_count: usize,
    byte_stride: usize,
) -> Result<Vec<u8>, MeshoptError> {
    let indices = decode_index_sequence(source, index_count)?;
    indices_to_bytes(&indices, byte_stride)
}

fn indices_to_bytes(indices: &[u32], byte_stride: usize) -> Result<Vec<u8>, MeshoptError> {
    match byte_stride {
        2 => {
            let mut out = Vec::with_capacity(indices.len() * 2);
            for &i in indices {
                out.extend_from_slice(&(i as u16).to_le_bytes());
            }
            Ok(out)
        }
        4 => {
            let mut out = Vec::with_capacity(indices.len() * 4);
            for &i in indices {
                out.extend_from_slice(&i.to_le_bytes());
            }
            Ok(out)
        }
        _ => Err(MeshoptError::InvalidInput(format!(
            "index byte_stride {} must be 2 or 4",
            byte_stride
        ))),
    }
}
