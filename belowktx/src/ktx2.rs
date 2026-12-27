// Exact KTX2 container writer for ETC1S + BasisLZ (KHR_texture_basisu).

use crate::basislz::BasisLzEncoded;

pub(crate) const KTX2_MAGIC: [u8; 12] = [0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A];

const DFD_ETC1S_RGB: [u8; 44] = [
    0x2C, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
    0x02, 0x00, 0x28, 0x00,
    0xA3, 0x01, 0x02, 0x00, // transferFunction at byte 14: 0x02=SRGB, 0x01=LINEAR
    0x03, 0x03, 0x00, 0x00,
    0x08, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x3F, 0x00,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
    0xFF, 0xFF, 0xFF, 0xFF,
];

const DFD_ETC1S_RGBA: [u8; 60] = [
    0x3C, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
    0x02, 0x00, 0x38, 0x00,
    0xA3, 0x01, 0x02, 0x00,
    0x03, 0x03, 0x00, 0x00,
    0x08, 0x08, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x3F, 0x00,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
    0xFF, 0xFF, 0xFF, 0xFF,
    0x40, 0x00, 0x3F, 0x0F,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
    0xFF, 0xFF, 0xFF, 0xFF,
];

pub fn write_ktx2_etc1s(
    width: u32,
    height: u32,
    num_levels: usize,
    is_srgb: bool,
    has_alpha: bool,
    num_endpoints: u16,
    num_selectors: u16,
    encoded: &BasisLzEncoded,
) -> Vec<u8> {
    // 1. DFD
    let mut dfd: Vec<u8> = if has_alpha { DFD_ETC1S_RGBA.to_vec() } else { DFD_ETC1S_RGB.to_vec() };
    dfd[14] = if is_srgb { 0x02 } else { 0x01 };

    // 2. KVD (key-value data): KTXwriter
    let key = b"KTXwriter\0";
    let val = b"BelowKTX 0.2\0";
    let kv_len = (key.len() + val.len()) as u32;
    let mut kvd = Vec::with_capacity(4 + kv_len as usize + 4);
    kvd.extend_from_slice(&kv_len.to_le_bytes());
    kvd.extend_from_slice(key);
    kvd.extend_from_slice(val);
    while kvd.len() & 3 != 0 {
        kvd.push(0);
    }

    // 3. SGD (BasisLZ supercompression global data)
    let mut sgd = Vec::with_capacity(
        20 + num_levels * 20
            + encoded.endpoint_palette.len()
            + encoded.selector_palette.len()
            + encoded.tables.len(),
    );
    sgd.extend_from_slice(&num_endpoints.to_le_bytes());
    sgd.extend_from_slice(&num_selectors.to_le_bytes());
    sgd.extend_from_slice(&(encoded.endpoint_palette.len() as u32).to_le_bytes());
    sgd.extend_from_slice(&(encoded.selector_palette.len() as u32).to_le_bytes());
    sgd.extend_from_slice(&(encoded.tables.len() as u32).to_le_bytes());
    sgd.extend_from_slice(&0u32.to_le_bytes()); // extendedByteLength

    for level in 0..num_levels {
        let rgb_len = encoded.slice_bytes[level].len() as u32;
        let (alpha_ofs, alpha_len) = if has_alpha {
            (rgb_len, encoded.slice_bytes[num_levels + level].len() as u32)
        } else {
            (0, 0)
        };
        sgd.extend_from_slice(&0u32.to_le_bytes()); // imageFlags
        sgd.extend_from_slice(&0u32.to_le_bytes()); // rgbSliceByteOffset
        sgd.extend_from_slice(&rgb_len.to_le_bytes());
        sgd.extend_from_slice(&alpha_ofs.to_le_bytes());
        sgd.extend_from_slice(&alpha_len.to_le_bytes());
    }
    sgd.extend_from_slice(&encoded.endpoint_palette);
    sgd.extend_from_slice(&encoded.selector_palette);
    sgd.extend_from_slice(&encoded.tables);

    // 4. Layout offsets (levels stored smallest-mip-first!)
    let header_size = 80usize;
    let level_index_size = num_levels * 24;
    let dfd_offset = header_size + level_index_size;
    let kvd_offset = dfd_offset + dfd.len();
    let sgd_offset = kvd_offset + kvd.len();
    let data_start = sgd_offset + sgd.len();

    let mut level_offsets = vec![0u64; num_levels];
    let mut level_lengths = vec![0u64; num_levels];
    let mut cursor = data_start as u64;
    for level in (0..num_levels).rev() {
        let rgb_len = encoded.slice_bytes[level].len() as u64;
        let alpha_len = if has_alpha {
            encoded.slice_bytes[num_levels + level].len() as u64
        } else {
            0
        };
        level_offsets[level] = cursor;
        level_lengths[level] = rgb_len + alpha_len;
        cursor += rgb_len + alpha_len;
    }

    let mut out = Vec::with_capacity(cursor as usize);
    // 80-byte KTX2 header
    out.extend_from_slice(&KTX2_MAGIC);
    out.extend_from_slice(&0u32.to_le_bytes()); // vkFormat = VK_FORMAT_UNDEFINED
    out.extend_from_slice(&1u32.to_le_bytes()); // typeSize = 1
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // pixelDepth
    out.extend_from_slice(&0u32.to_le_bytes()); // layerCount
    out.extend_from_slice(&1u32.to_le_bytes()); // faceCount
    out.extend_from_slice(&(num_levels as u32).to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes()); // supercompressionScheme = BASISLZ
    out.extend_from_slice(&(dfd_offset as u32).to_le_bytes());
    out.extend_from_slice(&(dfd.len() as u32).to_le_bytes());
    out.extend_from_slice(&(kvd_offset as u32).to_le_bytes());
    out.extend_from_slice(&(kvd.len() as u32).to_le_bytes());
    out.extend_from_slice(&(sgd_offset as u64).to_le_bytes());
    out.extend_from_slice(&(sgd.len() as u64).to_le_bytes());

    // Level index array (level 0 .. num_levels - 1)
    for level in 0..num_levels {
        out.extend_from_slice(&level_offsets[level].to_le_bytes());
        out.extend_from_slice(&level_lengths[level].to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes()); // uncompressedByteLength = 0 for BasisLZ
    }

    out.extend_from_slice(&dfd);
    out.extend_from_slice(&kvd);
    out.extend_from_slice(&sgd);

    // Payload (smallest mip first!)
    for level in (0..num_levels).rev() {
        out.extend_from_slice(&encoded.slice_bytes[level]);
        if has_alpha {
            out.extend_from_slice(&encoded.slice_bytes[num_levels + level]);
        }
    }
    out
}
