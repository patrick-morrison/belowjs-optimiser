// Zero-dependency 3D Tiles 1.1 (.3tz) builder for Node.js and browsers (including module workers).
//
// Features:
// - Pure .glb tiles (no legacy .b3dm) with optional KHR_texture_basisu (KTX2) and
//   KHR_draco_mesh_compression (sequential 20-bit by default).
// - OGC 3D Tiles Archive (.3tz) writer:
//     * STORE compression (method 0) for every entry
//     * UTF-8 filename flag (0x0800), NO data descriptors (bit 3 = 0)
//     * Exact IEEE CRC-32 and sizes in both Local File Header and Central Directory
//     * `tileset.json` placed first at archive root
//     * `@3dtilesIndex1@` placed last, uncompressed, containing sorted 24-byte entries:
//       [16-byte raw MD5 of normalized UTF-8 path] + [8-byte LE uint64 local header offset],
//       sorted ascending by comparing bytes [0..7] as uint64 LE then bytes [8..15] as uint64 LE.
//     * Automatic ZIP64 upgrade ONLY when an entry/offset/CD >= 0xFFFFFFFF or entries >= 0xFFFF.
// - Fast spatial tiling (longest-axis centroid median BVH using iterative Hoare quickselect)
//   + bottom-up HLOD simplification with strictly decreasing `geometricError` and `refine: "REPLACE"`.
// - Coordinate convention (3D Tiles 1.1 spec):
//     * glTF 2.0 tiles store right-handed Y-up coordinates (default glTF convention).
//     * Per the 3D Tiles 1.1 spec, loaders automatically rotate glTF Y-up -> 3D Tiles Z-up
//       ((x, y, z)_gltf -> (x, -z, y)_3dtiles, +90 deg X, matching Cesium.Axis.Y_UP_TO_Z_UP).
//     * Therefore `boundingVolume.box` is emitted in Z-up ((x, -z, y)) to match the rotated
//       tile geometry, and `root.transform` defaults to null/identity (no double rotation!).
//     * Pass `rootTransform: Z_UP_TO_Y_UP_TRANSFORM` only if targeting a non-standard viewer
//       that expects root-level Y-up after its automatic glTF Y-up -> Z-up conversion.
// - Texture strategy (`textureMode: 'external' | 'embedded'`, default `'external'`):
//     * `'external'` stores each unique KTX2 texture ONCE at `textures/tex_<id>.ktx2` and places
//       tile GLBs at archive root (`r.glb`, `r_0.glb`, ...) referencing `images[i].uri = "textures/tex_<id>.ktx2"`
//       with zero `..` traversal segments. Avoids duplicating multi-MB atlases across every tile.
//       Caveat: minimal `.3tz` viewers that only intercept `content.uri` (and do not hook secondary
//       glTF image fetches) should use `textureMode: 'embedded'`.
//     * `'embedded'` embeds the KTX2 buffer inside each tile GLB that uses it (self-contained tiles,
//       larger archive when atlases span many tiles).
//
// Zero bare specifiers, zero `node:` imports, zero CDN imports.

const TEXT_ENCODER = new TextEncoder();
const TEXT_DECODER = new TextDecoder();

export const INDEX_FILENAME = '@3dtilesIndex1@';
export const TILESET_FILENAME = 'tileset.json';
export const EXTERNAL_URI_EXTRA = '__belowExtUri';
export const TEX_INDEX_EXTRA = '__belowTexIndex';

// Standard column-major 4x4 matrix rotating glTF Y-up to 3D Tiles Z-up:
//   (x, y, z)_gltf -> (x, -z, y)_3dtiles   (det = +1, matches Cesium.Axis.Y_UP_TO_Z_UP)
export const Y_UP_TO_Z_UP_TRANSFORM = Object.freeze([
    1, 0, 0, 0,
    0, 0, 1, 0,
    0, -1, 0, 0,
    0, 0, 0, 1,
]);

// Inverse column-major 4x4 matrix rotating 3D Tiles Z-up back to Y-up:
//   (x, y, z)_3dtiles -> (x, z, -y)_gltf   (det = +1, matches Cesium.Axis.Z_UP_TO_Y_UP)
export const Z_UP_TO_Y_UP_TRANSFORM = Object.freeze([
    1, 0, 0, 0,
    0, 0, -1, 0,
    0, 1, 0, 0,
    0, 0, 0, 1,
]);

// Draco compression presets.
// - DEFAULT_DRACO_OPTIONS keeps 20-bit sequential for backward compatibility with single-GLB contract.
// - DRACO_PRESET_20BIT_EB keeps exact 20-bit precision with edgebreaker (~3x smaller than sequential).
// - DRACO_PRESET_3TZ_BALANCED (16-bit pos / 12-bit normal / 14-bit UV, edgebreaker): sub-mm on 25m tile,
//   0.5-texel on 8K atlases, ~4.9x smaller than 20-bit sequential.
// - DRACO_PRESET_3TZ_COMPACT (14-bit pos / 10-bit normal / 14-bit UV, edgebreaker): ~1.5mm on 25m tile,
//   0.5-texel on 8K atlases, ~5.9x smaller & ~1.7x faster than 20-bit sequential.
export const DRACO_PRESET_20BIT_SEQ = Object.freeze({
    method: 'sequential',
    encodeSpeed: 7,
    decodeSpeed: 7,
    quantizePosition: 20,
    quantizeNormal: 20,
    quantizeColor: 20,
    quantizeTexcoord: 20,
    quantizeGeneric: 20,
});

export const DRACO_PRESET_20BIT_EB = Object.freeze({
    method: 'edgebreaker',
    encodeSpeed: 7,
    decodeSpeed: 7,
    quantizePosition: 20,
    quantizeNormal: 20,
    quantizeColor: 20,
    quantizeTexcoord: 20,
    quantizeGeneric: 20,
});

export const DRACO_PRESET_3TZ_BALANCED = Object.freeze({
    method: 'edgebreaker',
    encodeSpeed: 7,
    decodeSpeed: 7,
    quantizePosition: 16,
    quantizeNormal: 12,
    quantizeColor: 8,
    quantizeTexcoord: 14,
    quantizeGeneric: 10,
});

export const DRACO_PRESET_3TZ_COMPACT = Object.freeze({
    method: 'edgebreaker',
    encodeSpeed: 7,
    decodeSpeed: 7,
    quantizePosition: 14,
    quantizeNormal: 10,
    quantizeColor: 8,
    quantizeTexcoord: 14,
    quantizeGeneric: 10,
});

export const DEFAULT_DRACO_OPTIONS = DRACO_PRESET_3TZ_BALANCED;

const KTX2_MAGIC = [0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a];
const SNAPSHOT_PLACEHOLDER = new Uint8Array([0]);
const UINT32_MAX = 0xffffffff;
const UINT16_MAX = 0xffff;

// ---------------------------------------------------------------------------
// MIME sniffing & path normalization
// ---------------------------------------------------------------------------

export function detectImageMimeType(bytes) {
    if (!bytes || bytes.byteLength < 12) return null;
    const b = bytes instanceof Uint8Array
        ? bytes
        : new Uint8Array(bytes.buffer || bytes, bytes.byteOffset || 0, Math.min(12, bytes.byteLength));
    if (b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47) return 'image/png';
    if (b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff) return 'image/jpeg';
    if (
        b[0] === 0x52 && b[1] === 0x49 && b[2] === 0x46 && b[3] === 0x46 &&
        b[8] === 0x57 && b[9] === 0x45 && b[10] === 0x42 && b[11] === 0x50
    ) return 'image/webp';
    for (let i = 0; i < KTX2_MAGIC.length; i++) {
        if (b[i] !== KTX2_MAGIC[i]) return null;
    }
    return 'image/ktx2';
}

function mimeToExt(mimeType) {
    switch (mimeType) {
        case 'image/ktx2': return 'ktx2';
        case 'image/png': return 'png';
        case 'image/jpeg': return 'jpg';
        case 'image/webp': return 'webp';
        default: return 'bin';
    }
}

export function normalize3tzPath(inputPath) {
    const raw = String(inputPath || '').replace(/\\/g, '/');
    const segments = raw.split('/');
    const out = [];
    for (let i = 0; i < segments.length; i++) {
        const seg = segments[i];
        if (!seg || seg === '.') continue;
        if (seg === '..') {
            if (out.length > 0) out.pop();
            continue;
        }
        out.push(seg);
    }
    return out.join('/');
}

// ---------------------------------------------------------------------------
// CRC-32 (IEEE 802.3) — Slicing-by-8 (8 bytes/iter, 8 KB L1-resident LUT)
// ---------------------------------------------------------------------------

const CRC32_TABLES = (() => {
    const tables = new Array(8);
    const t0 = new Uint32Array(256);
    for (let i = 0; i < 256; i++) {
        let c = i;
        for (let k = 0; k < 8; k++) {
            c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
        }
        t0[i] = c >>> 0;
    }
    tables[0] = t0;
    for (let t = 1; t < 8; t++) {
        const prev = tables[t - 1];
        const curr = new Uint32Array(256);
        for (let i = 0; i < 256; i++) {
            curr[i] = ((prev[i] >>> 8) ^ t0[prev[i] & 0xff]) >>> 0;
        }
        tables[t] = curr;
    }
    return tables;
})();

export function crc32(input) {
    const b = toUint8Array(input);
    const len = b.length;
    const t0 = CRC32_TABLES[0];
    const t1 = CRC32_TABLES[1];
    const t2 = CRC32_TABLES[2];
    const t3 = CRC32_TABLES[3];
    const t4 = CRC32_TABLES[4];
    const t5 = CRC32_TABLES[5];
    const t6 = CRC32_TABLES[6];
    const t7 = CRC32_TABLES[7];
    let c = 0xffffffff;
    let i = 0;
    const limit8 = len - 7;
    while (i < limit8) {
        const lo = (b[i] | (b[i + 1] << 8) | (b[i + 2] << 16) | (b[i + 3] << 24)) ^ c;
        const hi = b[i + 4] | (b[i + 5] << 8) | (b[i + 6] << 16) | (b[i + 7] << 24);
        c = t7[lo & 0xff] ^
            t6[(lo >>> 8) & 0xff] ^
            t5[(lo >>> 16) & 0xff] ^
            t4[lo >>> 24] ^
            t3[hi & 0xff] ^
            t2[(hi >>> 8) & 0xff] ^
            t1[(hi >>> 16) & 0xff] ^
            t0[hi >>> 24];
        i += 8;
    }
    while (i < len) {
        c = t0[(c ^ b[i]) & 0xff] ^ (c >>> 8);
        i++;
    }
    return (c ^ 0xffffffff) >>> 0;
}

// ---------------------------------------------------------------------------
// Pure-JS RFC 1321 MD5 (zero dependencies, browser + Node)
// ---------------------------------------------------------------------------

const MD5_S = new Uint8Array([
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
    5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
]);

const MD5_K = (() => {
    const k = new Uint32Array(64);
    for (let i = 0; i < 64; i++) {
        k[i] = Math.floor(Math.abs(Math.sin(i + 1)) * 0x100000000) >>> 0;
    }
    return k;
})();

export function md5(input) {
    const src = typeof input === 'string' ? TEXT_ENCODER.encode(input) : toUint8Array(input);
    const len = src.length;
    const bitLen = len * 8;
    const paddedLen = (((len + 8) >>> 6) + 1) << 6;
    const buf = new Uint8Array(paddedLen);
    buf.set(src);
    buf[len] = 0x80;
    const dv = new DataView(buf.buffer);
    dv.setUint32(paddedLen - 8, bitLen >>> 0, true);
    dv.setUint32(paddedLen - 4, Math.floor(len / 0x20000000) >>> 0, true);

    let a0 = 0x67452301;
    let b0 = 0xefcdab89;
    let c0 = 0x98badcfe;
    let d0 = 0x10325476;
    const m = new Uint32Array(16);

    for (let off = 0; off < paddedLen; off += 64) {
        for (let j = 0; j < 16; j++) m[j] = dv.getUint32(off + j * 4, true);
        let a = a0;
        let b = b0;
        let c = c0;
        let d = d0;
        for (let i = 0; i < 64; i++) {
            let f;
            let g;
            if (i < 16) {
                f = (b & c) | (~b & d);
                g = i;
            } else if (i < 32) {
                f = (d & b) | (~d & c);
                g = (5 * i + 1) & 15;
            } else if (i < 48) {
                f = b ^ c ^ d;
                g = (3 * i + 5) & 15;
            } else {
                f = c ^ (b | ~d);
                g = (7 * i) & 15;
            }
            const temp = d;
            d = c;
            c = b;
            const x = (a + f + MD5_K[i] + m[g]) | 0;
            const s = MD5_S[i];
            b = (b + ((x << s) | (x >>> (32 - s)))) | 0;
            a = temp;
        }
        a0 = (a0 + a) | 0;
        b0 = (b0 + b) | 0;
        c0 = (c0 + c) | 0;
        d0 = (d0 + d) | 0;
    }

    const out = new Uint8Array(16);
    const odv = new DataView(out.buffer);
    odv.setUint32(0, a0 >>> 0, true);
    odv.setUint32(4, b0 >>> 0, true);
    odv.setUint32(8, c0 >>> 0, true);
    odv.setUint32(12, d0 >>> 0, true);
    return out;
}

function toUint8Array(input) {
    if (input instanceof Uint8Array) return input;
    if (typeof input === 'string') return TEXT_ENCODER.encode(input);
    if (input instanceof ArrayBuffer) return new Uint8Array(input);
    if (ArrayBuffer.isView(input)) return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
    throw new TypeError('Expected Uint8Array, ArrayBuffer, TypedArray, or string');
}

// Compare two 16-byte MD5 hashes per the 3TZ @3dtilesIndex1@ spec:
// treat as two little-endian uint64s: hi = readBigUInt64LE(0), lo = readBigUInt64LE(8).
export function compareMd5IndexKeys(a, b) {
    const dvA = new DataView(a.buffer, a.byteOffset, 16);
    const dvB = new DataView(b.buffer, b.byteOffset, 16);
    const a0 = dvA.getBigUint64(0, true);
    const b0 = dvB.getBigUint64(0, true);
    if (a0 !== b0) return a0 < b0 ? -1 : 1;
    const a1 = dvA.getBigUint64(8, true);
    const b1 = dvB.getBigUint64(8, true);
    if (a1 !== b1) return a1 < b1 ? -1 : 1;
    return 0;
}

export function build3tzIndexBuffer(indexEntries) {
    const hashed = indexEntries.map((entry) => ({
        hash: entry.hash ? entry.hash : md5(normalize3tzPath(entry.path)),
        offset: BigInt(entry.offset),
    }));
    hashed.sort((a, b) => compareMd5IndexKeys(a.hash, b.hash));

    const out = new Uint8Array(hashed.length * 24);
    const dv = new DataView(out.buffer);
    for (let i = 0; i < hashed.length; i++) {
        const base = i * 24;
        out.set(hashed[i].hash, base);
        dv.setBigUint64(base + 16, hashed[i].offset, true);
    }
    return out;
}

// ---------------------------------------------------------------------------
// OGC 3D Tiles Archive (.3tz) writer & reader
// ---------------------------------------------------------------------------

function makeZip64Extra({ uncompressedSize = null, compressedSize = null, localHeaderOffset = null }) {
    let len = 0;
    if (uncompressedSize !== null) len += 8;
    if (compressedSize !== null) len += 8;
    if (localHeaderOffset !== null) len += 8;
    if (len === 0) return new Uint8Array(0);
    const extra = new Uint8Array(4 + len);
    const dv = new DataView(extra.buffer);
    dv.setUint16(0, 0x0001, true); // ZIP64 extended information extra field ID
    dv.setUint16(2, len, true);
    let p = 4;
    if (uncompressedSize !== null) {
        dv.setBigUint64(p, BigInt(uncompressedSize), true);
        p += 8;
    }
    if (compressedSize !== null) {
        dv.setBigUint64(p, BigInt(compressedSize), true);
        p += 8;
    }
    if (localHeaderOffset !== null) {
        dv.setBigUint64(p, BigInt(localHeaderOffset), true);
        p += 8;
    }
    return extra;
}

function writeLocalFileHeader(nameBytes, sizeBig, crc, needZip64) {
    const extra = needZip64
        ? makeZip64Extra({ uncompressedSize: sizeBig, compressedSize: sizeBig })
        : new Uint8Array(0);
    const header = new Uint8Array(30 + nameBytes.length + extra.length);
    const dv = new DataView(header.buffer);
    dv.setUint32(0, 0x04034b50, true); // local file header signature
    dv.setUint16(4, needZip64 ? 45 : 20, true); // version needed
    dv.setUint16(6, 0x0800, true); // UTF-8, NO data descriptor (bit 3 = 0)
    dv.setUint16(8, 0, true); // compression method: STORE (0)
    dv.setUint16(10, 0, true); // mod time
    dv.setUint16(12, 0x5421, true); // mod date (deterministic: 2022-01-01)
    dv.setUint32(14, crc >>> 0, true);
    dv.setUint32(18, needZip64 ? UINT32_MAX : Number(sizeBig), true);
    dv.setUint32(22, needZip64 ? UINT32_MAX : Number(sizeBig), true);
    dv.setUint16(26, nameBytes.length, true);
    dv.setUint16(28, extra.length, true);
    header.set(nameBytes, 30);
    if (extra.length) header.set(extra, 30 + nameBytes.length);
    return header;
}

function writeCentralDirectoryHeader(rec, forceZip64) {
    const needSize64 = forceZip64 || rec.size > BigInt(UINT32_MAX);
    const needOffset64 = forceZip64 || rec.offset > BigInt(UINT32_MAX);
    const needZip64 = needSize64 || needOffset64;
    const extra = needZip64
        ? makeZip64Extra({
            uncompressedSize: needSize64 ? rec.size : null,
            compressedSize: needSize64 ? rec.size : null,
            localHeaderOffset: needOffset64 ? rec.offset : null,
        })
        : new Uint8Array(0);
    const header = new Uint8Array(46 + rec.nameBytes.length + extra.length);
    const dv = new DataView(header.buffer);
    dv.setUint32(0, 0x02014b50, true); // central file header signature
    dv.setUint16(4, needZip64 ? 45 : 20, true); // version made by
    dv.setUint16(6, needZip64 ? 45 : 20, true); // version needed
    dv.setUint16(8, 0x0800, true); // UTF-8, NO data descriptor
    dv.setUint16(10, 0, true); // STORE (0)
    dv.setUint16(12, 0, true); // mod time
    dv.setUint16(14, 0x5421, true); // mod date
    dv.setUint32(16, rec.crc >>> 0, true);
    dv.setUint32(20, needSize64 ? UINT32_MAX : Number(rec.size), true);
    dv.setUint32(24, needSize64 ? UINT32_MAX : Number(rec.size), true);
    dv.setUint16(28, rec.nameBytes.length, true);
    dv.setUint16(30, extra.length, true);
    dv.setUint16(32, 0, true); // comment length
    dv.setUint16(34, 0, true); // disk number start
    dv.setUint16(36, 0, true); // internal file attrs
    dv.setUint32(38, 0, true); // external file attrs
    dv.setUint32(42, needOffset64 ? UINT32_MAX : Number(rec.offset), true);
    header.set(rec.nameBytes, 46);
    if (extra.length) header.set(extra, 46 + rec.nameBytes.length);
    return header;
}

export function build3tzArchiveChunks(entries, options = {}) {
    const {
        requireTilesetJson = true,
        forceZip64 = false,
        crc32Fn = null,
    } = options;
    const computeCrc32 = typeof crc32Fn === 'function' ? crc32Fn : crc32;

    if (!Array.isArray(entries)) {
        throw new TypeError('build3tzArchiveChunks: entries must be an array');
    }

    const normalized = [];
    const seen = new Set();
    let tilesetEntry = null;

    for (const entry of entries) {
        const path = normalize3tzPath(entry.path);
        if (!path) continue;
        if (path === INDEX_FILENAME) continue; // always generated as the final entry
        if (seen.has(path)) {
            throw new Error(`Duplicate archive entry path: ${path}`);
        }
        seen.add(path);
        const rec = { path, data: toUint8Array(entry.data) };
        if (path === TILESET_FILENAME) tilesetEntry = rec;
        else normalized.push(rec);
    }

    if (requireTilesetJson && !tilesetEntry) {
        throw new Error(`3TZ archive must contain ${TILESET_FILENAME} at root`);
    }

    const ordered = tilesetEntry ? [tilesetEntry, ...normalized] : normalized;
    const chunks = [];
    const cdRecords = [];
    const indexRecords = [];
    let offset = 0n;

    for (const item of ordered) {
        const nameBytes = TEXT_ENCODER.encode(item.path);
        const sizeBig = BigInt(item.data.byteLength);
        const crc = computeCrc32(item.data);
        const entryNeedZip64 = forceZip64 || sizeBig > BigInt(UINT32_MAX);
        const lfh = writeLocalFileHeader(nameBytes, sizeBig, crc, entryNeedZip64);
        chunks.push(lfh, item.data);
        cdRecords.push({ path: item.path, nameBytes, size: sizeBig, crc, offset });
        indexRecords.push({ path: item.path, hash: md5(nameBytes), offset });
        offset += BigInt(lfh.byteLength) + sizeBig;
    }

    // Build and append @3dtilesIndex1@ as the final entry in both archive & CD.
    const indexBytes = build3tzIndexBuffer(indexRecords);
    const indexNameBytes = TEXT_ENCODER.encode(INDEX_FILENAME);
    const indexSizeBig = BigInt(indexBytes.byteLength);
    const indexCrc = computeCrc32(indexBytes);
    const indexNeedZip64 = forceZip64 || indexSizeBig > BigInt(UINT32_MAX);
    const indexLfh = writeLocalFileHeader(indexNameBytes, indexSizeBig, indexCrc, indexNeedZip64);
    chunks.push(indexLfh, indexBytes);
    cdRecords.push({
        path: INDEX_FILENAME,
        nameBytes: indexNameBytes,
        size: indexSizeBig,
        crc: indexCrc,
        offset,
    });
    offset += BigInt(indexLfh.byteLength) + indexSizeBig;

    const cdOffset = offset;
    let cdSize = 0n;
    for (const rec of cdRecords) {
        const cdh = writeCentralDirectoryHeader(rec, forceZip64);
        chunks.push(cdh);
        cdSize += BigInt(cdh.byteLength);
    }
    const cdEndOffset = cdOffset + cdSize;

    const totalCount = BigInt(cdRecords.length);
    const needZip64Eocd = forceZip64 ||
        totalCount > BigInt(UINT16_MAX) ||
        cdSize > BigInt(UINT32_MAX) ||
        cdOffset > BigInt(UINT32_MAX) ||
        cdRecords.some((r) => r.offset > BigInt(UINT32_MAX) || r.size > BigInt(UINT32_MAX));

    let trailerBytes = 0n;
    if (needZip64Eocd) {
        const z64 = new Uint8Array(56);
        const zdv = new DataView(z64.buffer);
        zdv.setUint32(0, 0x06064b50, true); // ZIP64 EOCD signature
        zdv.setBigUint64(4, 44n, true); // size of remaining ZIP64 EOCD record
        zdv.setUint16(12, 45, true); // version made by
        zdv.setUint16(14, 45, true); // version needed
        zdv.setUint32(16, 0, true); // disk number
        zdv.setUint32(20, 0, true); // CD disk number
        zdv.setBigUint64(24, totalCount, true);
        zdv.setBigUint64(32, totalCount, true);
        zdv.setBigUint64(40, cdSize, true);
        zdv.setBigUint64(48, cdOffset, true);
        chunks.push(z64);

        const loc = new Uint8Array(20);
        const ldv = new DataView(loc.buffer);
        ldv.setUint32(0, 0x07064b50, true); // ZIP64 EOCD locator signature
        ldv.setUint32(4, 0, true); // disk with ZIP64 EOCD
        ldv.setBigUint64(8, cdEndOffset, true);
        ldv.setUint32(16, 1, true); // total disks
        chunks.push(loc);
        trailerBytes += 76n;
    }

    const eocd = new Uint8Array(22);
    const edv = new DataView(eocd.buffer);
    edv.setUint32(0, 0x06054b50, true); // EOCD signature
    edv.setUint16(4, 0, true);
    edv.setUint16(6, 0, true);
    edv.setUint16(8, totalCount > BigInt(UINT16_MAX) ? UINT16_MAX : Number(totalCount), true);
    edv.setUint16(10, totalCount > BigInt(UINT16_MAX) ? UINT16_MAX : Number(totalCount), true);
    edv.setUint32(12, cdSize > BigInt(UINT32_MAX) ? UINT32_MAX : Number(cdSize), true);
    edv.setUint32(16, cdOffset > BigInt(UINT32_MAX) ? UINT32_MAX : Number(cdOffset), true);
    edv.setUint16(20, 0, true);
    chunks.push(eocd);
    trailerBytes += 22n;

    return {
        chunks,
        totalBytes: Number(cdEndOffset + trailerBytes),
        entryCount: cdRecords.length,
        indexBytes: indexBytes.byteLength,
        isZip64: needZip64Eocd,
    };
}

export function build3tzArchive(entries, options = {}) {
    const { chunks, totalBytes } = build3tzArchiveChunks(entries, options);
    const out = new Uint8Array(totalBytes);
    let pos = 0;
    for (let i = 0; i < chunks.length; i++) {
        out.set(chunks[i], pos);
        pos += chunks[i].byteLength;
    }
    return out;
}

function readLocalFilePayload(bytes, offset) {
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (offset + 30 > bytes.byteLength) {
        throw new Error(`Truncated local file header at offset ${offset}`);
    }
    const sig = dv.getUint32(offset, true);
    if (sig !== 0x04034b50) {
        throw new Error(`Invalid local file header signature 0x${sig.toString(16)} at offset ${offset}`);
    }
    const flags = dv.getUint16(offset + 6, true);
    const method = dv.getUint16(offset + 8, true);
    const crc = dv.getUint32(offset + 14, true);
    let compSize = BigInt(dv.getUint32(offset + 18, true));
    let uncompSize = BigInt(dv.getUint32(offset + 22, true));
    const nameLen = dv.getUint16(offset + 26, true);
    const extraLen = dv.getUint16(offset + 28, true);
    const nameStart = offset + 30;
    const extraStart = nameStart + nameLen;
    const dataOffset = extraStart + extraLen;

    if (extraLen > 0 && (compSize === BigInt(UINT32_MAX) || uncompSize === BigInt(UINT32_MAX))) {
        let p = extraStart;
        const end = extraStart + extraLen;
        while (p + 4 <= end) {
            const id = dv.getUint16(p, true);
            const sz = dv.getUint16(p + 2, true);
            p += 4;
            if (id === 0x0001) {
                let q = p;
                if (uncompSize === BigInt(UINT32_MAX) && q + 8 <= p + sz) {
                    uncompSize = dv.getBigUint64(q, true);
                    q += 8;
                }
                if (compSize === BigInt(UINT32_MAX) && q + 8 <= p + sz) {
                    compSize = dv.getBigUint64(q, true);
                }
                break;
            }
            p += sz;
        }
    }

    const sizeNum = Number(compSize);
    if (dataOffset + sizeNum > bytes.byteLength) {
        throw new Error(`Truncated local file payload at offset ${offset}`);
    }
    return {
        path: TEXT_DECODER.decode(bytes.subarray(nameStart, extraStart)),
        flags,
        method,
        crc,
        compressedSize: sizeNum,
        uncompressedSize: Number(uncompSize),
        dataOffset,
        data: bytes.subarray(dataOffset, dataOffset + sizeNum),
    };
}

export function parse3tzArchive(input) {
    const bytes = toUint8Array(input);
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const minEocd = Math.max(0, bytes.byteLength - 65557);
    let eocdOffset = -1;
    for (let i = bytes.byteLength - 22; i >= minEocd; i--) {
        if (dv.getUint32(i, true) === 0x06054b50) {
            const commentLen = dv.getUint16(i + 20, true);
            if (i + 22 + commentLen === bytes.byteLength) {
                eocdOffset = i;
                break;
            }
        }
    }
    if (eocdOffset < 0) throw new Error('Invalid ZIP/3TZ archive: EOCD not found');

    let totalEntries = BigInt(dv.getUint16(eocdOffset + 10, true));
    let cdSize = BigInt(dv.getUint32(eocdOffset + 12, true));
    let cdOffset = BigInt(dv.getUint32(eocdOffset + 16, true));
    let isZip64 = false;

    if (
        eocdOffset >= 20 &&
        dv.getUint32(eocdOffset - 20, true) === 0x07064b50
    ) {
        const z64Off = Number(dv.getBigUint64(eocdOffset - 12, true));
        if (z64Off >= 0 && z64Off + 56 <= eocdOffset - 20 && dv.getUint32(z64Off, true) === 0x06064b50) {
            isZip64 = true;
            totalEntries = dv.getBigUint64(z64Off + 32, true);
            cdSize = dv.getBigUint64(z64Off + 40, true);
            cdOffset = dv.getBigUint64(z64Off + 48, true);
        }
    }

    const entries = new Map();
    const order = [];
    let p = Number(cdOffset);
    const cdEnd = p + Number(cdSize);
    while (p < cdEnd && entries.size < Number(totalEntries)) {
        if (dv.getUint32(p, true) !== 0x02014b50) {
            throw new Error(`Invalid central directory signature at offset ${p}`);
        }
        const flags = dv.getUint16(p + 8, true);
        const method = dv.getUint16(p + 10, true);
        const crc = dv.getUint32(p + 16, true);
        let compSize = BigInt(dv.getUint32(p + 20, true));
        let uncompSize = BigInt(dv.getUint32(p + 24, true));
        const nameLen = dv.getUint16(p + 28, true);
        const extraLen = dv.getUint16(p + 30, true);
        const commentLen = dv.getUint16(p + 32, true);
        let localOffset = BigInt(dv.getUint32(p + 42, true));
        const nameStart = p + 46;
        const extraStart = nameStart + nameLen;
        const path = TEXT_DECODER.decode(bytes.subarray(nameStart, extraStart));

        if (extraLen > 0) {
            let ep = extraStart;
            const eEnd = extraStart + extraLen;
            while (ep + 4 <= eEnd) {
                const id = dv.getUint16(ep, true);
                const sz = dv.getUint16(ep + 2, true);
                ep += 4;
                if (id === 0x0001) {
                    let q = ep;
                    if (uncompSize === BigInt(UINT32_MAX) && q + 8 <= ep + sz) {
                        uncompSize = dv.getBigUint64(q, true);
                        q += 8;
                    }
                    if (compSize === BigInt(UINT32_MAX) && q + 8 <= ep + sz) {
                        compSize = dv.getBigUint64(q, true);
                        q += 8;
                    }
                    if (localOffset === BigInt(UINT32_MAX) && q + 8 <= ep + sz) {
                        localOffset = dv.getBigUint64(q, true);
                    }
                    break;
                }
                ep += sz;
            }
        }

        const local = readLocalFilePayload(bytes, Number(localOffset));
        const rec = {
            path,
            offset: Number(localOffset),
            dataOffset: local.dataOffset,
            compressedSize: Number(compSize),
            uncompressedSize: Number(uncompSize),
            crc32: crc,
            method,
            flags,
        };
        entries.set(path, rec);
        order.push(path);
        p = extraStart + extraLen + commentLen;
    }

    const indexMeta = entries.get(INDEX_FILENAME);
    let indexEntries = null;
    if (indexMeta) {
        const raw = bytes.subarray(indexMeta.dataOffset, indexMeta.dataOffset + indexMeta.compressedSize);
        if (raw.byteLength % 24 !== 0) {
            throw new Error(`Invalid ${INDEX_FILENAME} byte length ${raw.byteLength} (must be multiple of 24)`);
        }
        const idv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
        indexEntries = [];
        for (let i = 0; i < raw.byteLength; i += 24) {
            indexEntries.push({
                hash: raw.subarray(i, i + 16),
                offset: idv.getBigUint64(i + 16, true),
            });
        }
    }

    return {
        entries,
        order,
        hasIndex: !!indexMeta,
        indexLast: order.length > 0 && order[order.length - 1] === INDEX_FILENAME,
        indexEntries,
        isZip64,
    };
}

export function lookup3tzEntry(input, path) {
    const bytes = toUint8Array(input);
    const parsed = parse3tzArchive(bytes);
    if (!parsed.indexEntries) {
        throw new Error(`Archive does not contain ${INDEX_FILENAME}`);
    }
    const targetHash = md5(normalize3tzPath(path));
    let lo = 0;
    let hi = parsed.indexEntries.length - 1;
    while (lo <= hi) {
        const mid = (lo + hi) >>> 1;
        const cmp = compareMd5IndexKeys(parsed.indexEntries[mid].hash, targetHash);
        if (cmp === 0) {
            return readLocalFilePayload(bytes, Number(parsed.indexEntries[mid].offset));
        }
        if (cmp < 0) lo = mid + 1;
        else hi = mid - 1;
    }
    return null;
}

// ---------------------------------------------------------------------------
// GLB external image URI rewriter (zero orphaned bufferViews, 4-byte aligned)
// ---------------------------------------------------------------------------

function collectReferencedBufferViews(node, out) {
    if (!node || typeof node !== 'object') return;
    if (Array.isArray(node)) {
        for (let i = 0; i < node.length; i++) collectReferencedBufferViews(node[i], out);
        return;
    }
    for (const key of Object.keys(node)) {
        const val = node[key];
        if (key === 'bufferView' && typeof val === 'number') {
            out.add(val);
        } else if (val && typeof val === 'object') {
            collectReferencedBufferViews(val, out);
        }
    }
}

function remapBufferViewIndices(node, remap) {
    if (!node || typeof node !== 'object') return;
    if (Array.isArray(node)) {
        for (let i = 0; i < node.length; i++) remapBufferViewIndices(node[i], remap);
        return;
    }
    for (const key of Object.keys(node)) {
        const val = node[key];
        if (key === 'bufferView' && typeof val === 'number') {
            const next = remap.get(val);
            if (next === undefined) {
                throw new Error(`Unmapped bufferView index ${val} during GLB rewrite`);
            }
            node[key] = next;
        } else if (val && typeof val === 'object') {
            remapBufferViewIndices(val, remap);
        }
    }
}

function stripInternalExtras(node) {
    if (!node || typeof node !== 'object') return;
    if (Array.isArray(node)) {
        for (let i = 0; i < node.length; i++) stripInternalExtras(node[i]);
        return;
    }
    if (node.extras && typeof node.extras === 'object') {
        delete node.extras[EXTERNAL_URI_EXTRA];
        delete node.extras[TEX_INDEX_EXTRA];
        if (Object.keys(node.extras).length === 0) delete node.extras;
    }
    for (const key of Object.keys(node)) {
        const val = node[key];
        if (val && typeof val === 'object') stripInternalExtras(val);
    }
}

export function rewriteGlbExternalImageUris(glbInput, imageUriMap = null) {
    const glb = toUint8Array(glbInput);
    const dv = new DataView(glb.buffer, glb.byteOffset, glb.byteLength);
    if (glb.byteLength < 20 || dv.getUint32(0, true) !== 0x46546c67) {
        throw new Error('Invalid GLB header');
    }
    const version = dv.getUint32(4, true);
    if (version !== 2) throw new Error(`Unsupported GLB version ${version}`);

    let off = 12;
    const jsonLen = dv.getUint32(off, true);
    const jsonType = dv.getUint32(off + 4, true);
    if (jsonType !== 0x4e4f534a) throw new Error('GLB missing JSON chunk');
    const json = JSON.parse(TEXT_DECODER.decode(glb.subarray(off + 8, off + 8 + jsonLen)));
    off += 8 + jsonLen;

    let bin = new Uint8Array(0);
    if (off + 8 <= glb.byteLength) {
        const binLen = dv.getUint32(off, true);
        const binType = dv.getUint32(off + 4, true);
        if (binType === 0x004e4942) {
            bin = glb.subarray(off + 8, off + 8 + binLen);
        }
    }

    let rewritten = false;
    if (Array.isArray(json.images)) {
        for (let i = 0; i < json.images.length; i++) {
            const img = json.images[i];
            const mapped = imageUriMap
                ? (imageUriMap instanceof Map ? imageUriMap.get(i) : imageUriMap[i])
                : (img.extras && typeof img.extras[EXTERNAL_URI_EXTRA] === 'string' ? img.extras[EXTERNAL_URI_EXTRA] : null);
            if (mapped) {
                const uri = typeof mapped === 'string' ? mapped : mapped.uri;
                const mimeType = typeof mapped === 'string' ? img.mimeType : (mapped.mimeType || img.mimeType);
                delete img.bufferView;
                img.uri = normalize3tzPath(uri);
                if (mimeType) img.mimeType = mimeType;
                rewritten = true;
            }
        }
    }

    stripInternalExtras(json);

    let outBin = bin;
    if (rewritten && Array.isArray(json.bufferViews)) {
        const used = new Set();
        collectReferencedBufferViews(json, used);
        const remap = new Map();
        const newViews = [];
        const parts = [];
        let cursor = 0;
        for (let i = 0; i < json.bufferViews.length; i++) {
            if (!used.has(i)) continue;
            const bv = json.bufferViews[i];
            const start = bv.byteOffset || 0;
            const len = bv.byteLength || 0;
            const pad = (4 - (cursor & 3)) & 3;
            if (pad > 0) {
                parts.push(new Uint8Array(pad));
                cursor += pad;
            }
            const nextBv = { ...bv, byteOffset: cursor };
            remap.set(i, newViews.length);
            newViews.push(nextBv);
            parts.push(bin.subarray(start, start + len));
            cursor += len;
        }
        const tailPad = (4 - (cursor & 3)) & 3;
        if (tailPad > 0) {
            parts.push(new Uint8Array(tailPad));
            cursor += tailPad;
        }
        outBin = new Uint8Array(cursor);
        let p = 0;
        for (let i = 0; i < parts.length; i++) {
            outBin.set(parts[i], p);
            p += parts[i].byteLength;
        }
        remapBufferViewIndices(json, remap);
        if (newViews.length > 0) {
            json.bufferViews = newViews;
        } else {
            delete json.bufferViews;
        }
        if (Array.isArray(json.buffers) && json.buffers.length > 0) {
            if (cursor > 0) {
                json.buffers[0] = { ...json.buffers[0], byteLength: cursor };
                delete json.buffers[0].uri;
            } else {
                delete json.buffers;
            }
        }
    }

    const rawJson = TEXT_ENCODER.encode(JSON.stringify(json));
    const jsonPad = (4 - (rawJson.byteLength & 3)) & 3;
    const paddedJsonLen = rawJson.byteLength + jsonPad;
    const hasBin = outBin.byteLength > 0;
    const totalLen = 12 + 8 + paddedJsonLen + (hasBin ? 8 + outBin.byteLength : 0);
    const out = new Uint8Array(totalLen);
    const odv = new DataView(out.buffer);
    odv.setUint32(0, 0x46546c67, true);
    odv.setUint32(4, 2, true);
    odv.setUint32(8, totalLen, true);
    odv.setUint32(12, paddedJsonLen, true);
    odv.setUint32(16, 0x4e4f534a, true);
    out.set(rawJson, 20);
    for (let i = 0; i < jsonPad; i++) out[20 + rawJson.byteLength + i] = 0x20;
    if (hasBin) {
        const bOff = 20 + paddedJsonLen;
        odv.setUint32(bOff, outBin.byteLength, true);
        odv.setUint32(bOff + 4, 0x004e4942, true);
        out.set(outBin, bOff + 8);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Matrix & Bounding Box helpers
// ---------------------------------------------------------------------------

function createEmptyBounds() {
    return {
        min: [Infinity, Infinity, Infinity],
        max: [-Infinity, -Infinity, -Infinity],
    };
}

function expandBoundsPoint(b, x, y, z) {
    if (x < b.min[0]) b.min[0] = x;
    if (y < b.min[1]) b.min[1] = y;
    if (z < b.min[2]) b.min[2] = z;
    if (x > b.max[0]) b.max[0] = x;
    if (y > b.max[1]) b.max[1] = y;
    if (z > b.max[2]) b.max[2] = z;
}

function unionBounds(a, b) {
    return {
        min: [
            Math.min(a.min[0], b.min[0]),
            Math.min(a.min[1], b.min[1]),
            Math.min(a.min[2], b.min[2]),
        ],
        max: [
            Math.max(a.max[0], b.max[0]),
            Math.max(a.max[1], b.max[1]),
            Math.max(a.max[2], b.max[2]),
        ],
    };
}

function boundsDiagonal(b) {
    if (!Number.isFinite(b.min[0])) return 0;
    return Math.hypot(b.max[0] - b.min[0], b.max[1] - b.min[1], b.max[2] - b.min[2]);
}

function boundsMaxExtent(b) {
    if (!Number.isFinite(b.min[0])) return 0;
    return Math.max(b.max[0] - b.min[0], b.max[1] - b.min[1], b.max[2] - b.min[2]);
}

function boundsToBox(b, padFactor = 2e-6) {
    if (!Number.isFinite(b.min[0])) {
        return [0, 0, 0, 1e-6, 0, 0, 0, 1e-6, 0, 0, 0, 1e-6];
    }
    // Rotate glTF Y-up bounds into 3D Tiles Z-up: (x, y, z)_gltf -> (x, -z, y)_3dtiles.
    // Matches the implicit Y_UP_TO_Z_UP transform applied by 3D Tiles 1.1 loaders to glTF tiles.
    const cx = (b.min[0] + b.max[0]) * 0.5;
    const cy = -(b.min[2] + b.max[2]) * 0.5;
    const cz = (b.min[1] + b.max[1]) * 0.5;
    // Pad covers Draco/quantization rounding so every decoded vertex stays strictly inside box.
    const pad = Math.max(boundsMaxExtent(b) * padFactor, 1e-6);
    const hx = (b.max[0] - b.min[0]) * 0.5 + pad;
    const hy = (b.max[2] - b.min[2]) * 0.5 + pad;
    const hz = (b.max[1] - b.min[1]) * 0.5 + pad;
    return [cx, cy, cz, hx, 0, 0, 0, hy, 0, 0, 0, hz];
}

// Normal matrix = transpose(inverse(upper 3x3 of column-major 4x4 matrix)).
function computeNormalMatrix3(m) {
    const a00 = m[0], a01 = m[4], a02 = m[8];
    const a10 = m[1], a11 = m[5], a12 = m[9];
    const a20 = m[2], a21 = m[6], a22 = m[10];

    const c00 = a11 * a22 - a12 * a21;
    const c01 = -(a10 * a22 - a12 * a20);
    const c02 = a10 * a21 - a11 * a20;
    const c10 = -(a01 * a22 - a02 * a21);
    const c11 = a00 * a22 - a02 * a20;
    const c12 = -(a00 * a21 - a01 * a20);
    const c20 = a01 * a12 - a02 * a11;
    const c21 = -(a00 * a12 - a02 * a10);
    const c22 = a00 * a11 - a01 * a10;

    const det = a00 * c00 + a01 * c01 + a02 * c02;
    if (Math.abs(det) < 1e-20) {
        return { det: 1, m: [1, 0, 0, 0, 1, 0, 0, 0, 1] };
    }
    const inv = 1 / det;
    // Row-major transpose of cofactor/det = cofactor/det laid out per row:
    return {
        det,
        m: [
            c00 * inv, c01 * inv, c02 * inv,
            c10 * inv, c11 * inv, c12 * inv,
            c20 * inv, c21 * inv, c22 * inv,
        ],
    };
}

// ---------------------------------------------------------------------------
// Source document extraction (world-space primitives + textures)
// ---------------------------------------------------------------------------

function resolveTextureBytes(tex, texIndex, ktx2Map) {
    const extras = tex.getExtras ? tex.getExtras() : null;
    const keyedIdx = extras && typeof extras[TEX_INDEX_EXTRA] === 'number' ? extras[TEX_INDEX_EXTRA] : null;
    const lookupKeys = keyedIdx !== null ? [keyedIdx, texIndex] : [texIndex];
    if (ktx2Map) {
        for (const k of lookupKeys) {
            if (ktx2Map instanceof Map && ktx2Map.has(k)) {
                const raw = toUint8Array(ktx2Map.get(k));
                const mime = detectImageMimeType(raw) || 'image/ktx2';
                return { bytes: raw, mimeType: mime, isKtx2: mime === 'image/ktx2' };
            }
            if (!(ktx2Map instanceof Map) && Object.prototype.hasOwnProperty.call(ktx2Map, k)) {
                const raw = toUint8Array(ktx2Map[k]);
                const mime = detectImageMimeType(raw) || 'image/ktx2';
                return { bytes: raw, mimeType: mime, isKtx2: mime === 'image/ktx2' };
            }
        }
    }
    const img = tex.getImage();
    if (!img) return null;
    const raw = toUint8Array(img);
    const mime = detectImageMimeType(raw) || tex.getMimeType() || 'application/octet-stream';
    return { bytes: raw, mimeType: mime, isKtx2: mime === 'image/ktx2' };
}

function captureTextureInfo(info, texIdMap) {
    if (!info) return null;
    return {
        texCoord: info.getTexCoord ? info.getTexCoord() : 0,
        wrapS: info.getWrapS ? info.getWrapS() : 10497,
        wrapT: info.getWrapT ? info.getWrapT() : 10497,
        magFilter: info.getMagFilter ? info.getMagFilter() : null,
        minFilter: info.getMinFilter ? info.getMinFilter() : null,
    };
}

function applyTextureInfo(info, saved) {
    if (!info || !saved) return;
    if (saved.texCoord && info.setTexCoord) info.setTexCoord(saved.texCoord);
    if (saved.wrapS && info.setWrapS) info.setWrapS(saved.wrapS);
    if (saved.wrapT && info.setWrapT) info.setWrapT(saved.wrapT);
    if (saved.magFilter && info.setMagFilter) info.setMagFilter(saved.magFilter);
    if (saved.minFilter && info.setMinFilter) info.setMinFilter(saved.minFilter);
}

function isIdentityMatrix4(m) {
    return (
        m[0] === 1 && m[1] === 0 && m[2] === 0 && m[3] === 0 &&
        m[4] === 0 && m[5] === 1 && m[6] === 0 && m[7] === 0 &&
        m[8] === 0 && m[9] === 0 && m[10] === 1 && m[11] === 0 &&
        m[12] === 0 && m[13] === 0 && m[14] === 0 && m[15] === 1
    );
}

function copyFloat32VecAttr(attr, vertCount, elemSize) {
    const arr = attr.getArray();
    const isNorm = attr.getNormalized ? attr.getNormalized() : false;
    if (arr instanceof Float32Array && !isNorm && arr.length >= vertCount * elemSize) {
        return arr.subarray(0, vertCount * elemSize);
    }
    const out = new Float32Array(vertCount * elemSize);
    const tmp = new Array(elemSize);
    for (let i = 0; i < vertCount; i++) {
        attr.getElement(i, tmp);
        const o = i * elemSize;
        for (let c = 0; c < elemSize; c++) out[o + c] = tmp[c];
    }
    return out;
}

/**
 * The source model's author, licence and so on, for the tileset's `asset`.
 * A tileset has no `copyright` of its own, so that goes in `extras` as well.
 */
function sourceCredits(document) {
    const { copyright, extras } = document.getRoot().getAsset();
    const credits = { ...(copyright ? { copyright } : {}), ...extras };
    return Object.keys(credits).length > 0 ? { extras: credits } : {};
}

function extractSourceScene(document, ktx2Map) {
    const root = document.getRoot();
    const textures = [];
    const texIdMap = new Map();
    const texByHash = new Map();

    root.listTextures().forEach((tex, texIndex) => {
        const resolved = resolveTextureBytes(tex, texIndex, ktx2Map);
        if (!resolved || resolved.bytes.byteLength === 0) return;
        // Deduplicate identical texture payloads (zero duplicate KTX2 files in .3tz!).
        const keyBytes = md5(resolved.bytes);
        let keyHex = '';
        for (let i = 0; i < 16; i++) keyHex += keyBytes[i].toString(16).padStart(2, '0');
        let id = texByHash.get(keyHex);
        if (id === undefined) {
            id = textures.length;
            const ext = mimeToExt(resolved.mimeType);
            textures.push({
                id,
                name: tex.getName() || `tex_${id}`,
                mimeType: resolved.mimeType,
                isKtx2: resolved.isKtx2,
                ext,
                uri: `textures/tex_${id}.${ext}`,
                bytes: resolved.bytes,
            });
            texByHash.set(keyHex, id);
        }
        texIdMap.set(tex, id);
    });

    const materials = [];
    const matIdMap = new Map();
    const captureMat = (mat) => {
        if (!mat) return -1;
        if (matIdMap.has(mat)) return matIdMap.get(mat);
        const getTexSlot = (tex, info) => {
            if (!tex || !texIdMap.has(tex)) return null;
            return { texId: texIdMap.get(tex), info: captureTextureInfo(info, texIdMap) };
        };
        const exts = mat.listExtensions ? mat.listExtensions() : [];
        const hasUnlit = exts.some((e) => e.extensionName === 'KHR_materials_unlit');
        const id = materials.length;
        materials.push({
            id,
            name: mat.getName ? mat.getName() : `mat_${id}`,
            baseColorFactor: mat.getBaseColorFactor ? mat.getBaseColorFactor() : [1, 1, 1, 1],
            metallicFactor: mat.getMetallicFactor ? mat.getMetallicFactor() : 0,
            roughnessFactor: mat.getRoughnessFactor ? mat.getRoughnessFactor() : 1,
            emissiveFactor: mat.getEmissiveFactor ? mat.getEmissiveFactor() : [0, 0, 0],
            alphaMode: mat.getAlphaMode ? mat.getAlphaMode() : 'OPAQUE',
            alphaCutoff: mat.getAlphaCutoff ? mat.getAlphaCutoff() : 0.5,
            doubleSided: mat.getDoubleSided ? mat.getDoubleSided() : false,
            unlit: hasUnlit,
            baseColorTexture: getTexSlot(mat.getBaseColorTexture?.(), mat.getBaseColorTextureInfo?.()),
            normalTexture: getTexSlot(mat.getNormalTexture?.(), mat.getNormalTextureInfo?.()),
            normalScale: mat.getNormalScale ? mat.getNormalScale() : 1,
            metallicRoughnessTexture: getTexSlot(mat.getMetallicRoughnessTexture?.(), mat.getMetallicRoughnessTextureInfo?.()),
            occlusionTexture: getTexSlot(mat.getOcclusionTexture?.(), mat.getOcclusionTextureInfo?.()),
            occlusionStrength: mat.getOcclusionStrength ? mat.getOcclusionStrength() : 1,
            emissiveTexture: getTexSlot(mat.getEmissiveTexture?.(), mat.getEmissiveTextureInfo?.()),
        });
        matIdMap.set(mat, id);
        return id;
    };

    const prims = [];
    const seenPrims = new Set();
    let totalTris = 0;

    for (const node of root.listNodes()) {
        const mesh = node.getMesh();
        if (!mesh) continue;
        const m = node.getWorldMatrix();
        const isIdentity = isIdentityMatrix4(m);
        const { det, m: nm } = isIdentity ? { det: 1, m: null } : computeNormalMatrix3(m);
        const flipWinding = det < 0;

        for (const prim of mesh.listPrimitives()) {
            if (seenPrims.has(prim)) continue;
            seenPrims.add(prim);
            if (prim.getMode && prim.getMode() !== 4) continue; // TRIANGLES only
            const posAttr = prim.getAttribute('POSITION');
            if (!posAttr) continue;

            const vertCount = posAttr.getCount();
            const pt = [0, 0, 0];
            let positions;
            if (isIdentity) {
                positions = copyFloat32VecAttr(posAttr, vertCount, 3);
            } else {
                positions = new Float32Array(vertCount * 3);
                for (let i = 0; i < vertCount; i++) {
                    posAttr.getElement(i, pt);
                    const x = pt[0], y = pt[1], z = pt[2];
                    const o = i * 3;
                    positions[o] = m[0] * x + m[4] * y + m[8] * z + m[12];
                    positions[o + 1] = m[1] * x + m[5] * y + m[9] * z + m[13];
                    positions[o + 2] = m[2] * x + m[6] * y + m[10] * z + m[14];
                }
            }

            const nrmAttr = prim.getAttribute('NORMAL');
            let normals = null;
            if (nrmAttr && nrmAttr.getCount() === vertCount) {
                if (isIdentity) {
                    normals = copyFloat32VecAttr(nrmAttr, vertCount, 3);
                } else {
                    normals = new Float32Array(vertCount * 3);
                    for (let i = 0; i < vertCount; i++) {
                        nrmAttr.getElement(i, pt);
                        const nx = nm[0] * pt[0] + nm[1] * pt[1] + nm[2] * pt[2];
                        const ny = nm[3] * pt[0] + nm[4] * pt[1] + nm[5] * pt[2];
                        const nz = nm[6] * pt[0] + nm[7] * pt[1] + nm[8] * pt[2];
                        const l = Math.hypot(nx, ny, nz) || 1;
                        const o = i * 3;
                        normals[o] = nx / l;
                        normals[o + 1] = ny / l;
                        normals[o + 2] = nz / l;
                    }
                }
            }

            const uv0Attr = prim.getAttribute('TEXCOORD_0');
            let uv0 = null;
            if (uv0Attr && uv0Attr.getCount() === vertCount) {
                uv0 = copyFloat32VecAttr(uv0Attr, vertCount, 2);
            }

            const uv1Attr = prim.getAttribute('TEXCOORD_1');
            let uv1 = null;
            if (uv1Attr && uv1Attr.getCount() === vertCount) {
                uv1 = copyFloat32VecAttr(uv1Attr, vertCount, 2);
            }

            const colAttr = prim.getAttribute('COLOR_0');
            let colors = null;
            let colorSize = 0;
            if (colAttr && colAttr.getCount() === vertCount) {
                colorSize = colAttr.getElementSize();
                colors = copyFloat32VecAttr(colAttr, vertCount, colorSize);
            }

            const idxAttr = prim.getIndices();
            let indices;
            if (idxAttr) {
                const rawIdx = idxAttr.getArray();
                const usable = Math.floor(rawIdx.length / 3) * 3;
                indices = new Uint32Array(usable);
                if (flipWinding) {
                    for (let i = 0; i < usable; i += 3) {
                        indices[i] = rawIdx[i];
                        indices[i + 1] = rawIdx[i + 2];
                        indices[i + 2] = rawIdx[i + 1];
                    }
                } else {
                    for (let i = 0; i < usable; i++) indices[i] = rawIdx[i];
                }
            } else {
                const usable = Math.floor(vertCount / 3) * 3;
                indices = new Uint32Array(usable);
                if (flipWinding) {
                    for (let i = 0; i < usable; i += 3) {
                        indices[i] = i;
                        indices[i + 1] = i + 2;
                        indices[i + 2] = i + 1;
                    }
                } else {
                    for (let i = 0; i < usable; i++) indices[i] = i;
                }
            }

            const triCount = indices.length / 3;
            if (triCount === 0) continue;

            prims.push({
                primIndex: prims.length,
                materialId: captureMat(prim.getMaterial ? prim.getMaterial() : null),
                positions,
                normals,
                uv0,
                uv1,
                colors,
                colorSize,
                indices,
                vertCount,
                triCount,
            });
            totalTris += triCount;
        }
    }

    return { textures, materials, prims, totalTris };
}

// ---------------------------------------------------------------------------
// Iterative Hoare quickselect BVH spatial partitioner (longest centroid axis)
// ---------------------------------------------------------------------------

function quickselect(order, keys, left, right, k) {
    while (left < right) {
        const mid = (left + right) >>> 1;
        const pivotVal = keys[order[mid]];
        let i = left;
        let j = right;
        while (i <= j) {
            while (keys[order[i]] < pivotVal) i++;
            while (keys[order[j]] > pivotVal) j--;
            if (i <= j) {
                const tmp = order[i];
                order[i] = order[j];
                order[j] = tmp;
                i++;
                j--;
            }
        }
        if (k <= j) right = j;
        else if (k >= i) left = i;
        else break;
    }
}

// 30-bit 3D Morton code (Z-order space-filling curve) helpers for O(N) LBVH partitioning.
function expandBits10(v) {
    let x = v & 0x3ff;
    x = (x | (x << 16)) & 0x030000ff;
    x = (x | (x << 8)) & 0x0300f00f;
    x = (x | (x << 4)) & 0x030c30c3;
    x = (x | (x << 2)) & 0x09249249;
    return x >>> 0;
}

// 3-pass 10-bit LSD radix sort (strictly O(N), branchless, zero recursion).
function radixSortMorton30(order, codes, count) {
    let src = order;
    let dst = new Uint32Array(count);
    const hist = new Uint32Array(1024);

    for (let shift = 0; shift < 30; shift += 10) {
        hist.fill(0);
        for (let i = 0; i < count; i++) {
            hist[(codes[src[i]] >>> shift) & 0x3ff]++;
        }
        let sum = 0;
        for (let b = 0; b < 1024; b++) {
            const c = hist[b];
            hist[b] = sum;
            sum += c;
        }
        for (let i = 0; i < count; i++) {
            const idx = src[i];
            const bucket = (codes[idx] >>> shift) & 0x3ff;
            dst[hist[bucket]++] = idx;
        }
        const tmp = src;
        src = dst;
        dst = tmp;
    }
    // 3 passes (odd): `src` holds the sorted result in the newly allocated buffer.
    return src;
}

// Karras LBVH binary split: finds the exact highest differing Morton bit boundary inside [start, end).
function findMortonSplit(order, codes, start, end) {
    const first = codes[order[start]];
    const last = codes[order[end - 1]];
    if (first === last) return (start + end) >>> 1;
    const commonPrefix = Math.clz32(first ^ last);
    let lo = start;
    let hi = end - 1;
    while (hi - lo > 1) {
        const mid = (lo + hi) >>> 1;
        if (Math.clz32(first ^ codes[order[mid]]) > commonPrefix) lo = mid;
        else hi = mid;
    }
    return hi;
}

function buildSpatialBvh(scene, { maxLeafTriangles, maxDepth, minSplitTriangles, branchFactor = 4, partitioner = 'quickselect' }) {
    const totalTris = scene.totalTris;
    let triOrder = new Uint32Array(totalTris);
    const triPrim = scene.prims.length <= 65535
        ? new Uint16Array(totalTris)
        : new Uint32Array(totalTris);
    const triLocal = new Uint32Array(totalTris);
    const cx = new Float32Array(totalTris);
    const cy = new Float32Array(totalTris);
    const cz = new Float32Array(totalTris);

    let gMinX = Infinity, gMinY = Infinity, gMinZ = Infinity;
    let gMaxX = -Infinity, gMaxY = -Infinity, gMaxZ = -Infinity;
    const trackGlobalBounds = partitioner === 'morton';
    let t = 0;
    for (const p of scene.prims) {
        const pos = p.positions;
        const idx = p.indices;
        const pIdx = p.primIndex;
        for (let lt = 0; lt < p.triCount; lt++) {
            const o = lt * 3;
            const i0 = idx[o] * 3;
            const i1 = idx[o + 1] * 3;
            const i2 = idx[o + 2] * 3;
            const mx = (pos[i0] + pos[i1] + pos[i2]) * (1 / 3);
            const my = (pos[i0 + 1] + pos[i1 + 1] + pos[i2 + 1]) * (1 / 3);
            const mz = (pos[i0 + 2] + pos[i1 + 2] + pos[i2 + 2]) * (1 / 3);
            triOrder[t] = t;
            triPrim[t] = pIdx;
            triLocal[t] = lt;
            cx[t] = mx;
            cy[t] = my;
            cz[t] = mz;
            if (trackGlobalBounds) {
                if (mx < gMinX) gMinX = mx;
                if (my < gMinY) gMinY = my;
                if (mz < gMinZ) gMinZ = mz;
                if (mx > gMaxX) gMaxX = mx;
                if (my > gMaxY) gMaxY = my;
                if (mz > gMaxZ) gMaxZ = mz;
            }
            t++;
        }
    }

    const targetBranch = Math.max(2, Math.min(8, Math.round(branchFactor || 2)));

    if (partitioner === 'morton') {
        const spanX = gMaxX - gMinX;
        const spanY = gMaxY - gMinY;
        const spanZ = gMaxZ - gMinZ;
        let codes = null;
        if (Math.max(spanX, spanY, spanZ) > 1e-12 && totalTris > maxLeafTriangles) {
            const sx = spanX > 1e-12 ? 1023 / spanX : 0;
            const sy = spanY > 1e-12 ? 1023 / spanY : 0;
            const sz = spanZ > 1e-12 ? 1023 / spanZ : 0;
            codes = new Uint32Array(totalTris);
            for (let i = 0; i < totalTris; i++) {
                const ix = Math.min(1023, Math.max(0, ((cx[i] - gMinX) * sx) | 0));
                const iy = Math.min(1023, Math.max(0, ((cy[i] - gMinY) * sy) | 0));
                const iz = Math.min(1023, Math.max(0, ((cz[i] - gMinZ) * sz) | 0));
                codes[i] = expandBits10(ix) | (expandBits10(iy) << 1) | (expandBits10(iz) << 2);
            }
            triOrder = radixSortMorton30(triOrder, codes, totalTris);
        }

        // Karras bit-boundary k-way split: avoids Z-order discontinuities AND coalesces tiny siblings
        // so boxes stay super tight while leaves stay balanced and <= maxLeafTriangles.
        const partitionMortonKWay = (start, end, k) => {
            const ranges = [{ start, end }];
            while (ranges.length < k) {
                let bestIdx = -1;
                let bestCount = minSplitTriangles - 1;
                for (let i = 0; i < ranges.length; i++) {
                    const c = ranges[i].end - ranges[i].start;
                    if (c > bestCount) {
                        bestCount = c;
                        bestIdx = i;
                    }
                }
                if (bestIdx < 0) break;
                const r = ranges[bestIdx];
                const mid = codes ? findMortonSplit(triOrder, codes, r.start, r.end) : ((r.start + r.end) >>> 1);
                if (mid <= r.start || mid >= r.end) break;
                ranges.splice(bestIdx, 1, { start: r.start, end: mid }, { start: mid, end: r.end });
            }
            // Coalesce adjacent tiny ranges whose merged size still fits within maxLeafTriangles.
            const minBalanced = Math.max(minSplitTriangles, Math.floor(maxLeafTriangles * 0.2));
            for (let i = 0; i < ranges.length - 1; ) {
                const a = ranges[i];
                const b = ranges[i + 1];
                const aCount = a.end - a.start;
                const bCount = b.end - b.start;
                if ((aCount < minBalanced || bCount < minBalanced) && aCount + bCount <= maxLeafTriangles) {
                    ranges.splice(i, 2, { start: a.start, end: b.end });
                    if (i > 0) i--;
                } else {
                    i++;
                }
            }
            return ranges;
        };

        const splitMorton = (start, end, depth, name) => {
            const count = end - start;
            if (count <= maxLeafTriangles || depth >= maxDepth || count < minSplitTriangles) {
                return { name, depth, isLeaf: true, start, end, triCount: count, children: [] };
            }
            const k = Math.min(targetBranch, Math.max(2, Math.ceil(count / maxLeafTriangles)));
            const ranges = partitionMortonKWay(start, end, k);
            if (ranges.length <= 1) {
                return { name, depth, isLeaf: true, start, end, triCount: count, children: [] };
            }
            // Also collapse adjacent tiny child leaves inside the returned node.
            const children = ranges.map((r, i) => splitMorton(r.start, r.end, depth + 1, `${name}_${i}`));
            const merged = [];
            for (let i = 0; i < children.length; i++) {
                const ch = children[i];
                const prev = merged.length > 0 ? merged[merged.length - 1] : null;
                if (
                    prev &&
                    prev.isLeaf &&
                    ch.isLeaf &&
                    prev.triCount + ch.triCount <= maxLeafTriangles &&
                    (prev.triCount < minSplitTriangles * 4 || ch.triCount < minSplitTriangles * 4)
                ) {
                    prev.end = ch.end;
                    prev.triCount = prev.end - prev.start;
                } else {
                    merged.push(ch);
                }
            }
            for (let i = 0; i < merged.length; i++) merged[i].name = `${name}_${i}`;
            if (merged.length === 1) {
                return { name, depth, isLeaf: merged[0].isLeaf, start, end, triCount: count, children: merged[0].children };
            }
            return { name, depth, isLeaf: false, start, end, triCount: count, children: merged };
        };

        const root = splitMorton(0, totalTris, 0, 'r');
        return { root, triOrder, triPrim, triLocal };
    }

    const axes = [cx, cy, cz];

    // Partition [start, end) into up to `k` spatially compact sub-ranges by recursively
    // bisecting the largest sub-range along its own longest centroid axis (k-d median split).
    const partitionKWay = (start, end, k) => {
        const ranges = [{ start, end }];
        while (ranges.length < k) {
            let bestIdx = -1;
            let bestCount = minSplitTriangles - 1;
            for (let i = 0; i < ranges.length; i++) {
                const c = ranges[i].end - ranges[i].start;
                if (c > bestCount) {
                    bestCount = c;
                    bestIdx = i;
                }
            }
            if (bestIdx < 0) break;
            const r = ranges[bestIdx];
            let minX = Infinity, minY = Infinity, minZ = Infinity;
            let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
            for (let i = r.start; i < r.end; i++) {
                const ti = triOrder[i];
                const x = cx[ti], y = cy[ti], z = cz[ti];
                if (x < minX) minX = x;
                if (y < minY) minY = y;
                if (z < minZ) minZ = z;
                if (x > maxX) maxX = x;
                if (y > maxY) maxY = y;
                if (z > maxZ) maxZ = z;
            }
            const dx = maxX - minX;
            const dy = maxY - minY;
            const dz = maxZ - minZ;
            if (Math.max(dx, dy, dz) <= 1e-12) break;
            const axis = dx >= dy && dx >= dz ? 0 : (dy >= dz ? 1 : 2);
            const mid = (r.start + r.end) >>> 1;
            quickselect(triOrder, axes[axis], r.start, r.end - 1, mid);
            if (mid <= r.start || mid >= r.end) break;
            ranges.splice(bestIdx, 1, { start: r.start, end: mid }, { start: mid, end: r.end });
        }
        return ranges;
    };

    const split = (start, end, depth, name) => {
        const count = end - start;
        if (count <= maxLeafTriangles || depth >= maxDepth || count < minSplitTriangles) {
            return { name, depth, isLeaf: true, start, end, triCount: count, children: [] };
        }
        const k = Math.min(targetBranch, Math.max(2, Math.ceil(count / maxLeafTriangles)));
        const ranges = partitionKWay(start, end, k);
        if (ranges.length <= 1) {
            return { name, depth, isLeaf: true, start, end, triCount: count, children: [] };
        }
        const children = ranges.map((r, i) => split(r.start, r.end, depth + 1, `${name}_${i}`));
        return { name, depth, isLeaf: false, start, end, triCount: count, children };
    };

    const root = split(0, totalTris, 0, 'r');
    return { root, triOrder, triPrim, triLocal };
}

// ---------------------------------------------------------------------------
// Tile geometry extraction, merging & HLOD simplification
// ---------------------------------------------------------------------------

export function computeGeometryBounds(primSlices) {
    const b = createEmptyBounds();
    for (let s = 0; s < primSlices.length; s++) {
        const pos = primSlices[s].positions;
        for (let i = 0; i < pos.length; i += 3) {
            expandBoundsPoint(b, pos[i], pos[i + 1], pos[i + 2]);
        }
    }
    return b;
}

export function countSliceTriangles(primSlices) {
    let total = 0;
    for (let i = 0; i < primSlices.length; i++) total += primSlices[i].indices.length / 3;
    return total;
}

function extractLeafSlices(scene, bvh, leaf, remapScratch) {
    const buckets = new Map();
    const { triOrder, triPrim, triLocal } = bvh;
    for (let i = leaf.start; i < leaf.end; i++) {
        const ti = triOrder[i];
        const pIdx = triPrim[ti];
        let list = buckets.get(pIdx);
        if (!list) {
            list = [];
            buckets.set(pIdx, list);
        }
        list.push(triLocal[ti]);
    }

    const slices = [];
    const sortedPrimIds = Array.from(buckets.keys()).sort((a, b) => a - b);
    for (const pIdx of sortedPrimIds) {
        const src = scene.prims[pIdx];
        const tris = buckets.get(pIdx);
        let remap = remapScratch.get(pIdx);
        if (!remap) {
            remap = new Int32Array(src.vertCount);
            remap.fill(-1);
            remapScratch.set(pIdx, remap);
        }
        const usedVerts = [];
        const outIdx = new Uint32Array(tris.length * 3);
        const sIdx = src.indices;
        for (let t = 0; t < tris.length; t++) {
            const so = tris[t] * 3;
            const doff = t * 3;
            for (let k = 0; k < 3; k++) {
                const sv = sIdx[so + k];
                let lv = remap[sv];
                if (lv === -1) {
                    lv = usedVerts.length;
                    remap[sv] = lv;
                    usedVerts.push(sv);
                }
                outIdx[doff + k] = lv;
            }
        }

        const n = usedVerts.length;
        const positions = new Float32Array(n * 3);
        const normals = src.normals ? new Float32Array(n * 3) : null;
        const uv0 = src.uv0 ? new Float32Array(n * 2) : null;
        const uv1 = src.uv1 ? new Float32Array(n * 2) : null;
        const colors = src.colors ? new Float32Array(n * src.colorSize) : null;

        for (let i = 0; i < n; i++) {
            const sv = usedVerts[i];
            const s3 = sv * 3;
            const d3 = i * 3;
            positions[d3] = src.positions[s3];
            positions[d3 + 1] = src.positions[s3 + 1];
            positions[d3 + 2] = src.positions[s3 + 2];
            if (normals) {
                normals[d3] = src.normals[s3];
                normals[d3 + 1] = src.normals[s3 + 1];
                normals[d3 + 2] = src.normals[s3 + 2];
            }
            if (uv0) {
                const s2 = sv * 2;
                const d2 = i * 2;
                uv0[d2] = src.uv0[s2];
                uv0[d2 + 1] = src.uv0[s2 + 1];
            }
            if (uv1) {
                const s2 = sv * 2;
                const d2 = i * 2;
                uv1[d2] = src.uv1[s2];
                uv1[d2 + 1] = src.uv1[s2 + 1];
            }
            if (colors) {
                const cs = src.colorSize;
                const sc = sv * cs;
                const dc = i * cs;
                for (let c = 0; c < cs; c++) colors[dc + c] = src.colors[sc + c];
            }
            remap[sv] = -1; // O(localVerts) reset!
        }

        slices.push({
            primIndex: pIdx,
            materialId: src.materialId,
            positions,
            normals,
            uv0,
            uv1,
            colors,
            colorSize: src.colorSize,
            indices: outIdx,
        });
    }
    return slices;
}

function mergeChildSlices(childSliceArrays) {
    const byPrim = new Map();
    for (const arr of childSliceArrays) {
        for (const s of arr) {
            let group = byPrim.get(s.primIndex);
            if (!group) {
                group = [];
                byPrim.set(s.primIndex, group);
            }
            group.push(s);
        }
    }

    const merged = [];
    const sortedPrimIds = Array.from(byPrim.keys()).sort((a, b) => a - b);
    for (const pIdx of sortedPrimIds) {
        const group = byPrim.get(pIdx);
        if (group.length === 1) {
            merged.push(group[0]);
            continue;
        }
        const first = group[0];
        let totalVerts = 0;
        let totalIdx = 0;
        const hasNormals = group.every((g) => g.normals !== null);
        const hasUv0 = group.every((g) => g.uv0 !== null);
        const hasUv1 = group.every((g) => g.uv1 !== null);
        const hasColors = group.every((g) => g.colors !== null && g.colorSize === first.colorSize);
        for (const g of group) {
            totalVerts += g.positions.length / 3;
            totalIdx += g.indices.length;
        }
        const positions = new Float32Array(totalVerts * 3);
        const normals = hasNormals ? new Float32Array(totalVerts * 3) : null;
        const uv0 = hasUv0 ? new Float32Array(totalVerts * 2) : null;
        const uv1 = hasUv1 ? new Float32Array(totalVerts * 2) : null;
        const colors = hasColors ? new Float32Array(totalVerts * first.colorSize) : null;
        const indices = new Uint32Array(totalIdx);

        let vOff = 0;
        let iOff = 0;
        for (const g of group) {
            const vCount = g.positions.length / 3;
            positions.set(g.positions, vOff * 3);
            if (normals) normals.set(g.normals, vOff * 3);
            if (uv0) uv0.set(g.uv0, vOff * 2);
            if (uv1) uv1.set(g.uv1, vOff * 2);
            if (colors) colors.set(g.colors, vOff * first.colorSize);
            for (let i = 0; i < g.indices.length; i++) {
                indices[iOff + i] = g.indices[i] + vOff;
            }
            vOff += vCount;
            iOff += g.indices.length;
        }

        merged.push({
            primIndex: pIdx,
            materialId: first.materialId,
            positions,
            normals,
            uv0,
            uv1,
            colors,
            colorSize: hasColors ? first.colorSize : 0,
            indices,
        });
    }
    return merged;
}

function compactSlice(slice, newIndices) {
    const vertCount = slice.positions.length / 3;
    const remap = new Int32Array(vertCount);
    remap.fill(-1);
    const usedVerts = [];
    const outIdx = new Uint32Array(newIndices.length);
    for (let i = 0; i < newIndices.length; i++) {
        const sv = newIndices[i];
        let lv = remap[sv];
        if (lv === -1) {
            lv = usedVerts.length;
            remap[sv] = lv;
            usedVerts.push(sv);
        }
        outIdx[i] = lv;
    }

    const n = usedVerts.length;
    const positions = new Float32Array(n * 3);
    const normals = slice.normals ? new Float32Array(n * 3) : null;
    const uv0 = slice.uv0 ? new Float32Array(n * 2) : null;
    const uv1 = slice.uv1 ? new Float32Array(n * 2) : null;
    const colors = slice.colors ? new Float32Array(n * slice.colorSize) : null;

    for (let i = 0; i < n; i++) {
        const sv = usedVerts[i];
        const s3 = sv * 3;
        const d3 = i * 3;
        positions[d3] = slice.positions[s3];
        positions[d3 + 1] = slice.positions[s3 + 1];
        positions[d3 + 2] = slice.positions[s3 + 2];
        if (normals) {
            normals[d3] = slice.normals[s3];
            normals[d3 + 1] = slice.normals[s3 + 1];
            normals[d3 + 2] = slice.normals[s3 + 2];
        }
        if (uv0) {
            const s2 = sv * 2;
            const d2 = i * 2;
            uv0[d2] = slice.uv0[s2];
            uv0[d2 + 1] = slice.uv0[s2 + 1];
        }
        if (uv1) {
            const s2 = sv * 2;
            const d2 = i * 2;
            uv1[d2] = slice.uv1[s2];
            uv1[d2 + 1] = slice.uv1[s2 + 1];
        }
        if (colors) {
            const cs = slice.colorSize;
            const sc = sv * cs;
            const dc = i * cs;
            for (let c = 0; c < cs; c++) colors[dc + c] = slice.colors[sc + c];
        }
    }

    return {
        primIndex: slice.primIndex,
        materialId: slice.materialId,
        positions,
        normals,
        uv0,
        uv1,
        colors,
        colorSize: slice.colorSize,
        indices: outIdx,
    };
}

export function simplifySlices(primSlices, targetTris, { MeshoptSimplifier, errorLimit = 0.05 }) {
    const initialTris = countSliceTriangles(primSlices);
    if (initialTris <= targetTris || !MeshoptSimplifier) {
        return { slices: primSlices, before: initialTris, after: initialTris, relError: 0, worldError: 0 };
    }

    const bounds = computeGeometryBounds(primSlices);
    const extent = boundsMaxExtent(bounds) || 1;
    const targetIdxCount = Math.max(3, Math.floor(targetTris) * 3);
    const limits = errorLimit > 0.02 ? [0.01, 0.02, errorLimit] : [errorLimit];

    // Single-primitive fast path
    if (primSlices.length === 1) {
        const s = primSlices[0];
        let result = s.indices;
        let relError = 0;
        const useAttrs = s.uv0 !== null && typeof MeshoptSimplifier.simplifyWithAttributes === 'function';
        for (let a = 0; a < limits.length; a++) {
            if (useAttrs) {
                [result, relError] = MeshoptSimplifier.simplifyWithAttributes(
                    s.indices,
                    s.positions,
                    3,
                    s.uv0,
                    2,
                    [0.5, 0.5],
                    null,
                    Math.min(targetIdxCount, s.indices.length),
                    limits[a],
                    ['LockBorder', 'Permissive']
                );
            } else {
                [result, relError] = MeshoptSimplifier.simplify(
                    s.indices,
                    s.positions,
                    3,
                    Math.min(targetIdxCount, s.indices.length),
                    limits[a],
                    ['LockBorder', 'Permissive']
                );
            }
            if (result.length <= targetIdxCount) break;
        }
        const out = result.length > 0 ? [compactSlice(s, result)] : primSlices;
        const after = countSliceTriangles(out);
        return { slices: out, before: initialTris, after, relError, worldError: relError * extent };
    }

    // Multi-primitive joint simplification (prevents cross-material collapses).
    let totalVerts = 0;
    let totalIdx = 0;
    for (const s of primSlices) {
        totalVerts += s.positions.length / 3;
        totalIdx += s.indices.length;
    }
    const positions = new Float32Array(totalVerts * 3);
    const attrs = new Float32Array(totalVerts * 3);
    const indices = new Uint32Array(totalIdx);
    const owner = new Uint32Array(totalVerts);
    const baseVertex = new Uint32Array(primSlices.length);

    let vOff = 0;
    let iOff = 0;
    for (let k = 0; k < primSlices.length; k++) {
        const s = primSlices[k];
        const vCount = s.positions.length / 3;
        baseVertex[k] = vOff;
        positions.set(s.positions, vOff * 3);
        for (let i = 0; i < vCount; i++) {
            const ao = (vOff + i) * 3;
            if (s.uv0) {
                attrs[ao] = s.uv0[i * 2];
                attrs[ao + 1] = s.uv0[i * 2 + 1];
            }
            attrs[ao + 2] = k;
            owner[vOff + i] = k;
        }
        for (let i = 0; i < s.indices.length; i++) {
            indices[iOff + i] = s.indices[i] + vOff;
        }
        vOff += vCount;
        iOff += s.indices.length;
    }

    let result = indices;
    let relError = 0;
    for (let a = 0; a < limits.length; a++) {
        [result, relError] = MeshoptSimplifier.simplifyWithAttributes(
            indices,
            positions,
            3,
            attrs,
            3,
            [0.5, 0.5, 100],
            null,
            Math.min(targetIdxCount, indices.length),
            limits[a],
            ['LockBorder', 'Permissive']
        );
        if (result.length <= targetIdxCount) break;
    }

    // Count per-slice output indices first for pre-sized Uint32Array scatter.
    const counts = new Uint32Array(primSlices.length);
    for (let t = 0; t < result.length; t += 3) {
        const k = owner[result[t]];
        if (owner[result[t + 1]] === k && owner[result[t + 2]] === k) counts[k] += 3;
    }
    const perSlice = primSlices.map((_, k) => new Uint32Array(counts[k]));
    const writePos = new Uint32Array(primSlices.length);
    for (let t = 0; t < result.length; t += 3) {
        const k = owner[result[t]];
        if (owner[result[t + 1]] !== k || owner[result[t + 2]] !== k) continue;
        const arr = perSlice[k];
        const base = baseVertex[k];
        const wp = writePos[k];
        arr[wp] = result[t] - base;
        arr[wp + 1] = result[t + 1] - base;
        arr[wp + 2] = result[t + 2] - base;
        writePos[k] = wp + 3;
    }

    const out = [];
    for (let k = 0; k < primSlices.length; k++) {
        if (perSlice[k].length === 0) continue;
        out.push(compactSlice(primSlices[k], perSlice[k]));
    }
    if (out.length === 0) return { slices: primSlices, before: initialTris, after: initialTris, relError: 0, worldError: 0 };
    return {
        slices: out,
        before: initialTris,
        after: countSliceTriangles(out),
        relError,
        worldError: relError * extent,
    };
}

// ---------------------------------------------------------------------------
// Tile GLB writer (uses injected @gltf-transform Document + io + Draco)
// ---------------------------------------------------------------------------

function toDracoEncoderOptions(opts) {
    const method = opts.method === 'edgebreaker' || opts.method === 1 ? 1 : 0;
    return {
        method,
        encodeSpeed: opts.encodeSpeed ?? 7,
        decodeSpeed: opts.decodeSpeed ?? 7,
        quantizationBits: {
            POSITION: opts.quantizePosition ?? 16,
            NORMAL: opts.quantizeNormal ?? 12,
            COLOR: opts.quantizeColor ?? 8,
            TEX_COORD: opts.quantizeTexcoord ?? 14,
            GENERIC: opts.quantizeGeneric ?? 10,
        },
    };
}

// Direct Draco -> single-pass GLB 2.0 writer.
// Bypasses @gltf-transform Document allocation, io.writeBinary(), and rewriteGlbExternalImageUris()!
function extractDracoBytes(encoderModule, dracoBuffer, byteLength) {
    if (
        encoderModule.HEAPU32 &&
        encoderModule.HEAPU8 &&
        typeof dracoBuffer.ptr === 'number' &&
        dracoBuffer.ptr > 0
    ) {
        const base = dracoBuffer.ptr >>> 2;
        const begin = encoderModule.HEAPU32[base];
        const end = encoderModule.HEAPU32[base + 1];
        if (
            end - begin === byteLength &&
            begin >= 0 &&
            end <= encoderModule.HEAPU8.byteLength &&
            encoderModule.HEAPU8[begin] === 0x44 &&     // 'D'
            encoderModule.HEAPU8[begin + 1] === 0x52 && // 'R'
            encoderModule.HEAPU8[begin + 2] === 0x41 && // 'A'
            encoderModule.HEAPU8[begin + 3] === 0x43 && // 'C'
            encoderModule.HEAPU8[begin + 4] === 0x4f    // 'O'
        ) {
            return encoderModule.HEAPU8.slice(begin, end);
        }
    }
    const out = new Uint8Array(byteLength);
    for (let i = 0; i < byteLength; i++) out[i] = dracoBuffer.GetValue(i) & 0xff;
    return out;
}

function encodePrimitiveDirectDraco(s, encoderModule, dracoOpts) {
    const numFaces = s.indices.length / 3;
    const vertCount = s.positions.length / 3;
    const builder = new encoderModule.MeshBuilder();
    const mesh = new encoderModule.Mesh();
    let encoder = null;
    let dracoBuf = null;
    try {
        builder.AddFacesToMesh(mesh, numFaces, s.indices);
        const attributes = {};
        const quant = dracoOpts.quantizationBits;

        const idPos = builder.AddFloatAttributeToMesh(mesh, encoderModule.POSITION, vertCount, 3, s.positions);
        if (idPos === -1) throw new Error('Draco failed adding POSITION');
        attributes.POSITION = idPos;

        let idNrm = -1;
        if (s.normals) {
            idNrm = builder.AddFloatAttributeToMesh(mesh, encoderModule.NORMAL, vertCount, 3, s.normals);
            if (idNrm !== -1) attributes.NORMAL = idNrm;
        }
        let idUv0 = -1;
        if (s.uv0) {
            idUv0 = builder.AddFloatAttributeToMesh(mesh, encoderModule.TEX_COORD, vertCount, 2, s.uv0);
            if (idUv0 !== -1) attributes.TEXCOORD_0 = idUv0;
        }
        let idUv1 = -1;
        if (s.uv1) {
            idUv1 = builder.AddFloatAttributeToMesh(mesh, encoderModule.TEX_COORD, vertCount, 2, s.uv1);
            if (idUv1 !== -1) attributes.TEXCOORD_1 = idUv1;
        }
        let idCol = -1;
        if (s.colors) {
            idCol = builder.AddFloatAttributeToMesh(mesh, encoderModule.COLOR, vertCount, s.colorSize, s.colors);
            if (idCol !== -1) attributes.COLOR_0 = idCol;
        }

        encoder = new encoderModule.ExpertEncoder(mesh);
        encoder.SetEncodingMethod(
            dracoOpts.method === 1
                ? encoderModule.MESH_EDGEBREAKER_ENCODING
                : encoderModule.MESH_SEQUENTIAL_ENCODING
        );
        encoder.SetSpeedOptions(dracoOpts.encodeSpeed, dracoOpts.decodeSpeed);
        encoder.SetAttributeQuantization(idPos, quant.POSITION);
        if (idNrm !== -1) encoder.SetAttributeQuantization(idNrm, quant.NORMAL);
        if (idUv0 !== -1) encoder.SetAttributeQuantization(idUv0, quant.TEX_COORD);
        if (idUv1 !== -1) encoder.SetAttributeQuantization(idUv1, quant.TEX_COORD);
        if (idCol !== -1) encoder.SetAttributeQuantization(idCol, quant.COLOR);

        dracoBuf = new encoderModule.DracoInt8Array();
        const byteLength = encoder.EncodeToDracoBuffer(true, dracoBuf);
        if (byteLength <= 0) throw new Error('Draco EncodeToDracoBuffer failed');
        const data = extractDracoBytes(encoderModule, dracoBuf, byteLength);
        const numVertices = encoder.GetNumberOfEncodedPoints();
        const numIndices = encoder.GetNumberOfEncodedFaces() * 3;
        return { data, numVertices, numIndices, attributes };
    } finally {
        if (dracoBuf) encoderModule.destroy(dracoBuf);
        if (encoder) encoderModule.destroy(encoder);
        encoderModule.destroy(mesh);
        encoderModule.destroy(builder);
    }
}

function computeVec3MinMax(pos) {
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < pos.length; i += 3) {
        const x = pos[i], y = pos[i + 1], z = pos[i + 2];
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (z < minZ) minZ = z;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
        if (z > maxZ) maxZ = z;
    }
    return { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] };
}

export function encodeTileGlbDirectDraco(primSlices, scene, dracoEncoder, options = {}) {
    const {
        textureMode = 'external',
        dracoOptions = DEFAULT_DRACO_OPTIONS,
    } = options;
    const encOpts = toDracoEncoderOptions(dracoOptions);

    const binParts = [];
    let binCursor = 0;
    const appendBin = (bytes) => {
        const pad = (4 - (binCursor & 3)) & 3;
        if (pad > 0) {
            binParts.push(new Uint8Array(pad));
            binCursor += pad;
        }
        const byteOffset = binCursor;
        binParts.push(bytes);
        binCursor += bytes.byteLength;
        return { byteOffset, byteLength: bytes.byteLength };
    };

    const bufferViews = [];
    const accessors = [];
    const images = [];
    const samplers = [];
    const textures = [];
    const materials = [];
    const primitives = [];

    const texMap = new Map();
    const matMap = new Map();
    const samplerMap = new Map();
    const usedTexIds = new Set();
    let hasKtx2 = false;
    let hasUnlit = false;
    const tileBounds = createEmptyBounds();

    const getSamplerIdx = (info) => {
        const wrapS = info?.wrapS || 10497;
        const wrapT = info?.wrapT || 10497;
        const magFilter = info?.magFilter || 0;
        const minFilter = info?.minFilter || 0;
        const key = `${wrapS}:${wrapT}:${magFilter}:${minFilter}`;
        let idx = samplerMap.get(key);
        if (idx === undefined) {
            idx = samplers.length;
            const s = { wrapS, wrapT };
            if (magFilter) s.magFilter = magFilter;
            if (minFilter) s.minFilter = minFilter;
            samplers.push(s);
            samplerMap.set(key, idx);
        }
        return idx;
    };

    const getTexInfoJson = (slot) => {
        if (!slot) return null;
        const srcTex = scene.textures[slot.texId];
        if (!srcTex) return null;
        usedTexIds.add(slot.texId);
        if (srcTex.isKtx2) hasKtx2 = true;
        const sIdx = getSamplerIdx(slot.info);
        const key = `${slot.texId}:${sIdx}`;
        let tIdx = texMap.get(key);
        if (tIdx === undefined) {
            let imgIdx = -1;
            const existingKey = `img:${slot.texId}`;
            if (texMap.has(existingKey)) {
                imgIdx = texMap.get(existingKey);
            } else {
                imgIdx = images.length;
                if (textureMode === 'external') {
                    images.push({ name: srcTex.name, uri: srcTex.uri, mimeType: srcTex.mimeType });
                } else {
                    const bv = appendBin(srcTex.bytes);
                    const bvIdx = bufferViews.length;
                    bufferViews.push({ buffer: 0, byteOffset: bv.byteOffset, byteLength: bv.byteLength });
                    images.push({ name: srcTex.name, mimeType: srcTex.mimeType, bufferView: bvIdx });
                }
                texMap.set(existingKey, imgIdx);
            }
            tIdx = textures.length;
            const texObj = { sampler: sIdx };
            if (srcTex.isKtx2) {
                texObj.extensions = { KHR_texture_basisu: { source: imgIdx } };
            } else {
                texObj.source = imgIdx;
            }
            textures.push(texObj);
            texMap.set(key, tIdx);
        }
        const out = { index: tIdx };
        if (slot.info?.texCoord) out.texCoord = slot.info.texCoord;
        return out;
    };

    const getMatIdx = (matId) => {
        if (matId < 0) return -1;
        let idx = matMap.get(matId);
        if (idx !== undefined) return idx;
        const sm = scene.materials[matId];
        if (!sm) return -1;
        const pbr = {};
        const bcf = sm.baseColorFactor;
        if (bcf && (bcf[0] !== 1 || bcf[1] !== 1 || bcf[2] !== 1 || bcf[3] !== 1)) {
            pbr.baseColorFactor = Array.from(bcf);
        }
        if (sm.metallicFactor !== 1) pbr.metallicFactor = sm.metallicFactor;
        if (sm.roughnessFactor !== 1) pbr.roughnessFactor = sm.roughnessFactor;
        const bct = getTexInfoJson(sm.baseColorTexture);
        if (bct) pbr.baseColorTexture = bct;
        const mrt = getTexInfoJson(sm.metallicRoughnessTexture);
        if (mrt) pbr.metallicRoughnessTexture = mrt;

        const mat = { name: sm.name, pbrMetallicRoughness: pbr };
        if (sm.doubleSided) mat.doubleSided = true;
        if (sm.alphaMode && sm.alphaMode !== 'OPAQUE') {
            mat.alphaMode = sm.alphaMode;
            if (sm.alphaMode === 'MASK') mat.alphaCutoff = sm.alphaCutoff;
        }
        const ef = sm.emissiveFactor;
        if (ef && (ef[0] !== 0 || ef[1] !== 0 || ef[2] !== 0)) {
            mat.emissiveFactor = Array.from(ef);
        }
        const nt = getTexInfoJson(sm.normalTexture);
        if (nt) {
            if (sm.normalScale !== 1) nt.scale = sm.normalScale;
            mat.normalTexture = nt;
        }
        const ot = getTexInfoJson(sm.occlusionTexture);
        if (ot) {
            if (sm.occlusionStrength !== 1) ot.strength = sm.occlusionStrength;
            mat.occlusionTexture = ot;
        }
        const et = getTexInfoJson(sm.emissiveTexture);
        if (et) mat.emissiveTexture = et;
        if (sm.unlit) {
            hasUnlit = true;
            mat.extensions = { KHR_materials_unlit: {} };
        }
        idx = materials.length;
        materials.push(mat);
        matMap.set(matId, idx);
        return idx;
    };

    const tW0 = performance.now();
    for (let i = 0; i < primSlices.length; i++) {
        const s = primSlices[i];
        const posMM = computeVec3MinMax(s.positions);
        if (posMM.min[0] < tileBounds.min[0]) tileBounds.min[0] = posMM.min[0];
        if (posMM.min[1] < tileBounds.min[1]) tileBounds.min[1] = posMM.min[1];
        if (posMM.min[2] < tileBounds.min[2]) tileBounds.min[2] = posMM.min[2];
        if (posMM.max[0] > tileBounds.max[0]) tileBounds.max[0] = posMM.max[0];
        if (posMM.max[1] > tileBounds.max[1]) tileBounds.max[1] = posMM.max[1];
        if (posMM.max[2] > tileBounds.max[2]) tileBounds.max[2] = posMM.max[2];

        const encoded = encodePrimitiveDirectDraco(s, dracoEncoder, encOpts);
        const bv = appendBin(encoded.data);
        const bvIdx = bufferViews.length;
        bufferViews.push({ buffer: 0, byteOffset: bv.byteOffset, byteLength: bv.byteLength });

        const attrs = {};
        const posAccIdx = accessors.length;
        accessors.push({
            componentType: 5126, // FLOAT
            count: encoded.numVertices,
            type: 'VEC3',
            min: posMM.min,
            max: posMM.max,
        });
        attrs.POSITION = posAccIdx;

        if (encoded.attributes.NORMAL !== undefined) {
            attrs.NORMAL = accessors.length;
            accessors.push({ componentType: 5126, count: encoded.numVertices, type: 'VEC3' });
        }
        if (encoded.attributes.TEXCOORD_0 !== undefined) {
            attrs.TEXCOORD_0 = accessors.length;
            accessors.push({ componentType: 5126, count: encoded.numVertices, type: 'VEC2' });
        }
        if (encoded.attributes.TEXCOORD_1 !== undefined) {
            attrs.TEXCOORD_1 = accessors.length;
            accessors.push({ componentType: 5126, count: encoded.numVertices, type: 'VEC2' });
        }
        if (encoded.attributes.COLOR_0 !== undefined) {
            attrs.COLOR_0 = accessors.length;
            accessors.push({
                componentType: 5126,
                count: encoded.numVertices,
                type: s.colorSize === 4 ? 'VEC4' : 'VEC3',
            });
        }

        const idxAccIdx = accessors.length;
        accessors.push({
            componentType: encoded.numVertices <= 65535 ? 5123 : 5125, // UNSIGNED_SHORT : UNSIGNED_INT
            count: encoded.numIndices,
            type: 'SCALAR',
        });

        const primObj = {
            mode: 4,
            attributes: attrs,
            indices: idxAccIdx,
            extensions: {
                KHR_draco_mesh_compression: {
                    bufferView: bvIdx,
                    attributes: encoded.attributes,
                },
            },
        };
        const matIdx = getMatIdx(s.materialId);
        if (matIdx >= 0) primObj.material = matIdx;
        primitives.push(primObj);
    }
    const writeMs = performance.now() - tW0;

    const tailPad = (4 - (binCursor & 3)) & 3;
    if (tailPad > 0) {
        binParts.push(new Uint8Array(tailPad));
        binCursor += tailPad;
    }

    const extensionsUsed = ['KHR_draco_mesh_compression'];
    const extensionsRequired = ['KHR_draco_mesh_compression'];
    if (hasKtx2) {
        extensionsUsed.push('KHR_texture_basisu');
        extensionsRequired.push('KHR_texture_basisu');
    }
    if (hasUnlit) {
        extensionsUsed.push('KHR_materials_unlit');
    }

    const json = {
        asset: { version: '2.0', generator: 'below-optimiser/tiles3d-3tz' },
        extensionsUsed,
        extensionsRequired,
        scene: 0,
        scenes: [{ name: 'scene', nodes: [0] }],
        nodes: [{ name: 'tile', mesh: 0 }],
        meshes: [{ name: 'tile', primitives }],
        accessors,
        bufferViews,
        buffers: [{ byteLength: binCursor }],
    };
    if (materials.length > 0) json.materials = materials;
    if (textures.length > 0) json.textures = textures;
    if (samplers.length > 0) json.samplers = samplers;
    if (images.length > 0) json.images = images;

    const rawJson = TEXT_ENCODER.encode(JSON.stringify(json));
    const jsonPad = (4 - (rawJson.byteLength & 3)) & 3;
    const paddedJsonLen = rawJson.byteLength + jsonPad;
    const totalLen = 12 + 8 + paddedJsonLen + 8 + binCursor;
    const out = new Uint8Array(totalLen);
    const dv = new DataView(out.buffer);
    dv.setUint32(0, 0x46546c67, true); // 'glTF'
    dv.setUint32(4, 2, true);
    dv.setUint32(8, totalLen, true);
    dv.setUint32(12, paddedJsonLen, true);
    dv.setUint32(16, 0x4e4f534a, true); // 'JSON'
    out.set(rawJson, 20);
    for (let i = 0; i < jsonPad; i++) out[20 + rawJson.byteLength + i] = 0x20;
    const binOff = 20 + paddedJsonLen;
    dv.setUint32(binOff, binCursor, true);
    dv.setUint32(binOff + 4, 0x004e4942, true); // 'BIN\0'
    let p = binOff + 8;
    for (let i = 0; i < binParts.length; i++) {
        out.set(binParts[i], p);
        p += binParts[i].byteLength;
    }

    return { glb: out, usedTexIds, dracoMs: 0, writeMs, bounds: tileBounds };
}

export async function encodeTileGlb(primSlices, scene, deps, options) {
    const {
        Document,
        io,
        draco = null,
        dracoEncoder = null,
        KHRDracoMeshCompression = null,
        KHRTextureBasisu = null,
        meshopt = null,
        MeshoptEncoder = null,
    } = deps;
    const {
        textureMode = 'external',
        codec = 'draco',
        dracoOptions = DEFAULT_DRACO_OPTIONS,
        meshoptLevel = 'high',
    } = options;

    if (codec === 'draco' && dracoOptions && dracoEncoder) {
        return encodeTileGlbDirectDraco(primSlices, scene, dracoEncoder, { textureMode, dracoOptions });
    }

    const tileDoc = new Document();
    const buf = tileDoc.createBuffer();
    const createdTextures = new Map();
    const createdMaterials = new Map();
    let hasKtx2 = false;

    const getTileTexture = (texId) => {
        if (createdTextures.has(texId)) return createdTextures.get(texId);
        const srcTex = scene.textures[texId];
        if (!srcTex) return null;
        if (srcTex.isKtx2) hasKtx2 = true;
        const tex = tileDoc.createTexture(srcTex.name).setMimeType(srcTex.mimeType);
        if (textureMode === 'external') {
            tex.setImage(SNAPSHOT_PLACEHOLDER);
            tex.setExtras({ [EXTERNAL_URI_EXTRA]: srcTex.uri });
        } else {
            tex.setImage(srcTex.bytes);
        }
        createdTextures.set(texId, tex);
        return tex;
    };

    const getTileMaterial = (matId) => {
        if (matId < 0) return null;
        if (createdMaterials.has(matId)) return createdMaterials.get(matId);
        const sm = scene.materials[matId];
        if (!sm) return null;
        const mat = tileDoc.createMaterial(sm.name)
            .setBaseColorFactor(sm.baseColorFactor)
            .setMetallicFactor(sm.metallicFactor)
            .setRoughnessFactor(sm.roughnessFactor)
            .setEmissiveFactor(sm.emissiveFactor)
            .setAlphaMode(sm.alphaMode)
            .setAlphaCutoff(sm.alphaCutoff)
            .setDoubleSided(sm.doubleSided);

        if (sm.baseColorTexture) {
            const t = getTileTexture(sm.baseColorTexture.texId);
            if (t) {
                mat.setBaseColorTexture(t);
                applyTextureInfo(mat.getBaseColorTextureInfo(), sm.baseColorTexture.info);
            }
        }
        if (sm.normalTexture) {
            const t = getTileTexture(sm.normalTexture.texId);
            if (t) {
                mat.setNormalTexture(t).setNormalScale(sm.normalScale);
                applyTextureInfo(mat.getNormalTextureInfo(), sm.normalTexture.info);
            }
        }
        if (sm.metallicRoughnessTexture) {
            const t = getTileTexture(sm.metallicRoughnessTexture.texId);
            if (t) {
                mat.setMetallicRoughnessTexture(t);
                applyTextureInfo(mat.getMetallicRoughnessTextureInfo(), sm.metallicRoughnessTexture.info);
            }
        }
        if (sm.occlusionTexture) {
            const t = getTileTexture(sm.occlusionTexture.texId);
            if (t) {
                mat.setOcclusionTexture(t).setOcclusionStrength(sm.occlusionStrength);
                applyTextureInfo(mat.getOcclusionTextureInfo(), sm.occlusionTexture.info);
            }
        }
        if (sm.emissiveTexture) {
            const t = getTileTexture(sm.emissiveTexture.texId);
            if (t) {
                mat.setEmissiveTexture(t);
                applyTextureInfo(mat.getEmissiveTextureInfo(), sm.emissiveTexture.info);
            }
        }
        createdMaterials.set(matId, mat);
        return mat;
    };

    const mesh = tileDoc.createMesh('tile');
    const usedTexIds = new Set();

    for (const s of primSlices) {
        const prim = tileDoc.createPrimitive();
        prim.setAttribute('POSITION', tileDoc.createAccessor().setType('VEC3').setArray(s.positions).setBuffer(buf));
        if (s.normals) {
            prim.setAttribute('NORMAL', tileDoc.createAccessor().setType('VEC3').setArray(s.normals).setBuffer(buf));
        }
        if (s.uv0) {
            prim.setAttribute('TEXCOORD_0', tileDoc.createAccessor().setType('VEC2').setArray(s.uv0).setBuffer(buf));
        }
        if (s.uv1) {
            prim.setAttribute('TEXCOORD_1', tileDoc.createAccessor().setType('VEC2').setArray(s.uv1).setBuffer(buf));
        }
        if (s.colors) {
            const type = s.colorSize === 4 ? 'VEC4' : 'VEC3';
            prim.setAttribute('COLOR_0', tileDoc.createAccessor().setType(type).setArray(s.colors).setBuffer(buf));
        }
        const vertCount = s.positions.length / 3;
        const idxArr = vertCount <= 65535 ? new Uint16Array(s.indices) : s.indices;
        prim.setIndices(tileDoc.createAccessor().setType('SCALAR').setArray(idxArr).setBuffer(buf));

        const mat = getTileMaterial(s.materialId);
        if (mat) prim.setMaterial(mat);
        mesh.addPrimitive(prim);
    }

    for (const texId of createdTextures.keys()) usedTexIds.add(texId);

    const node = tileDoc.createNode('tile').setMesh(mesh);
    tileDoc.createScene('scene').addChild(node);

    if (hasKtx2 && KHRTextureBasisu) {
        tileDoc.createExtension(KHRTextureBasisu).setRequired(true);
    }

    let prepMs = 0;
    if (codec === 'meshopt' && meshopt && MeshoptEncoder) {
        const tP0 = performance.now();
        await tileDoc.transform(meshopt({ encoder: MeshoptEncoder, level: meshoptLevel }));
        prepMs = performance.now() - tP0;
    } else if (codec === 'draco' && dracoOptions) {
        const tP0 = performance.now();
        if (KHRDracoMeshCompression) {
            // Bypass @gltf-transform/functions draco()'s redundant internal weld({ overwrite: true }).
            tileDoc.createExtension(KHRDracoMeshCompression)
                .setRequired(true)
                .setEncoderOptions(toDracoEncoderOptions(dracoOptions));
        } else if (draco) {
            await tileDoc.transform(draco(dracoOptions));
        }
        prepMs = performance.now() - tP0;
    }

    const tW0 = performance.now();
    let glb = await io.writeBinary(tileDoc);
    const writeMs = performance.now() - tW0;

    if (textureMode === 'external' && createdTextures.size > 0) {
        glb = rewriteGlbExternalImageUris(glb);
    }
    return { glb, usedTexIds, dracoMs: prepMs, writeMs };
}

// Collect unique standalone ArrayBuffers backing a list of primitive slices for zero-copy postMessage transfer.
export function collectSliceTransferables(primSlices) {
    const out = [];
    const seen = new Set();
    if (!Array.isArray(primSlices)) return out;
    for (let i = 0; i < primSlices.length; i++) {
        const s = primSlices[i];
        const views = [s.positions, s.normals, s.uv0, s.uv1, s.colors, s.indices];
        for (let v = 0; v < views.length; v++) {
            const arr = views[v];
            if (!arr || !arr.buffer) continue;
            if (arr.byteOffset !== 0 || arr.byteLength !== arr.buffer.byteLength) continue;
            if (seen.has(arr.buffer)) continue;
            seen.add(arr.buffer);
            out.push(arr.buffer);
        }
    }
    return out;
}

// Execute a single leaf or parent HLOD tile job (shared by single-thread, browser Worker, and Node worker_threads).
export async function processTileJob(job, sceneMeta, deps) {
    const {
        primSlices,
        targetTris = null,
        errorLimit = 0.05,
        returnSlices = false,
        textureMode = 'external',
        codec = 'draco',
        dracoOptions = DEFAULT_DRACO_OPTIONS,
        meshoptLevel = 'high',
    } = job;

    let slices = primSlices;
    let worldError = 0;
    let simplifyMs = 0;

    if (targetTris !== null && deps.MeshoptSimplifier) {
        const tS0 = performance.now();
        const simp = simplifySlices(primSlices, targetTris, {
            MeshoptSimplifier: deps.MeshoptSimplifier,
            errorLimit,
        });
        simplifyMs = performance.now() - tS0;
        slices = simp.slices;
        worldError = simp.worldError;
    }

    const triCount = countSliceTriangles(slices);
    const encoded = await encodeTileGlb(slices, sceneMeta, deps, {
        textureMode,
        codec,
        dracoOptions,
        meshoptLevel,
    });
    const bounds = encoded.bounds || computeGeometryBounds(slices);
    const { glb, usedTexIds, dracoMs, writeMs } = encoded;
    const glbBuffer = glb.byteOffset === 0 && glb.byteLength === glb.buffer.byteLength
        ? glb.buffer
        : glb.slice().buffer;

    return {
        glbBuffer,
        slices: returnSlices ? slices : null,
        bounds,
        triCount,
        worldError,
        usedTexIds: Array.from(usedTexIds),
        simplifyMs,
        dracoMs,
        writeMs,
    };
}

// Reusable browser module-worker pool for parallel 3D tile simplification + Draco encoding.
export function createTileWorkerPool({
    workerUrl,
    workerCount,
} = {}) {
    const defaultCount = typeof navigator !== 'undefined' && navigator.hardwareConcurrency
        ? Math.min(6, Math.max(2, navigator.hardwareConcurrency - 1))
        : 4;
    const count = Math.max(1, Math.min(16, Math.round(workerCount || defaultCount)));
    const resolvedUrl = workerUrl || new URL('./tiles3d-worker.js', import.meta.url).href;

    const workers = [];
    const idle = [];
    const queue = [];
    const pending = new Map();
    let nextId = 1;
    let sceneCounter = 1;
    let disposed = false;

    const spawnWorker = () => {
        const w = new Worker(resolvedUrl, { type: 'module' });
        w.onmessage = (event) => {
            const msg = event.data || {};
            if (msg.type === 'tile-done') {
                const entry = pending.get(msg.id);
                if (entry) {
                    pending.delete(msg.id);
                    entry.resolve(msg);
                }
                if (!disposed) {
                    idle.push(w);
                    pump();
                }
            } else if (msg.type === 'error') {
                const entry = pending.get(msg.id);
                if (entry) {
                    pending.delete(msg.id);
                    entry.reject(new Error(msg.error || 'Tile worker error'));
                }
                if (!disposed) {
                    idle.push(w);
                    pump();
                }
            }
        };
        w.onerror = (err) => {
            const message = err?.message || 'Tile worker crashed';
            for (const [id, entry] of pending) {
                if (entry.worker === w) {
                    pending.delete(id);
                    entry.reject(new Error(message));
                }
            }
        };
        workers.push(w);
        idle.push(w);
    };

    const ensureStarted = () => {
        while (workers.length < count) spawnWorker();
    };

    const pump = () => {
        while (idle.length > 0 && queue.length > 0 && !disposed) {
            const w = idle.pop();
            const item = queue.shift();
            pending.set(item.id, { resolve: item.resolve, reject: item.reject, worker: w });
            w.postMessage(item.payload, item.transferables);
        }
    };

    return {
        workerCount: count,
        initScene(sceneMeta, textureMode = 'external') {
            if (disposed) throw new Error('TileWorkerPool is disposed');
            ensureStarted();
            const sceneId = sceneCounter++;
            // External mode NEVER transfers multi-MB KTX2 payloads into tile workers!
            const slimTextures = sceneMeta.textures.map((t) => ({
                id: t.id,
                name: t.name,
                mimeType: t.mimeType,
                isKtx2: t.isKtx2,
                ext: t.ext,
                uri: t.uri,
                bytes: textureMode === 'embedded' ? t.bytes : null,
            }));
            for (const w of workers) {
                w.postMessage({
                    type: 'init-scene',
                    sceneId,
                    textures: slimTextures,
                    materials: sceneMeta.materials,
                });
            }
            return sceneId;
        },
        encodeTile(sceneId, job) {
            if (disposed) return Promise.reject(new Error('TileWorkerPool is disposed'));
            ensureStarted();
            const id = nextId++;
            const transferables = collectSliceTransferables(job.primSlices);
            const payload = { type: 'encode-tile', id, sceneId, ...job };
            return new Promise((resolve, reject) => {
                queue.push({ id, payload, transferables, resolve, reject });
                pump();
            });
        },
        releaseScene(sceneId) {
            for (const w of workers) {
                w.postMessage({ type: 'release-scene', sceneId });
            }
        },
        dispose() {
            disposed = true;
            for (const w of workers) w.terminate();
            workers.length = 0;
            idle.length = 0;
            while (queue.length > 0) {
                queue.shift().reject(new Error('TileWorkerPool disposed'));
            }
            for (const [, entry] of pending) {
                entry.reject(new Error('TileWorkerPool disposed'));
            }
            pending.clear();
        },
    };
}

// ---------------------------------------------------------------------------
// Main 3D Tiles 1.1 .3tz Builder
// ---------------------------------------------------------------------------

// Compute smooth area-weighted vertex normals across ALL primitives in the extracted scene
// whenever any primitive lacks `normals`, without overwriting existing source normals.
// Uses linearity of vector addition (local face cross products per primitive, then exact-position
// hash merge with 8-bit inline tag) and runs before buildSpatialBvh() so tile edges stay seamless.
function ensureSceneNormals(scene) {
    const prims = scene.prims;
    if (!prims.some((p) => !p.normals)) return;

    let totalVerts = 0;
    for (const p of prims) totalVerts += p.positions.length / 3;
    if (totalVerts === 0) {
        for (const p of prims) {
            if (!p.normals) p.normals = new Float32Array(0);
        }
        return;
    }

    // Pass 1: Accumulate local face cross products per primitive (sequential, zero hash lookups).
    const localAccs = new Array(prims.length);
    for (let pi = 0; pi < prims.length; pi++) {
        const pos = prims[pi].positions;
        const idx = prims[pi].indices;
        const vc = pos.length / 3;
        const lacc = new Float32Array(pos.length);
        for (let t = 0; t + 2 < idx.length; t += 3) {
            const i0 = idx[t], i1 = idx[t + 1], i2 = idx[t + 2];
            if (i0 >= vc || i1 >= vc || i2 >= vc) continue;
            const o0 = i0 * 3, o1 = i1 * 3, o2 = i2 * 3;
            const e1x = pos[o1] - pos[o0];
            const e1y = pos[o1 + 1] - pos[o0 + 1];
            const e1z = pos[o1 + 2] - pos[o0 + 2];
            const e2x = pos[o2] - pos[o0];
            const e2y = pos[o2 + 1] - pos[o0 + 1];
            const e2z = pos[o2 + 2] - pos[o0 + 2];
            const nx = e1y * e2z - e1z * e2y;
            const ny = e1z * e2x - e1x * e2z;
            const nz = e1x * e2y - e1y * e2x;
            if (!Number.isFinite(nx) || !Number.isFinite(ny) || !Number.isFinite(nz)) continue;
            lacc[o0] += nx; lacc[o0 + 1] += ny; lacc[o0 + 2] += nz;
            lacc[o1] += nx; lacc[o1 + 1] += ny; lacc[o1 + 2] += nz;
            lacc[o2] += nx; lacc[o2 + 1] += ny; lacc[o2 + 2] += nz;
        }
        localAccs[pi] = lacc;
    }

    // Pass 2: Merge vertex sums across exact canonical positions (-0.0 == +0.0) with 8-bit tag table.
    let cap = 16;
    while (cap < totalVerts * 2) cap *= 2;
    const mask = cap - 1;
    const useTag = totalVerts < 0x1000000;
    const table = new Uint32Array(cap); // (tag8 << 24) | (uid + 1), 0 = empty
    const uniqueX = new Uint32Array(totalVerts);
    const uniqueY = new Uint32Array(totalVerts);
    const uniqueZ = new Uint32Array(totalVerts);
    const acc = new Float64Array(totalVerts * 3);
    let uniqueCount = 0;
    const primUids = new Array(prims.length);

    for (let pi = 0; pi < prims.length; pi++) {
        const pos = prims[pi].positions;
        const lacc = localAccs[pi];
        const vc = pos.length / 3;
        const posU32 = new Uint32Array(pos.buffer, pos.byteOffset, pos.length);
        const needUids = !prims[pi].normals;
        const uids = needUids ? new Uint32Array(vc) : null;
        for (let i = 0; i < vc; i++) {
            const o = i * 3;
            let kx = posU32[o];
            let ky = posU32[o + 1];
            let kz = posU32[o + 2];
            if (kx === 0x80000000) kx = 0;
            if (ky === 0x80000000) ky = 0;
            if (kz === 0x80000000) kz = 0;
            let h = Math.imul(kx ^ 0x9e3779b9, 0x85ebca6b) ^ Math.imul(ky ^ 0xc2b2ae35, 0x27d4eb2f) ^ Math.imul(kz, 0x165667b1);
            h ^= h >>> 16;
            h = Math.imul(h, 0x7feb352d);
            h ^= h >>> 15;
            const tag = useTag ? ((h >>> 24) << 24) >>> 0 : 0;
            let slot = h & mask;
            const ax = lacc[o], ay = lacc[o + 1], az = lacc[o + 2];
            for (;;) {
                const entry = table[slot];
                if (entry === 0) {
                    const uid = uniqueCount++;
                    table[slot] = useTag ? (tag | (uid + 1)) : (uid + 1);
                    uniqueX[uid] = kx;
                    uniqueY[uid] = ky;
                    uniqueZ[uid] = kz;
                    const uo = uid * 3;
                    acc[uo] = ax; acc[uo + 1] = ay; acc[uo + 2] = az;
                    if (needUids) uids[i] = uid;
                    break;
                }
                if (!useTag || ((entry & 0xff000000) >>> 0) === tag) {
                    const uid = (useTag ? (entry & 0x00ffffff) : entry) - 1;
                    if (uniqueX[uid] === kx && uniqueY[uid] === ky && uniqueZ[uid] === kz) {
                        const uo = uid * 3;
                        acc[uo] += ax; acc[uo + 1] += ay; acc[uo + 2] += az;
                        if (needUids) uids[i] = uid;
                        break;
                    }
                }
                slot = (slot + 1) & mask;
            }
        }
        primUids[pi] = uids;
    }

    const unit = new Float32Array(uniqueCount * 3);
    for (let u = 0; u < uniqueCount; u++) {
        const o = u * 3;
        const ax = acc[o], ay = acc[o + 1], az = acc[o + 2];
        const lenSq = ax * ax + ay * ay + az * az;
        if (lenSq > 0 && Number.isFinite(lenSq)) {
            const inv = 1 / Math.sqrt(lenSq);
            const nx = Math.fround(ax * inv);
            const ny = Math.fround(ay * inv);
            const nz = Math.fround(az * inv);
            if (Number.isFinite(nx) && Number.isFinite(ny) && Number.isFinite(nz)) {
                unit[o] = nx; unit[o + 1] = ny; unit[o + 2] = nz;
                continue;
            }
        }
        unit[o] = 0; unit[o + 1] = 1; unit[o + 2] = 0;
    }

    for (let pi = 0; pi < prims.length; pi++) {
        if (!prims[pi].normals) {
            const uids = primUids[pi];
            const out = new Float32Array(uids.length * 3);
            for (let i = 0; i < uids.length; i++) {
                const uo = uids[i] * 3;
                const dst = i * 3;
                out[dst] = unit[uo];
                out[dst + 1] = unit[uo + 1];
                out[dst + 2] = unit[uo + 2];
            }
            prims[pi].normals = out;
        }
    }
}

export async function buildTileset3tz(document, deps, options = {}) {
    if (!document) throw new TypeError('buildTileset3tz: document is required');
    if (!deps || !deps.Document || !deps.io) {
        throw new TypeError('buildTileset3tz: deps.{Document, io} are required');
    }

    const {
        maxLeafTriangles = 200000,
        maxParentTriangles = maxLeafTriangles,
        maxDepth = 8,
        branchFactor = 4,
        partitioner = 'quickselect',
        minSplitTriangles = 64,
        parentSimplifyRatio = 0.5,
        simplifyErrorLimit = 0.05,
        textureMode = 'external',
        ktx2Map = null,
        codec = 'draco',
        dracoOptions = DEFAULT_DRACO_OPTIONS,
        meshoptLevel = 'high',
        rootTransform = null,
        refine = 'REPLACE',
        onProgress = () => {},
        outputMode = 'bytes',
        archiveOptions = {},
        encodeTileFn = null,
        concurrency = 1,
        tileWorkerPool = null,
    } = options;

    if (textureMode !== 'external' && textureMode !== 'embedded') {
        throw new Error(`Invalid textureMode "${textureMode}" (expected "external" or "embedded")`);
    }

    const posBits = codec === 'draco' && dracoOptions ? (dracoOptions.quantizePosition ?? 16) : 20;
    const boxPadFactor = Math.max(2e-6, 1.5 / (1 << Math.min(24, Math.max(8, posBits))));

    const tStart = performance.now();
    const timings = {
        extractMs: 0,
        partitionMs: 0,
        simplifyMs: 0,
        dracoMs: 0,
        writeMs: 0,
        tilesMs: 0,
        archiveMs: 0,
        totalMs: 0,
    };

    const useExternalPool = !!(tileWorkerPool || encodeTileFn);
    if (!useExternalPool) {
        if (deps.MeshoptSimplifier && deps.MeshoptSimplifier.ready) {
            await deps.MeshoptSimplifier.ready;
        }
        if (codec === 'meshopt' && deps.MeshoptEncoder && deps.MeshoptEncoder.ready) {
            await deps.MeshoptEncoder.ready;
        }
    }

    onProgress('Extracting geometry for 3D Tiles...', 0.05);
    const tExtract0 = performance.now();
    const scene = extractSourceScene(document, ktx2Map);
    timings.extractMs = Math.round(performance.now() - tExtract0);

    if (scene.totalTris === 0) {
        throw new Error('Cannot build 3D Tiles archive: document has 0 triangles');
    }

    // Compute smooth area-weighted normals across the full scene before spatial BVH split
    // so tile exports without source normals never show seams along tile edges.
    ensureSceneNormals(scene);

    onProgress('Partitioning triangles spatially...', 0.15);
    const tPart0 = performance.now();
    const bvh = buildSpatialBvh(scene, { maxLeafTriangles, maxDepth, minSplitTriangles, branchFactor, partitioner });
    timings.partitionMs = Math.round(performance.now() - tPart0);

    // Flatten tree & wire parent links for DAG work-stealing scheduling.
    const leaves = [];
    let nodeTotal = 0;
    let internalTotal = 0;
    let deepest = 0;
    const prepTree = (n, parent = null) => {
        n.parent = parent;
        n.remainingChildren = n.children.length;
        n.childResults = n.children.length > 0 ? new Array(n.children.length) : null;
        nodeTotal++;
        if (n.depth > deepest) deepest = n.depth;
        if (n.isLeaf) {
            leaves.push(n);
        } else {
            internalTotal++;
            for (let i = 0; i < n.children.length; i++) {
                n.children[i].childIndex = i;
                prepTree(n.children[i], n);
            }
        }
    };
    prepTree(bvh.root, null);

    const remapScratch = new Map();
    const archiveEntries = [];
    const tileStats = [];
    const referencedTexIds = new Set();
    let builtCount = 0;
    let totalTileBytes = 0;
    let simplifyMsAccum = 0;
    let dracoMsAccum = 0;
    let writeMsAccum = 0;

    let poolSceneId = null;
    if (tileWorkerPool) {
        poolSceneId = tileWorkerPool.initScene(scene, textureMode);
    }

    const activeConcurrency = tileWorkerPool
        ? Math.max(1, tileWorkerPool.workerCount || concurrency)
        : (encodeTileFn ? Math.max(1, concurrency) : 1);

    const runOneNode = async (node) => {
        let primSlices;
        let targetTris = null;
        let baseBounds = createEmptyBounds();
        let maxChildError = 0;
        let childTileJsons = [];

        if (node.isLeaf) {
            primSlices = extractLeafSlices(scene, bvh, node, remapScratch);
        } else {
            primSlices = mergeChildSlices(node.childResults.map((r) => r.slices));
            const mergedTris = countSliceTriangles(primSlices);
            targetTris = Math.max(
                minSplitTriangles,
                Math.min(maxParentTriangles, Math.round(mergedTris * parentSimplifyRatio))
            );
            for (const r of node.childResults) {
                baseBounds = unionBounds(baseBounds, r.bounds);
                if (r.geometricError > maxChildError) maxChildError = r.geometricError;
            }
            childTileJsons = node.childResults.map((r) => r.tileJson);
            // Release child slices immediately once merged into parent (keeps RAM tiny on 20M+!).
            for (let i = 0; i < node.childResults.length; i++) node.childResults[i].slices = null;
            node.childResults = null;
        }

        const returnSlices = node.parent !== null;
        const job = {
            name: node.name,
            depth: node.depth,
            isLeaf: node.isLeaf,
            primSlices,
            targetTris,
            errorLimit: simplifyErrorLimit,
            returnSlices,
            textureMode,
            codec,
            dracoOptions,
            meshoptLevel,
            boxPadFactor,
        };

        let result;
        if (tileWorkerPool) {
            result = await tileWorkerPool.encodeTile(poolSceneId, job);
        } else if (encodeTileFn) {
            result = await encodeTileFn(job, scene);
        } else {
            result = await processTileJob(job, scene, deps);
        }

        simplifyMsAccum += result.simplifyMs || 0;
        dracoMsAccum += result.dracoMs || 0;
        writeMsAccum += result.writeMs || 0;
        for (const id of result.usedTexIds) referencedTexIds.add(id);

        const glb = result.glbBuffer instanceof Uint8Array
            ? result.glbBuffer
            : new Uint8Array(result.glbBuffer);

        let bounds;
        let geometricError;
        if (node.isLeaf) {
            bounds = result.bounds;
            geometricError = 0;
        } else {
            bounds = unionBounds(result.bounds, baseBounds);
            const diag = boundsDiagonal(bounds);
            const floorError = maxChildError > 0
                ? Math.max(maxChildError * 1.5, maxChildError + Math.max(diag * 0.005, 1e-4))
                : Math.max(diag * 0.02, 1e-3);
            geometricError = Math.max(result.worldError || 0, floorError);
        }

        const uri = `${node.name}.glb`;
        const box = boundsToBox(bounds, boxPadFactor);
        archiveEntries.push({ path: uri, data: glb });
        totalTileBytes += glb.byteLength;

        const tileJson = {
            boundingVolume: { box },
            geometricError,
            content: { uri },
        };
        if (childTileJsons.length > 0) tileJson.children = childTileJsons;

        tileStats.push({
            uri,
            depth: node.depth,
            isLeaf: node.isLeaf,
            triangles: result.triCount,
            bytes: glb.byteLength,
            geometricError,
            box,
        });

        builtCount++;
        onProgress(
            `Building 3D tile ${builtCount}/${nodeTotal} (${uri})...`,
            0.20 + (builtCount / Math.max(1, nodeTotal)) * 0.70
        );

        return {
            slices: result.slices,
            bounds,
            geometricError,
            tileJson,
        };
    };

    const tTiles0 = performance.now();
    let rootResult = null;
    try {
        if (activeConcurrency <= 1) {
            // Deterministic single-threaded post-order walk.
            const walk = async (node) => {
                if (!node.isLeaf) {
                    for (let i = 0; i < node.children.length; i++) {
                        node.childResults[i] = await walk(node.children[i]);
                    }
                }
                return runOneNode(node);
            };
            rootResult = await walk(bvh.root);
        } else {
            // Parallel DAG work-stealing scheduler: all leaves run immediately; each parent
            // fires the instant its last child finishes (zero idle level-barrier tail!).
            const ready = leaves.slice();
            let inFlight = 0;
            let failed = false;
            await new Promise((resolve, reject) => {
                const pump = () => {
                    if (failed) return;
                    while (inFlight < activeConcurrency && ready.length > 0) {
                        const node = ready.shift();
                        inFlight++;
                        runOneNode(node).then(
                            (res) => {
                                inFlight--;
                                if (!node.parent) {
                                    rootResult = res;
                                    resolve();
                                    return;
                                }
                                node.parent.childResults[node.childIndex] = res;
                                node.parent.remainingChildren--;
                                if (node.parent.remainingChildren === 0) {
                                    ready.push(node.parent);
                                }
                                pump();
                            },
                            (err) => {
                                failed = true;
                                reject(err);
                            }
                        );
                    }
                };
                pump();
            });
        }
    } finally {
        if (tileWorkerPool && poolSceneId !== null) {
            tileWorkerPool.releaseScene(poolSceneId);
        }
    }

    // Release BVH & scratch remap buffers before packing the archive (frees hundreds of MB on 20M+ tris).
    bvh.triOrder = null;
    bvh.triPrim = null;
    bvh.triLocal = null;
    remapScratch.clear();
    timings.tilesMs = Math.round(performance.now() - tTiles0);
    timings.simplifyMs = Math.round(simplifyMsAccum);
    timings.dracoMs = Math.round(dracoMsAccum);
    timings.writeMs = Math.round(writeMsAccum);

    // Emit each referenced external texture once inside textures/tex_<id>.<ext>.
    let totalTextureBytes = 0;
    const sortedTexIds = Array.from(referencedTexIds).sort((a, b) => a - b);
    if (textureMode === 'external') {
        for (const id of sortedTexIds) {
            const t = scene.textures[id];
            archiveEntries.push({ path: t.uri, data: t.bytes });
            totalTextureBytes += t.bytes.byteLength;
        }
    } else {
        for (const id of sortedTexIds) totalTextureBytes += scene.textures[id].bytes.byteLength;
    }

    const rootDiag = boundsDiagonal(rootResult.bounds);
    const rootNode = {
        ...rootResult.tileJson,
        refine,
    };
    if (rootTransform) {
        rootNode.transform = Array.from(rootTransform);
    }

    const tileset = {
        asset: {
            version: '1.1',
            generator: 'below-optimiser/tiles3d-3tz',
            ...sourceCredits(document),
        },
        geometricError: rootResult.geometricError > 0
            ? rootResult.geometricError * 2
            : Math.max(rootDiag, 1e-3),
        root: rootNode,
    };

    const tilesetJsonBytes = TEXT_ENCODER.encode(JSON.stringify(tileset));
    archiveEntries.unshift({ path: TILESET_FILENAME, data: tilesetJsonBytes });

    onProgress('Packing .3tz archive...', 0.94);
    const tArch0 = performance.now();
    const packed = build3tzArchiveChunks(archiveEntries, { ...archiveOptions, requireTilesetJson: true });
    let archive = null;
    if (outputMode === 'bytes') {
        archive = new Uint8Array(packed.totalBytes);
        let pos = 0;
        for (let i = 0; i < packed.chunks.length; i++) {
            archive.set(packed.chunks[i], pos);
            pos += packed.chunks[i].byteLength;
        }
    }
    timings.archiveMs = Math.round(performance.now() - tArch0);
    timings.totalMs = Math.round(performance.now() - tStart);

    onProgress('3D Tiles (.3tz) ready', 1.0);

    return {
        archive,
        chunks: outputMode === 'chunks' ? packed.chunks : null,
        totalBytes: packed.totalBytes,
        tileset,
        stats: {
            version: '1.1',
            textureMode,
            codec,
            branchFactor,
            refine,
            sourceTriangles: scene.totalTris,
            leafCount: leaves.length,
            internalCount: internalTotal,
            tileCount: nodeTotal,
            maxDepth: deepest,
            textureCount: sortedTexIds.length,
            textureBytes: totalTextureBytes,
            tileBytes: totalTileBytes,
            indexBytes: packed.indexBytes,
            tilesetJsonBytes: tilesetJsonBytes.byteLength,
            totalBytes: packed.totalBytes,
            isZip64: packed.isZip64,
            concurrency: activeConcurrency,
            rootGeometricError: rootResult.geometricError,
            rootTriangles: tileStats.find((s) => s.uri === 'r.glb')?.triangles || 0,
            timings,
            tiles: tileStats,
        },
    };
}
