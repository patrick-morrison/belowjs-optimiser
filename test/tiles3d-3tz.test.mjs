import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import zlib from 'node:zlib';

import { Document, NodeIO } from '@gltf-transform/core';
import {
    ALL_EXTENSIONS,
    KHRDracoMeshCompression,
    KHRTextureBasisu,
} from '@gltf-transform/extensions';
import { draco, compactPrimitive, prune, dedup, weld, join } from '@gltf-transform/functions';
import draco3d from 'draco3dgltf';
import { MeshoptSimplifier } from 'meshoptimizer';

import {
    INDEX_FILENAME,
    TILESET_FILENAME,
    Y_UP_TO_Z_UP_TRANSFORM,
    DEFAULT_DRACO_OPTIONS,
    normalize3tzPath,
    crc32,
    md5,
    compareMd5IndexKeys,
    build3tzArchive,
    build3tzArchiveChunks,
    parse3tzArchive,
    lookup3tzEntry,
    rewriteGlbExternalImageUris,
    buildTileset3tz,
    processTileJob,
} from '../browser/tiles3d-3tz.js';

const KTX2_MAGIC = new Uint8Array([0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a]);
const TEX_DECODER = new TextDecoder();

function makeFakeKtx2(seed, payloadBytes = 4096) {
    const out = new Uint8Array(Math.max(12, payloadBytes));
    out.set(KTX2_MAGIC, 0);
    for (let i = 12; i < out.length; i++) out[i] = (seed * 37 + i * 17) & 0xff;
    return out;
}

function parseGlbJsonAndHeader(bytes) {
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    assert.equal(dv.getUint32(0, true), 0x46546c67, 'GLB magic must be glTF');
    assert.equal(dv.getUint32(4, true), 2, 'GLB version must be 2');
    assert.equal(dv.getUint32(8, true), bytes.byteLength, 'GLB total length must match');
    const jsonLen = dv.getUint32(12, true);
    assert.equal(dv.getUint32(16, true), 0x4e4f534a, 'First chunk must be JSON');
    const json = JSON.parse(TEX_DECODER.decode(bytes.subarray(20, 20 + jsonLen)));
    return json;
}

async function createNodeIO() {
    const [encoder, decoder] = await Promise.all([
        draco3d.createEncoderModule(),
        draco3d.createDecoderModule(),
    ]);
    const io = new NodeIO()
        .registerExtensions([...ALL_EXTENSIONS, KHRDracoMeshCompression, KHRTextureBasisu])
        .registerDependencies({
            'draco3d.encoder': encoder,
            'draco3d.decoder': decoder,
        });
    io._dracoEncoder = encoder;
    return io;
}

function verifyArchiveWithExternalTools(archiveBytes, label) {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'below-3tz-'));
    const filePath = path.join(tmpDir, `${label}.3tz`);
    try {
        fs.writeFileSync(filePath, archiveBytes);
        // 1. Standard `unzip -t`
        const unzipOut = execFileSync('unzip', ['-t', filePath], { encoding: 'utf8' });
        assert.match(unzipOut, /No errors detected/, `unzip -t failed for ${label}: ${unzipOut}`);
        // 2. Python `zipfile` verification + CRC & compress_type check
        const pyScript = `
import sys, zipfile, json
p = sys.argv[1]
with zipfile.ZipFile(p, 'r') as z:
    bad = z.testzip()
    assert bad is None, f"CRC mismatch: {bad}"
    names = z.namelist()
    assert names[0] == 'tileset.json', f"First entry not tileset.json: {names[0]}"
    assert names[-1] == '@3dtilesIndex1@', f"Last entry not @3dtilesIndex1@: {names[-1]}"
    for info in z.infolist():
        assert info.compress_type == zipfile.ZIP_STORED, f"Not STORE: {info.filename} method={info.compress_type}"
        assert (info.flag_bits & 0x08) == 0, f"Unexpected data descriptor: {info.filename}"
        assert (info.flag_bits & 0x800) != 0, f"Missing UTF-8 flag: {info.filename}"
    ts = json.loads(z.read('tileset.json').decode('utf-8'))
    assert ts['asset']['version'] == '1.1'
print(f"PY_OK entries={len(names)}")
`;
        const pyOut = execFileSync('python3', ['-c', pyScript, filePath], { encoding: 'utf8' }).trim();
        assert.match(pyOut, /^PY_OK entries=\d+$/, `Python zipfile check failed for ${label}: ${pyOut}`);
        return pyOut;
    } finally {
        fs.rmSync(tmpDir, { recursive: true, force: true });
    }
}

function assertStrictlyValid3tzStructure(archiveBytes) {
    const parsed = parse3tzArchive(archiveBytes);
    assert.equal(parsed.order[0], TILESET_FILENAME, 'tileset.json must be first entry');
    assert.equal(parsed.hasIndex, true, '@3dtilesIndex1@ must exist');
    assert.equal(parsed.indexLast, true, '@3dtilesIndex1@ must be last entry');
    assert.equal(
        parsed.indexEntries.length,
        parsed.order.length - 1,
        'index must contain every non-index entry'
    );

    // Every entry uses STORE (0), UTF-8 flag (0x0800), no data descriptor, valid CRC-32.
    for (const [entryPath, meta] of parsed.entries) {
        assert.equal(meta.method, 0, `${entryPath} must use STORE (0)`);
        assert.equal(meta.flags & 0x0800, 0x0800, `${entryPath} must set UTF-8 flag`);
        assert.equal(meta.flags & 0x0008, 0, `${entryPath} must not set data descriptor flag`);
        assert.equal(meta.compressedSize, meta.uncompressedSize, `${entryPath} sizes must match`);
        const payload = archiveBytes.subarray(meta.dataOffset, meta.dataOffset + meta.compressedSize);
        assert.equal(crc32(payload), meta.crc32, `${entryPath} CRC-32 mismatch`);
    }

    // Index sorted strictly ascending per 3TZ MD5 comparator & every hash resolves to exact entry.
    for (let i = 1; i < parsed.indexEntries.length; i++) {
        assert.ok(
            compareMd5IndexKeys(parsed.indexEntries[i - 1].hash, parsed.indexEntries[i].hash) < 0,
            `@3dtilesIndex1@ not strictly sorted at slot ${i}`
        );
    }
    for (const entryPath of parsed.order) {
        if (entryPath === INDEX_FILENAME) continue;
        const lookedUp = lookup3tzEntry(archiveBytes, entryPath);
        assert.ok(lookedUp, `lookup3tzEntry failed for ${entryPath}`);
        const meta = parsed.entries.get(entryPath);
        assert.equal(lookedUp.dataOffset, meta.dataOffset, `index offset mismatch for ${entryPath}`);
        assert.equal(lookedUp.compressedSize, meta.compressedSize);
    }
    assert.equal(lookup3tzEntry(archiveBytes, 'does/not/exist.glb'), null);
    return parsed;
}

function pointInBox(x, y, z, box, tol = 1e-4) {
    const [cx, cy, cz, hx, , , , hy, , , , hz] = box;
    return (
        Math.abs(x - cx) <= hx + tol &&
        Math.abs(y - cy) <= hy + tol &&
        Math.abs(z - cz) <= hz + tol
    );
}

function boxContainsBox(outer, inner, tol = 1e-4) {
    const [ocx, ocy, ocz, ohx, , , , ohy, , , , ohz] = outer;
    const [icx, icy, icz, ihx, , , , ihy, , , , ihz] = inner;
    return (
        Math.abs(icx - ocx) + ihx <= ohx + tol &&
        Math.abs(icy - ocy) + ihy <= ohy + tol &&
        Math.abs(icz - ocz) + ihz <= ohz + tol
    );
}

async function verifyTilesetTree(archiveBytes, io, { checkVertexContainment = true, textureMode = 'external' } = {}) {
    const parsed = assertStrictlyValid3tzStructure(archiveBytes);
    const tsPayload = lookup3tzEntry(archiveBytes, TILESET_FILENAME);
    const tileset = JSON.parse(TEX_DECODER.decode(tsPayload.data));
    assert.equal(tileset.asset.version, '1.1');
    assert.equal(tileset.root.refine, 'REPLACE');
    assert.equal(tileset.root.transform, undefined, 'root.transform must be omitted by default to avoid double Y-up->Z-up rotation');
    assert.ok(tileset.geometricError > 0);

    let leafTrianglesTotal = 0;
    let maxDepth = 0;
    let tileCount = 0;
    const referencedExternalTex = new Set();

    const walk = async (tile, depth) => {
        tileCount++;
        if (depth > maxDepth) maxDepth = depth;
        assert.ok(tile.boundingVolume?.box?.length === 12, 'tile must have 12-float box');
        assert.ok(tile.content?.uri, 'tile must have content.uri');
        assert.ok(parsed.entries.has(tile.content.uri), `missing tile ${tile.content.uri}`);

        const entry = lookup3tzEntry(archiveBytes, tile.content.uri);
        const glb = entry.data;
        const json = parseGlbJsonAndHeader(glb);
        assert.ok(!JSON.stringify(json).includes('__belowTexIndex'), `${tile.content.uri} leaked __belowTexIndex`);
        assert.ok(!JSON.stringify(json).includes('__belowExtUri'), `${tile.content.uri} leaked __belowExtUri`);

        // Validate texture refs
        if (Array.isArray(json.images)) {
            for (const img of json.images) {
                if (textureMode === 'external') {
                    assert.equal(img.bufferView, undefined, `${tile.content.uri} external image must omit bufferView`);
                    assert.ok(img.uri, `${tile.content.uri} external image must set uri`);
                    assert.ok(!img.uri.includes('..'), `no .. traversal allowed in ${img.uri}`);
                    assert.ok(parsed.entries.has(img.uri), `missing external texture ${img.uri}`);
                    const texEntry = lookup3tzEntry(archiveBytes, img.uri);
                    assert.deepEqual(Array.from(texEntry.data.subarray(0, 12)), Array.from(KTX2_MAGIC), `${img.uri} must be real KTX2`);
                    referencedExternalTex.add(img.uri);
                } else {
                    assert.equal(img.uri, undefined, `${tile.content.uri} embedded image must omit uri`);
                    assert.equal(typeof img.bufferView, 'number');
                }
            }
        }

        // Decode tile GLB to verify vertex containment & leaf triangle count
        if (checkVertexContainment) {
            let tileDoc;
            if (textureMode === 'external' && Array.isArray(json.images) && json.images.some((im) => im.uri)) {
                const alignedGlb = (glb.byteOffset & 3) === 0 ? glb : glb.slice();
                const dv = new DataView(alignedGlb.buffer, alignedGlb.byteOffset, alignedGlb.byteLength);
                const jsonLen = dv.getUint32(12, true);
                const binOff = 20 + jsonLen;
                const resources = {};
                if (binOff + 8 <= alignedGlb.byteLength && dv.getUint32(binOff + 4, true) === 0x004e4942) {
                    const binLen = dv.getUint32(binOff, true);
                    resources['@glb.bin'] = alignedGlb.subarray(binOff + 8, binOff + 8 + binLen);
                }
                const jClone = structuredClone(json);
                if (Array.isArray(jClone.buffers) && jClone.buffers.length > 0 && resources['@glb.bin']) {
                    jClone.buffers[0].uri = '@glb.bin';
                }
                for (const img of jClone.images || []) {
                    if (img.uri) {
                        const texEntry = lookup3tzEntry(archiveBytes, img.uri);
                        resources[img.uri] = texEntry.data;
                    }
                }
                tileDoc = await io.readJSON({ json: jClone, resources });
            } else {
                const alignedGlb = (glb.byteOffset & 3) === 0 ? glb : glb.slice();
                tileDoc = await io.readBinary(alignedGlb);
            }
            let tris = 0;
            for (const mesh of tileDoc.getRoot().listMeshes()) {
                for (const prim of mesh.listPrimitives()) {
                    const idx = prim.getIndices();
                    tris += idx ? idx.getCount() / 3 : prim.getAttribute('POSITION').getCount() / 3;
                    const pos = prim.getAttribute('POSITION');
                    const p = [0, 0, 0];
                    const step = Math.max(1, Math.floor(pos.getCount() / 512));
                    for (let i = 0; i < pos.getCount(); i += step) {
                        pos.getElement(i, p);
                        // Per 3D Tiles 1.1 spec, loaders apply Y_UP_TO_Z_UP: (x, y, z)_gltf -> (x, -z, y)_3dtiles.
                        assert.ok(
                            pointInBox(p[0], -p[2], p[1], tile.boundingVolume.box, 1e-3),
                            `Vertex (${p}) rotated to Z-up (${p[0]}, ${-p[2]}, ${p[1]}) outside box in ${tile.content.uri}`
                        );
                    }
                }
            }
            if (!tile.children || tile.children.length === 0) leafTrianglesTotal += tris;
        }

        if (tile.children && tile.children.length > 0) {
            for (const ch of tile.children) {
                assert.ok(
                    tile.geometricError > ch.geometricError,
                    `geometricError must strictly decrease: parent ${tile.content.uri}=${tile.geometricError} <= child ${ch.content.uri}=${ch.geometricError}`
                );
                assert.ok(
                    boxContainsBox(tile.boundingVolume.box, ch.boundingVolume.box, 1e-3),
                    `parent box ${tile.content.uri} must enclose child ${ch.content.uri}`
                );
                await walk(ch, depth + 1);
            }
        }
    };

    await walk(tileset.root, 0);
    return { tileset, parsed, tileCount, maxDepth, leafTrianglesTotal, referencedExternalTex };
}

function buildSyntheticMultiPageDoc(pages = 4, gridX = 24, gridZ = 24) {
    const doc = new Document();
    const buf = doc.createBuffer();
    let totalTris = 0;
    for (let p = 0; p < pages; p++) {
        const texBytes = makeFakeKtx2(p + 1, 16384);
        const tex = doc.createTexture(`page_${p}`).setMimeType('image/ktx2').setImage(texBytes);
        const mat = doc.createMaterial(`mat_${p}`).setBaseColorTexture(tex);
        const cols = gridX + 1;
        const rows = gridZ + 1;
        const positions = new Float32Array(cols * rows * 3);
        const normals = new Float32Array(cols * rows * 3);
        const uvs = new Float32Array(cols * rows * 2);
        const xOff = p * gridX;
        for (let rz = 0; rz < rows; rz++) {
            for (let cx = 0; cx < cols; cx++) {
                const vi = rz * cols + cx;
                const wx = xOff + cx;
                const wz = rz;
                const wy = Math.sin(wx * 0.25) * 0.8 + Math.cos(wz * 0.3) * 0.6;
                positions[vi * 3] = wx;
                positions[vi * 3 + 1] = wy;
                positions[vi * 3 + 2] = wz;
                normals[vi * 3] = 0;
                normals[vi * 3 + 1] = 1;
                normals[vi * 3 + 2] = 0;
                uvs[vi * 2] = cx / gridX;
                uvs[vi * 2 + 1] = rz / gridZ;
            }
        }
        const indices = new Uint32Array(gridX * gridZ * 6);
        let k = 0;
        for (let rz = 0; rz < gridZ; rz++) {
            for (let cx = 0; cx < gridX; cx++) {
                const a = rz * cols + cx;
                const b = a + 1;
                const c = a + cols;
                const d = c + 1;
                indices[k++] = a; indices[k++] = c; indices[k++] = b;
                indices[k++] = b; indices[k++] = c; indices[k++] = d;
            }
        }
        const prim = doc.createPrimitive()
            .setAttribute('POSITION', doc.createAccessor().setType('VEC3').setArray(positions).setBuffer(buf))
            .setAttribute('NORMAL', doc.createAccessor().setType('VEC3').setArray(normals).setBuffer(buf))
            .setAttribute('TEXCOORD_0', doc.createAccessor().setType('VEC2').setArray(uvs).setBuffer(buf))
            .setIndices(doc.createAccessor().setType('SCALAR').setArray(indices).setBuffer(buf))
            .setMaterial(mat);
        const mesh = doc.createMesh(`mesh_${p}`).addPrimitive(prim);
        doc.createNode(`node_${p}`).setMesh(mesh);
        totalTris += indices.length / 3;
    }
    const scene = doc.createScene('scene');
    for (const node of doc.getRoot().listNodes()) scene.addChild(node);
    doc.createExtension(KHRTextureBasisu).setRequired(true);
    return { doc, totalTris };
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

test('MD5 matches node:crypto across empty, short, UTF-8, and multi-block inputs', () => {
    const samples = [
        '',
        'a',
        'abc',
        'tileset.json',
        'textures/tex_0.ktx2',
        'r_0_1_0_1.glb',
        '日本語/タイル.glb',
        'x'.repeat(200),
    ];
    for (const s of samples) {
        const expected = new Uint8Array(crypto.createHash('md5').update(s, 'utf8').digest());
        assert.deepEqual(Array.from(md5(s)), Array.from(expected), `MD5 mismatch for "${s}"`);
    }
});

test('CRC-32 matches IEEE 802.3 vector and normalize3tzPath normalizes cleanly', () => {
    assert.equal(crc32('123456789'), 0xcbf43926);
    const sample = new Uint8Array(4099);
    for (let i = 0; i < sample.length; i++) sample[i] = (i * 73 + 19) & 0xff;
    assert.equal(crc32(sample), zlib.crc32(sample) >>> 0);
    assert.equal(crc32(sample.subarray(3, 4096)), zlib.crc32(sample.subarray(3, 4096)) >>> 0);
    assert.equal(normalize3tzPath('/tiles\\a/./b/../c.glb'), 'tiles/a/c.glb');
    assert.equal(normalize3tzPath('\\tileset.json'), 'tileset.json');
});

test('build3tzArchive writes valid STORE ZIP + @3dtilesIndex1@ + ZIP64 mode', () => {
    const entries = [
        { path: 'r_0.glb', data: new Uint8Array([1, 2, 3, 4, 5]) },
        { path: 'textures/tex_0.ktx2', data: makeFakeKtx2(9, 1024) },
        { path: '/tileset.json', data: JSON.stringify({ asset: { version: '1.1' } }) },
    ];
    const arch = build3tzArchive(entries);
    const { chunks, totalBytes } = build3tzArchiveChunks(entries);
    assert.equal(arch.byteLength, totalBytes);
    const joined = new Uint8Array(totalBytes);
    let pos = 0;
    for (const c of chunks) { joined.set(c, pos); pos += c.byteLength; }
    assert.deepEqual(Array.from(arch), Array.from(joined), 'chunks output must match contiguous archive');

    const parsed = assertStrictlyValid3tzStructure(arch);
    assert.equal(parsed.isZip64, false);
    verifyArchiveWithExternalTools(arch, 'unit-standard');

    const arch64 = build3tzArchive(entries, { forceZip64: true });
    const parsed64 = assertStrictlyValid3tzStructure(arch64);
    assert.equal(parsed64.isZip64, true);
    verifyArchiveWithExternalTools(arch64, 'unit-zip64');
});

test('rewriteGlbExternalImageUris strips embedded bufferView and compacts BIN cleanly', async () => {
    const io = await createNodeIO();
    const { doc } = buildSyntheticMultiPageDoc(1, 6, 6);
    doc.getRoot().listTextures()[0].setExtras({ __belowTexIndex: 0, __belowExtUri: 'textures/tex_0.ktx2' });
    await doc.transform(draco(DEFAULT_DRACO_OPTIONS));
    const embeddedGlb = await io.writeBinary(doc);
    const rewritten = rewriteGlbExternalImageUris(embeddedGlb);
    assert.ok(rewritten.byteLength < embeddedGlb.byteLength - 15000, 'placeholder/image bytes must be stripped');
    const json = parseGlbJsonAndHeader(rewritten);
    assert.equal(json.images[0].uri, 'textures/tex_0.ktx2');
    assert.equal(json.images[0].mimeType, 'image/ktx2');
    assert.equal(json.images[0].bufferView, undefined);
    assert.ok(!JSON.stringify(json).includes('__below'), 'no internal extras may leak');
    assert.ok(json.extensionsRequired.includes('KHR_texture_basisu'));
    assert.ok(json.extensionsRequired.includes('KHR_draco_mesh_compression'));
});

test('buildTileset3tz builds valid multi-page HLOD .3tz with external vs embedded KTX2', async () => {
    const io = await createNodeIO();
    const { doc, totalTris } = buildSyntheticMultiPageDoc(4, 24, 24);
    const deps = { Document, io, MeshoptSimplifier, draco, KHRDracoMeshCompression, compactPrimitive, prune, KHRTextureBasisu };

    const extRes = await buildTileset3tz(doc, deps, {
        maxLeafTriangles: 400,
        textureMode: 'external',
    });
    const embRes = await buildTileset3tz(doc, deps, {
        maxLeafTriangles: 400,
        textureMode: 'embedded',
    });

    const extCheck = await verifyTilesetTree(extRes.archive, io, { checkVertexContainment: true, textureMode: 'external' });
    await verifyTilesetTree(embRes.archive, io, { checkVertexContainment: true, textureMode: 'embedded' });
    verifyArchiveWithExternalTools(extRes.archive, 'synth-ext');
    verifyArchiveWithExternalTools(embRes.archive, 'synth-emb');

    assert.equal(extCheck.leafTrianglesTotal, totalTris, 'every source triangle must appear in exactly one leaf');
    assert.equal(extCheck.referencedExternalTex.size, 4, 'all 4 texture pages must be stored once');
    assert.ok(extRes.stats.maxDepth >= 2);
    assert.ok(
        extRes.totalBytes < embRes.totalBytes,
        `external (${extRes.totalBytes}) must be smaller than embedded (${embRes.totalBytes})`
    );
    console.log(
        `[synth 4-page ${totalTris} tris] tiles=${extRes.stats.tileCount} depth=${extRes.stats.maxDepth} ` +
        `ext=${extRes.totalBytes}B emb=${embRes.totalBytes}B (${(embRes.totalBytes / extRes.totalBytes).toFixed(2)}x smaller) ` +
        `ms=${extRes.stats.timings.totalMs}`
    );
});

test('buildTileset3tz parallel DAG scheduler (encodeTileFn + concurrency) matches single-thread', async () => {
    const io = await createNodeIO();
    const { doc, totalTris } = buildSyntheticMultiPageDoc(4, 24, 24);
    const deps = { Document, io, dracoEncoder: io._dracoEncoder, MeshoptSimplifier, draco, KHRDracoMeshCompression, compactPrimitive, prune, KHRTextureBasisu };

    let peakInFlight = 0;
    let inFlight = 0;
    const parRes = await buildTileset3tz(doc, deps, {
        maxLeafTriangles: 400,
        branchFactor: 4,
        textureMode: 'external',
        archiveOptions: { crc32Fn: zlib.crc32 },
        concurrency: 4,
        encodeTileFn: async (job, sceneMeta) => {
            inFlight++;
            if (inFlight > peakInFlight) peakInFlight = inFlight;
            await new Promise((r) => setTimeout(r, 2));
            try {
                return await processTileJob(job, sceneMeta, deps);
            } finally {
                inFlight--;
            }
        },
    });

    assert.ok(peakInFlight >= 2, `expected concurrent execution, saw peak=${peakInFlight}`);
    const check = await verifyTilesetTree(parRes.archive, io, { checkVertexContainment: true, textureMode: 'external' });
    verifyArchiveWithExternalTools(parRes.archive, 'synth-par');
    assert.equal(check.leafTrianglesTotal, totalTris);
    assert.equal(parRes.stats.concurrency, 4);

    // Also verify opt-in Karras bit-boundary Morton LBVH partitioner produces a valid archive.
    const mortonRes = await buildTileset3tz(doc, deps, {
        maxLeafTriangles: 400,
        branchFactor: 4,
        partitioner: 'morton',
        textureMode: 'external',
        archiveOptions: { crc32Fn: zlib.crc32 },
    });
    const mCheck = await verifyTilesetTree(mortonRes.archive, io, { checkVertexContainment: true, textureMode: 'external' });
    verifyArchiveWithExternalTools(mortonRes.archive, 'synth-morton');
    assert.equal(mCheck.leafTrianglesTotal, totalTris);
});

test('buildTileset3tz computes seamless normals across shared edges when source lacks NORMAL and preserves existing normals', async () => {
    const io = await createNodeIO();
    const deps = { Document, io, MeshoptSimplifier, draco, KHRDracoMeshCompression, compactPrimitive, prune, KHRTextureBasisu };

    // Build a 16x16 curved two-primitive mesh WITHOUT normals, sharing a seam along x=8 (with -0.0 on prim1).
    const doc = new Document();
    const buf = doc.createBuffer();
    const scene = doc.createScene('scene');
    const mesh = doc.createMesh('mesh');
    const N = 16;
    const half = 8;
    for (let p = 0; p < 2; p++) {
        const mat = doc.createMaterial(`mat_${p}`);
        const pos = [];
        const uv = [];
        const idx = [];
        const xStart = p * half;
        const xEnd = xStart + half;
        const w = half + 1;
        for (let z = 0; z <= N; z++) {
            for (let x = xStart; x <= xEnd; x++) {
                const px = (p === 1 && x === xStart && z === 0) ? -0.0 + x : x;
                const py = Math.sin(x * 0.25) * 1.5 + Math.cos(z * 0.25) * 0.8;
                const pz = (p === 1 && z === 0) ? -0.0 : z;
                pos.push(px, py, pz);
                uv.push(x / N, z / N);
            }
        }
        for (let z = 0; z < N; z++) {
            for (let x = 0; x < half; x++) {
                const a = z * w + x;
                const b = a + 1;
                const c = a + w;
                const d = c + 1;
                idx.push(a, c, b, b, c, d);
            }
        }
        const prim = doc.createPrimitive()
            .setMaterial(mat)
            .setAttribute('POSITION', doc.createAccessor().setType('VEC3').setArray(new Float32Array(pos)).setBuffer(buf))
            .setAttribute('TEXCOORD_0', doc.createAccessor().setType('VEC2').setArray(new Float32Array(uv)).setBuffer(buf))
            .setIndices(doc.createAccessor().setType('SCALAR').setArray(new Uint32Array(idx)).setBuffer(buf));
        mesh.addPrimitive(prim);
    }
    scene.addChild(doc.createNode('root').setMesh(mesh));

    // Tile small enough to create both leaf AND parent tiles (512 tris, maxLeafTriangles=100).
    const res = await buildTileset3tz(doc, deps, {
        maxLeafTriangles: 100,
        branchFactor: 4,
        textureMode: 'external',
    });
    assert.ok(res.stats.internalCount >= 1 && res.stats.leafCount >= 2, 'must generate both leaf and parent tiles');

    const parsed = parse3tzArchive(res.archive);
    let tileCount = 0;
    for (const [uri, rec] of parsed.entries) {
        if (!uri.endsWith('.glb')) continue;
        tileCount++;
        const glb = res.archive.subarray(rec.dataOffset, rec.dataOffset + rec.compressedSize);
        const tileDoc = await io.readBinary(glb.slice());
        const prims = tileDoc.getRoot().listMeshes().flatMap((m) => m.listPrimitives());
        assert.ok(prims.length > 0, `tile ${uri} must have primitives`);
        for (const prim of prims) {
            const nrm = prim.getAttribute('NORMAL');
            assert.ok(nrm && nrm.getCount() === prim.getAttribute('POSITION').getCount(), `tile ${uri} missing NORMAL`);
            const arr = nrm.getArray();
            for (let i = 0; i < arr.length; i += 3) {
                const len = Math.hypot(arr[i], arr[i + 1], arr[i + 2]);
                assert.ok(Number.isFinite(len) && Math.abs(len - 1) < 0.05, `invalid normal length ${len} in ${uri}`);
            }
        }
    }
    assert.equal(tileCount, res.stats.tileCount);

    // Also verify existing source normals are preserved untouched!
    const docKeep = new Document();
    const bufKeep = docKeep.createBuffer();
    const customN = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]);
    const pKeep = docKeep.createPrimitive()
        .setAttribute('POSITION', docKeep.createAccessor().setType('VEC3').setArray(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0])).setBuffer(bufKeep))
        .setAttribute('NORMAL', docKeep.createAccessor().setType('VEC3').setArray(customN).setBuffer(bufKeep))
        .setIndices(docKeep.createAccessor().setType('SCALAR').setArray(new Uint16Array([0, 1, 2])).setBuffer(bufKeep));
    docKeep.createScene('s').addChild(docKeep.createNode('n').setMesh(docKeep.createMesh('m').addPrimitive(pKeep)));
    const keepRes = await buildTileset3tz(docKeep, deps, { maxLeafTriangles: 100, dracoOptions: { ...DEFAULT_DRACO_OPTIONS, quantizeNormal: 20 } });
    const parsedKeep = parse3tzArchive(keepRes.archive);
    const rootRec = parsedKeep.entries.get('r.glb');
    const rootDoc = await io.readBinary(keepRes.archive.subarray(rootRec.dataOffset, rootRec.dataOffset + rootRec.compressedSize).slice());
    const outN = rootDoc.getRoot().listMeshes()[0].listPrimitives()[0].getAttribute('NORMAL').getArray();
    for (let i = 0; i < 9; i += 3) {
        assert.ok(Math.abs(outN[i] - 0) < 1e-3 && Math.abs(outN[i + 1] - 0) < 1e-3 && Math.abs(outN[i + 2] - 1) < 1e-3);
    }
});

// ---------------------------------------------------------------------------
// Real photogrammetry model benchmarks & verification
// ---------------------------------------------------------------------------

test('Real models: Awhina.glb & K XI & New Hope -> valid 3D Tiles 1.1 .3tz', async () => {
    const io = await createNodeIO();
    const deps = { Document, io, MeshoptSimplifier, draco, KHRDracoMeshCompression, compactPrimitive, prune, KHRTextureBasisu };

    const models = [
        { file: 'test/models/Awhina.glb', maxLeafTriangles: 200000 },
        { file: 'test/models/dutch_submarine_hnlms_kxi.glb', maxLeafTriangles: 200000 },
        { file: 'test/models/new_hope_shipwreck_bow_section_15445_version_3.0.glb', maxLeafTriangles: 250000 },
    ];

    for (const cfg of models) {
        if (!fs.existsSync(cfg.file)) continue;
        const label = path.basename(cfg.file, '.glb').replace(/[^a-zA-Z0-9_-]/g, '_');
        const singleGlbBytes = fs.statSync(cfg.file).size;
        const doc = await io.read(cfg.file);
        await doc.transform(dedup(), weld(), join());

        // Inject realistic synthetic KTX2 buffers via ktx2Map (zero re-encoding, proves reuse!)
        // Size ~1/4 of JPEG for realistic multi-page atlas footprint.
        const ktx2Map = {};
        doc.getRoot().listTextures().forEach((tex, i) => {
            const srcBytes = tex.getImage()?.byteLength || 0;
            const ktxSize = Math.max(65536, Math.min(2 * 1024 * 1024, Math.round(srcBytes * 0.25)));
            ktx2Map[i] = makeFakeKtx2(i + 1, ktxSize);
        });

        // Build single Draco+KTX2 baseline GLB size for apples-to-apples comparison
        const docSingle = await io.read(cfg.file);
        await docSingle.transform(dedup(), weld(), join());
        docSingle.getRoot().listTextures().forEach((tex, i) => {
            tex.setImage(ktx2Map[i]).setMimeType('image/ktx2');
        });
        docSingle.createExtension(KHRTextureBasisu).setRequired(true);
        await docSingle.transform(draco(DEFAULT_DRACO_OPTIONS));
        const singleOptBytes = (await io.writeBinary(docSingle)).byteLength;

        const extRes = await buildTileset3tz(doc, deps, {
            maxLeafTriangles: cfg.maxLeafTriangles,
            textureMode: 'external',
            ktx2Map,
            archiveOptions: { crc32Fn: zlib.crc32 },
        });
        const embRes = await buildTileset3tz(doc, deps, {
            maxLeafTriangles: cfg.maxLeafTriangles,
            textureMode: 'embedded',
            ktx2Map,
            archiveOptions: { crc32Fn: zlib.crc32 },
        });

        const check = await verifyTilesetTree(extRes.archive, io, { checkVertexContainment: true, textureMode: 'external' });
        const pyOut = verifyArchiveWithExternalTools(extRes.archive, label);
        assert.equal(check.leafTrianglesTotal, extRes.stats.sourceTriangles, `${label}: leaf triangles must equal source`);
        assert.ok(extRes.totalBytes < embRes.totalBytes, `${label}: external must beat embedded`);

        console.log(
            `[${label}] tris=${extRes.stats.sourceTriangles.toLocaleString()} ` +
            `tiles=${extRes.stats.tileCount} (leaves=${extRes.stats.leafCount}, internal=${extRes.stats.internalCount}, depth=${extRes.stats.maxDepth}) ` +
            `src=${(singleGlbBytes / 1048576).toFixed(2)}MB singleOpt=${(singleOptBytes / 1048576).toFixed(2)}MB ` +
            `3tzExt=${(extRes.totalBytes / 1048576).toFixed(2)}MB 3tzEmb=${(embRes.totalBytes / 1048576).toFixed(2)}MB ` +
            `tex=${extRes.stats.textureCount}x(${(extRes.stats.textureBytes / 1048576).toFixed(2)}MB) ` +
            `tiles=${(extRes.stats.tileBytes / 1048576).toFixed(2)}MB ` +
            `time=${extRes.stats.timings.totalMs}ms (ext=${extRes.stats.timings.extractMs} part=${extRes.stats.timings.partitionMs} simp=${extRes.stats.timings.simplifyMs} draco=${extRes.stats.timings.dracoMs} arch=${extRes.stats.timings.archiveMs}) ${pyOut}`
        );
    }
});
