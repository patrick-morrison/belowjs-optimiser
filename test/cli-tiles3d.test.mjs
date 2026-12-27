import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, writeFileSync, rmSync, mkdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Document, NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS, KHRTextureBasisu } from '@gltf-transform/extensions';
import { write as writeKtx2, VK_FORMAT_R8G8B8A8_UNORM } from 'ktx-parse';
import { tileTo3tz, untileFrom3tz, weldGroupSpatialHash } from '../src/tiles3d.js';
import { parse3tzArchive, Y_UP_TO_Z_UP_TRANSFORM, Z_UP_TO_Y_UP_TRANSFORM } from '../browser/tiles3d-3tz.js';

function makeGridGlb(gridN = 16, pages = 2) {
  const doc = new Document();
  const buf = doc.createBuffer();
  const scene = doc.createScene('scene');
  const mesh = doc.createMesh('mesh');
  for (let p = 0; p < pages; p++) {
    const levelData = new Uint8Array(4 * 4 * 4).fill(p === 0 ? 120 : 200);
    const texBytes = writeKtx2({
      vkFormat: VK_FORMAT_R8G8B8A8_UNORM,
      typeSize: 1,
      pixelWidth: 4,
      pixelHeight: 4,
      pixelDepth: 0,
      layerCount: 0,
      faceCount: 1,
      supercompressionScheme: 0,
      levels: [{ levelData, uncompressedByteLength: levelData.byteLength }],
      dataFormatDescriptor: [{
        vendorId: 0,
        descriptorType: 0,
        versionNumber: 2,
        colorModel: 1,
        colorPrimaries: 1,
        transferFunction: 1,
        flags: 0,
        texelBlockDimension: [0, 0, 0, 0],
        bytesPlane: [4, 0, 0, 0, 0, 0, 0, 0],
        samples: [],
      }],
      keyValue: {},
      globalData: null,
    });
    const tex = doc.createTexture(`tex_${p}`).setImage(texBytes).setMimeType('image/ktx2');
    const mat = doc.createMaterial(`mat_${p}`).setBaseColorTexture(tex);
    const pos = [];
    const norm = [];
    const uv = [];
    const idx = [];
    for (let z = 0; z <= gridN; z++) {
      for (let x = 0; x <= gridN; x++) {
        pos.push(x + p * (gridN + 2), Math.sin(x * 0.3) * 0.5 + z * 0.05, z);
        norm.push(0, 1, 0);
        uv.push(x / gridN, z / gridN);
      }
    }
    const stride = gridN + 1;
    for (let z = 0; z < gridN; z++) {
      for (let x = 0; x < gridN; x++) {
        const a = z * stride + x;
        const b = a + 1;
        const c = a + stride;
        const d = c + 1;
        idx.push(a, c, b, b, c, d);
      }
    }
    const prim = doc.createPrimitive()
      .setMaterial(mat)
      .setAttribute('POSITION', doc.createAccessor().setType('VEC3').setArray(new Float32Array(pos)).setBuffer(buf))
      .setAttribute('NORMAL', doc.createAccessor().setType('VEC3').setArray(new Float32Array(norm)).setBuffer(buf))
      .setAttribute('TEXCOORD_0', doc.createAccessor().setType('VEC2').setArray(new Float32Array(uv)).setBuffer(buf))
      .setIndices(doc.createAccessor().setType('SCALAR').setArray(new Uint32Array(idx)).setBuffer(buf));
    mesh.addPrimitive(prim);
  }
  doc.createExtension(KHRTextureBasisu).setRequired(true);
  scene.addChild(doc.createNode('root').setMesh(mesh));
  return doc;
}

function readGlbStats(path) {
  const buf = readFileSync(path);
  const magic = buf.readUInt32LE(0);
  const version = buf.readUInt32LE(4);
  const jLen = buf.readUInt32LE(12);
  const json = JSON.parse(buf.toString('utf8', 20, 20 + jLen));
  let tris = 0;
  for (const m of json.meshes || []) {
    for (const p of m.primitives || []) {
      tris += (json.accessors[p.indices].count || 0) / 3;
    }
  }
  return { magic, version, json, tris, textures: (json.textures || []).length };
}

test('CLI tile -> untile round-trips exact tris, bboxes, KTX2, depth, and transforms', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'below-cli-3tz-'));
  try {
    const io = new NodeIO().registerExtensions(ALL_EXTENSIONS);
    const srcDoc = makeGridGlb(16, 2);
    const extras = { author: 'A. Diver', license: 'CC-BY-4.0', source: 'https://example.com/wreck' };
    Object.assign(srcDoc.getRoot().getAsset(), { copyright: '2023 A. Diver', extras });
    const credits = { copyright: '2023 A. Diver', ...extras };
    const srcGlb = join(dir, 'src.glb');
    writeFileSync(srcGlb, await io.writeBinary(srcDoc));

    const out3tz = join(dir, 'out.3tz');
    const tileRes = await tileTo3tz(srcGlb, {
      output: out3tz,
      maxLeafTriangles: 256,
      branchFactor: 4,
      concurrency: 2,
    });
    assert.equal(tileRes.initialTriangles, 1024);
    assert.ok(tileRes.tileCount >= 5);
    assert.equal(tileRes.ktx2Passthrough, 2);
    assert.equal(tileRes.ktx2Encoded, 0);

    // 1. Default fast direct-streaming untile (leaves)
    const mergedRaw = join(dir, 'merged-raw.glb');
    const rawRes = await untileFrom3tz(out3tz, { output: mergedRaw, concurrency: 2 });
    assert.equal(rawRes.polygonsAfter, 1024);
    assert.equal(rawRes.textureCount, 2);
    const stRaw = readGlbStats(mergedRaw);
    assert.equal(stRaw.magic, 0x46546c67);
    assert.equal(stRaw.version, 2);
    assert.equal(stRaw.tris, 1024);
    assert.equal(stRaw.textures, 2);
    assert.equal(stRaw.json.asset.copyright, credits.copyright);
    assert.deepEqual(stRaw.json.asset.extras, credits);
    assert.ok(stRaw.json.extensionsRequired?.includes('KHR_texture_basisu'));

    // 2. Depth=0 untile (single root tile!)
    const mergedD0 = join(dir, 'merged-d0.glb');
    const d0Res = await untileFrom3tz(out3tz, { output: mergedD0, maxDepth: 0, concurrency: 2 });
    assert.equal(d0Res.tileCount, 1);
    assert.ok(d0Res.polygonsAfter <= 1024);

    // 3. Simplify + Draco untile
    const mergedSimp = join(dir, 'merged-simp.glb');
    const simpRes = await untileFrom3tz(out3tz, { output: mergedSimp, weld: true, targetPolygons: 400, useDraco: true, concurrency: 2 });
    assert.ok(simpRes.polygonsAfter <= 420);
    const stSimp = readGlbStats(mergedSimp);
    assert.equal(stSimp.json.asset.copyright, credits.copyright);
    assert.deepEqual(stSimp.json.asset.extras, credits);
    assert.ok(stSimp.json.extensionsRequired?.includes('KHR_draco_mesh_compression'));

    // 4. Directory tileset.json with non-identity root.transform (translate Z+10 in 3D Tiles Z-up = Y+10 in glTF Y-up!)
    const extDir = join(dir, 'extracted');
    mkdirSync(extDir, { recursive: true });
    const archiveBytes = new Uint8Array(readFileSync(out3tz));
    const parsed = parse3tzArchive(archiveBytes);
    for (const [relPath, entry] of parsed.entries) {
      if (relPath === '@3dtilesIndex1@') continue;
      const dest = join(extDir, relPath);
      mkdirSync(join(dest, '..'), { recursive: true });
      writeFileSync(dest, archiveBytes.subarray(entry.dataOffset, entry.dataOffset + entry.compressedSize));
    }
    const tilesetPath = join(extDir, 'tileset.json');
    const ts = JSON.parse(readFileSync(tilesetPath, 'utf8'));
    assert.deepEqual(ts.asset.extras, credits);
    ts.root.transform = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 5, 0, 10, 1]; // +5 X, +10 Z (up in Z-up!)
    writeFileSync(tilesetPath, JSON.stringify(ts));

    const mergedShift = join(dir, 'merged-shift.glb');
    await untileFrom3tz(extDir, { output: mergedShift, concurrency: 2 });
    const shiftDoc = await io.read(mergedShift);
    const rawDoc = await io.read(mergedRaw);
    let minRawY = Infinity, minShiftY = Infinity, minRawX = Infinity, minShiftX = Infinity;
    for (const p of rawDoc.getRoot().listMeshes()[0].listPrimitives()) {
      const a = p.getAttribute('POSITION').getArray();
      for (let i = 0; i < a.length; i += 3) {
        if (a[i] < minRawX) minRawX = a[i];
        if (a[i + 1] < minRawY) minRawY = a[i + 1];
      }
    }
    for (const p of shiftDoc.getRoot().listMeshes()[0].listPrimitives()) {
      const a = p.getAttribute('POSITION').getArray();
      for (let i = 0; i < a.length; i += 3) {
        if (a[i] < minShiftX) minShiftX = a[i];
        if (a[i + 1] < minShiftY) minShiftY = a[i + 1];
      }
    }
    assert.ok(Math.abs((minShiftX - minRawX) - 5) < 1e-2, `Expected +5 X shift, got ${minShiftX - minRawX}`);
    assert.ok(Math.abs((minShiftY - minRawY) - 10) < 1e-2, `Expected +10 Y (Z-up) shift, got ${minShiftY - minRawY}`);

    // 5. Rejects non-1.1 tileset and legacy .b3dm cleanly
    const badTs = join(dir, 'bad-v10.json');
    writeFileSync(badTs, JSON.stringify({ asset: { version: '1.0' }, root: { content: { uri: 'a.b3dm' }, geometricError: 0 } }));
    await assert.rejects(() => untileFrom3tz(badTs, { output: join(dir, 'x.glb') }), /3D Tiles 1\.1/);
    const badB3dm = join(dir, 'bad-b3dm.json');
    writeFileSync(badB3dm, JSON.stringify({ asset: { version: '1.1' }, root: { content: { uri: 'a.b3dm' }, geometricError: 0 } }));
    await assert.rejects(() => untileFrom3tz(badB3dm, { output: join(dir, 'y.glb') }), /Only 3D Tiles 1\.1 \.glb/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('Y_UP_TO_Z_UP_TRANSFORM and Z_UP_TO_Y_UP_TRANSFORM are exact inverses', () => {
  for (let row = 0; row < 4; row++) {
    for (let col = 0; col < 4; col++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) sum += Z_UP_TO_Y_UP_TRANSFORM[k * 4 + row] * Y_UP_TO_Z_UP_TRANSFORM[col * 4 + k];
      assert.equal(sum, row === col ? 1 : 0);
    }
  }
});

test('weldGroupSpatialHash welds 27-neighbor sub-mm seams while preserving UV & normal splits', () => {
  // Two triangles meeting at x = 1.0 (which sits right on a cell boundary for tolerance = 0.002!)
  // Seam vertex pair A (v1 vs v3): straddles x = 1.0 by 0.0004m, SAME UV & normal -> MUST weld!
  // Seam vertex pair B (v2 vs v4): straddles x = 1.0 by 0.0004m, DIFFERENT UV (chart seam!) -> MUST NOT merge index, MUST snap position!
  const group = {
    pos: new Float32Array([
      0.0, 0.0, 0.0,       // v0 (tile 0)
      0.9998, 0.0, 0.0,    // v1 (tile 0 seam A)
      0.9998, 1.0, 0.0,    // v2 (tile 0 seam B)
      1.0002, 0.0, 0.0,    // v3 (tile 1 seam A -> within 0.0004m of v1, matching UV/norm)
      1.0002, 1.0, 0.0,    // v4 (tile 1 seam B -> within 0.0004m of v2, DIFFERENT UV!)
      2.0, 0.5, 0.0,       // v5 (tile 1)
    ]),
    norm: new Float32Array([
      0, 0, 1,
      0, 0, 1,
      0, 0, 1,
      0, 0, 1,
      0, 0, 1,
      0, 0, 1,
    ]),
    uv: new Float32Array([
      0.0, 0.0,
      0.5, 0.0,
      0.5, 1.0,
      0.5001, 0.0, // within uvTolerance of v1
      0.85, 1.0,   // UV chart jump from v2 (0.5 -> 0.85)
      1.0, 0.5,
    ]),
    col: null,
    colorSize: 0,
    idx: new Uint32Array([0, 1, 2, 3, 5, 4]),
    tileIds: new Int32Array([0, 0, 0, 1, 1, 1]),
  };

  const stats = weldGroupSpatialHash(group, { tolerance: 0.002 });
  assert.equal(stats.weldedVertices, 1, 'Seam pair A (matching UV+normal) must weld');
  assert.equal(stats.snappedSeamVertices, 1, 'Seam pair B (UV split) must snap position without merging');
  assert.equal(stats.verticesAfter, 5, '6 verts - 1 welded = 5 verts');
  assert.equal(group.idx.length, 6, 'Exact triangle count preserved (2 tris)');

  // Triangle 0 (0,1,2) and Triangle 1 (3,5,4) must now share the welded seam A index,
  // while keeping distinct indices for seam B whose positions are bit-identical!
  const a0 = group.idx[1], a1 = group.idx[3];
  assert.equal(a0, a1, 'Welded seam A shares vertex index across triangles');
  const b0 = group.idx[2], b1 = group.idx[5];
  assert.notEqual(b0, b1, 'UV-split seam B retains separate vertex indices');
  assert.equal(group.pos[b0 * 3], group.pos[b1 * 3], 'UV-split seam B snapped X to zero gap');
  assert.equal(group.pos[b0 * 3 + 1], group.pos[b1 * 3 + 1], 'UV-split seam B snapped Y to zero gap');
  assert.equal(group.pos[b0 * 3 + 2], group.pos[b1 * 3 + 2], 'UV-split seam B snapped Z to zero gap');
  assert.ok(Math.abs(group.uv[b0 * 2] - 0.5) < 1e-5 && Math.abs(group.uv[b1 * 2] - 0.85) < 1e-5, 'UV split values preserved');
});

test('untile --weld-tolerance welds real Draco-quantized tile seams & preserves bounds/triangles', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'below-cli-weld-'));
  try {
    const io = new NodeIO().registerExtensions(ALL_EXTENSIONS);
    const srcDoc = makeGridGlb(16, 2);
    const srcGlb = join(dir, 'src.glb');
    writeFileSync(srcGlb, await io.writeBinary(srcDoc));

    const out3tz = join(dir, 'out.3tz');
    await tileTo3tz(srcGlb, {
      output: out3tz,
      preset: 'compact', // 14-bit Draco introduces larger cross-tile quantization deltas
      maxLeafTriangles: 256,
      branchFactor: 4,
      concurrency: 2,
    });

    const rawGlb = join(dir, 'raw.glb');
    const weldedGlb = join(dir, 'welded.glb');
    const rawRes = await untileFrom3tz(out3tz, { output: rawGlb, concurrency: 2 });
    const weldRes = await untileFrom3tz(out3tz, { output: weldedGlb, weldTolerance: 0.05, concurrency: 2 });

    assert.equal(weldRes.polygonsAfter, rawRes.polygonsAfter, 'Exact triangle count preserved');
    assert.ok(weldRes.weldedVertices > 0, `Expected cross-tile seam vertices welded (got ${weldRes.weldedVertices})`);
    assert.ok(weldRes.outputSize < rawRes.outputSize, 'Welded GLB must be smaller due to deduplicated seam vertices');

    // Verify worker-computed accessor POSITION min/max matches actual vertices tightly
    const st = readGlbStats(weldedGlb);
    assert.equal(st.magic, 0x46546c67);
    assert.equal(st.version, 2);
    const weldedDoc = await io.read(weldedGlb);
    for (let pi = 0; pi < st.json.meshes[0].primitives.length; pi++) {
      const pJson = st.json.meshes[0].primitives[pi];
      const posAccJson = st.json.accessors[pJson.attributes.POSITION];
      const posArr = weldedDoc.getRoot().listMeshes()[0].listPrimitives()[pi].getAttribute('POSITION').getArray();
      let minX = Infinity, maxX = -Infinity;
      for (let i = 0; i < posArr.length; i += 3) {
        if (posArr[i] < minX) minX = posArr[i];
        if (posArr[i] > maxX) maxX = posArr[i];
      }
      assert.ok(Math.abs(posAccJson.min[0] - minX) < 1e-5, 'POSITION accessor min[0] exact');
      assert.ok(Math.abs(posAccJson.max[0] - maxX) < 1e-5, 'POSITION accessor max[0] exact');
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('pipelined KTX2 encoding preserves multiple distinct PNG textures without deduplication collisions', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'below-cli-ktx2-'));
  try {
    const sharp = (await import('sharp')).default;
    const pngA = await sharp({ create: { width: 16, height: 16, channels: 3, background: { r: 220, g: 40, b: 40 } } }).png().toBuffer();
    const pngB = await sharp({ create: { width: 16, height: 16, channels: 3, background: { r: 40, g: 40, b: 220 } } }).png().toBuffer();

    const doc = new Document();
    const buf = doc.createBuffer();
    const mesh = doc.createMesh('two_tex');
    for (let p = 0; p < 2; p++) {
      const tex = doc.createTexture(`t_${p}`).setImage(new Uint8Array(p === 0 ? pngA : pngB)).setMimeType('image/png');
      const mat = doc.createMaterial(`m_${p}`).setBaseColorTexture(tex);
      const x0 = p * 2;
      const prim = doc.createPrimitive()
        .setMaterial(mat)
        .setAttribute('POSITION', doc.createAccessor().setType('VEC3').setArray(new Float32Array([x0, 0, 0, x0 + 1, 0, 0, x0, 1, 0])).setBuffer(buf))
        .setAttribute('TEXCOORD_0', doc.createAccessor().setType('VEC2').setArray(new Float32Array([0, 0, 1, 0, 0, 1])).setBuffer(buf))
        .setIndices(doc.createAccessor().setType('SCALAR').setArray(new Uint32Array([0, 1, 2])).setBuffer(buf));
      mesh.addPrimitive(prim);
    }
    doc.createScene('scene').addChild(doc.createNode('root').setMesh(mesh));
    const io = new NodeIO().registerExtensions(ALL_EXTENSIONS);
    const srcGlb = join(dir, 'two_png.glb');
    writeFileSync(srcGlb, await io.writeBinary(doc));

    const out3tz = join(dir, 'two_png.3tz');
    const tileRes = await tileTo3tz(srcGlb, { output: out3tz, encodeKtx2: true, concurrency: 2 });
    assert.equal(tileRes.ktx2Encoded, 2, 'Both distinct PNGs encoded to KTX2');

    const parsed = parse3tzArchive(new Uint8Array(readFileSync(out3tz)));
    const texEntries = parsed.order.filter((p) => p.startsWith('textures/') && p.endsWith('.ktx2'));
    assert.equal(texEntries.length, 2, 'Both distinct KTX2 files preserved in .3tz archive');

    const mergedGlb = join(dir, 'merged.glb');
    const untileRes = await untileFrom3tz(out3tz, { output: mergedGlb, concurrency: 2 });
    assert.equal(untileRes.textureCount, 2, 'Untile preserves both distinct KTX2 textures');
    assert.equal(untileRes.polygonsAfter, 2);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
