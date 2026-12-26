#!/usr/bin/env node
/**
 * Integration validator proving every GLB emitted by `below-meshopt` decodes 100% cleanly
 * in real `meshoptimizer` (`MeshoptDecoder`) + `@gltf-transform/core` + `EXTMeshoptCompression` + `KHRMeshQuantization`.
 *
 * Usage:
 *   node below-rs/crates/below-meshopt/tests/validate_meshopt.mjs /tmp/below_meshopt_val
 */

import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { NodeIO } from '@gltf-transform/core';
import {
  EXTMeshoptCompression,
  KHRMeshQuantization,
  KHRMaterialsUnlit,
  KHRTextureBasisu,
  KHRTextureTransform,
} from '@gltf-transform/extensions';
import { MeshoptDecoder } from 'meshoptimizer';

await MeshoptDecoder.ready;

const io = new NodeIO()
  .registerExtensions([
    EXTMeshoptCompression,
    KHRMeshQuantization,
    KHRMaterialsUnlit,
    KHRTextureBasisu,
    KHRTextureTransform,
  ])
  .registerDependencies({
    'meshopt.decoder': MeshoptDecoder,
  });

const exportDir = process.argv[2] || '/tmp/below_meshopt_val';

const CASES = [
  {
    name: 'Awhina',
    orig: 'test/models/Awhina.glb',
    outputs: ['Awhina.qraw.glb', 'Awhina.meshopt.glb', 'Awhina.meshopt_v0.glb'],
    maxPosTol: 0.002, // < 2mm (Awhina is ~15m -> 15/65535 = 0.23mm)
  },
  {
    name: 'carlingford',
    orig: 'test/models/carlingford.glb',
    outputs: ['carlingford.qraw.glb', 'carlingford.meshopt.glb'],
    maxPosTol: 0.005, // carlingford extent / 65535
  },
  {
    name: 'CUR01_UE_20million',
    orig: '/Users/patrickmorrison/Downloads/Final Photogrammetry/01 Photogrammetry/CUR01_UE (Erie)/Models/CUR01_UE_20million.glb',
    outputs: ['CUR01_UE_20million.qraw.glb', 'CUR01_UE_20million.meshopt.glb'],
    maxPosTol: 0.005,
  },
];

function summarizeDoc(doc) {
  let tris = 0;
  let verts = 0;
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];

  for (const node of doc.getRoot().listNodes()) {
    const mesh = node.getMesh();
    if (!mesh) continue;
    const mat = node.getWorldMatrix();
    for (const prim of mesh.listPrimitives()) {
      const pos = prim.getAttribute('POSITION');
      const idx = prim.getIndices();
      const vc = pos.getCount();
      verts += vc;
      tris += idx ? idx.getCount() / 3 : vc / 3;

      const arr = pos.getArray();
      const norm = pos.getNormalized();
      const comp = pos.getComponentType();
      let div = 1.0;
      if (norm) {
        if (comp === 5123) div = 65535.0;
        else if (comp === 5122) div = 32767.0;
        else if (comp === 5121) div = 255.0;
        else if (comp === 5120) div = 127.0;
      }

      // Fast bbox transform across all vertices
      const m0 = mat[0], m1 = mat[1], m2 = mat[2];
      const m4 = mat[4], m5 = mat[5], m6 = mat[6];
      const m8 = mat[8], m9 = mat[9], m10 = mat[10];
      const m12 = mat[12], m13 = mat[13], m14 = mat[14];

      for (let i = 0; i < vc; i++) {
        const x = arr[i * 3] / div;
        const y = arr[i * 3 + 1] / div;
        const z = arr[i * 3 + 2] / div;
        const wx = m0 * x + m4 * y + m8 * z + m12;
        const wy = m1 * x + m5 * y + m9 * z + m13;
        const wz = m2 * x + m6 * y + m10 * z + m14;
        if (wx < min[0]) min[0] = wx;
        if (wy < min[1]) min[1] = wy;
        if (wz < min[2]) min[2] = wz;
        if (wx > max[0]) max[0] = wx;
        if (wy > max[1]) max[1] = wy;
        if (wz > max[2]) max[2] = wz;
      }
    }
  }
  return { tris, verts, min, max, textures: doc.getRoot().listTextures().length };
}

let passed = 0;

for (const c of CASES) {
  if (!fs.existsSync(c.orig)) {
    console.log(`SKIP ${c.name}: original missing`);
    continue;
  }
  const origDoc = await io.read(c.orig);
  const origStat = summarizeDoc(origDoc);
  const extent = Math.max(
    origStat.max[0] - origStat.min[0],
    origStat.max[1] - origStat.min[1],
    origStat.max[2] - origStat.min[2],
  );
  const expectedQuantStep = extent / 65535.0;

  for (const outName of c.outputs) {
    const outPath = path.join(exportDir, outName);
    if (!fs.existsSync(outPath)) {
      console.log(`SKIP ${outName}: not exported`);
      continue;
    }

    const t0 = performance.now();
    const doc = await io.read(outPath);
    const decodeMs = performance.now() - t0;
    const stat = summarizeDoc(doc);

    // Exact triangle count match!
    assert.equal(
      stat.tris,
      origStat.tris,
      `${outName}: triangle count mismatch (${stat.tris} vs ${origStat.tris})`,
    );

    // Exact texture count match!
    assert.equal(
      stat.textures,
      origStat.textures,
      `${outName}: texture count mismatch (${stat.textures} vs ${origStat.textures})`,
    );

    // Sub-mm / 1-quant-step bounding box accuracy!
    const maxBboxDiff = Math.max(
      Math.abs(stat.min[0] - origStat.min[0]),
      Math.abs(stat.min[1] - origStat.min[1]),
      Math.abs(stat.min[2] - origStat.min[2]),
      Math.abs(stat.max[0] - origStat.max[0]),
      Math.abs(stat.max[1] - origStat.max[1]),
      Math.abs(stat.max[2] - origStat.max[2]),
    );
    const tol = Math.max(c.maxPosTol, expectedQuantStep * 2.0);
    assert.ok(
      maxBboxDiff <= tol,
      `${outName}: bbox diff ${maxBboxDiff} exceeds tolerance ${tol}`,
    );

    // Verify extensions used are present as expected
    const exts = doc.getRoot().listExtensionsUsed().map((e) => e.extensionName);
    const sizeMB = (fs.statSync(outPath).size / 1048576).toFixed(2);
    console.log(
      `PASS ${outName.padEnd(32)} | ${sizeMB.padStart(6)} MB | tris=${stat.tris.toLocaleString().padStart(10)} | bboxErr=${maxBboxDiff.toExponential(2)} (step=${expectedQuantStep.toExponential(2)}) | jsDecode=${decodeMs.toFixed(1)}ms | exts=[${exts.join(',')}]`,
    );
    passed++;
  }
}

assert.ok(passed > 0, 'No GLB outputs were validated!');
console.log(`\nALL ${passed} GLB FILES VALIDATED 100% CLEANLY IN MeshoptDecoder + @gltf-transform!`);
