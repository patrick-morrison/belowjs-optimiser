import { parentPort } from 'node:worker_threads';
import { readFileSync } from 'node:fs';
import draco3d from 'draco3dgltf';

// Lazy module loaders: workers doing `decode-tile` NEVER parse @gltf-transform, meshoptimizer,
// or tiles3d-3tz.js (cuts 8-worker cold startup by ~50%!).
let ioPromise = null;
let dracoEncoderPromise = null;
let dracoDecoderPromise = null;
let meshoptPromise = null;
let tiles3dModPromise = null;
let wasmInstancePromise = null;
let sharpPromise = null;

// Reusable grow-only WASM scratch buffer for direct Draco attribute/index decoding.
let dracoScratchPtr = 0;
let dracoScratchCap = 0;

function getDracoEncoder() {
  if (!dracoEncoderPromise) {
    dracoEncoderPromise = draco3d.createEncoderModule();
  }
  return dracoEncoderPromise;
}

function getDracoDecoder() {
  if (!dracoDecoderPromise) {
    dracoDecoderPromise = draco3d.createDecoderModule().then((module) => ({
      module,
      decoder: new module.Decoder(),
    }));
  }
  return dracoDecoderPromise;
}

function getMeshopt() {
  if (!meshoptPromise) {
    meshoptPromise = import('meshoptimizer').then(async ({ MeshoptSimplifier }) => {
      await MeshoptSimplifier.ready;
      return MeshoptSimplifier;
    });
  }
  return meshoptPromise;
}

function getTiles3dMod() {
  if (!tiles3dModPromise) {
    tiles3dModPromise = import('../browser/tiles3d-3tz.js');
  }
  return tiles3dModPromise;
}

function ensureDracoScratch(dm, byteLength) {
  if (byteLength > dracoScratchCap) {
    if (dracoScratchPtr) dm._free(dracoScratchPtr);
    const cap = (byteLength + 65535) & ~65535;
    dracoScratchPtr = dm._malloc(cap);
    dracoScratchCap = cap;
  }
  return dracoScratchPtr;
}

async function getIO() {
  if (!ioPromise) {
    ioPromise = (async () => {
      const [{ Document, NodeIO }, { ALL_EXTENSIONS, KHRDracoMeshCompression, KHRTextureBasisu }, encoder, dec] = await Promise.all([
        import('@gltf-transform/core'),
        import('@gltf-transform/extensions'),
        getDracoEncoder(),
        getDracoDecoder(),
        getMeshopt(),
      ]);
      const io = new NodeIO()
        .registerExtensions([...ALL_EXTENSIONS, KHRDracoMeshCompression, KHRTextureBasisu])
        .registerDependencies({
          'draco3d.encoder': encoder,
          'draco3d.decoder': dec.module,
        });
      return { Document, io, KHRDracoMeshCompression, KHRTextureBasisu };
    })();
  }
  return ioPromise;
}

async function getBelowKtxInstance() {
  if (!wasmInstancePromise) {
    const wasmBytes = readFileSync(new URL('../browser/belowktx.wasm', import.meta.url));
    wasmInstancePromise = WebAssembly.instantiate(wasmBytes, {}).then((res) => res.instance);
  }
  return wasmInstancePromise;
}

async function getSharp() {
  if (!sharpPromise) {
    sharpPromise = import('sharp').then((m) => {
      const s = m.default;
      s.concurrency(2);
      return s;
    });
  }
  return sharpPromise;
}

// Up to 256 MiB raw pixels (e.g. 8K RGB8 = 192 MiB, 8K RGBA8 = 256 MiB), single-shot
// bk_encode_rgb/bk_encode_rgba eliminates 32 JS->WASM strip copies and mip1 re-buffer overhead.
const DIRECT_KTX2_MAX_BYTES = 256 * 1024 * 1024;

async function encodeTextureKtx2({ imageBytes, isSRGB, quality = 64, effort = 0 }) {
  const sharp = await getSharp();
  const srcBuf = Buffer.from(imageBytes.buffer, imageBytes.byteOffset, imageBytes.byteLength);
  const meta = await sharp(srcBuf, { limitInputPixels: false }).metadata();
  const w = meta.width;
  const h = meta.height;
  if (!w || !h || (w % 4) !== 0 || (h % 4) !== 0) {
    throw new Error(`glTF KTX2 requires dimensions divisible by 4 (got ${w}x${h}).`);
  }
  const hasAlpha = meta.hasAlpha === true;
  const channels = hasAlpha ? 4 : 3;
  const rawPipe = sharp(srcBuf, { limitInputPixels: false, sequentialRead: true });
  if (!hasAlpha) rawPipe.removeAlpha();
  else rawPipe.ensureAlpha();
  const { data: pixels, info } = await rawPipe.raw().toBuffer({ resolveWithObject: true });

  const inst = await getBelowKtxInstance();
  const exp = inst.exports;

  if (pixels.byteLength <= DIRECT_KTX2_MAX_BYTES && typeof exp.bk_encode_rgb === 'function' && typeof exp.bk_encode_rgba === 'function') {
    const ptr = exp.bk_alloc(pixels.byteLength);
    let rc;
    try {
      new Uint8Array(exp.memory.buffer, ptr, pixels.byteLength).set(pixels);
      rc = channels === 3
        ? exp.bk_encode_rgb(ptr, pixels.byteLength, info.width, info.height, isSRGB ? 1 : 0, quality, effort, 0, 0)
        : exp.bk_encode_rgba(ptr, pixels.byteLength, info.width, info.height, isSRGB ? 1 : 0, quality, effort, 0, 0);
    } finally {
      exp.bk_dealloc(ptr, pixels.byteLength);
    }
    if (rc !== 0) {
      const err = new TextDecoder().decode(new Uint8Array(exp.memory.buffer, exp.bk_err_ptr(), exp.bk_err_len()));
      throw new Error(`BelowKTX direct encode failed: ${err}`);
    }
  } else {
    const rcBegin = exp.bk_stream_begin(info.width, info.height, channels, isSRGB ? 1 : 0, hasAlpha ? 1 : 0);
    if (rcBegin !== 0) {
      const err = new TextDecoder().decode(new Uint8Array(exp.memory.buffer, exp.bk_err_ptr(), exp.bk_err_len()));
      throw new Error(`BelowKTX stream_begin failed: ${err}`);
    }

    const stripH = 256;
    const rowStride = info.width * channels;
    const maxStripBytes = rowStride * stripH;
    const ptr = exp.bk_alloc(maxStripBytes);
    try {
      for (let y0 = 0; y0 < info.height; y0 += stripH) {
        const sh = Math.min(stripH, info.height - y0);
        const byteLen = sh * rowStride;
        const srcSlice = pixels.subarray(y0 * rowStride, y0 * rowStride + byteLen);
        new Uint8Array(exp.memory.buffer, ptr, byteLen).set(srcSlice);
        const rc = exp.bk_stream_strip(ptr, byteLen, y0, sh, effort);
        if (rc !== 0) {
          const err = new TextDecoder().decode(new Uint8Array(exp.memory.buffer, exp.bk_err_ptr(), exp.bk_err_len()));
          throw new Error(`BelowKTX stream_strip failed: ${err}`);
        }
      }
    } finally {
      exp.bk_dealloc(ptr, maxStripBytes);
    }

    const rcFin = exp.bk_stream_finish(quality, effort);
    if (rcFin !== 0) {
      const err = new TextDecoder().decode(new Uint8Array(exp.memory.buffer, exp.bk_err_ptr(), exp.bk_err_len()));
      throw new Error(`BelowKTX stream_finish failed: ${err}`);
    }
  }

  const outLen = exp.bk_out_len();
  const outCopy = new Uint8Array(outLen);
  outCopy.set(new Uint8Array(exp.memory.buffer, exp.bk_out_ptr(), outLen));
  exp.bk_clear_out();
  return outCopy;
}

// ---------------------------------------------------------------------------
// Matrix & Geometry Utilities
// ---------------------------------------------------------------------------

const IDENTITY_MAT4 = new Float64Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

function isIdentityMat4(m) {
  if (!m) return true;
  const eps = 1e-7;
  return (
    Math.abs(m[0] - 1) < eps && Math.abs(m[1]) < eps && Math.abs(m[2]) < eps && Math.abs(m[3]) < eps &&
    Math.abs(m[4]) < eps && Math.abs(m[5] - 1) < eps && Math.abs(m[6]) < eps && Math.abs(m[7]) < eps &&
    Math.abs(m[8]) < eps && Math.abs(m[9]) < eps && Math.abs(m[10] - 1) < eps && Math.abs(m[11]) < eps &&
    Math.abs(m[12]) < eps && Math.abs(m[13]) < eps && Math.abs(m[14]) < eps && Math.abs(m[15] - 1) < eps
  );
}

function normalMatrix3(m) {
  const a00 = m[0], a01 = m[4], a02 = m[8];
  const a10 = m[1], a11 = m[5], a12 = m[9];
  const a20 = m[2], a21 = m[6], a22 = m[10];
  const b01 = a22 * a11 - a12 * a21;
  const b11 = -a22 * a10 + a12 * a20;
  const b21 = a21 * a10 - a11 * a20;
  const det = a00 * b01 + a01 * b11 + a02 * b21;
  if (Math.abs(det) < 1e-12) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const inv = 1 / det;
  return [
    b01 * inv, b11 * inv, b21 * inv,
    (-a22 * a01 + a02 * a21) * inv, (a22 * a00 - a02 * a20) * inv, (-a21 * a00 + a01 * a20) * inv,
    (a12 * a01 - a02 * a11) * inv, (-a12 * a00 + a02 * a10) * inv, (a11 * a00 - a01 * a10) * inv,
  ];
}

function mulMat4Col(a, b) {
  const out = new Float64Array(16);
  for (let col = 0; col < 4; col++) {
    const c = col * 4;
    const b0 = b[c], b1 = b[c + 1], b2 = b[c + 2], b3 = b[c + 3];
    out[c] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[c + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[c + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[c + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

function nodeLocalMat4(node) {
  if (Array.isArray(node.matrix) && node.matrix.length === 16) {
    return Float64Array.from(node.matrix);
  }
  const t = node.translation;
  const r = node.rotation;
  const s = node.scale;
  if (!t && !r && !s) return IDENTITY_MAT4;
  const tx = t ? t[0] : 0, ty = t ? t[1] : 0, tz = t ? t[2] : 0;
  const qx = r ? r[0] : 0, qy = r ? r[1] : 0, qz = r ? r[2] : 0, qw = r ? r[3] : 1;
  const sx = s ? s[0] : 1, sy = s ? s[1] : 1, sz = s ? s[2] : 1;
  const x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
  const xx = qx * x2, xy = qx * y2, xz = qx * z2;
  const yy = qy * y2, yz = qy * z2, zz = qz * z2;
  const wx = qw * x2, wy = qw * y2, wz = qw * z2;
  const out = new Float64Array(16);
  out[0] = (1 - (yy + zz)) * sx;
  out[1] = (xy + wz) * sx;
  out[2] = (xz - wy) * sx;
  out[3] = 0;
  out[4] = (xy - wz) * sy;
  out[5] = (1 - (xx + zz)) * sy;
  out[6] = (yz + wx) * sy;
  out[7] = 0;
  out[8] = (xz + wy) * sz;
  out[9] = (yz - wx) * sz;
  out[10] = (1 - (xx + yy)) * sz;
  out[11] = 0;
  out[12] = tx;
  out[13] = ty;
  out[14] = tz;
  out[15] = 1;
  return out;
}

// Compute position copy/transform + AABB bounds in one fused pass.
function copyAndBoundPositions(rawPos, vCount, mat, identity) {
  const len = vCount * 3;
  const pos = new Float32Array(len);
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  if (identity) {
    pos.set(rawPos.subarray(0, len));
    for (let i = 0; i < len; i += 3) {
      const x = pos[i], y = pos[i + 1], z = pos[i + 2];
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    }
  } else {
    const m0 = mat[0], m1 = mat[1], m2 = mat[2];
    const m4 = mat[4], m5 = mat[5], m6 = mat[6];
    const m8 = mat[8], m9 = mat[9], m10 = mat[10];
    const m12 = mat[12], m13 = mat[13], m14 = mat[14];
    for (let i = 0; i < len; i += 3) {
      const rx = rawPos[i], ry = rawPos[i + 1], rz = rawPos[i + 2];
      const x = m0 * rx + m4 * ry + m8 * rz + m12;
      const y = m1 * rx + m5 * ry + m9 * rz + m13;
      const z = m2 * rx + m6 * ry + m10 * rz + m14;
      pos[i] = x;
      pos[i + 1] = y;
      pos[i + 2] = z;
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    }
  }
  return { pos, bounds: { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] } };
}

function copyOrTransformNormals(rawNorm, vCount, mat, identity) {
  const len = vCount * 3;
  const norm = new Float32Array(len);
  if (identity) {
    norm.set(rawNorm.subarray(0, len));
  } else {
    const nm = normalMatrix3(mat);
    const n0 = nm[0], n1 = nm[1], n2 = nm[2];
    const n3 = nm[3], n4 = nm[4], n5 = nm[5];
    const n6 = nm[6], n7 = nm[7], n8 = nm[8];
    for (let i = 0; i < len; i += 3) {
      const rx = rawNorm[i], ry = rawNorm[i + 1], rz = rawNorm[i + 2];
      const nx = n0 * rx + n1 * ry + n2 * rz;
      const ny = n3 * rx + n4 * ry + n5 * rz;
      const nz = n6 * rx + n7 * ry + n8 * rz;
      const invL = 1 / (Math.hypot(nx, ny, nz) || 1);
      norm[i] = nx * invL;
      norm[i + 1] = ny * invL;
      norm[i + 2] = nz * invL;
    }
  }
  return norm;
}

// Identify open boundary vertices (vertices incident to any undirected edge with face count === 1)
// using a zero-GC flat open-addressing hash table. Runs in O(T) inside tile workers in parallel!
function computeBoundaryMask(indices, vCount) {
  const mask = new Uint8Array(vCount);
  const triCount = (indices.length / 3) | 0;
  if (triCount === 0) return mask;

  let cap = 16;
  const target = Math.max(16, triCount * 4);
  while (cap < target) cap <<= 1;
  const capMask = cap - 1;

  const edgeA = new Int32Array(cap);
  edgeA.fill(-1);
  const edgeB = new Int32Array(cap);
  const edgeCnt = new Uint8Array(cap);

  for (let i = 0, n = triCount * 3; i < n; i += 3) {
    const i0 = indices[i];
    const i1 = indices[i + 1];
    const i2 = indices[i + 2];
    for (let e = 0; e < 3; e++) {
      let a = e === 0 ? i0 : e === 1 ? i1 : i2;
      let b = e === 0 ? i1 : e === 1 ? i2 : i0;
      if (a > b) { const tmp = a; a = b; b = tmp; }
      let slot = (Math.imul(a, 73856093) ^ Math.imul(b, 19349663)) & capMask;
      while (true) {
        const ka = edgeA[slot];
        if (ka === -1) {
          edgeA[slot] = a;
          edgeB[slot] = b;
          edgeCnt[slot] = 1;
          break;
        }
        if (ka === a && edgeB[slot] === b) {
          if (edgeCnt[slot] < 255) edgeCnt[slot]++;
          break;
        }
        slot = (slot + 1) & capMask;
      }
    }
  }

  for (let s = 0; s < cap; s++) {
    if (edgeCnt[s] === 1) {
      mask[edgeA[s]] = 1;
      mask[edgeB[s]] = 1;
    }
  }
  return mask;
}

function splitGlb(glbBytes) {
  const u8 = glbBytes instanceof Uint8Array ? glbBytes : new Uint8Array(glbBytes);
  const view = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  if (u8.byteLength < 20 || view.getUint32(0, true) !== 0x46546c67) {
    throw new Error('Invalid GLB header');
  }
  const jLen = view.getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(u8.subarray(20, 20 + jLen)));
  let bin = new Uint8Array(0);
  const binOff = 20 + jLen;
  if (binOff + 8 <= u8.byteLength && view.getUint32(binOff + 4, true) === 0x004e4942) {
    const bLen = view.getUint32(binOff, true);
    bin = u8.subarray(binOff + 8, binOff + 8 + bLen);
  }
  return { json, bin };
}

function buildMatMetaFromJson(json, bin, tileDir) {
  const images = json.images || [];
  const textures = json.textures || [];
  const materials = json.materials || [];
  const bufferViews = json.bufferViews || [];
  const embeddedCache = new Map();

  const imageMeta = images.map((im, i) => {
    if (im.uri) {
      const resolved = tileDir ? `${tileDir}/${im.uri}` : im.uri;
      return { kind: 'external', uri: resolved, mimeType: im.mimeType || 'image/ktx2' };
    }
    return { kind: 'embedded', imageIndex: i, bufferView: im.bufferView, mimeType: im.mimeType || '' };
  });

  const texRefByIdx = (texIdx) => {
    if (texIdx === undefined || texIdx === null || !textures[texIdx]) return null;
    const tJson = textures[texIdx];
    const srcIdx = tJson.extensions?.KHR_texture_basisu?.source ?? tJson.source;
    if (srcIdx === undefined || !imageMeta[srcIdx]) return null;
    const m = imageMeta[srcIdx];
    if (m.kind === 'external') return { kind: 'external', uri: m.uri, mimeType: m.mimeType };
    if (m.bufferView === undefined || !bufferViews[m.bufferView]) return null;
    let bytes = embeddedCache.get(srcIdx);
    if (!bytes) {
      const bv = bufferViews[m.bufferView];
      const off = bv.byteOffset || 0;
      bytes = bin.slice(off, off + bv.byteLength);
      embeddedCache.set(srcIdx, bytes);
    }
    return { kind: 'embedded', mimeType: m.mimeType, bytes };
  };

  return materials.map((mj, mi) => ({
    name: mj.name || `mat_${mi}`,
    baseColorFactor: mj.pbrMetallicRoughness?.baseColorFactor || [1, 1, 1, 1],
    metallicFactor: mj.pbrMetallicRoughness?.metallicFactor ?? 1,
    roughnessFactor: mj.pbrMetallicRoughness?.roughnessFactor ?? 1,
    alphaMode: mj.alphaMode || 'OPAQUE',
    alphaCutoff: mj.alphaCutoff ?? 0.5,
    doubleSided: !!mj.doubleSided,
    unlit: !!mj.extensions?.KHR_materials_unlit,
    baseColorTexture: texRefByIdx(mj.pbrMetallicRoughness?.baseColorTexture?.index),
    normalTexture: texRefByIdx(mj.normalTexture?.index),
    metallicRoughnessTexture: texRefByIdx(mj.pbrMetallicRoughness?.metallicRoughnessTexture?.index),
    emissiveTexture: texRefByIdx(mj.emissiveTexture?.index),
    occlusionTexture: texRefByIdx(mj.occlusionTexture?.index),
  }));
}

function collectMeshNodes(json) {
  const nodes = json.nodes || [];
  const results = [];
  if (Array.isArray(json.scenes) && json.scenes.length > 0) {
    const scene = json.scenes[json.scene ?? 0] || json.scenes[0];
    const visit = (nodeIdx, parentMat) => {
      const node = nodes[nodeIdx];
      if (!node) return;
      const local = nodeLocalMat4(node);
      const world = local === IDENTITY_MAT4 ? parentMat : (parentMat === IDENTITY_MAT4 ? local : mulMat4Col(parentMat, local));
      if (node.mesh !== undefined) results.push({ meshIndex: node.mesh, worldMat: world });
      if (Array.isArray(node.children)) {
        for (let i = 0; i < node.children.length; i++) visit(node.children[i], world);
      }
    };
    const roots = scene.nodes || [];
    for (let i = 0; i < roots.length; i++) visit(roots[i], IDENTITY_MAT4);
  } else {
    for (let i = 0; i < nodes.length; i++) {
      if (nodes[i].mesh !== undefined) {
        results.push({ meshIndex: nodes[i].mesh, worldMat: nodeLocalMat4(nodes[i]) });
      }
    }
  }
  return results;
}

function decodeDracoAttributeFloat32(dm, decoder, mesh, attr, accessorDef) {
  const numComponents = attr.num_components();
  const numValues = mesh.num_points() * numComponents;
  const compType = accessorDef?.componentType ?? 5126;

  if (compType === 5126) {
    const byteLen = numValues * 4;
    const ptr = ensureDracoScratch(dm, byteLen);
    decoder.GetAttributeDataArrayForAllPoints(mesh, attr, dm.DT_FLOAT32, byteLen, ptr);
    return { view: new Float32Array(dm.HEAPF32.buffer, ptr, numValues), numComponents };
  }
  if (compType === 5121) {
    const ptr = ensureDracoScratch(dm, numValues);
    decoder.GetAttributeDataArrayForAllPoints(mesh, attr, dm.DT_UINT8, numValues, ptr);
    const raw = new Uint8Array(dm.HEAPU8.buffer, ptr, numValues);
    const out = new Float32Array(numValues);
    const scale = accessorDef?.normalized ? 1 / 255 : 1;
    for (let i = 0; i < numValues; i++) out[i] = raw[i] * scale;
    return { view: out, numComponents, owned: true };
  }
  if (compType === 5123) {
    const byteLen = numValues * 2;
    const ptr = ensureDracoScratch(dm, byteLen);
    decoder.GetAttributeDataArrayForAllPoints(mesh, attr, dm.DT_UINT16, byteLen, ptr);
    const raw = new Uint16Array(dm.HEAPU16.buffer, ptr, numValues);
    const out = new Float32Array(numValues);
    const scale = accessorDef?.normalized ? 1 / 65535 : 1;
    for (let i = 0; i < numValues; i++) out[i] = raw[i] * scale;
    return { view: out, numComponents, owned: true };
  }
  return null;
}

function readTightAccessor(json, bin, accIdx, expectedComponents) {
  const acc = json.accessors?.[accIdx];
  if (!acc || acc.sparse || acc.bufferView === undefined) return null;
  const bv = json.bufferViews?.[acc.bufferView];
  if (!bv) return null;
  const bpe = acc.componentType === 5126 || acc.componentType === 5125 ? 4 : acc.componentType === 5123 || acc.componentType === 5122 ? 2 : 1;
  const stride = bv.byteStride || 0;
  if (stride !== 0 && stride !== expectedComponents * bpe) return null;
  const byteOff = (bv.byteOffset || 0) + (acc.byteOffset || 0);
  const count = acc.count * expectedComponents;
  const byteLen = count * bpe;
  if (byteOff + byteLen > bin.byteLength) return null;

  const absOff = bin.byteOffset + byteOff;
  const aligned = (absOff % bpe) === 0;
  const srcBuf = aligned ? bin.buffer : bin.slice(byteOff, byteOff + byteLen).buffer;
  const off = aligned ? absOff : 0;

  if (acc.componentType === 5126) return { arr: new Float32Array(srcBuf, off, count), acc };
  if (acc.componentType === 5125) return { arr: new Uint32Array(srcBuf, off, count), acc };
  if (acc.componentType === 5123) return { arr: new Uint16Array(srcBuf, off, count), acc };
  if (acc.componentType === 5121) return { arr: new Uint8Array(srcBuf, off, count), acc };
  return null;
}

// Fast direct GLB + Draco decoder bypassing @gltf-transform Document & NodeIO completely!
async function decodeTileJobFast(json, bin, tileDir, tileToRootYUp, computeBoundary) {
  const reqExt = json.extensionsRequired || [];
  if (reqExt.includes('EXT_meshopt_compression')) return null;

  const meshes = json.meshes || [];
  const meshNodes = collectMeshNodes(json);
  const matMeta = buildMatMetaFromJson(json, bin, tileDir);
  const baseMat = tileToRootYUp ? Float64Array.from(tileToRootYUp) : null;

  const prims = [];
  const transferables = [];
  let dracoPair = null;

  for (let ni = 0; ni < meshNodes.length; ni++) {
    const { meshIndex, worldMat } = meshNodes[ni];
    const meshDef = meshes[meshIndex];
    if (!meshDef || !Array.isArray(meshDef.primitives)) continue;
    const combined = baseMat
      ? (worldMat === IDENTITY_MAT4 ? baseMat : mulMat4Col(baseMat, worldMat))
      : worldMat;
    const identity = isIdentityMat4(combined);

    for (let pi = 0; pi < meshDef.primitives.length; pi++) {
      const prim = meshDef.primitives[pi];
      if ((prim.mode ?? 4) !== 4) continue;
      if (prim.targets && prim.targets.length > 0) return null;
      if (prim.extensions?.EXT_meshopt_compression) return null;

      let pos, bounds, norm = null, uv = null, color = null, colorSize = 0, idx;

      const dracoExt = prim.extensions?.KHR_draco_mesh_compression;
      if (dracoExt) {
        if (!dracoPair) dracoPair = await getDracoDecoder();
        const { module: dm, decoder } = dracoPair;
        const bv = json.bufferViews?.[dracoExt.bufferView];
        if (!bv) return null;
        const bvOff = bv.byteOffset || 0;
        const compressed = bin.subarray(bvOff, bvOff + bv.byteLength);

        const dracoMesh = new dm.Mesh();
        try {
          const inArr = new Int8Array(compressed.buffer, compressed.byteOffset, compressed.byteLength);
          const status = decoder.DecodeArrayToMesh(inArr, compressed.byteLength, dracoMesh);
          if (!status.ok() || dracoMesh.ptr === 0) {
            return null;
          }

          const vCount = dracoMesh.num_points();
          const fCount = dracoMesh.num_faces();
          if (vCount === 0 || fCount === 0) continue;

          // 1. Indices directly as Uint32Array
          const iCount = fCount * 3;
          const idxBytes = iCount * 4;
          const idxPtr = ensureDracoScratch(dm, idxBytes);
          decoder.GetTrianglesUInt32Array(dracoMesh, idxBytes, idxPtr);
          idx = new Uint32Array(dm.HEAPU32.buffer, idxPtr, iCount).slice();

          // 2. POSITION + fused transform + parallel min/max bounds
          const posUid = dracoExt.attributes?.POSITION;
          if (posUid === undefined) continue;
          const posAttr = decoder.GetAttributeByUniqueId(dracoMesh, posUid);
          if (!posAttr || posAttr.ptr === 0) return null;
          const posBytes = vCount * 3 * 4;
          const posPtr = ensureDracoScratch(dm, posBytes);
          decoder.GetAttributeDataArrayForAllPoints(dracoMesh, posAttr, dm.DT_FLOAT32, posBytes, posPtr);
          const rawPos = new Float32Array(dm.HEAPF32.buffer, posPtr, vCount * 3);
          const posRes = copyAndBoundPositions(rawPos, vCount, combined, identity);
          pos = posRes.pos;
          bounds = posRes.bounds;

          // 3. NORMAL
          const normUid = dracoExt.attributes?.NORMAL;
          if (normUid !== undefined) {
            const normAttr = decoder.GetAttributeByUniqueId(dracoMesh, normUid);
            if (normAttr && normAttr.ptr !== 0) {
              const normBytes = vCount * 3 * 4;
              const normPtr = ensureDracoScratch(dm, normBytes);
              decoder.GetAttributeDataArrayForAllPoints(dracoMesh, normAttr, dm.DT_FLOAT32, normBytes, normPtr);
              const rawNorm = new Float32Array(dm.HEAPF32.buffer, normPtr, vCount * 3);
              norm = copyOrTransformNormals(rawNorm, vCount, combined, identity);
            }
          }

          // 4. TEXCOORD_0
          const uvUid = dracoExt.attributes?.TEXCOORD_0;
          if (uvUid !== undefined) {
            const uvAttr = decoder.GetAttributeByUniqueId(dracoMesh, uvUid);
            if (uvAttr && uvAttr.ptr !== 0) {
              const uvAccDef = json.accessors?.[prim.attributes?.TEXCOORD_0];
              const dec = decodeDracoAttributeFloat32(dm, decoder, dracoMesh, uvAttr, uvAccDef);
              if (!dec) return null;
              uv = dec.owned ? dec.view : dec.view.slice();
            }
          }

          // 5. COLOR_0
          const colUid = dracoExt.attributes?.COLOR_0;
          if (colUid !== undefined) {
            const colAttr = decoder.GetAttributeByUniqueId(dracoMesh, colUid);
            if (colAttr && colAttr.ptr !== 0) {
              const colAccDef = json.accessors?.[prim.attributes?.COLOR_0];
              const dec = decodeDracoAttributeFloat32(dm, decoder, dracoMesh, colAttr, colAccDef);
              if (!dec) return null;
              colorSize = dec.numComponents;
              color = dec.owned ? dec.view : dec.view.slice();
            }
          }
        } finally {
          dm.destroy(dracoMesh);
        }
      } else {
        // Direct uncompressed glTF primitive path
        const posIdx = prim.attributes?.POSITION;
        if (posIdx === undefined) continue;
        const posData = readTightAccessor(json, bin, posIdx, 3);
        if (!posData || posData.acc.componentType !== 5126) return null;
        const vCount = posData.acc.count;
        if (vCount === 0) continue;
        const posRes = copyAndBoundPositions(posData.arr, vCount, combined, identity);
        pos = posRes.pos;
        bounds = posRes.bounds;

        if (prim.attributes?.NORMAL !== undefined) {
          const nData = readTightAccessor(json, bin, prim.attributes.NORMAL, 3);
          if (!nData || nData.acc.componentType !== 5126) return null;
          norm = copyOrTransformNormals(nData.arr, vCount, combined, identity);
        }
        if (prim.attributes?.TEXCOORD_0 !== undefined) {
          const uData = readTightAccessor(json, bin, prim.attributes.TEXCOORD_0, 2);
          if (!uData) return null;
          if (uData.arr instanceof Float32Array) {
            uv = uData.arr.slice();
          } else {
            const scale = uData.acc.normalized ? (uData.arr instanceof Uint8Array ? 1 / 255 : 1 / 65535) : 1;
            uv = new Float32Array(uData.arr.length);
            for (let i = 0; i < uData.arr.length; i++) uv[i] = uData.arr[i] * scale;
          }
        }
        if (prim.attributes?.COLOR_0 !== undefined) {
          const colAcc = json.accessors?.[prim.attributes.COLOR_0];
          colorSize = colAcc?.type === 'VEC4' ? 4 : colAcc?.type === 'VEC3' ? 3 : 0;
          if (!colorSize) return null;
          const cData = readTightAccessor(json, bin, prim.attributes.COLOR_0, colorSize);
          if (!cData) return null;
          if (cData.arr instanceof Float32Array) {
            color = cData.arr.slice();
          } else {
            const scale = cData.acc.normalized ? (cData.arr instanceof Uint8Array ? 1 / 255 : 1 / 65535) : 1;
            color = new Float32Array(cData.arr.length);
            for (let i = 0; i < cData.arr.length; i++) color[i] = cData.arr[i] * scale;
          }
        }
        if (prim.indices !== undefined) {
          const iData = readTightAccessor(json, bin, prim.indices, 1);
          if (!iData) return null;
          idx = iData.arr instanceof Uint32Array ? iData.arr.slice() : Uint32Array.from(iData.arr);
        } else {
          idx = new Uint32Array(vCount);
          for (let i = 0; i < vCount; i++) idx[i] = i;
        }
      }

      transferables.push(pos.buffer, idx.buffer);
      if (norm) transferables.push(norm.buffer);
      if (uv) transferables.push(uv.buffer);
      if (color) transferables.push(color.buffer);

      let boundaryMask = null;
      if (computeBoundary) {
        boundaryMask = computeBoundaryMask(idx, pos.length / 3);
        transferables.push(boundaryMask.buffer);
      }

      const meta = prim.material !== undefined && prim.material >= 0 ? matMeta[prim.material] || null : null;
      if (meta) {
        for (const key of ['baseColorTexture', 'normalTexture', 'metallicRoughnessTexture', 'emissiveTexture', 'occlusionTexture']) {
          const ref = meta[key];
          if (ref && ref.kind === 'embedded' && ref.bytes) {
            transferables.push(ref.bytes.buffer);
          }
        }
      }

      prims.push({ positions: pos, normals: norm, uvs: uv, colors: color, colorSize, indices: idx, bounds, boundaryMask, matMeta: meta });
    }
  }

  return { result: { prims }, transferables };
}

// Fallback decoder using @gltf-transform NodeIO for exotic glTFs (EXT_meshopt_compression, sparse, interleaved, etc.).
async function decodeTileJobFallback(json, bin, tileDir, tileToRootYUp, computeBoundary) {
  const { io } = await getIO();
  const images = json.images || [];
  const textures = json.textures || [];
  const materials = json.materials || [];

  const stubResources = {};
  const imageMeta = images.map((im, i) => {
    if (im.uri) {
      const resolved = tileDir ? `${tileDir}/${im.uri}` : im.uri;
      stubResources[im.uri] = new Uint8Array([0]);
      return { kind: 'external', uri: resolved, mimeType: im.mimeType || 'image/ktx2' };
    }
    return { kind: 'embedded', imageIndex: i, mimeType: im.mimeType || '' };
  });

  const doc = await io.readJSON({ json, resources: { ...stubResources, '@glb.bin': bin } });
  const root = doc.getRoot();
  const docTextures = root.listTextures();
  const docMaterials = root.listMaterials();

  const texRefByIdx = (texIdx) => {
    if (texIdx === undefined || texIdx === null || !textures[texIdx]) return null;
    const tJson = textures[texIdx];
    const srcIdx = tJson.extensions?.KHR_texture_basisu?.source ?? tJson.source;
    if (srcIdx === undefined || !imageMeta[srcIdx]) return null;
    const m = imageMeta[srcIdx];
    if (m.kind === 'external') return { kind: 'external', uri: m.uri, mimeType: m.mimeType };
    const docTex = docTextures[texIdx];
    const img = docTex?.getImage();
    if (!img) return null;
    return { kind: 'embedded', mimeType: m.mimeType || docTex.getMimeType(), bytes: img.slice() };
  };

  const matMeta = docMaterials.map((mat, mi) => {
    const mj = materials[mi] || {};
    return {
      name: mat.getName() || `mat_${mi}`,
      baseColorFactor: mj.pbrMetallicRoughness?.baseColorFactor || [1, 1, 1, 1],
      metallicFactor: mj.pbrMetallicRoughness?.metallicFactor ?? 1,
      roughnessFactor: mj.pbrMetallicRoughness?.roughnessFactor ?? 1,
      alphaMode: mj.alphaMode || 'OPAQUE',
      alphaCutoff: mj.alphaCutoff ?? 0.5,
      doubleSided: !!mj.doubleSided,
      unlit: !!mj.extensions?.KHR_materials_unlit,
      baseColorTexture: texRefByIdx(mj.pbrMetallicRoughness?.baseColorTexture?.index),
      normalTexture: texRefByIdx(mj.normalTexture?.index),
      metallicRoughnessTexture: texRefByIdx(mj.pbrMetallicRoughness?.metallicRoughnessTexture?.index),
      emissiveTexture: texRefByIdx(mj.emissiveTexture?.index),
      occlusionTexture: texRefByIdx(mj.occlusionTexture?.index),
    };
  });

  const baseMat = tileToRootYUp ? Float64Array.from(tileToRootYUp) : null;
  const prims = [];
  const transferables = [];

  for (const node of root.listNodes()) {
    const mesh = node.getMesh();
    if (!mesh) continue;
    const nw = node.getWorldMatrix();
    const combined = baseMat ? mulMat4Col(baseMat, nw) : Float64Array.from(nw);
    const identity = isIdentityMat4(combined);

    for (const prim of mesh.listPrimitives()) {
      if (prim.getMode() !== 4) continue;
      const posAcc = prim.getAttribute('POSITION');
      if (!posAcc || posAcc.getCount() === 0) continue;
      const vCount = posAcc.getCount();
      const rawPos = posAcc.getArray();
      const { pos, bounds } = copyAndBoundPositions(rawPos, vCount, combined, identity);
      transferables.push(pos.buffer);

      let norm = null;
      const normAcc = prim.getAttribute('NORMAL');
      if (normAcc) {
        norm = copyOrTransformNormals(normAcc.getArray(), vCount, combined, identity);
        transferables.push(norm.buffer);
      }

      let uv = null;
      const uvAcc = prim.getAttribute('TEXCOORD_0');
      if (uvAcc) {
        const rawUv = uvAcc.getArray();
        uv = rawUv instanceof Float32Array ? new Float32Array(rawUv) : Float32Array.from(rawUv);
        transferables.push(uv.buffer);
      }

      let color = null;
      let colorSize = 0;
      const colAcc = prim.getAttribute('COLOR_0');
      if (colAcc) {
        colorSize = colAcc.getElementSize();
        const rawCol = colAcc.getArray();
        if (rawCol instanceof Float32Array) {
          color = new Float32Array(rawCol);
        } else if (colAcc.getNormalized()) {
          const scale = rawCol instanceof Uint8Array ? 1 / 255 : rawCol instanceof Uint16Array ? 1 / 65535 : 1;
          color = new Float32Array(rawCol.length);
          for (let i = 0; i < rawCol.length; i++) color[i] = rawCol[i] * scale;
        } else {
          color = Float32Array.from(rawCol);
        }
        transferables.push(color.buffer);
      }

      const idxAcc = prim.getIndices();
      let idx;
      if (idxAcc) {
        const rawIdx = idxAcc.getArray();
        idx = rawIdx instanceof Uint32Array ? new Uint32Array(rawIdx) : Uint32Array.from(rawIdx);
      } else {
        idx = new Uint32Array(vCount);
        for (let i = 0; i < vCount; i++) idx[i] = i;
      }
      transferables.push(idx.buffer);

      let boundaryMask = null;
      if (computeBoundary) {
        boundaryMask = computeBoundaryMask(idx, vCount);
        transferables.push(boundaryMask.buffer);
      }

      const matObj = prim.getMaterial();
      const matIndex = matObj ? docMaterials.indexOf(matObj) : -1;
      const meta = matIndex >= 0 ? matMeta[matIndex] : null;
      if (meta) {
        for (const key of ['baseColorTexture', 'normalTexture', 'metallicRoughnessTexture', 'emissiveTexture', 'occlusionTexture']) {
          const ref = meta[key];
          if (ref && ref.kind === 'embedded' && ref.bytes) {
            transferables.push(ref.bytes.buffer);
          }
        }
      }
      prims.push({ positions: pos, normals: norm, uvs: uv, colors: color, colorSize, indices: idx, bounds, boundaryMask, matMeta: meta });
    }
  }

  return { result: { prims }, transferables };
}

async function decodeTileJob(job) {
  const { glbBytes, tileToRootYUp, tileDir = '', computeBoundary = false } = job;
  const { json, bin } = splitGlb(glbBytes);
  const fast = await decodeTileJobFast(json, bin, tileDir, tileToRootYUp, computeBoundary);
  if (fast) return fast;
  return decodeTileJobFallback(json, bin, tileDir, tileToRootYUp, computeBoundary);
}

// Per-scene slice cache for tile encode DAG (matches browser/tiles3d-worker.js).
const sceneState = new Map();

parentPort.on('message', async (msg) => {
  if (!msg) return;
  try {
    if (msg.type === 'init-scene') {
      sceneState.set(msg.sceneId, {
        textures: msg.textures || [],
        materials: msg.materials || [],
      });
      return;
    }
    if (msg.type === 'release-scene') {
      sceneState.delete(msg.sceneId);
      return;
    }
    if (msg.type === 'encode-tile') {
      const sceneMeta = sceneState.get(msg.sceneId);
      if (!sceneMeta) {
        throw new Error(`Tile worker missing scene metadata for sceneId=${msg.sceneId}`);
      }
      const [{ processTileJob, collectSliceTransferables }, MeshoptSimplifier, dracoEncoder] = await Promise.all([
        getTiles3dMod(),
        getMeshopt(),
        getDracoEncoder(),
      ]);
      // Fast path: pass dracoEncoder directly so encodeTileGlbDirectDraco bypasses @gltf-transform Document + io!
      let deps;
      if ((msg.codec || 'draco') === 'draco') {
        deps = { dracoEncoder, MeshoptSimplifier };
      } else {
        const ioBundle = await getIO();
        deps = { ...ioBundle, dracoEncoder, MeshoptSimplifier };
      }
      const result = await processTileJob(msg, sceneMeta, deps);
      const transfers = [result.glbBuffer];
      if (result.slices) {
        for (const buf of collectSliceTransferables(result.slices)) {
          transfers.push(buf);
        }
      }
      parentPort.postMessage({ type: 'tile-done', id: msg.id, ...result }, transfers);
      return;
    }
    if (msg.type === 'encode-ktx2') {
      const ktx2 = await encodeTextureKtx2(msg);
      parentPort.postMessage({ type: 'ktx2-done', id: msg.id, ktx2 }, [ktx2.buffer]);
      return;
    }
    if (msg.type === 'decode-tile') {
      const { result, transferables } = await decodeTileJob(msg);
      const uniq = Array.from(new Set(transferables));
      parentPort.postMessage({ type: 'decode-tile-done', id: msg.id, result }, uniq);
      return;
    }
  } catch (err) {
    parentPort.postMessage({
      type: 'error',
      id: msg.id,
      error: err instanceof Error ? err.message : String(err),
    });
  }
});
