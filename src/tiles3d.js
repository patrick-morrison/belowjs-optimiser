import { Worker } from 'node:worker_threads';
import { existsSync, statSync, openSync, readSync, writevSync, closeSync, readFileSync } from 'node:fs';
import { resolve, dirname, posix } from 'node:path';
import { cpus } from 'node:os';
import { createHash } from 'node:crypto';
import * as zlib from 'node:zlib';
import { Document, NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS, KHRDracoMeshCompression, KHRTextureBasisu, KHRMaterialsUnlit } from '@gltf-transform/extensions';
import { dedup, getTextureColorSpace, compactPrimitive, prune } from '@gltf-transform/functions';
import { MeshoptSimplifier } from 'meshoptimizer';
import draco3d from 'draco3dgltf';
import {
  buildTileset3tz,
  collectSliceTransferables,
  normalize3tzPath,
  Y_UP_TO_Z_UP_TRANSFORM,
  Z_UP_TO_Y_UP_TRANSFORM,
  DRACO_PRESET_3TZ_BALANCED,
  DRACO_PRESET_3TZ_COMPACT,
  DRACO_PRESET_20BIT_EB,
  DRACO_PRESET_20BIT_SEQ,
} from '../browser/tiles3d-3tz.js';
import {
  detectImageMimeType,
  normalizeTextureMimeTypes,
  countPolygonsFromDocument,
  fastWeldDocument,
  simplifyDocumentJoint,
} from '../browser/mesh-simplify.js';

const WORKER_URL = new URL('./tile-worker.js', import.meta.url);
const KTX2_SUPPORTED_MIME_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp']);
const KTX2_PLACEHOLDER = new Uint8Array([0]);
const KTX2_MAGIC_BYTES = [0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a];
const NATIVE_CRC32 = typeof zlib.crc32 === 'function' ? zlib.crc32 : null;

const DRACO_PRESETS = {
  balanced: DRACO_PRESET_3TZ_BALANCED,
  compact: DRACO_PRESET_3TZ_COMPACT,
  exact: DRACO_PRESET_20BIT_EB,
  sequential: DRACO_PRESET_20BIT_SEQ,
};

function defaultConcurrency() {
  return Math.min(8, Math.max(2, cpus().length - 1));
}

function createNodeWorkerPool(concurrency) {
  const workers = [];
  const idle = [];
  const queue = [];
  const pending = new Map();
  let nextId = 1;
  let sceneCounter = 1;
  let closed = false;

  const spawn = () => {
    const w = new Worker(WORKER_URL);
    w.on('message', (msg) => {
      const entry = pending.get(msg.id);
      if (!entry) return;
      pending.delete(msg.id);
      idle.push(w);
      drain();
      if (msg.type === 'error') entry.reject(new Error(msg.error || 'Tile worker error'));
      else entry.resolve(msg);
    });
    w.on('error', (err) => {
      for (const [, p] of pending) p.reject(err);
      pending.clear();
    });
    workers.push(w);
    idle.push(w);
    return w;
  };

  for (let i = 0; i < concurrency; i++) spawn();

  const drain = () => {
    while (!closed && idle.length > 0 && queue.length > 0) {
      const w = idle.pop();
      const item = queue.shift();
      pending.set(item.id, item);
      w.postMessage(item.msg, item.transfer || []);
    }
  };

  return {
    concurrency,
    workerCount: concurrency,
    initScene(sceneMeta, textureMode = 'external') {
      const sceneId = sceneCounter++;
      const slimTextures = (sceneMeta.textures || []).map((t) => ({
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
          materials: sceneMeta.materials || [],
        });
      }
      return sceneId;
    },
    releaseScene(sceneId) {
      for (const w of workers) {
        w.postMessage({ type: 'release-scene', sceneId });
      }
    },
    encodeTile(sceneId, job) {
      const id = nextId++;
      const transferables = collectSliceTransferables(job.primSlices);
      return new Promise((res, rej) => {
        queue.push({ id, msg: { type: 'encode-tile', id, sceneId, ...job }, transfer: transferables, resolve: res, reject: rej });
        drain();
      });
    },
    runTask(msg, transfer = []) {
      return new Promise((res, rej) => {
        const id = nextId++;
        queue.push({ id, msg: { ...msg, id }, transfer, resolve: res, reject: rej });
        drain();
      });
    },
    async dispose() {
      closed = true;
      await Promise.all(workers.map((w) => w.terminate()));
      workers.length = 0;
      idle.length = 0;
      queue.length = 0;
    },
  };
}

async function createNodeIO({ needEncoder = true, needDecoder = true, needMeshopt = true } = {}) {
  const deps = {};
  const tasks = [];
  if (needEncoder) tasks.push(draco3d.createEncoderModule().then((m) => { deps['draco3d.encoder'] = m; }));
  if (needDecoder) tasks.push(draco3d.createDecoderModule().then((m) => { deps['draco3d.decoder'] = m; }));
  if (needMeshopt) tasks.push(MeshoptSimplifier.ready);
  if (tasks.length > 0) await Promise.all(tasks);
  const io = new NodeIO().registerExtensions([...ALL_EXTENSIONS, KHRDracoMeshCompression, KHRTextureBasisu]);
  if (Object.keys(deps).length > 0) io.registerDependencies(deps);
  return io;
}

// ---------------------------------------------------------------------------
// Vectored streaming I/O (fs.writevSync with small-chunk coalescing)
// ---------------------------------------------------------------------------

const IOV_BATCH_MAX = 512; // safely below macOS/Linux IOV_MAX (1024)
const COALESCE_THRESHOLD = 16 * 1024;

function toU8View(buf) {
  return buf instanceof Uint8Array && !Buffer.isBuffer(buf)
    ? buf
    : new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
}

function flushIovBatch(fd, views) {
  if (views.length === 0) return;
  let idx = 0;
  let off = 0;
  while (idx < views.length) {
    const batch = off === 0
      ? (idx === 0 ? views : views.slice(idx))
      : [views[idx].subarray(off), ...views.slice(idx + 1)];
    let written = writevSync(fd, batch);
    if (written <= 0) throw new Error('Short vectored write (0 bytes written)');
    while (written > 0 && idx < views.length) {
      const rem = views[idx].byteLength - off;
      if (written >= rem) {
        written -= rem;
        idx++;
        off = 0;
      } else {
        off += written;
        written = 0;
      }
    }
  }
}

/**
 * Write an array of TypedArrays / Uint8Arrays using vectored fs.writevSync.
 * Packs all small chunks (< 16 KiB: ZIP headers, GLB header/JSON, 4-byte pads) into one
 * pre-sized scratch buffer so contiguous small runs become a single slice, while passing
 * large buffers (>= 16 KiB) zero-copy in iovec -> 1 syscall for an entire 538 MB GLB!
 */
function writevChunksToFd(fd, chunks) {
  let smallTotal = 0;
  for (let i = 0; i < chunks.length; i++) {
    const len = chunks[i].byteLength;
    if (len > 0 && len < COALESCE_THRESHOLD) smallTotal += len;
  }
  const smallBuf = smallTotal > 0 ? Buffer.allocUnsafe(smallTotal) : null;
  let smallOff = 0;
  let runStart = 0;
  const iov = [];

  for (let i = 0; i < chunks.length; i++) {
    const u8 = toU8View(chunks[i]);
    const len = u8.byteLength;
    if (len === 0) continue;

    if (len < COALESCE_THRESHOLD) {
      smallBuf.set(u8, smallOff);
      smallOff += len;
    } else {
      if (smallOff > runStart) {
        iov.push(smallBuf.subarray(runStart, smallOff));
        runStart = smallOff;
      }
      iov.push(u8);
    }
  }
  if (smallOff > runStart) {
    iov.push(smallBuf.subarray(runStart, smallOff));
  }

  for (let i = 0; i < iov.length; i += IOV_BATCH_MAX) {
    flushIovBatch(fd, i === 0 && iov.length <= IOV_BATCH_MAX ? iov : iov.slice(i, i + IOV_BATCH_MAX));
  }
}

function writeChunksToFile(outputPath, chunks) {
  const fd = openSync(outputPath, 'w');
  try {
    writevChunksToFd(fd, chunks);
  } finally {
    closeSync(fd);
  }
}

// Fast GLB header split for zero-copy pre-inspection (returns null if not a valid GLB).
function trySplitGlb(buf) {
  if (!buf || buf.byteLength < 20) return null;
  const u8 = toU8View(buf);
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  if (dv.getUint32(0, true) !== 0x46546c67) return null;
  const jLen = dv.getUint32(12, true);
  if (20 + jLen > u8.byteLength) return null;
  const json = JSON.parse(new TextDecoder().decode(u8.subarray(20, 20 + jLen)));
  let bin = new Uint8Array(0);
  const binOff = 20 + jLen;
  if (binOff + 8 <= u8.byteLength && dv.getUint32(binOff + 4, true) === 0x004e4942) {
    const bLen = dv.getUint32(binOff, true);
    bin = u8.subarray(binOff + 8, binOff + 8 + bLen);
  }
  return { json, bin };
}

function fastContentKey(bytes, isSRGB) {
  if (NATIVE_CRC32) {
    // Hardware-accelerated CRC-32 + byteLength + head/tail fingerprint (~2ms for 65 MB).
    const c = NATIVE_CRC32(bytes);
    const n = bytes.byteLength;
    const h0 = n >= 4 ? (bytes[0] | (bytes[1] << 8) | (bytes[2] << 16) | (bytes[3] << 24)) : 0;
    const t0 = n >= 4 ? (bytes[n - 4] | (bytes[n - 3] << 8) | (bytes[n - 2] << 16) | (bytes[n - 1] << 24)) : 0;
    return `${isSRGB ? 1 : 0}:${n}:${c}:${h0}:${t0}`;
  }
  const hash = createHash('sha256').update(bytes).digest('hex');
  return `${isSRGB ? 1 : 0}:${bytes.byteLength}:${hash}`;
}

/**
 * Tile a GLB model into a 3D Tiles 1.1 .3tz archive using parallel Node worker_threads.
 */
export async function tileTo3tz(inputPath, options = {}) {
  const t0 = performance.now();
  const {
    output,
    preset = 'balanced',
    maxLeafTriangles = 200000,
    branchFactor = 4,
    textureMode = 'external',
    encodeKtx2 = true,
    ktx2Quality = 64,
    concurrency = defaultConcurrency(),
    onProgress = () => {},
  } = options;

  const dracoOptions = DRACO_PRESETS[preset];
  if (!dracoOptions) {
    throw new Error(`Unknown preset "${preset}". Use: ${Object.keys(DRACO_PRESETS).join(', ')}.`);
  }

  const inputSize = statSync(inputPath).size;
  // Spawn worker pool immediately so worker threads boot in parallel with disk read & GLB parse!
  const pool = createNodeWorkerPool(Math.max(1, concurrency));

  try {
    onProgress('read', 'Reading model...');
    const tRead0 = performance.now();
    const rawFile = readFileSync(inputPath);
    const glbParts = trySplitGlb(rawFile);

    // Pre-dispatch non-KTX2 texture encoding to workers BEFORE io.readBinary() + dedup(),
    // overlapping single-threaded GLB parsing with parallel multi-core PNG/JPEG -> KTX2 encoding!
    const preflightKtx2 = new Map(); // contentKey -> Promise<Uint8Array>
    const tTex0 = performance.now();
    if (encodeKtx2 && glbParts && Array.isArray(glbParts.json.images) && glbParts.json.images.length > 0) {
      const { json, bin } = glbParts;
      const bvs = json.bufferViews || [];
      const texList = json.textures || [];
      const matList = json.materials || [];

      // Identify sRGB images from material baseColorTexture / emissiveTexture slots (matches getTextureColorSpace).
      const srgbImageIdx = new Set();
      const markTexSRGB = (texInfo) => {
        if (!texInfo || texInfo.index === undefined) return;
        const t = texList[texInfo.index];
        if (!t) return;
        const src = t.extensions?.KHR_texture_basisu?.source ?? t.source;
        if (src !== undefined) srgbImageIdx.add(src);
      };
      for (let i = 0; i < matList.length; i++) {
        const m = matList[i];
        markTexSRGB(m.pbrMetallicRoughness?.baseColorTexture);
        markTexSRGB(m.emissiveTexture);
      }

      for (let i = 0; i < json.images.length; i++) {
        const im = json.images[i];
        if (im.bufferView === undefined || !bvs[im.bufferView]) continue;
        const bv = bvs[im.bufferView];
        const off = bv.byteOffset || 0;
        const slice = bin.subarray(off, off + bv.byteLength);
        const mime = detectImageMimeType(slice) || im.mimeType || '';
        if (!KTX2_SUPPORTED_MIME_TYPES.has(mime)) continue;
        const isSRGB = srgbImageIdx.has(i);
        const key = fastContentKey(slice, isSRGB);
        if (preflightKtx2.has(key)) continue;
        const copy = new Uint8Array(slice.byteLength);
        copy.set(slice);
        const quality = isSRGB ? ktx2Quality : Math.max(ktx2Quality, 128);
        const effort = isSRGB ? 0 : 1;
        preflightKtx2.set(
          key,
          pool.runTask(
            { type: 'encode-ktx2', imageBytes: copy, isSRGB, quality, effort },
            [copy.buffer]
          ).then((res) => new Uint8Array(res.ktx2))
        );
      }
    }

    // Only load Draco decoder on main thread if the input GLB is actually Draco-compressed!
    const inputNeedsDraco = !glbParts || !!(glbParts.json.extensionsUsed?.includes('KHR_draco_mesh_compression'));
    const io = await createNodeIO({ needEncoder: false, needDecoder: inputNeedsDraco, needMeshopt: false });
    const doc = glbParts ? await io.readBinary(rawFile) : await io.read(inputPath);
    const readMs = Math.round(performance.now() - tRead0);

    const root = doc.getRoot();
    const fixedMimeCount = normalizeTextureMimeTypes(root.listTextures());
    await doc.transform(dedup());
    const initialTriangles = countPolygonsFromDocument(doc);

    // Collect already-valid KTX2 pass-throughs (zero-copy!) and match preflight KTX2 encodes.
    const tTexPost0 = performance.now();
    const textures = root.listTextures();
    const ktx2Map = {};
    let ktx2Encoded = 0;
    let ktx2Passthrough = 0;
    const pendingTexPromises = [];

    textures.forEach((tex, texIndex) => {
      const img = tex.getImage();
      if (!img || img.byteLength === 0) return;
      const mime = detectImageMimeType(img) || tex.getMimeType() || '';
      if (mime === 'image/ktx2') {
        ktx2Map[texIndex] = toU8View(img);
        tex.setImage(KTX2_PLACEHOLDER);
        ktx2Passthrough++;
      } else if (encodeKtx2 && KTX2_SUPPORTED_MIME_TYPES.has(mime)) {
        const isSRGB = getTextureColorSpace(tex) === 'srgb';
        const key = fastContentKey(img, isSRGB);
        let prom = preflightKtx2.get(key);
        if (!prom) {
          const copy = new Uint8Array(img.byteLength);
          copy.set(img);
          const quality = isSRGB ? ktx2Quality : Math.max(ktx2Quality, 128);
          const effort = isSRGB ? 0 : 1;
          prom = pool.runTask(
            { type: 'encode-ktx2', imageBytes: copy, isSRGB, quality, effort },
            [copy.buffer]
          ).then((res) => new Uint8Array(res.ktx2));
          preflightKtx2.set(key, prom);
        }
        tex.setImage(KTX2_PLACEHOLDER);
        pendingTexPromises.push({ texIndex, prom });
      }
    });

    // Pipeline parallelism: in `textureMode === 'external'`, tile workers NEVER read KTX2 bytes
    // (only `textures/tex_X.ktx2` URIs), and real KTX2 bytes are only needed at archive-pack time
    // after the root tile completes! Pass unique 12-byte KTX2-magic stubs into `ktx2Map`, let
    // BVH partitioning + parallel tile encoding overlap with in-flight KTX2 worker jobs, and
    // resolve/patch `scene.textures[i].bytes` before the root tile returns!
    let ktx2Ms = 0;
    let buildPool = pool;

    if (pendingTexPromises.length > 0 && textureMode === 'external') {
      ktx2Encoded = pendingTexPromises.length;
      const stubToProm = new Map();
      for (const { texIndex, prom } of pendingTexPromises) {
        // Unique 20-byte stub per texture: starts with 12-byte KTX2 magic (so extractSourceScene
        // marks isKtx2=true & uri=textures/tex_X.ktx2) + unique 8-byte tag so extractSourceScene
        // NEVER deduplicates distinct textures!
        const stub = new Uint8Array(20);
        stub.set(KTX2_MAGIC_BYTES, 0);
        const sdv = new DataView(stub.buffer);
        sdv.setUint32(12, texIndex >>> 0, true);
        sdv.setUint32(16, 0x54534b32, true); // '2KST'
        ktx2Map[texIndex] = stub;
        stubToProm.set(stub, prom);
      }
      // Track completion time of all KTX2 encodes (while preventing unhandled rejection during tiling).
      let ktx2EndTime = 0;
      const allRawKtx2 = Promise.all(pendingTexPromises.map((p) => p.prom)).then(() => {
        ktx2EndTime = performance.now();
      });
      allRawKtx2.catch(() => {});

      let allPatched = null;
      buildPool = {
        concurrency: pool.concurrency,
        workerCount: pool.workerCount,
        initScene(sceneMeta, texMode) {
          const patchProms = [];
          for (const t of sceneMeta.textures || []) {
            const p = stubToProm.get(t.bytes);
            if (p) {
              patchProms.push(p.then((realBytes) => { t.bytes = realBytes; }));
            }
          }
          allPatched = Promise.all(patchProms);
          allPatched.catch(() => {});
          return pool.initScene(sceneMeta, texMode);
        },
        releaseScene(sceneId) {
          return pool.releaseScene(sceneId);
        },
        async encodeTile(sceneId, job) {
          const tileRes = await pool.encodeTile(sceneId, job);
          // Root tile has returnSlices === false and is guaranteed to be the final tile before archive pack!
          if (!job.returnSlices && allPatched) {
            await allPatched;
            ktx2Ms = Math.round((ktx2EndTime || performance.now()) - tTex0);
          }
          return tileRes;
        },
      };
    } else if (pendingTexPromises.length > 0) {
      onProgress('ktx2', `Encoding ${pendingTexPromises.length} texture(s) with BelowKTX...`);
      let done = 0;
      await Promise.all(
        pendingTexPromises.map(async ({ texIndex, prom }) => {
          ktx2Map[texIndex] = await prom;
          done++;
          onProgress('ktx2', `KTX2 texture ${done}/${pendingTexPromises.length}`);
        })
      );
      ktx2Encoded = pendingTexPromises.length;
      ktx2Ms = Math.round(performance.now() - tTex0);
    } else {
      ktx2Ms = Math.round(performance.now() - tTexPost0);
    }

    onProgress('tile', `Building 3D Tiles 1.1 (${pool.concurrency} workers)...`);
    const res = await buildTileset3tz(
      doc,
      { Document, io, KHRTextureBasisu },
      {
        tileWorkerPool: buildPool,
        concurrency: pool.concurrency,
        maxLeafTriangles,
        branchFactor,
        textureMode,
        ktx2Map: Object.keys(ktx2Map).length > 0 ? ktx2Map : null,
        dracoOptions,
        outputMode: 'chunks',
        archiveOptions: NATIVE_CRC32 ? { crc32Fn: NATIVE_CRC32 } : {},
        onProgress: (stage) => onProgress('tile', stage),
      }
    );

    const tWrite0 = performance.now();
    onProgress('write', 'Writing .3tz archive...');
    writeChunksToFile(output, res.chunks);
    const writeMs = Math.round(performance.now() - tWrite0);

    return {
      output,
      inputSize,
      outputSize: res.totalBytes,
      initialTriangles,
      tileCount: res.stats.tileCount,
      leafCount: res.stats.leafCount,
      internalCount: res.stats.internalCount,
      maxDepth: res.stats.maxDepth,
      textureBytes: res.stats.textureBytes,
      tileBytes: res.stats.tileBytes,
      ktx2Encoded,
      ktx2Passthrough,
      fixedMimeCount,
      timings: {
        readMs,
        ktx2Ms,
        buildMs: res.stats.timings?.totalMs ?? 0,
        writeMs,
        totalMs: Math.round(performance.now() - t0),
        tileTimings: res.stats.timings,
      },
    };
  } finally {
    await pool.dispose();
  }
}

// ---------------------------------------------------------------------------
// Fast zero-copy seek-based .3tz (STORE ZIP, standard + ZIP64) reader
// ---------------------------------------------------------------------------

function readAtBuf(fd, size, offset) {
  const buf = Buffer.allocUnsafe(size);
  let got = 0;
  while (got < size) {
    const n = readSync(fd, buf, got, size - got, offset + got);
    if (n <= 0) throw new Error(`Unexpected EOF reading .3tz at offset ${offset + got}`);
    got += n;
  }
  return buf;
}

// Allocates a standalone unpooled Uint8Array directly (zero-copy transferable to workers!).
function readAtU8(fd, size, offset) {
  const u8 = new Uint8Array(size);
  let got = 0;
  while (got < size) {
    const n = readSync(fd, u8, got, size - got, offset + got);
    if (n <= 0) throw new Error(`Unexpected EOF reading .3tz at offset ${offset + got}`);
    got += n;
  }
  return u8;
}

function open3tzReader(filePath) {
  const fileSize = statSync(filePath).size;
  const fd = openSync(filePath, 'r');
  try {
    const tailSize = Math.min(fileSize, 65557);
    const tailOffset = fileSize - tailSize;
    const tail = readAtBuf(fd, tailSize, tailOffset);

    let eocdPos = -1;
    for (let i = tail.length - 22; i >= 0; i--) {
      if (tail.readUInt32LE(i) === 0x06054b50) {
        eocdPos = i;
        break;
      }
    }
    if (eocdPos < 0) throw new Error('Invalid .3tz archive: missing ZIP EOCD record.');

    let cdCount = tail.readUInt16LE(eocdPos + 10);
    let cdSize = tail.readUInt32LE(eocdPos + 12);
    let cdOffset = tail.readUInt32LE(eocdPos + 16);

    // Check ZIP64 EOCD locator (20 bytes before standard EOCD).
    if (cdOffset === 0xffffffff || cdSize === 0xffffffff || cdCount === 0xffff) {
      const locPos = eocdPos - 20;
      if (locPos < 0 || tail.readUInt32LE(locPos) !== 0x07064b50) {
        throw new Error('Invalid ZIP64 .3tz archive: missing ZIP64 locator.');
      }
      const z64EocdOff = Number(tail.readBigUInt64LE(locPos + 8));
      const z64 = readAtBuf(fd, 56, z64EocdOff);
      if (z64.readUInt32LE(0) !== 0x06064b50) {
        throw new Error('Invalid ZIP64 .3tz archive: bad ZIP64 EOCD signature.');
      }
      cdCount = Number(z64.readBigUInt64LE(32));
      cdSize = Number(z64.readBigUInt64LE(40));
      cdOffset = Number(z64.readBigUInt64LE(48));
    }

    const cd = readAtBuf(fd, cdSize, cdOffset);
    const entries = new Map();
    let p = 0;
    for (let i = 0; i < cdCount; i++) {
      if (cd.readUInt32LE(p) !== 0x02014b50) {
        throw new Error(`Invalid .3tz central directory header at ${p}.`);
      }
      const method = cd.readUInt16LE(p + 10);
      let compSize = cd.readUInt32LE(p + 20);
      let uncompSize = cd.readUInt32LE(p + 24);
      const nameLen = cd.readUInt16LE(p + 28);
      const extraLen = cd.readUInt16LE(p + 30);
      const commentLen = cd.readUInt16LE(p + 32);
      let localOff = cd.readUInt32LE(p + 42);
      const name = normalize3tzPath(cd.toString('utf8', p + 46, p + 46 + nameLen));

      // Parse ZIP64 extra field if needed.
      let ex = p + 46 + nameLen;
      const exEnd = ex + extraLen;
      while (ex + 4 <= exEnd) {
        const tag = cd.readUInt16LE(ex);
        const len = cd.readUInt16LE(ex + 2);
        if (tag === 0x0001) {
          let q = ex + 4;
          if (uncompSize === 0xffffffff) { uncompSize = Number(cd.readBigUInt64LE(q)); q += 8; }
          if (compSize === 0xffffffff) { compSize = Number(cd.readBigUInt64LE(q)); q += 8; }
          if (localOff === 0xffffffff) { localOff = Number(cd.readBigUInt64LE(q)); q += 8; }
        }
        ex += 4 + len;
      }

      if (method !== 0) {
        throw new Error(`Unsupported .3tz compression method ${method} for "${name}" (3TZ requires STORE method 0).`);
      }
      entries.set(name, { name, size: uncompSize, localOff });
      p += 46 + nameLen + extraLen + commentLen;
    }

    const lfhScratch = Buffer.allocUnsafe(30);

    return {
      has(relPath) {
        return entries.has(normalize3tzPath(relPath));
      },
      readEntry(relPath) {
        const key = normalize3tzPath(relPath);
        const e = entries.get(key);
        if (!e) throw new Error(`Entry not found in .3tz: ${key}`);
        let got = 0;
        while (got < 30) {
          const n = readSync(fd, lfhScratch, got, 30 - got, e.localOff + got);
          if (n <= 0) throw new Error(`Unexpected EOF reading local header for "${key}".`);
          got += n;
        }
        if (lfhScratch.readUInt32LE(0) !== 0x04034b50) {
          throw new Error(`Invalid local file header for "${key}".`);
        }
        const nameLen = lfhScratch.readUInt16LE(26);
        const extraLen = lfhScratch.readUInt16LE(28);
        const dataOff = e.localOff + 30 + nameLen + extraLen;
        return readAtU8(fd, e.size, dataOff);
      },
      close() {
        closeSync(fd);
      },
    };
  } catch (err) {
    closeSync(fd);
    throw err;
  }
}

function openDirReader(rootDir) {
  return {
    has(relPath) {
      return existsSync(resolve(rootDir, relPath));
    },
    readEntry(relPath) {
      const buf = readFileSync(resolve(rootDir, relPath));
      if (buf.byteOffset === 0 && buf.byteLength === buf.buffer.byteLength) {
        return new Uint8Array(buf.buffer, 0, buf.byteLength);
      }
      return new Uint8Array(buf);
    },
    close() {},
  };
}

// Column-major 4x4 matrix multiply.
function mulMat4(a, b) {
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

const IDENTITY_MAT4 = new Float64Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

function isIdentityMat4(m) {
  for (let i = 0; i < 16; i++) {
    if (Math.abs(m[i] - IDENTITY_MAT4[i]) > 1e-7) return false;
  }
  return true;
}

// Collect 3D Tiles 1.1 .glb tiles from tileset JSON tree according to refine & depth/error target.
function selectTiles(tileset, { maxDepth = Infinity, maxError = null } = {}) {
  const selected = [];
  const visit = (node, parentMat, parentRefine, depth) => {
    const refine = node.refine || parentRefine || 'REPLACE';
    const worldMat = node.transform ? mulMat4(parentMat, node.transform) : parentMat;
    const children = Array.isArray(node.children) ? node.children : [];
    const hasChildren = children.length > 0;
    const stopHere = !hasChildren || depth >= maxDepth || (maxError !== null && node.geometricError <= maxError);
    const contentUri = node.content?.uri || (Array.isArray(node.contents) && node.contents[0]?.uri) || null;

    const addContent = () => {
      if (!contentUri) return;
      const lower = contentUri.toLowerCase();
      if (!lower.endsWith('.glb') && !lower.endsWith('.gltf')) {
        throw new Error(`Only 3D Tiles 1.1 .glb/.gltf content is supported by untile (got "${contentUri}").`);
      }
      // 3D Tiles 1.1 loaders rotate glTF Y-up -> Z-up (Y_UP_TO_Z_UP), then apply worldMat.
      // Converting back to upright glTF Y-up root space is Z_UP_TO_Y_UP * worldMat * Y_UP_TO_Z_UP.
      const tileToRootYUp = isIdentityMat4(worldMat)
        ? IDENTITY_MAT4
        : mulMat4(Z_UP_TO_Y_UP_TRANSFORM, mulMat4(worldMat, Y_UP_TO_Z_UP_TRANSFORM));
      selected.push({ uri: normalize3tzPath(contentUri), tileToRootYUp, depth, geometricError: node.geometricError ?? 0 });
    };

    if (refine === 'ADD') {
      addContent();
      if (!stopHere) {
        for (const ch of children) visit(ch, worldMat, refine, depth + 1);
      }
    } else {
      // REPLACE
      if (stopHere) {
        if (contentUri) {
          addContent();
        } else if (hasChildren) {
          for (const ch of children) visit(ch, worldMat, refine, depth + 1);
        }
      } else {
        for (const ch of children) visit(ch, worldMat, refine, depth + 1);
      }
    }
  };

  if (tileset?.root) visit(tileset.root, IDENTITY_MAT4, 'REPLACE', 0);
  return selected;
}

// ---------------------------------------------------------------------------
// O(N) Quantized Spatial-Hash Seam Welding (27-neighbor exact Euclidean ball)
// ---------------------------------------------------------------------------

function hashCell3D(cx, cy, cz) {
  let h = (Math.imul(cx, 73856093) ^ Math.imul(cy, 19349663) ^ Math.imul(cz, 83492791)) | 0;
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b);
  h ^= h >>> 13;
  return h;
}

function computeBoundaryMaskLocal(indices, vCount) {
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
    const i0 = indices[i], i1 = indices[i + 1], i2 = indices[i + 2];
    for (let e = 0; e < 3; e++) {
      let a = e === 0 ? i0 : e === 1 ? i1 : i2;
      let b = e === 0 ? i1 : e === 1 ? i2 : i0;
      if (a > b) { const t = a; a = b; b = t; }
      let slot = (Math.imul(a, 73856093) ^ Math.imul(b, 19349663)) & capMask;
      while (true) {
        const ka = edgeA[slot];
        if (ka === -1) {
          edgeA[slot] = a; edgeB[slot] = b; edgeCnt[slot] = 1;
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

/**
 * O(N) quantized spatial-hash seam welder operating directly on a merged material group's
 * flat typed arrays. Uses cell size h = tolerance and checks all 27 neighboring cells
 * (exact Euclidean distance <= tolerance — never misses grid-straddling pairs!).
 *
 * Seam preservation:
 * - Vertices within `tolerance` whose UV, NORMAL, and COLOR_0 also match within tolerances
 *   are topologically welded into a single shared vertex.
 * - Vertices within `tolerance` across a UV chart seam or hard normal crease keep separate
 *   indices (preserving UV/normal splits!) while snapping positions to the canonical
 *   representative so there is zero geometric crack across tile seams.
 */
export function weldGroupSpatialHash(group, options = {}) {
  const {
    tolerance = 1e-3,
    uvTolerance = 2e-3,
    normalMinDot = 0.95,
    colorTolerance = 0.02,
    boundaryOnly = true,
  } = options;

  const pos = group.pos;
  const norm = group.norm;
  const uv = group.uv;
  const col = group.col;
  const colorSize = group.colorSize || 0;
  const idx = group.idx;
  const tileIds = group.tileIds || null;
  const vCount = (pos.length / 3) | 0;
  if (vCount === 0 || idx.length === 0 || !(tolerance > 0)) {
    return { verticesBefore: vCount, verticesAfter: vCount, weldedVertices: 0, snappedSeamVertices: 0, droppedDegenerateTris: 0 };
  }

  let candVerts;
  if (boundaryOnly) {
    const bMask = group.boundaryMask || computeBoundaryMaskLocal(idx, vCount);
    let m = 0;
    for (let v = 0; v < vCount; v++) if (bMask[v]) m++;
    if (m === 0) {
      return { verticesBefore: vCount, verticesAfter: vCount, weldedVertices: 0, snappedSeamVertices: 0, droppedDegenerateTris: 0 };
    }
    candVerts = new Int32Array(m);
    let k = 0;
    for (let v = 0; v < vCount; v++) if (bMask[v]) candVerts[k++] = v;
  } else {
    candVerts = new Int32Array(vCount);
    for (let v = 0; v < vCount; v++) candVerts[v] = v;
  }

  const M = candVerts.length;
  let cap = 16;
  const targetCap = Math.max(16, M * 2);
  while (cap < targetCap) cap <<= 1;
  const capMask = cap - 1;

  // Flat zero-GC open linked-list buckets indexed by 3D cell hash.
  const head = new Int32Array(cap);
  head.fill(-1);
  const repVerts = new Int32Array(M); // slot r -> vertex index
  const next = new Int32Array(M);     // slot r -> next slot in bucket
  let repCount = 0;

  const remap = new Int32Array(vCount);
  for (let v = 0; v < vCount; v++) remap[v] = v;

  const invH = 1.0 / tolerance;
  const eps2 = tolerance * tolerance;
  let weldedVertices = 0;
  let snappedSeamVertices = 0;

  for (let ci = 0; ci < M; ci++) {
    const v = candVerts[ci];
    const v3 = v * 3;
    const vx = pos[v3], vy = pos[v3 + 1], vz = pos[v3 + 2];
    const cx = Math.floor(vx * invH) | 0;
    const cy = Math.floor(vy * invH) | 0;
    const cz = Math.floor(vz * invH) | 0;

    let bestFull = -1;
    let bestFullD2 = Infinity;
    let bestPos = -1;
    let bestPosD2 = Infinity;

    const vu = uv ? uv[v * 2] : 0;
    const vv = uv ? uv[v * 2 + 1] : 0;
    const vnx = norm ? norm[v3] : 0;
    const vny = norm ? norm[v3 + 1] : 0;
    const vnz = norm ? norm[v3 + 2] : 0;
    const vTile = tileIds ? tileIds[v] : -1;

    // Probe all 27 cells (cx + dx, cy + dy, cz + dz) for dx, dy, dz in {-1, 0, 1}.
    for (let dz = -1; dz <= 1; dz++) {
      const nz = (cz + dz) | 0;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = (cy + dy) | 0;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = (cx + dx) | 0;
          let r = head[hashCell3D(nx, ny, nz) & capMask];
          while (r !== -1) {
            const u = repVerts[r];
            // When welding multi-tile seams, never collapse distinct vertices within the same tile!
            if (tileIds && tileIds[u] === vTile) {
              r = next[r];
              continue;
            }
            const u3 = u * 3;
            const ddx = vx - pos[u3];
            const ddy = vy - pos[u3 + 1];
            const ddz = vz - pos[u3 + 2];
            const d2 = ddx * ddx + ddy * ddy + ddz * ddz;
            if (d2 <= eps2) {
              if (d2 < bestPosD2) {
                bestPosD2 = d2;
                bestPos = u;
              }
              if (d2 < bestFullD2) {
                let compat = true;
                if (uv) {
                  const u2 = u * 2;
                  if (Math.abs(vu - uv[u2]) > uvTolerance || Math.abs(vv - uv[u2 + 1]) > uvTolerance) {
                    compat = false;
                  }
                }
                if (compat && norm) {
                  const dot = vnx * norm[u3] + vny * norm[u3 + 1] + vnz * norm[u3 + 2];
                  if (dot < normalMinDot) compat = false;
                }
                if (compat && col) {
                  const vc = v * colorSize;
                  const uc = u * colorSize;
                  for (let k = 0; k < colorSize; k++) {
                    if (Math.abs(col[vc + k] - col[uc + k]) > colorTolerance) {
                      compat = false;
                      break;
                    }
                  }
                }
                if (compat) {
                  bestFullD2 = d2;
                  bestFull = u;
                }
              }
            }
            r = next[r];
          }
        }
      }
    }

    if (bestFull !== -1) {
      remap[v] = bestFull;
      weldedVertices++;
    } else {
      if (bestPos !== -1 && bestPosD2 > 0) {
        // Different UV/normal/color seam across tile boundary: keep vertex split, snap position!
        const u3 = bestPos * 3;
        pos[v3] = pos[u3];
        pos[v3 + 1] = pos[u3 + 1];
        pos[v3 + 2] = pos[u3 + 2];
        snappedSeamVertices++;
      }
      const bucket = hashCell3D(cx, cy, cz) & capMask;
      const slot = repCount++;
      repVerts[slot] = v;
      next[slot] = head[bucket];
      head[bucket] = slot;
    }
  }

  if (weldedVertices === 0) {
    return { verticesBefore: vCount, verticesAfter: vCount, weldedVertices: 0, snappedSeamVertices, droppedDegenerateTris: 0 };
  }

  // Remap indices and drop any degenerate triangles collapsed by welding.
  let outICount = 0;
  let droppedDegenerateTris = 0;
  for (let i = 0; i < idx.length; i += 3) {
    const a = remap[idx[i]];
    const b = remap[idx[i + 1]];
    const c = remap[idx[i + 2]];
    if (a === b || b === c || c === a) {
      droppedDegenerateTris++;
      continue;
    }
    idx[outICount] = a;
    idx[outICount + 1] = b;
    idx[outICount + 2] = c;
    outICount += 3;
  }
  const finalIdx = outICount === idx.length ? idx : idx.subarray(0, outICount);

  // Compact referenced vertices in one O(N) pass.
  const compactMap = new Int32Array(vCount);
  compactMap.fill(-1);
  let newVCount = 0;
  for (let i = 0; i < outICount; i++) {
    const v = finalIdx[i];
    let nv = compactMap[v];
    if (nv === -1) {
      nv = newVCount++;
      compactMap[v] = nv;
    }
    finalIdx[i] = nv;
  }

  const newPos = new Float32Array(newVCount * 3);
  const newNorm = norm ? new Float32Array(newVCount * 3) : null;
  const newUv = uv ? new Float32Array(newVCount * 2) : null;
  const newCol = col ? new Float32Array(newVCount * colorSize) : null;

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  for (let v = 0; v < vCount; v++) {
    const nv = compactMap[v];
    if (nv === -1) continue;
    const s3 = v * 3, d3 = nv * 3;
    const x = pos[s3], y = pos[s3 + 1], z = pos[s3 + 2];
    newPos[d3] = x; newPos[d3 + 1] = y; newPos[d3 + 2] = z;
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    if (newNorm) {
      newNorm[d3] = norm[s3]; newNorm[d3 + 1] = norm[s3 + 1]; newNorm[d3 + 2] = norm[s3 + 2];
    }
    if (newUv) {
      const s2 = v * 2, d2 = nv * 2;
      newUv[d2] = uv[s2]; newUv[d2 + 1] = uv[s2 + 1];
    }
    if (newCol) {
      const sc = v * colorSize, dc = nv * colorSize;
      for (let k = 0; k < colorSize; k++) newCol[dc + k] = col[sc + k];
    }
  }

  group.pos = newPos;
  group.norm = newNorm;
  group.uv = newUv;
  group.col = newCol;
  group.idx = outICount === idx.length ? idx : new Uint32Array(finalIdx);
  group.bounds = { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] };
  group.boundaryMask = null;

  return {
    verticesBefore: vCount,
    verticesAfter: newVCount,
    weldedVertices,
    snappedSeamVertices,
    droppedDegenerateTris,
  };
}

function pad4(n) {
  return (4 - (n & 3)) & 3;
}

const ZERO_PAD = new Uint8Array(4);
const SPACE_PAD = new Uint8Array([0x20, 0x20, 0x20, 0x20]);

function computeVec3MinMax(arr) {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < arr.length; i += 3) {
    const x = arr[i], y = arr[i + 1], z = arr[i + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  return { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] };
}

/**
 * Direct zero-copy vectored streaming GLB 2.0 writer for fast uncompressed untile exports.
 * Uses worker-precomputed bounds (zero main-thread float scan) + fs.writevSync!
 */
function writeMergedGlbFast(outputPath, mergedGroups, textureEntries, hasKtx2, credits) {
  const bufferViews = [];
  const accessors = [];
  const binViews = []; // Uint8Array / TypedArray views (including padding)
  let binByteOffset = 0;

  const pushChunk = (typed, target) => {
    const byteLength = typed.byteLength;
    const bvIndex = bufferViews.length;
    bufferViews.push({
      buffer: 0,
      byteOffset: binByteOffset,
      byteLength,
      ...(target !== undefined ? { target } : {}),
    });
    const padLen = pad4(byteLength);
    binViews.push(toU8View(typed));
    if (padLen > 0) binViews.push(ZERO_PAD.subarray(0, padLen));
    binByteOffset += byteLength + padLen;
    return bvIndex;
  };

  // Images & textures (shared/deduped once!)
  const images = [];
  const textures = [];
  for (const te of textureEntries) {
    const bvIndex = pushChunk(te.bytes);
    const imgIdx = images.length;
    images.push({ bufferView: bvIndex, mimeType: te.mimeType });
    if (te.mimeType === 'image/ktx2') {
      textures.push({ extensions: { KHR_texture_basisu: { source: imgIdx } } });
    } else {
      textures.push({ source: imgIdx });
    }
  }

  const materials = [];
  const primitives = [];
  let hasUnlit = false;

  for (const g of mergedGroups) {
    const m = g.meta;
    const matObj = {
      name: m?.name || `mat_${materials.length}`,
      pbrMetallicRoughness: {
        baseColorFactor: m?.baseColorFactor || [1, 1, 1, 1],
        metallicFactor: m?.metallicFactor ?? 1,
        roughnessFactor: m?.roughnessFactor ?? 1,
      },
    };
    if (g.baseColorTexIdx !== null) matObj.pbrMetallicRoughness.baseColorTexture = { index: g.baseColorTexIdx };
    if (g.normalTexIdx !== null) matObj.normalTexture = { index: g.normalTexIdx };
    if (g.metallicRoughnessTexIdx !== null) matObj.pbrMetallicRoughness.metallicRoughnessTexture = { index: g.metallicRoughnessTexIdx };
    if (g.emissiveTexIdx !== null) matObj.emissiveTexture = { index: g.emissiveTexIdx };
    if (g.occlusionTexIdx !== null) matObj.occlusionTexture = { index: g.occlusionTexIdx };
    if (m?.alphaMode && m.alphaMode !== 'OPAQUE') matObj.alphaMode = m.alphaMode;
    if (m?.alphaMode === 'MASK' && m.alphaCutoff !== undefined) matObj.alphaCutoff = m.alphaCutoff;
    if (m?.doubleSided) matObj.doubleSided = true;
    if (m?.unlit) {
      matObj.extensions = { KHR_materials_unlit: {} };
      hasUnlit = true;
    }
    const matIdx = materials.length;
    materials.push(matObj);

    const attrs = {};
    const { min, max } = g.bounds || computeVec3MinMax(g.pos);
    const posBv = pushChunk(g.pos, 34962); // ARRAY_BUFFER
    attrs.POSITION = accessors.length;
    accessors.push({ bufferView: posBv, componentType: 5126, count: g.pos.length / 3, type: 'VEC3', min, max });

    if (g.norm) {
      const nBv = pushChunk(g.norm, 34962);
      attrs.NORMAL = accessors.length;
      accessors.push({ bufferView: nBv, componentType: 5126, count: g.norm.length / 3, type: 'VEC3' });
    }
    if (g.uv) {
      const uBv = pushChunk(g.uv, 34962);
      attrs.TEXCOORD_0 = accessors.length;
      accessors.push({ bufferView: uBv, componentType: 5126, count: g.uv.length / 2, type: 'VEC2' });
    }
    if (g.col) {
      const cBv = pushChunk(g.col, 34962);
      attrs.COLOR_0 = accessors.length;
      accessors.push({
        bufferView: cBv,
        componentType: 5126,
        count: g.col.length / g.colorSize,
        type: g.colorSize === 4 ? 'VEC4' : 'VEC3',
      });
    }
    const idxBv = pushChunk(g.idx, 34963); // ELEMENT_ARRAY_BUFFER
    const idxAcc = accessors.length;
    accessors.push({ bufferView: idxBv, componentType: 5125, count: g.idx.length, type: 'SCALAR' });

    primitives.push({ attributes: attrs, indices: idxAcc, material: matIdx, mode: 4 });
  }

  const extensionsUsed = [];
  const extensionsRequired = [];
  if (hasKtx2) {
    extensionsUsed.push('KHR_texture_basisu');
    extensionsRequired.push('KHR_texture_basisu');
  }
  if (hasUnlit) extensionsUsed.push('KHR_materials_unlit');

  const gltf = {
    asset: { version: '2.0', generator: 'belowjs-optimiser/untile', ...credits },
    scene: 0,
    scenes: [{ name: 'scene', nodes: [0] }],
    nodes: [{ name: 'merged', mesh: 0 }],
    meshes: [{ name: 'merged', primitives }],
    materials,
    ...(textures.length > 0 ? { textures, images } : {}),
    accessors,
    bufferViews,
    buffers: [{ byteLength: binByteOffset }],
    ...(extensionsUsed.length > 0 ? { extensionsUsed } : {}),
    ...(extensionsRequired.length > 0 ? { extensionsRequired } : {}),
  };

  const jsonRaw = Buffer.from(JSON.stringify(gltf), 'utf8');
  const jsonPad = pad4(jsonRaw.byteLength);
  const jsonChunkLen = jsonRaw.byteLength + jsonPad;
  const totalBytes = 12 + 8 + jsonChunkLen + 8 + binByteOffset;
  if (totalBytes > 0xffffffff) {
    throw new Error(`Merged GLB exceeds 4 GiB glTF binary chunk limit (${(totalBytes / 1073741824).toFixed(2)} GiB). Use --depth, --max-error, or --polygon/--draco.`);
  }

  const hdr = Buffer.allocUnsafe(20);
  hdr.writeUInt32LE(0x46546c67, 0); // 'glTF'
  hdr.writeUInt32LE(2, 4);
  hdr.writeUInt32LE(totalBytes, 8);
  hdr.writeUInt32LE(jsonChunkLen, 12);
  hdr.writeUInt32LE(0x4e4f534a, 16); // 'JSON'

  const binHdr = Buffer.allocUnsafe(8);
  binHdr.writeUInt32LE(binByteOffset, 0);
  binHdr.writeUInt32LE(0x004e4942, 4); // 'BIN\0'

  const allViews = [hdr, jsonRaw];
  if (jsonPad > 0) allViews.push(SPACE_PAD.subarray(0, jsonPad));
  allViews.push(binHdr);
  for (let i = 0; i < binViews.length; i++) allViews.push(binViews[i]);

  const fd = openSync(outputPath, 'w');
  try {
    writevChunksToFd(fd, allViews);
  } finally {
    closeSync(fd);
  }
  return totalBytes;
}

/**
 * Reconstruct a single GLB mesh from a 3D Tiles 1.1 .3tz archive or tileset.json folder.
 * Only supports 3D Tiles 1.1 (.glb content).
 */
export async function untileFrom3tz(inputPath, options = {}) {
  const t0 = performance.now();
  const {
    output,
    maxDepth = Infinity,
    maxError = null,
    weld = false,
    weldTolerance = 0,
    targetPolygons = null,
    useDraco = false,
    dracoPreset = 'exact',
    concurrency = defaultConcurrency(),
    onProgress = () => {},
  } = options;

  const useSpatialWeld = Number.isFinite(weldTolerance) && weldTolerance > 0;
  const st = statSync(inputPath);
  const isDir = st.isDirectory();
  const isTilesetJson = !isDir && inputPath.toLowerCase().endsWith('.json');
  // Spawn worker pool before opening archive so workers boot in parallel with tileset.json parse!
  const pool = createNodeWorkerPool(Math.max(1, concurrency));
  const reader = isDir
    ? openDirReader(inputPath)
    : isTilesetJson
      ? openDirReader(dirname(inputPath))
      : open3tzReader(inputPath);
  const tilesetName = isTilesetJson ? inputPath.split(/[/\\]/).pop() : 'tileset.json';

  try {
    onProgress('read', 'Reading tileset.json...');
    const tilesetBytes = reader.readEntry(tilesetName);
    const tileset = JSON.parse(new TextDecoder().decode(tilesetBytes));
    const version = tileset?.asset?.version;
    if (version && version !== '1.1') {
      throw new Error(`Expected 3D Tiles 1.1 tileset (got asset.version="${version}").`);
    }

    // Author, licence and so on, which `tile` copied from the source model.
    const extras = tileset?.asset?.extras;
    const sourceCredits = {
      ...(extras?.copyright ? { copyright: extras.copyright } : {}),
      ...(extras ? { extras } : {}),
    };

    const selected = selectTiles(tileset, { maxDepth, maxError });
    if (selected.length === 0) {
      throw new Error('No .glb tiles selected from tileset.');
    }

    // Parallel tile decode (seek only selected tile GLBs from disk, direct Draco decode + bounds in workers).
    onProgress('decode', `Decoding ${selected.length} tile(s) (${pool.concurrency} workers)...`);
    const tDec0 = performance.now();
    let decodedCount = 0;
    const decodedResults = await Promise.all(
      selected.map(async (tile) => {
        const glbBytes = reader.readEntry(tile.uri);
        const tileDir = posix.dirname(tile.uri);
        const res = await pool.runTask(
          {
            type: 'decode-tile',
            glbBytes,
            tileDir: tileDir === '.' ? '' : tileDir,
            tileToRootYUp: Array.from(tile.tileToRootYUp),
            computeBoundary: useSpatialWeld,
          },
          [glbBytes.buffer]
        );
        decodedCount++;
        if (decodedCount % 16 === 0 || decodedCount === selected.length) {
          onProgress('decode', `Decoded ${decodedCount}/${selected.length} tile(s)`);
        }
        return res.result.prims;
      })
    );
    const decodeMs = Math.round(performance.now() - tDec0);

    // Resolve & deduplicate textures (external URIs loaded ONCE from archive; embedded deduped by SHA-256).
    const tMerge0 = performance.now();
    onProgress('merge', 'Merging geometry and deduplicating textures...');

    const texIndexMap = new Map(); // key -> index in textureEntries
    const textureEntries = [];     // { bytes, mimeType }
    const resolveTexIdx = (ref) => {
      if (!ref) return null;
      let key;
      let bytes;
      if (ref.kind === 'external') {
        key = `ext:${normalize3tzPath(ref.uri)}`;
        if (texIndexMap.has(key)) return texIndexMap.get(key);
        bytes = reader.readEntry(ref.uri);
      } else {
        const hash = createHash('sha256').update(ref.bytes).digest('hex');
        key = `emb:${hash}`;
        if (texIndexMap.has(key)) return texIndexMap.get(key);
        bytes = ref.bytes;
      }
      const mimeType = detectImageMimeType(bytes) || ref.mimeType || 'image/ktx2';
      const idx = textureEntries.length;
      textureEntries.push({ bytes, mimeType });
      texIndexMap.set(key, idx);
      return idx;
    };

    const texKey = (ref) => {
      if (!ref) return '';
      if (ref.kind === 'external') return `e:${normalize3tzPath(ref.uri)}`;
      return `b:${createHash('sha256').update(ref.bytes).digest('hex')}`;
    };

    const groups = new Map();
    for (const primList of decodedResults) {
      for (const p of primList) {
        const m = p.matMeta;
        const attrSig = `${p.normals ? 'N' : ''}${p.uvs ? 'U' : ''}${p.colors ? `C${p.colorSize}` : ''}`;
        const matSig = m
          ? `${attrSig}|${texKey(m.baseColorTexture)}|${texKey(m.normalTexture)}|${texKey(m.metallicRoughnessTexture)}|${texKey(m.emissiveTexture)}|${texKey(m.occlusionTexture)}|${m.alphaMode}|${m.doubleSided ? 1 : 0}|${m.unlit ? 1 : 0}|${m.baseColorFactor.join(',')}`
          : `${attrSig}|default`;
        let g = groups.get(matSig);
        if (!g) {
          g = { meta: m, prims: [], vCount: 0, iCount: 0, hasN: !!p.normals, hasU: !!p.uvs, colorSize: p.colorSize || 0 };
          groups.set(matSig, g);
        }
        g.prims.push(p);
        g.vCount += p.positions.length / 3;
        g.iCount += p.indices.length;
      }
    }

    const mergedGroups = [];
    let polygonsBefore = 0;
    for (const g of groups.values()) {
      const pos = new Float32Array(g.vCount * 3);
      const norm = g.hasN ? new Float32Array(g.vCount * 3) : null;
      const uv = g.hasU ? new Float32Array(g.vCount * 2) : null;
      const col = g.colorSize > 0 ? new Float32Array(g.vCount * g.colorSize) : null;
      const boundaryMask = useSpatialWeld ? new Uint8Array(g.vCount) : null;
      const tileIds = useSpatialWeld && g.prims.length > 1 ? new Int32Array(g.vCount) : null;
      const idx = new Uint32Array(g.iCount);

      let minX = Infinity, minY = Infinity, minZ = Infinity;
      let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
      let hasBounds = true;

      // Exact overlap-box pruning for multi-tile spatial-hash seam welding:
      // Any cross-tile seam vertex pair (p in tile i, q in tile j, ||p - q|| <= eps) MUST lie
      // inside B_i intersect (B_j + [-eps, eps]^3). Filtering tile boundary vertices to only
      // overlap zones avoids hashing internal UV-island seams (20x faster, zero interior collapse!).
      let primOverlapBoxes = null;
      if (useSpatialWeld && g.prims.length > 1) {
        primOverlapBoxes = g.prims.map((pA, ai) => {
          if (!pA.bounds) return null;
          const aMin = pA.bounds.min, aMax = pA.bounds.max;
          const boxes = [];
          for (let bi = 0; bi < g.prims.length; bi++) {
            if (bi === ai) continue;
            const pB = g.prims[bi];
            if (!pB.bounds) return null;
            const bMin = pB.bounds.min, bMax = pB.bounds.max;
            const x0 = Math.max(aMin[0], bMin[0] - weldTolerance);
            const x1 = Math.min(aMax[0], bMax[0] + weldTolerance);
            if (x0 > x1) continue;
            const y0 = Math.max(aMin[1], bMin[1] - weldTolerance);
            const y1 = Math.min(aMax[1], bMax[1] + weldTolerance);
            if (y0 > y1) continue;
            const z0 = Math.max(aMin[2], bMin[2] - weldTolerance);
            const z1 = Math.min(aMax[2], bMax[2] + weldTolerance);
            if (z0 > z1) continue;
            boxes.push(x0, y0, z0, x1, y1, z1);
          }
          return boxes;
        });
      }

      let vOff = 0;
      let iOff = 0;
      for (let pi = 0; pi < g.prims.length; pi++) {
        const p = g.prims[pi];
        const vc = p.positions.length / 3;
        pos.set(p.positions, vOff * 3);
        if (norm && p.normals) norm.set(p.normals, vOff * 3);
        if (uv && p.uvs) uv.set(p.uvs, vOff * 2);
        if (col && p.colors) col.set(p.colors, vOff * g.colorSize);
        if (tileIds) tileIds.fill(pi, vOff, vOff + vc);
        if (boundaryMask && p.boundaryMask) {
          const boxes = primOverlapBoxes ? primOverlapBoxes[pi] : null;
          if (boxes === null) {
            boundaryMask.set(p.boundaryMask, vOff);
          } else if (boxes.length > 0) {
            const pPos = p.positions;
            const pBM = p.boundaryMask;
            const bLen = boxes.length;
            for (let v = 0; v < vc; v++) {
              if (!pBM[v]) continue;
              const v3 = v * 3;
              const x = pPos[v3], y = pPos[v3 + 1], z = pPos[v3 + 2];
              for (let bi = 0; bi < bLen; bi += 6) {
                if (x >= boxes[bi] && x <= boxes[bi + 3] &&
                    y >= boxes[bi + 1] && y <= boxes[bi + 4] &&
                    z >= boxes[bi + 2] && z <= boxes[bi + 5]) {
                  boundaryMask[vOff + v] = 1;
                  break;
                }
              }
            }
          }
        }
        if (p.bounds) {
          const mn = p.bounds.min, mx = p.bounds.max;
          if (mn[0] < minX) minX = mn[0]; if (mx[0] > maxX) maxX = mx[0];
          if (mn[1] < minY) minY = mn[1]; if (mx[1] > maxY) maxY = mx[1];
          if (mn[2] < minZ) minZ = mn[2]; if (mx[2] > maxZ) maxZ = mx[2];
        } else {
          hasBounds = false;
        }
        const srcIdx = p.indices;
        if (vOff === 0) {
          idx.set(srcIdx, iOff);
        } else {
          for (let i = 0; i < srcIdx.length; i++) idx[iOff + i] = srcIdx[i] + vOff;
        }
        vOff += vc;
        iOff += srcIdx.length;
      }
      g.prims.length = 0;
      polygonsBefore += idx.length / 3;
      mergedGroups.push({
        meta: g.meta,
        pos,
        norm,
        uv,
        col,
        colorSize: g.colorSize,
        idx,
        bounds: hasBounds ? { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] } : null,
        boundaryMask,
        tileIds,
        baseColorTexIdx: resolveTexIdx(g.meta?.baseColorTexture),
        normalTexIdx: resolveTexIdx(g.meta?.normalTexture),
        metallicRoughnessTexIdx: resolveTexIdx(g.meta?.metallicRoughnessTexture),
        emissiveTexIdx: resolveTexIdx(g.meta?.emissiveTexture),
        occlusionTexIdx: resolveTexIdx(g.meta?.occlusionTexture),
      });
    }
    polygonsBefore = Math.round(polygonsBefore);
    const hasKtx2 = textureEntries.some((t) => t.mimeType === 'image/ktx2');
    const mergeMs = Math.round(performance.now() - tMerge0);

    // O(N) quantized spatial-hash seam weld directly on flat typed arrays!
    let weldMs = 0;
    let weldedVertices = 0;
    let snappedSeamVertices = 0;
    let polygonsAfterWeld = polygonsBefore;
    if (useSpatialWeld) {
      const tW = performance.now();
      onProgress('weld', `Welding seams within ${weldTolerance}m (spatial hash)...`);
      let triSum = 0;
      for (const g of mergedGroups) {
        const ws = weldGroupSpatialHash(g, { tolerance: weldTolerance });
        weldedVertices += ws.weldedVertices;
        snappedSeamVertices += ws.snappedSeamVertices;
        triSum += g.idx.length / 3;
      }
      polygonsAfterWeld = Math.round(triSum);
      weldMs = Math.round(performance.now() - tW);
    }

    // Fast direct streaming GLB path when no exact-weld / simplify / Draco transforms are requested!
    // Supports BOTH raw untile AND --weld-tolerance directly without @gltf-transform Document!
    if ((!weld || useSpatialWeld) && !targetPolygons && !useDraco) {
      const tWrite0 = performance.now();
      onProgress('write', 'Streaming GLB to disk...');
      const outputSize = writeMergedGlbFast(output, mergedGroups, textureEntries, hasKtx2, sourceCredits);
      const writeMs = Math.round(performance.now() - tWrite0);
      return {
        output,
        tileCount: selected.length,
        materialGroups: mergedGroups.length,
        textureCount: textureEntries.length,
        polygonsBefore,
        polygonsAfter: polygonsAfterWeld,
        weldedVertices,
        snappedSeamVertices,
        outputSize,
        timings: { decodeMs, mergeMs, weldMs, simplifyMs: 0, writeMs, totalMs: Math.round(performance.now() - t0) },
      };
    }

    // Transform path (exact weld / simplify / Draco) via @gltf-transform Document.
    const outDoc = new Document();
    Object.assign(outDoc.getRoot().getAsset(), sourceCredits);
    const outBuf = outDoc.createBuffer();
    const outScene = outDoc.createScene('scene');
    const docTextures = textureEntries.map((t) => outDoc.createTexture().setImage(t.bytes).setMimeType(t.mimeType));
    const mesh = outDoc.createMesh('merged');
    for (const g of mergedGroups) {
      const mat = outDoc.createMaterial(g.meta?.name || 'material');
      if (g.meta) {
        mat.setBaseColorFactor(g.meta.baseColorFactor);
        mat.setMetallicFactor(g.meta.metallicFactor);
        mat.setRoughnessFactor(g.meta.roughnessFactor);
        mat.setAlphaMode(g.meta.alphaMode);
        mat.setAlphaCutoff(g.meta.alphaCutoff);
        mat.setDoubleSided(g.meta.doubleSided);
        if (g.baseColorTexIdx !== null) mat.setBaseColorTexture(docTextures[g.baseColorTexIdx]);
        if (g.normalTexIdx !== null) mat.setNormalTexture(docTextures[g.normalTexIdx]);
        if (g.metallicRoughnessTexIdx !== null) mat.setMetallicRoughnessTexture(docTextures[g.metallicRoughnessTexIdx]);
        if (g.emissiveTexIdx !== null) mat.setEmissiveTexture(docTextures[g.emissiveTexIdx]);
        if (g.occlusionTexIdx !== null) mat.setOcclusionTexture(docTextures[g.occlusionTexIdx]);
        if (g.meta.unlit) {
          const unlitExt = outDoc.createExtension(KHRMaterialsUnlit);
          mat.setExtension('KHR_materials_unlit', unlitExt.createUnlit());
        }
      }
      const prim = outDoc.createPrimitive()
        .setMaterial(mat)
        .setAttribute('POSITION', outDoc.createAccessor().setType('VEC3').setArray(g.pos).setBuffer(outBuf))
        .setIndices(outDoc.createAccessor().setType('SCALAR').setArray(g.idx).setBuffer(outBuf));
      if (g.norm) prim.setAttribute('NORMAL', outDoc.createAccessor().setType('VEC3').setArray(g.norm).setBuffer(outBuf));
      if (g.uv) prim.setAttribute('TEXCOORD_0', outDoc.createAccessor().setType('VEC2').setArray(g.uv).setBuffer(outBuf));
      if (g.col) prim.setAttribute('COLOR_0', outDoc.createAccessor().setType(g.colorSize === 4 ? 'VEC4' : 'VEC3').setArray(g.col).setBuffer(outBuf));
      mesh.addPrimitive(prim);
    }
    outScene.addChild(outDoc.createNode('merged').setMesh(mesh));
    if (hasKtx2) outDoc.createExtension(KHRTextureBasisu).setRequired(true);

    if (weld && !useSpatialWeld) {
      const tW = performance.now();
      onProgress('weld', 'Welding vertices across tile seams...');
      fastWeldDocument(outDoc);
      weldMs = Math.round(performance.now() - tW);
    }

    let simplifyMs = 0;
    let polygonsAfter = polygonsAfterWeld;
    if (targetPolygons && polygonsAfter > targetPolygons) {
      const tS = performance.now();
      onProgress('simplify', `Simplifying to ${targetPolygons.toLocaleString()} polygons...`);
      const sr = await simplifyDocumentJoint(outDoc, targetPolygons, {
        MeshoptSimplifier,
        compactPrimitive,
        prune,
        onProgress: (m) => onProgress('simplify', m),
      });
      polygonsAfter = sr.after;
      simplifyMs = Math.round(performance.now() - tS);
    }

    if (useDraco) {
      const dp = DRACO_PRESETS[dracoPreset] || DRACO_PRESET_20BIT_EB;
      outDoc.createExtension(KHRDracoMeshCompression).setRequired(true).setEncoderOptions(dp);
    }

    const tWrite0 = performance.now();
    onProgress('write', 'Writing GLB...');
    const io = await createNodeIO({ needEncoder: useDraco, needDecoder: false, needMeshopt: false });
    const glb = await io.writeBinary(outDoc);
    writeChunksToFile(output, [glb]);
    const writeMs = Math.round(performance.now() - tWrite0);

    return {
      output,
      tileCount: selected.length,
      materialGroups: mergedGroups.length,
      textureCount: textureEntries.length,
      polygonsBefore,
      polygonsAfter,
      weldedVertices,
      snappedSeamVertices,
      outputSize: glb.byteLength,
      timings: { decodeMs, mergeMs, weldMs, simplifyMs, writeMs, totalMs: Math.round(performance.now() - t0) },
    };
  } finally {
    reader.close();
    await pool.dispose();
  }
}
