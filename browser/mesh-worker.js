// Dedicated Module Worker for off-main-thread GLB mesh optimization + dual 1.2M / 500K export.
// Keeps the UI buttery smooth even on 8M-20M triangle photogrammetry models.
// Textures are extracted immediately after dedup(), transferred to the main thread for parallel
// BelowKTX encoding, and swapped to a 1-byte placeholder inside this worker so peak memory stays minimal.
//
// Key optimizations:
// - fastJoinDocument() BEFORE fastWeldDocument() eliminates chunk-border duplicates & skips no-op joins.
// - fastWeldDocument() uses direct Uint32Array hashing (no byte-by-byte VertexStream copy).
// - applyDracoOptions() attaches KHRDracoMeshCompression directly without draco()'s redundant internal weld().
// - Zero snapshot1200 write/read round-trip: KHRDracoMeshCompression.prewrite() doesn't mutate the Document,
//   so 500K LOD simplifies directly from the live pre-Draco Document after writing 1.2M!

import { WebIO } from 'https://esm.sh/@gltf-transform/core@4.4.2';
import { ALL_EXTENSIONS, KHRDracoMeshCompression, KHRTextureBasisu } from 'https://esm.sh/@gltf-transform/extensions@4.4.2?deps=@gltf-transform/core@4.4.2';
import {
    dedup,
    weld,
    join,
    prune,
    compactPrimitive,
    getTextureColorSpace,
} from 'https://esm.sh/@gltf-transform/functions@4.4.2?deps=@gltf-transform/core@4.4.2,@gltf-transform/extensions@4.4.2';
import { MeshoptSimplifier } from 'https://esm.sh/meshoptimizer@1.3.0';
import {
    detectImageMimeType,
    normalizeTextureMimeTypes,
    countPolygonsFromDocument,
    fastJoinDocument,
    fastWeldDocument,
    simplifyDocumentJoint,
} from './mesh-simplify.js?v=belowktx-20261225';

const KTX2_SUPPORTED_MIME_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp']);
const DRACO_CDN = 'https://unpkg.com/draco3dgltf@1.5.7/';
// Tiny 1-byte placeholder while BelowKTX encodes real images off-worker so mesh transforms
// never hold 200+ MB of source PNG/JPEG payloads.
const SNAPSHOT_PLACEHOLDER = new Uint8Array([0]);
const TEX_INDEX_EXTRA = '__belowTexIndex';

let ioPromise = null;
let ktx2Resolver = null;

async function loadClassicGlobal(url, globalName) {
    if (typeof globalThis[globalName] === 'function') return globalThis[globalName];
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Failed to fetch ${url}: ${res.status}`);
    const src = await res.text();
    const factory = new Function(`
        var module = { exports: {} };
        var exports = module.exports;
        ${src}
        return module.exports.default || module.exports || (typeof ${globalName} === "function" ? ${globalName} : null);
    `)();
    if (typeof factory === 'function') return factory;
    throw new Error(`Unable to resolve ${globalName} from ${url}`);
}

async function getIO() {
    if (!ioPromise) {
        ioPromise = (async () => {
            const [DracoEncoder, DracoDecoder] = await Promise.all([
                loadClassicGlobal(DRACO_CDN + 'draco_encoder_gltf_nodejs.js', 'DracoEncoderModule'),
                loadClassicGlobal(DRACO_CDN + 'draco_decoder_gltf_nodejs.js', 'DracoDecoderModule'),
                MeshoptSimplifier.ready,
            ]);
            const locateFile = (file) => (file.endsWith('.wasm') ? DRACO_CDN + file : file);
            const [encoder, decoder] = await Promise.all([
                Promise.resolve(DracoEncoder({ locateFile })),
                Promise.resolve(DracoDecoder({ locateFile })),
            ]);
            return new WebIO()
                .registerExtensions([...ALL_EXTENSIONS, KHRDracoMeshCompression])
                .registerDependencies({
                    'draco3d.encoder': encoder,
                    'draco3d.decoder': decoder,
                });
        })().catch((err) => {
            ioPromise = null;
            throw err;
        });
    }
    return ioPromise;
}

const DRACO_OPTIONS = {
    method: 'sequential',
    encodeSpeed: 7,
    decodeSpeed: 7,
    quantizePosition: 20,
    quantizeNormal: 20,
    quantizeColor: 20,
    quantizeTexcoord: 20,
    quantizeGeneric: 20,
};

// Configure KHR_draco_mesh_compression directly without @gltf-transform/functions draco()'s
// redundant internal weld({ overwrite: true }) pass (meshes are already joined & welded).
function applyDracoOptions(doc, options) {
    doc.createExtension(KHRDracoMeshCompression)
        .setRequired(true)
        .setEncoderOptions({
            method: options.method === 'edgebreaker'
                ? KHRDracoMeshCompression.EncoderMethod.EDGEBREAKER
                : KHRDracoMeshCompression.EncoderMethod.SEQUENTIAL,
            encodeSpeed: options.encodeSpeed,
            decodeSpeed: options.decodeSpeed,
            quantizationBits: {
                POSITION: options.quantizePosition,
                NORMAL: options.quantizeNormal,
                COLOR: options.quantizeColor,
                TEX_COORD: options.quantizeTexcoord,
                GENERIC: options.quantizeGeneric,
            },
        });
}

function stripTexIndexExtra(tex) {
    const extras = tex.getExtras();
    if (extras && Object.prototype.hasOwnProperty.call(extras, TEX_INDEX_EXTRA)) {
        const next = { ...extras };
        delete next[TEX_INDEX_EXTRA];
        tex.setExtras(next);
    }
}

function ensureBasisuExtension(doc) {
    const root = doc.getRoot();
    const hasRealKtx2 = root.listTextures().some((t) => detectImageMimeType(t.getImage()) === 'image/ktx2');
    if (hasRealKtx2) {
        doc.createExtension(KHRTextureBasisu).setRequired(true);
    } else {
        const ext = root.listExtensionsUsed().find((e) => e.extensionName === KHRTextureBasisu.EXTENSION_NAME);
        if (ext && typeof doc.disposeExtension === 'function') {
            doc.disposeExtension(KHRTextureBasisu.EXTENSION_NAME);
        }
    }
}

function applyTexturesAndBasisuExt(doc, texEntries, ktx2Map) {
    const root = doc.getRoot();
    const passthroughByIndex = new Map();
    for (const entry of texEntries) {
        if (entry.passthroughBuffer) passthroughByIndex.set(entry.texIndex, entry);
    }
    for (const tex of root.listTextures()) {
        const extras = tex.getExtras();
        const idx = extras && typeof extras[TEX_INDEX_EXTRA] === 'number' ? extras[TEX_INDEX_EXTRA] : null;
        if (idx !== null && Object.prototype.hasOwnProperty.call(ktx2Map, idx)) {
            const raw = ktx2Map[idx];
            const data = raw instanceof Uint8Array ? raw : new Uint8Array(raw);
            tex.setImage(data);
            const actual = detectImageMimeType(data);
            tex.setMimeType(actual || 'image/ktx2');
        } else if (idx !== null && passthroughByIndex.has(idx)) {
            const entry = passthroughByIndex.get(idx);
            tex.setImage(new Uint8Array(entry.passthroughBuffer));
            tex.setMimeType(entry.mimeType);
        }
        stripTexIndexExtra(tex);
    }
    ensureBasisuExtension(doc);
}

self.onmessage = async (event) => {
    const msg = event.data || {};
    if (msg.type === 'ktx2-ready') {
        if (ktx2Resolver) {
            const fn = ktx2Resolver;
            ktx2Resolver = null;
            fn(msg);
        }
        return;
    }
    if (msg.type !== 'optimize') return;

    let { glbBuffer } = msg;
    const { id, targetPolygons = 1200000, buildLod500k = false } = msg;
    const progress = (stage, fraction) => self.postMessage({ type: 'progress', id, stage, fraction });
    const t0 = performance.now();

    try {
        progress('Initialising mesh optimiser...', 0.02);
        const io = await getIO();

        progress('Reading model...', 0.06);
        const tRead0 = performance.now();
        const doc = await io.readBinary(new Uint8Array(glbBuffer));
        // Release reference to the giant input GLB ArrayBuffer so GC can reclaim it once detached.
        glbBuffer = null;
        msg.glbBuffer = null;
        const readMs = Math.round(performance.now() - tRead0);
        const root = doc.getRoot();

        // Fix mislabeled MIME types (e.g. PNG/JPEG marked as image/ktx2) BEFORE dedup() calls getSize()!
        const fixedMimeCount = normalizeTextureMimeTypes(root.listTextures());
        const polysInitial = countPolygonsFromDocument(doc);

        // Step 1: dedup() first so duplicate textures are never encoded twice.
        const tDedup0 = performance.now();
        progress('Removing duplicates...', 0.10);
        await doc.transform(dedup());
        const dedupMs = Math.round(performance.now() - tDedup0);

        // Extract textures immediately, transfer copies to main thread for parallel BelowKTX encoding,
        // and swap image payloads to a 1-byte placeholder inside this worker so mesh transforms
        // don't hold 200+ MB of source textures.
        const textures = root.listTextures();
        const extracted = [];
        const transferables = [];
        const passthroughBackup = [];
        textures.forEach((tex, texIndex) => {
            const img = tex.getImage();
            const mimeType = detectImageMimeType(img) || tex.getMimeType() || '';
            const label = tex.getName() || tex.getURI() || `texture_${texIndex + 1}`;
            const isSRGB = getTextureColorSpace(tex) === 'srgb';
            tex.setExtras({ ...(tex.getExtras() || {}), [TEX_INDEX_EXTRA]: texIndex });
            if (img && KTX2_SUPPORTED_MIME_TYPES.has(mimeType)) {
                const copy = img.slice().buffer;
                transferables.push(copy);
                extracted.push({ texIndex, label, mimeType, isSRGB, buffer: copy });
                tex.setImage(SNAPSHOT_PLACEHOLDER);
            } else if (img) {
                const copy = img.slice().buffer;
                passthroughBackup.push({ texIndex, mimeType, passthroughBuffer: copy });
                tex.setImage(SNAPSHOT_PLACEHOLDER);
            }
        });

        const ktx2DonePromise = new Promise((resolve, reject) => {
            ktx2Resolver = (payload) => {
                if (payload.error) reject(new Error(payload.error));
                else resolve(payload.ktx2Map || {});
            };
        });

        self.postMessage(
            {
                type: 'textures-ready',
                id,
                textures: extracted,
                polysInitial,
                fixedMimeCount,
            },
            transferables
        );

        // Step 2: Concurrent mesh optimisation (completely off main thread!)
        // Order: join() BEFORE weld() merges chunked primitives sharing a material so weld()
        // eliminates duplicate chunk-border vertices instead of leaving seams locked by LockBorder.
        const tMesh0 = performance.now();
        progress('Joining meshes...', 0.20);
        const tJoin0 = performance.now();
        await fastJoinDocument(doc, { join });
        const joinMs = Math.round(performance.now() - tJoin0);

        progress('Welding vertices...', 0.30);
        const tWeld0 = performance.now();
        await fastWeldDocument(doc, { weld, compactPrimitive });
        const weldMs = Math.round(performance.now() - tWeld0);

        let polys1200 = countPolygonsFromDocument(doc);
        let simplify1200 = { before: polys1200, after: polys1200, crossPage: 0 };
        let simplifyMs = 0;
        if (polys1200 > targetPolygons) {
            const tSimp0 = performance.now();
            simplify1200 = await simplifyDocumentJoint(doc, targetPolygons, {
                MeshoptSimplifier,
                compactPrimitive,
                prune,
                onProgress: (text) => progress(text, 0.42),
            });
            simplifyMs = Math.round(performance.now() - tSimp0);
            polys1200 = simplify1200.after;
        }

        const need500k = !!buildLod500k && polys1200 > 500000;

        progress('Applying 20-bit Draco compression...', 0.56);
        applyDracoOptions(doc, DRACO_OPTIONS);
        const meshMs = Math.round(performance.now() - tMesh0);

        // Wait for BelowKTX textures (usually already finished!)
        progress('Waiting for KTX2 textures...', 0.72);
        const tWait0 = performance.now();
        let ktx2Map = await ktx2DonePromise;
        const waitKtx2Ms = Math.round(performance.now() - tWait0);

        // Attach KTX2 textures directly onto doc (reused directly for 500K LOD without snapshot1200!)
        const tWrite0 = performance.now();
        progress('Writing GLB...', 0.80);
        applyTexturesAndBasisuExt(doc, passthroughBackup, ktx2Map);
        passthroughBackup.length = 0;
        ktx2Map = null;
        const glb1200 = await io.writeBinary(doc);
        const out1200Buf = glb1200.byteOffset === 0 && glb1200.byteLength === glb1200.buffer.byteLength
            ? glb1200.buffer
            : glb1200.slice().buffer;
        const writeMs = Math.round(performance.now() - tWrite0);

        // Optional 500K LOD simplifies directly from the live pre-Draco Document (KHRDracoMeshCompression.prewrite()
        // never mutates doc!) reusing the exact same attached KTX2 texture buffers — zero snapshot write/read!
        let out500kBuf = null;
        let lod500kInfo = null;
        if (need500k) {
            const t500 = performance.now();
            progress('Building 500K LOD (reusing KTX2 textures)...', 0.88);
            const t500Simp0 = performance.now();
            const simp500 = await simplifyDocumentJoint(doc, 500000, {
                MeshoptSimplifier,
                compactPrimitive,
                prune,
                onProgress: (text) => progress(text, 0.91),
            });
            const lod500kSimplifyMs = Math.round(performance.now() - t500Simp0);
            progress('Compressing 500K LOD with Draco...', 0.94);
            applyDracoOptions(doc, DRACO_OPTIONS);
            ensureBasisuExtension(doc);
            const t500Write0 = performance.now();
            const glb500 = await io.writeBinary(doc);
            const lod500kWriteMs = Math.round(performance.now() - t500Write0);
            out500kBuf = glb500.byteOffset === 0 && glb500.byteLength === glb500.buffer.byteLength
                ? glb500.buffer
                : glb500.slice().buffer;
            lod500kInfo = {
                before: simp500.before,
                after: simp500.after,
                crossPage: simp500.crossPage,
                bytes: out500kBuf.byteLength,
                simplifyMs: lod500kSimplifyMs,
                writeMs: lod500kWriteMs,
                ms: Math.round(performance.now() - t500),
            };
        }

        const outTransfers = [out1200Buf];
        if (out500kBuf) outTransfers.push(out500kBuf);
        self.postMessage(
            {
                type: 'done',
                id,
                glbBuffer: out1200Buf,
                glb500kBuffer: out500kBuf,
                lod500kInfo,
                stats: {
                    polysInitial,
                    polysAfter: polys1200,
                    simplifyCrossPage: simplify1200.crossPage,
                    fixedMimeCount,
                    readMs,
                    dedupMs,
                    weldMs,
                    joinMs,
                    simplifyMs,
                    snapshotMs: 0,
                    meshMs,
                    waitKtx2Ms,
                    writeMs,
                    workerTotalMs: Math.round(performance.now() - t0),
                },
            },
            outTransfers
        );
    } catch (err) {
        ktx2Resolver = null;
        self.postMessage({
            type: 'error',
            id,
            error: err instanceof Error ? err.message : String(err),
            stack: err instanceof Error ? err.stack : '',
        });
    }
};
