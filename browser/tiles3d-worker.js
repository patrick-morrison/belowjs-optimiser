// Dedicated Module Worker for parallel 3D Tiles 1.1 (.3tz) tile simplification + Draco encoding.
// Shares exact core logic with browser/tiles3d-3tz.js and matches browser/mesh-worker.js esm.sh
// dependency versions so the browser reuses cached modules and Draco WASM. Zero bare imports.

import { Document, WebIO } from 'https://esm.sh/@gltf-transform/core@4.4.2';
import {
    ALL_EXTENSIONS,
    KHRDracoMeshCompression,
    KHRTextureBasisu,
} from 'https://esm.sh/@gltf-transform/extensions@4.4.2?deps=@gltf-transform/core@4.4.2';
import { MeshoptSimplifier } from 'https://esm.sh/meshoptimizer@1.3.0';
import {
    processTileJob,
    collectSliceTransferables,
} from './tiles3d-3tz.js?v=belowktx-20261225';

const DRACO_CDN = 'https://unpkg.com/draco3dgltf@1.5.7/';

let depsPromise = null;
const sceneCache = new Map();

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

async function getDeps() {
    if (!depsPromise) {
        depsPromise = (async () => {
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
            const io = new WebIO()
                .registerExtensions([...ALL_EXTENSIONS, KHRDracoMeshCompression, KHRTextureBasisu])
                .registerDependencies({
                    'draco3d.encoder': encoder,
                    'draco3d.decoder': decoder,
                });
            return {
                Document,
                io,
                dracoEncoder: encoder,
                MeshoptSimplifier,
                KHRDracoMeshCompression,
                KHRTextureBasisu,
            };
        })().catch((err) => {
            depsPromise = null;
            throw err;
        });
    }
    return depsPromise;
}

self.onmessage = async (event) => {
    const msg = event.data || {};
    if (msg.type === 'init-scene') {
        sceneCache.set(msg.sceneId, {
            textures: msg.textures || [],
            materials: msg.materials || [],
        });
        return;
    }
    if (msg.type === 'release-scene') {
        sceneCache.delete(msg.sceneId);
        return;
    }
    if (msg.type !== 'encode-tile') return;

    const { id, sceneId } = msg;
    try {
        const sceneMeta = sceneCache.get(sceneId);
        if (!sceneMeta) {
            throw new Error(`Tile worker missing scene metadata for sceneId=${sceneId}`);
        }
        const deps = await getDeps();
        const result = await processTileJob(msg, sceneMeta, deps);
        const transfers = [result.glbBuffer];
        if (result.slices) {
            for (const buf of collectSliceTransferables(result.slices)) {
                transfers.push(buf);
            }
        }
        self.postMessage(
            {
                type: 'tile-done',
                id,
                ...result,
            },
            transfers
        );
    } catch (err) {
        self.postMessage({
            type: 'error',
            id,
            error: err instanceof Error ? err.message : String(err),
            stack: err instanceof Error ? err.stack : '',
        });
    }
};
