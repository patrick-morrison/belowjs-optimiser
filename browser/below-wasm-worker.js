// Dedicated Module Worker for the 100% pure-Rust `browser/below.wasm` engine (zero CDN imports!).
// Serves both roles using the exact same compiled 664 KB WASM module:
// 1. Coordinator: `optimize` (single-GLB + dual-LOD 1.2M/500K DracoSeq20) and `build-3tz`
//    (parallel DAG 3D Tiles 1.1 .3tz plan/extract/pack).
// 2. Stateless Tile Worker: `tile-init-meta`, `tile-encode`, `tile-clear-meta` (runs leaves &
//    merged internal HLOD parents concurrently with WebGPU BelowKTX texture encoding).

const DEFAULT_WASM_URL = new URL('./below.wasm?v=below-wasm-20261226', import.meta.url).href;
const TEXT_DECODER = new TextDecoder();

const MIME_CODE_TO_STR = [
    '',
    'image/png',
    'image/jpeg',
    'image/webp',
    'image/ktx2',
];

let wasmModulePromise = null;
let wasmExportsPromise = null;
let activeJob = null;

async function getWasmExports(wasmUrl = DEFAULT_WASM_URL) {
    if (!wasmExportsPromise) {
        wasmExportsPromise = (async () => {
            if (!wasmModulePromise) {
                wasmModulePromise = fetch(wasmUrl).then(async (res) => {
                    if (!res.ok) throw new Error(`Failed to fetch below.wasm: ${res.status}`);
                    if (typeof WebAssembly.compileStreaming === 'function') {
                        try {
                            return await WebAssembly.compileStreaming(res.clone());
                        } catch { /* fall through to arrayBuffer compile */ }
                    }
                    return WebAssembly.compile(await res.arrayBuffer());
                }).catch((err) => {
                    wasmModulePromise = null;
                    throw err;
                });
            }
            const mod = await wasmModulePromise;
            const instance = await WebAssembly.instantiate(mod, {});
            return instance.exports;
        })().catch((err) => {
            wasmExportsPromise = null;
            throw err;
        });
    }
    return wasmExportsPromise;
}

function readError(w) {
    const ptr = w.bw_err_ptr();
    const len = w.bw_err_len();
    if (!ptr || !len) return 'below.wasm operation failed.';
    return TEXT_DECODER.decode(new Uint8Array(w.memory.buffer, ptr, len));
}

function copyOwnedToWasm(w, bytes) {
    const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const len = u8.byteLength;
    if (len === 0) return { ptr: 0, len: 0 };
    const ptr = w.bw_alloc(len);
    if (!ptr) throw new Error(`below.wasm failed to allocate ${len} bytes`);
    new Uint8Array(w.memory.buffer, ptr, len).set(u8);
    return { ptr, len };
}

function takeOutBuffer(w) {
    const ptr = w.bw_out_ptr();
    const len = w.bw_out_len();
    const copy = len > 0 ? new Uint8Array(w.memory.buffer, ptr, len).slice().buffer : new ArrayBuffer(0);
    w.bw_clear_out();
    return copy;
}

function extractTexturesForMain(w) {
    const count = w.bw_scene_tex_count();
    const extracted = [];
    const transferables = [];
    let ktx2PassedThrough = 0;

    if (count === 0) {
        return { extracted, transferables, ktx2PassedThrough };
    }

    const infoPtr = w.bw_alloc(24);
    try {
        for (let i = 0; i < count; i++) {
            const rc = w.bw_scene_tex_info(i, infoPtr);
            if (rc !== 0) continue;
            const dv = new DataView(w.memory.buffer, infoPtr, 24);
            const srcPtr = dv.getUint32(0, true);
            const srcLen = dv.getUint32(4, true);
            const mimeCode = dv.getUint32(8, true);
            const isSRGB = dv.getUint32(12, true) !== 0;
            const labelPtr = dv.getUint32(16, true);
            const labelLen = dv.getUint32(20, true);
            const mimeType = MIME_CODE_TO_STR[mimeCode] || '';
            const label = (labelPtr && labelLen)
                ? TEXT_DECODER.decode(new Uint8Array(w.memory.buffer, labelPtr, labelLen))
                : `texture_${i + 1}`;

            if (mimeCode === 4) {
                // Already real KTX 2.0: keep inside WASM with zero copy and zero re-encoding!
                ktx2PassedThrough++;
                continue;
            }
            if (mimeCode >= 1 && mimeCode <= 3 && srcPtr && srcLen > 0) {
                const copy = new Uint8Array(w.memory.buffer, srcPtr, srcLen).slice().buffer;
                // Release source PNG/JPEG/WebP copy inside WASM immediately!
                w.bw_scene_tex_clear_src(i);
                transferables.push(copy);
                extracted.push({ texIndex: i, label, mimeType, isSRGB, buffer: copy });
            }
        }
    } finally {
        w.bw_dealloc(infoPtr, 24);
    }

    return { extracted, transferables, ktx2PassedThrough };
}

function attachKtx2Map(w, ktx2Map) {
    if (!ktx2Map) return;
    for (const [key, buf] of Object.entries(ktx2Map)) {
        const texIndex = Number(key);
        if (!Number.isInteger(texIndex) || !buf) continue;
        const { ptr, len } = copyOwnedToWasm(w, buf);
        const rc = w.bw_scene_tex_set(texIndex, ptr, len, 4);
        if (rc !== 0) {
            throw new Error(readError(w));
        }
    }
}

async function handleOptimize(msg) {
    const { id, glbBuffer, targetPolygons = 1200000, buildLod500k = false } = msg;
    const progress = (stage, fraction) => self.postMessage({ type: 'progress', id, stage, fraction });
    const t0 = performance.now();
    let w = null;

    try {
        progress('Initialising pure-Rust WASM engine...', 0.02);
        w = await getWasmExports();

        progress('Reading, joining & welding mesh...', 0.08);
        const tLoad0 = performance.now();
        const { ptr: glbPtr, len: glbLen } = copyOwnedToWasm(w, glbBuffer);
        // Let JS drop its reference to the transferred input buffer while WASM parses.
        const loadRc = w.bw_scene_load(glbPtr, glbLen);
        if (loadRc !== 0) throw new Error(readError(w));
        const readMs = Math.round(performance.now() - tLoad0);

        const polysInitial = w.bw_last_stat(0);
        const polysJoined = w.bw_last_stat(1);
        const fixedMimeCount = w.bw_last_stat(2);
        const weldedVerts = w.bw_last_stat(4);

        const { extracted, transferables, ktx2PassedThrough } = extractTexturesForMain(w);

        const ktx2DonePromise = new Promise((resolve, reject) => {
            activeJob = {
                id,
                kind: 'optimize',
                resolveKtx2: (payload) => {
                    if (payload.error) reject(new Error(payload.error));
                    else resolve(payload.ktx2Map || {});
                },
            };
        });

        self.postMessage(
            {
                type: 'textures-ready',
                id,
                textures: extracted,
                ktx2PassedThrough,
                polysInitial,
                fixedMimeCount,
            },
            transferables
        );

        // Concurrent mesh simplification in pure-Rust WASM while BelowKTX encodes on WebGPU!
        const tMesh0 = performance.now();
        let simplifyMs = 0;
        let simplifyCrossPage = 0;
        let polys1200 = polysJoined;
        if (polysJoined > targetPolygons) {
            progress(`Simplifying to ${Math.round(targetPolygons / 1000)}K tris...`, 0.34);
            const tSimp0 = performance.now();
            const sRc = w.bw_scene_simplify(targetPolygons);
            if (sRc !== 0) throw new Error(readError(w));
            simplifyMs = Math.round(performance.now() - tSimp0);
            polys1200 = w.bw_last_stat(1);
            simplifyCrossPage = w.bw_last_stat(8);
        }
        const meshMs = Math.round(performance.now() - tMesh0);

        progress('Waiting for KTX2 textures...', 0.68);
        const tWait0 = performance.now();
        const ktx2Map = await ktx2DonePromise;
        const waitKtx2Ms = Math.round(performance.now() - tWait0);

        progress('Attaching KTX2 & Draco compressing...', 0.78);
        const tWrite0 = performance.now();
        attachKtx2Map(w, ktx2Map);
        if (w.bw_scene_export_glb(0) !== 0) throw new Error(readError(w)); // 0 = DracoSeq20
        const out1200Buf = takeOutBuffer(w);
        const writeMs = Math.round(performance.now() - tWrite0);

        let out500kBuf = null;
        let lod500kInfo = null;
        if (buildLod500k && polys1200 > 500000) {
            const t500 = performance.now();
            progress('Building 500K LOD (reusing KTX2 textures)...', 0.88);
            const t500Simp0 = performance.now();
            if (w.bw_scene_simplify(500000) !== 0) throw new Error(readError(w));
            const lod500kSimplifyMs = Math.round(performance.now() - t500Simp0);
            const polys500 = w.bw_last_stat(1);
            const crossPage500 = w.bw_last_stat(8);

            progress('Compressing 500K LOD with Draco...', 0.94);
            const t500Write0 = performance.now();
            if (w.bw_scene_export_glb(0) !== 0) throw new Error(readError(w)); // 0 = DracoSeq20
            out500kBuf = takeOutBuffer(w);
            const lod500kWriteMs = Math.round(performance.now() - t500Write0);

            lod500kInfo = {
                before: polys1200,
                after: polys500,
                crossPage: crossPage500,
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
                    engine: 'below-wasm',
                    polysInitial,
                    polysAfter: polys1200,
                    weldedVerts,
                    simplifyCrossPage,
                    fixedMimeCount,
                    readMs,
                    dedupMs: 0,
                    weldMs: 0,
                    joinMs: 0,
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
        self.postMessage({
            type: 'error',
            id,
            error: err instanceof Error ? err.message : String(err),
            stack: err instanceof Error ? err.stack : '',
        });
    } finally {
        activeJob = null;
        if (w) {
            try { w.bw_scene_free(); } catch { /* ignore */ }
        }
    }
}

async function handleBuild3tz(msg) {
    const {
        id,
        glbBuffer,
        codec = 1,
        maxLeafTris = 200000,
        branchFactor = 4,
        textureMode = 0,
    } = msg;
    const progress = (stage, fraction) => self.postMessage({ type: 'progress', id, stage, fraction });
    const t0 = performance.now();
    let w = null;

    try {
        progress('Initialising pure-Rust WASM engine...', 0.02);
        w = await getWasmExports();

        progress('Reading model & partitioning geometry...', 0.05);
        const tLoad0 = performance.now();
        const { ptr: glbPtr, len: glbLen } = copyOwnedToWasm(w, glbBuffer);
        if (w.bw_scene_load(glbPtr, glbLen) !== 0) throw new Error(readError(w));
        const readMs = Math.round(performance.now() - tLoad0);

        const polysInitial = w.bw_last_stat(0);
        const fixedMimeCount = w.bw_last_stat(2);
        const { extracted, transferables, ktx2PassedThrough } = extractTexturesForMain(w);

        let ktx2Resolved = extracted.length === 0;
        let ktx2Error = null;
        let pendingKtx2Map = null;
        let ktx2Attached = extracted.length === 0;
        let plan = null;
        let nextLeafIdx = 0;
        let geomDropped = false;

        const job = {
            id,
            kind: 'build-3tz',
            w,
            codec,
            textureMode,
            resolveKtx2(payload) {
                if (payload.error) {
                    ktx2Error = new Error(payload.error);
                } else {
                    pendingKtx2Map = payload.ktx2Map || {};
                }
                ktx2Resolved = true;
                job.maybeWaiter?.();
            },
            onPullLeaves(count) {
                if (!plan || geomDropped) return;
                const n = Math.max(1, count || 1);
                for (let k = 0; k < n && nextLeafIdx < plan.leafIds.length; k++) {
                    const nodeId = plan.leafIds[nextLeafIdx++];
                    if (w.bw_tile_extract_leaf(nodeId) !== 0) {
                        throw new Error(readError(w));
                    }
                    const sliceBuffer = takeOutBuffer(w);
                    self.postMessage(
                        { type: '3tz-leaf', id, nodeId, sliceBuffer },
                        [sliceBuffer]
                    );
                }
                if (nextLeafIdx >= plan.leafIds.length && !geomDropped) {
                    geomDropped = true;
                    w.bw_tile_drop_geom();
                }
            },
            onSubmitTile(sub) {
                const { ptr: glbPtr2, len: glbLen2 } = copyOwnedToWasm(w, sub.glbBuffer);
                const texIds = sub.usedTexIds || [];
                let texPtr = 0;
                const texBytes = texIds.length * 4;
                if (texBytes > 0) {
                    texPtr = w.bw_alloc(texBytes);
                    new Uint32Array(w.memory.buffer, texPtr, texIds.length).set(texIds);
                }
                try {
                    const b = sub.bounds;
                    const rc = w.bw_tile_submit_result(
                        sub.nodeId,
                        glbPtr2,
                        glbLen2,
                        sub.triCount,
                        b[0], b[1], b[2], b[3], b[4], b[5],
                        sub.worldError,
                        texPtr,
                        texIds.length
                    );
                    if (rc !== 0) throw new Error(readError(w));
                } finally {
                    if (texPtr) w.bw_dealloc(texPtr, texBytes);
                }
            },
            onPack() {
                job.packRequested = true;
                job.maybeWaiter?.();
            },
            onAbort(err) {
                job.aborted = true;
                job.abortError = err;
                job.maybeWaiter?.();
            },
            packRequested: false,
            aborted: false,
            abortError: null,
            maybeWaiter: null,
        };
        activeJob = job;

        self.postMessage(
            {
                type: 'textures-ready',
                id,
                textures: extracted,
                ktx2PassedThrough,
                polysInitial,
                fixedMimeCount,
            },
            transferables
        );

        // In Embedded mode, KTX2 bytes must be attached before serializing META_BLOB.
        // In External mode (default), expect_ktx2=1 lets all tile workers run IN PARALLEL with BelowKTX!
        if (textureMode === 1 && !ktx2Resolved) {
            await new Promise((resolve) => {
                job.maybeWaiter = () => {
                    if (ktx2Resolved || job.aborted) {
                        job.maybeWaiter = null;
                        resolve();
                    }
                };
            });
            if (job.aborted) throw job.abortError || new Error('3D Tiles export aborted.');
            if (ktx2Error) throw ktx2Error;
            attachKtx2Map(w, pendingKtx2Map);
            pendingKtx2Map = null;
            ktx2Attached = true;
        }

        const tPlan0 = performance.now();
        const expectKtx2 = textureMode === 0 ? 1 : 0;
        if (w.bw_tile_plan_3tz(maxLeafTris, branchFactor, textureMode, expectKtx2) !== 0) {
            throw new Error(readError(w));
        }
        const planBuf = takeOutBuffer(w);
        plan = JSON.parse(TEXT_DECODER.decode(planBuf));
        const planMs = Math.round(performance.now() - tPlan0);

        if (w.bw_tile_meta_blob() !== 0) throw new Error(readError(w));
        const metaBuffer = takeOutBuffer(w);

        self.postMessage(
            {
                type: '3tz-plan',
                id,
                plan,
                metaBuffer,
                codec,
                textureMode,
                maxLeafTris,
            },
            [metaBuffer]
        );

        // Wait until main thread reports all tiles submitted (or abort) AND KTX2 is ready.
        await new Promise((resolve) => {
            const check = () => {
                if (job.aborted || (job.packRequested && ktx2Resolved)) {
                    job.maybeWaiter = null;
                    resolve();
                }
            };
            job.maybeWaiter = check;
            check();
        });

        if (job.aborted) throw job.abortError || new Error('3D Tiles export aborted.');
        if (ktx2Error) throw ktx2Error;
        if (!ktx2Attached && pendingKtx2Map) {
            attachKtx2Map(w, pendingKtx2Map);
            pendingKtx2Map = null;
            ktx2Attached = true;
        }

        progress('Packing 3D Tiles (.3tz) archive...', 0.94);
        const tPack0 = performance.now();
        if (w.bw_tile_pack_3tz(codec, textureMode) !== 0) {
            throw new Error(readError(w));
        }
        const archiveBuffer = takeOutBuffer(w);
        const packMs = Math.round(performance.now() - tPack0);

        const stats = {
            engine: 'below-wasm',
            tileCount: w.bw_last_stat(5),
            maxDepth: w.bw_last_stat(6),
            leafCount: w.bw_last_stat(7),
            sourceTriangles: plan.sourceTriangles ?? polysInitial,
            fixedMimeCount,
            readMs,
            planMs,
            packMs,
            workerTotalMs: Math.round(performance.now() - t0),
        };

        self.postMessage(
            {
                type: '3tz-done',
                id,
                archiveBuffer,
                stats,
            },
            [archiveBuffer]
        );
    } catch (err) {
        self.postMessage({
            type: 'error',
            id,
            error: err instanceof Error ? err.message : String(err),
            stack: err instanceof Error ? err.stack : '',
        });
    } finally {
        activeJob = null;
        if (w) {
            try { w.bw_scene_free(); } catch { /* ignore */ }
        }
    }
}

async function handleTileInitMeta(msg) {
    const { id, metaBuffer } = msg;
    try {
        const w = await getWasmExports();
        const { ptr, len } = copyOwnedToWasm(w, metaBuffer);
        if (w.bw_worker_set_meta(ptr, len) !== 0) {
            throw new Error(readError(w));
        }
        self.postMessage({ type: 'tile-meta-ready', id });
    } catch (err) {
        self.postMessage({
            type: 'error',
            id,
            error: err instanceof Error ? err.message : String(err),
        });
    }
}

async function handleTileEncode(msg) {
    const { id, sliceBuffers, targetTris = 0, codec = 1, textureMode = 0, needParentSlice = 0 } = msg;
    try {
        const w = await getWasmExports();
        let totalLen = 0;
        for (const buf of sliceBuffers) totalLen += buf.byteLength;
        const ptr = w.bw_alloc(totalLen);
        if (totalLen > 0 && !ptr) throw new Error(`below.wasm tile alloc failed (${totalLen} bytes)`);
        let offset = 0;
        const memView = new Uint8Array(w.memory.buffer);
        for (const buf of sliceBuffers) {
            memView.set(new Uint8Array(buf), ptr + offset);
            offset += buf.byteLength;
        }
        if (w.bw_tile_encode_job(ptr, totalLen, targetTris, codec, textureMode, needParentSlice ? 1 : 0) !== 0) {
            throw new Error(readError(w));
        }

        const outPtr = w.bw_out_ptr();
        const outLen = w.bw_out_len();
        const dv = new DataView(w.memory.buffer, outPtr, Math.min(outLen, 48));
        const glbLen = dv.getUint32(0, true);
        const parentSliceLen = dv.getUint32(4, true);
        const triCount = dv.getUint32(8, true);
        const usedTexCount = dv.getUint32(12, true);
        const bounds = [
            dv.getFloat32(16, true),
            dv.getFloat32(20, true),
            dv.getFloat32(24, true),
            dv.getFloat32(28, true),
            dv.getFloat32(32, true),
            dv.getFloat32(36, true),
        ];
        const worldError = dv.getFloat64(40, true);

        const texIds = new Array(usedTexCount);
        const fullDv = new DataView(w.memory.buffer, outPtr, 48 + usedTexCount * 4);
        for (let i = 0; i < usedTexCount; i++) {
            texIds[i] = fullDv.getUint32(48 + i * 4, true);
        }

        const glbOff = outPtr + 48 + usedTexCount * 4;
        const glbBuffer = new Uint8Array(w.memory.buffer, glbOff, glbLen).slice().buffer;
        let parentSliceBuffer = null;
        const transfers = [glbBuffer];
        if (parentSliceLen > 0) {
            parentSliceBuffer = new Uint8Array(w.memory.buffer, glbOff + glbLen, parentSliceLen).slice().buffer;
            transfers.push(parentSliceBuffer);
        }
        w.bw_clear_out();

        self.postMessage(
            {
                type: 'tile-done',
                id,
                nodeId: msg.nodeId,
                glbBuffer,
                parentSliceBuffer,
                triCount,
                bounds,
                worldError,
                usedTexIds: texIds,
            },
            transfers
        );
    } catch (err) {
        self.postMessage({
            type: 'error',
            id,
            error: err instanceof Error ? err.message : String(err),
        });
    }
}

async function handleTileClearMeta() {
    try {
        const w = await getWasmExports();
        w.bw_worker_clear_meta();
    } catch { /* ignore */ }
}

self.onmessage = (event) => {
    const msg = event.data || {};
    if (msg.type === 'ktx2-ready') {
        if (activeJob && (!msg.id || msg.id === activeJob.id)) {
            activeJob.resolveKtx2?.(msg);
        }
        return;
    }
    if (msg.type === '3tz-pull-leaves') {
        if (activeJob && activeJob.kind === 'build-3tz' && msg.id === activeJob.id) {
            try {
                activeJob.onPullLeaves(msg.count);
            } catch (err) {
                activeJob.onAbort(err instanceof Error ? err : new Error(String(err)));
            }
        }
        return;
    }
    if (msg.type === '3tz-submit') {
        if (activeJob && activeJob.kind === 'build-3tz' && msg.id === activeJob.id) {
            try {
                activeJob.onSubmitTile(msg);
            } catch (err) {
                activeJob.onAbort(err instanceof Error ? err : new Error(String(err)));
            }
        }
        return;
    }
    if (msg.type === '3tz-pack') {
        if (activeJob && activeJob.kind === 'build-3tz' && msg.id === activeJob.id) {
            activeJob.onPack();
        }
        return;
    }
    if (msg.type === '3tz-abort') {
        if (activeJob && activeJob.kind === 'build-3tz' && msg.id === activeJob.id) {
            activeJob.onAbort(new Error(msg.error || '3D Tiles export aborted.'));
        }
        return;
    }
    if (msg.type === 'optimize') {
        void handleOptimize(msg);
        return;
    }
    if (msg.type === 'build-3tz') {
        void handleBuild3tz(msg);
        return;
    }
    if (msg.type === 'tile-init-meta') {
        void handleTileInitMeta(msg);
        return;
    }
    if (msg.type === 'tile-encode') {
        void handleTileEncode(msg);
        return;
    }
    if (msg.type === 'tile-clear-meta') {
        void handleTileClearMeta();
        return;
    }
    if (msg.type === 'free') {
        void getWasmExports().then((w) => {
            try { w.bw_scene_free(); } catch { /* ignore */ }
            try { w.bw_worker_clear_meta(); } catch { /* ignore */ }
        }).catch(() => {});
    }
};
