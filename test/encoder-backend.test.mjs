import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { selectEncoderBackend, encoderURLs } from '../browser/encoder-backend.js';
import { detectImageMimeType, normalizeTextureMimeTypes } from '../browser/mesh-simplify.js';

const capable = { isolated: true, sharedMemory: true, cores: 12, deviceMemory: 16, userAgent: 'Chrome/140' };
test('threading is gated by isolation, memory, cores and WebKit safety', () => {
    assert.deepEqual(selectEncoderBackend(capable), { kind: 'threads', threads: 4 });
    for (const changes of [
        { isolated: false }, { sharedMemory: false }, { cores: 2 }, { deviceMemory: 4 },
        { userAgent: 'AppleWebKit Version/26.2 Safari' },
        { userAgent: 'AppleWebKit CriOS/140 Mobile Safari' }
    ]) assert.deepEqual(selectEncoderBackend({ ...capable, ...changes }), { kind: 'single', threads: 0 });
    assert.equal(selectEncoderBackend({ ...capable, cores: 4 }).threads, 2);
    assert.equal(selectEncoderBackend({ ...capable, userAgent: 'AppleWebKit Version/26.3 Safari' }).threads, 4);
});
test('separate artifacts are selected, never WASM64 by assumption', () => {
    assert.match(encoderURLs({ kind: 'single', threads: 0 }).jsUrl, /\/basis_encoder\.js\?/);
    assert.match(encoderURLs({ kind: 'threads', threads: 4 }).jsUrl, /\/basis_encoder_threads\.js\?/);
});
test('shipped encoder artifacts match the pinned build manifest', () => {
    const manifest = JSON.parse(readFileSync(new URL('../browser/basis-build.json', import.meta.url)));
    for (const [file, sha] of Object.entries(manifest.sha256)) {
        const bytes = readFileSync(new URL(`../browser/${file}`, import.meta.url));
        assert.equal(createHash('sha256').update(bytes).digest('hex'), sha, file);
        if (file.endsWith('.wasm')) assert.equal(WebAssembly.validate(bytes), true, file);
    }
});
test('the full-resolution texture control is checked by default', () => {
    const html = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
    assert.match(html, /<input type="checkbox" id="preserveFullResTextures" checked>/);
    assert.match(html, /\['full', 'full-res', 'fullres', 'source', 'preserve', 'default'\]/);
});
test('shipped BelowKTX WASM artifact matches manifest and validates', () => {
    const manifest = JSON.parse(readFileSync(new URL('../browser/belowktx-build.json', import.meta.url)));
    for (const [file, sha] of Object.entries(manifest.sha256)) {
        const bytes = readFileSync(new URL(`../browser/${file}`, import.meta.url));
        assert.equal(createHash('sha256').update(bytes).digest('hex'), sha, file);
        assert.equal(WebAssembly.validate(bytes), true, file);
    }
});
test('index.html and mesh-worker.js wire BelowKTX worker pool, joint simplify, Draco speed 7, and 500K LOD', () => {
    const html = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
    const worker = readFileSync(new URL('../browser/mesh-worker.js', import.meta.url), 'utf8');
    assert.match(html, /belowktx-worker\.js/);
    assert.match(html, /mesh-worker\.js/);
    assert.match(html, /download500kBtn/);
    assert.match(html, /generateLod500k/);
    assert.match(worker, /encodeSpeed:\s*7/);
    assert.match(worker, /normalizeTextureMimeTypes/);
    assert.match(worker, /simplifyDocumentJoint/);
    assert.doesNotMatch(worker, /\?external=/);
});
test('index.html reuses warm workers with zero-copy transfers, calm overlay, and working Build 500K LOD toggle', () => {
    const html = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
    // Warm mesh worker & BelowKTX pool reuse
    assert.match(html, /let warmMeshWorker = null;/);
    assert.match(html, /function getWarmMeshWorker\(\)/);
    assert.match(html, /function parkWarmMeshWorker\(worker\)/);
    assert.match(html, /function disposeWarmMeshWorker\(\)/);
    assert.match(html, /const belowKtxWarmPool = \[\];/);
    assert.match(html, /function parkBelowKtxWorker\(worker\)/);
    assert.match(html, /function disposeBelowKtxPool\(\)/);
    assert.match(html, /while \(belowKtxWarmPool\.length > maxWorkers\)/);
    assert.match(html, /window\.addEventListener\('pagehide'/);
    assert.match(html, /optimizationSummary\.workerReuse/);

    // Zero-copy Transferable handoff into BelowKTX worker pool + Basis fallback re-extract
    assert.match(html, /const transferBuf = isFullBuffer \? task\.imageBytes\.buffer : task\.imageBytes\.slice\(\)\.buffer;/);
    assert.match(html, /async function extractTexturesForFallback\(sourceGlbBuffer\)/);
    // Keep originalArrayBuffer intact via single copy transferred into mesh worker
    assert.match(html, /const copyForWorker = arrayBuffer\.slice\(0\);\s*meshWorker\.postMessage\([\s\S]*?\[copyForWorker\]/);

    // Calm focused loading overlay without scary warning banner; safe no-op kept
    assert.doesNotMatch(html, /id="optimizeWarning"/);
    assert.doesNotMatch(html, /\.optimize-overlay \.warning\s*\{/);
    assert.match(html, /id="optimizeElapsed"/);
    assert.match(html, /function startOptimizeElapsedTimer\(\)/);
    assert.match(html, /function stopOptimizeElapsedTimer\(\)/);
    assert.match(html, /function setOptimizeWarningVisible\(_show\)/);
    assert.match(html, /setOptimizeWarningVisible\(false\)/);
    assert.doesNotMatch(html, /setOptimizeWarningVisible\(true\)/);

    // Concise completion breakdown in modelStatus & single authoritative Build 500K LOD branch
    assert.match(html, /function formatTriCount\(count\)/);
    assert.match(html, /Optimised in \$\{timeSummary\} \(\$\{triSummary\}\)\./);
    assert.match(html, /optimiseBtn\.textContent = needs500kRebuild\s*\?\s*'Build 500K LOD'/);
    assert.doesNotMatch(html, /optimiseBtn\.style\.display = hasOptimized \? 'none' : 'block';/);

    // Full 12-byte KTX 2.0 identifier check and no legacy encoder naming
    assert.match(html, /b\[4\] === 0x20 && b\[5\] === 0x32 && b\[6\] === 0x30 && b\[7\] === 0xbb/);
    assert.doesNotMatch(html, /hyperktx|hk_alloc|hk_encode|hk_out/i);
});
test('index.html wires 3D Tiles 1.1 (.3tz) export with warm worker pool, KTX2 pass-through, and UI polish fixes', () => {
    const html = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
    assert.match(html, /id="tiles3dPreset"/);
    assert.match(html, /id="export3tzBtn"/);
    assert.match(html, /from '\.\/browser\/tiles3d-3tz\.js\?v=belowktx-20261225'/);
    assert.match(html, /tiles3d-worker\.js\?v=belowktx-20261225/);
    assert.match(html, /DRACO_PRESET_3TZ_BALANCED/);
    assert.match(html, /DRACO_PRESET_3TZ_COMPACT/);
    assert.match(html, /DRACO_PRESET_20BIT_EB/);
    assert.match(html, /createTileWorkerPool/);
    assert.match(html, /disposeWarmTileWorkerPool\(\)/);
    assert.match(html, /outputMode:\s*'chunks'/);
    assert.match(html, /textureMode:\s*'external'/);
    assert.match(html, /if \(mimeType === 'image\/ktx2'\) \{\s*ktx2PassedThrough\+\+;\s*continue;/);
    assert.match(html, /new Blob\(res\.chunks,\s*\{\s*type:\s*'application\/octet-stream'\s*\}\)/);
    assert.match(html, /window\.__belowOptimiserLast3tzSummary/);
    // Query param ?lod500k=1 applied before checking ?model=
    const fnStart = html.indexOf('async function loadModelFromQueryParam()');
    const lodIdx = html.indexOf("params.get('lod500k')", fnStart);
    const modelReturnIdx = html.indexOf('if (!modelParam) return;', fnStart);
    assert.ok(fnStart > 0 && lodIdx > fnStart && modelReturnIdx > lodIdx, '?lod500k=1 must apply before ?model= early return');
    // optimiseSection opens on load and does not stay collapsed after reset
    assert.match(html, /originalArrayBuffer = arrayBuffer;\s*lastBlobSize = arrayBuffer\.byteLength;\s*if \(optimiseSection\) \{\s*optimiseSection\.open = true;/);
    assert.doesNotMatch(html, /if \(!hasBaseModel\) \{\s*optimiseSection\.open = false;/);
});
test('shipped pure-Rust below.wasm artifact matches manifest and validates with zero imports', () => {
    const manifest = JSON.parse(readFileSync(new URL('../browser/below-build.json', import.meta.url)));
    for (const [file, sha] of Object.entries(manifest.sha256)) {
        const bytes = readFileSync(new URL(`../browser/${file}`, import.meta.url));
        assert.equal(createHash('sha256').update(bytes).digest('hex'), sha, file);
        assert.equal(WebAssembly.validate(bytes), true, file);
        const mod = new WebAssembly.Module(bytes);
        assert.equal(WebAssembly.Module.imports(mod).length, 0, `${file} must have zero host imports`);
    }
});
test('index.html and below-wasm-worker.js default to pure-Rust below.wasm with all 5 .3tz presets', () => {
    const html = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
    const wasmWorker = readFileSync(new URL('../browser/below-wasm-worker.js', import.meta.url), 'utf8');
    assert.match(html, /below-wasm-worker\.js\?v=below-wasm-20261226/);
    assert.match(html, /function canUseBelowWasm\(\)/);
    assert.match(html, /function run3tzExportBelowWasm\(/);
    assert.match(html, /belowWasmTilePool/);
    assert.match(html, /disposeBelowWasmTilePool\(\)/);
    for (const preset of ['meshopt', 'balanced', 'compact', 'quantized', 'exact']) {
        assert.match(html, new RegExp(`<option value="${preset}"`), `missing .3tz preset ${preset}`);
    }
    assert.match(wasmWorker, /\.\/below\.wasm\?v=below-wasm-20261226/);
    assert.match(wasmWorker, /bw_scene_load/);
    assert.match(wasmWorker, /bw_scene_simplify/);
    assert.match(wasmWorker, /bw_scene_export_glb\(0\)/);
    assert.match(wasmWorker, /bw_scene_free\(\)/);
    assert.match(wasmWorker, /bw_tile_plan_3tz/);
    assert.match(wasmWorker, /bw_tile_encode_job/);
    assert.match(wasmWorker, /bw_tile_pack_3tz/);
    assert.doesNotMatch(wasmWorker, /https?:\/\//);
    assert.doesNotMatch(wasmWorker, /hyperktx|hk_alloc|hk_encode|hk_out/i);
});
test('detectImageMimeType and normalizeTextureMimeTypes fix mislabeled PNG/JPEG as image/ktx2', () => {
    const png = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0]);
    const jpg = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0, 0, 0, 0, 0, 0, 0, 0]);
    const ktx = new Uint8Array([0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a]);
    const fakeKtx = new Uint8Array([0xab, 0x4b, 0x54, 0x58, 0x20, 0x31, 0x31, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a]);
    assert.equal(detectImageMimeType(png), 'image/png');
    assert.equal(detectImageMimeType(jpg), 'image/jpeg');
    assert.equal(detectImageMimeType(ktx), 'image/ktx2');
    assert.equal(detectImageMimeType(fakeKtx), null);

    let mimeA = 'image/ktx2';
    let mimeB = 'image/ktx2';
    const fakeTextures = [
        { getImage: () => png, getMimeType: () => mimeA, setMimeType: (m) => { mimeA = m; } },
        { getImage: () => ktx, getMimeType: () => mimeB, setMimeType: (m) => { mimeB = m; } },
    ];
    assert.equal(normalizeTextureMimeTypes(fakeTextures), 1);
    assert.equal(mimeA, 'image/png');
    assert.equal(mimeB, 'image/ktx2');
});
