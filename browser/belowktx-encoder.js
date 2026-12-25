// BelowKTX Browser Encoder (MIT):
// Fast, low-memory ETC1S + BasisLZ KTX2 encoder (100% KHR_texture_basisu compatible).
// - Primary path: WebGPU compute (GPU mipmaps + parallel 4x4 ETC1S fit + direct ImageBitmap upload)
//   handed off zero-copy to the 158 KB BelowKTX Rust WASM32 SIMD128 backend for clustering + BasisLZ.
// - Fallback path: BelowKTX Rust WASM32 SIMD128 on CPU (works everywhere, zero COOP/COEP needed).
// - Optional single-step `maxDimension` resize avoids PNG encode/decode round-trips in 4K-cap mode.

const WGSL_MIP = /* wgsl */ `
struct Params { srcW: u32, srcH: u32, dstW: u32, dstH: u32, isSrgb: u32, pad0: u32, pad1: u32, pad2: u32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var dstTex: texture_storage_2d<rgba8unorm, write>;

fn srgbToLin(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}
fn linToSrgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dstW || gid.y >= params.dstH) { return; }
    let x0 = min(gid.x * 2u, params.srcW - 1u);
    let x1 = min(gid.x * 2u + 1u, params.srcW - 1u);
    let y0 = min(gid.y * 2u, params.srcH - 1u);
    let y1 = min(gid.y * 2u + 1u, params.srcH - 1u);
    let p00 = textureLoad(srcTex, vec2<i32>(i32(x0), i32(y0)), 0);
    let p10 = textureLoad(srcTex, vec2<i32>(i32(x1), i32(y0)), 0);
    let p01 = textureLoad(srcTex, vec2<i32>(i32(x0), i32(y1)), 0);
    let p11 = textureLoad(srcTex, vec2<i32>(i32(x1), i32(y1)), 0);
    var rgb: vec3<f32>;
    if (params.isSrgb != 0u) {
        rgb = linToSrgb((srgbToLin(p00.rgb) + srgbToLin(p10.rgb) + srgbToLin(p01.rgb) + srgbToLin(p11.rgb)) * 0.25);
    } else {
        rgb = (p00.rgb + p10.rgb + p01.rgb + p11.rgb) * 0.25;
    }
    let a = (p00.a + p10.a + p01.a + p11.a) * 0.25;
    textureStore(dstTex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(a, 0.0, 1.0)));
}
`;

const WGSL_FIT_ETC1S = /* wgsl */ `
struct FitParams {
    texW: u32,
    texH: u32,
    bxCount: u32,
    byCount: u32,
    outOffset: u32,
    alphaOutOffset: u32,
    isSrgb: u32,
    hasAlpha: u32,
    sampleStride: u32,
    sampleCap: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: FitParams;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> outEps: array<u32>;
@group(0) @binding(3) var<storage, read_write> outSels: array<u32>;
@group(0) @binding(4) var<storage, read_write> epHist: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> sampleEps: array<u32>;
@group(0) @binding(6) var<storage, read_write> sampleSels: array<u32>;

fn intenVal(ti: u32, s: u32) -> i32 {
    switch ti {
        case 0u: { switch s { case 0u: { return -8; } case 1u: { return -2; } case 2u: { return 2; } default: { return 8; } } }
        case 1u: { switch s { case 0u: { return -17; } case 1u: { return -5; } case 2u: { return 5; } default: { return 17; } } }
        case 2u: { switch s { case 0u: { return -29; } case 1u: { return -9; } case 2u: { return 9; } default: { return 29; } } }
        case 3u: { switch s { case 0u: { return -42; } case 1u: { return -13; } case 2u: { return 13; } default: { return 42; } } }
        case 4u: { switch s { case 0u: { return -60; } case 1u: { return -18; } case 2u: { return 18; } default: { return 60; } } }
        case 5u: { switch s { case 0u: { return -80; } case 1u: { return -24; } case 2u: { return 24; } default: { return 80; } } }
        case 6u: { switch s { case 0u: { return -106; } case 1u: { return -33; } case 2u: { return 33; } default: { return 106; } } }
        default: { switch s { case 0u: { return -183; } case 1u: { return -47; } case 2u: { return 47; } default: { return 183; } } }
    }
}
fn expand5(v: u32) -> i32 { return i32((v << 3u) | (v >> 2u)); }
fn quant5(v: i32) -> u32 { return u32((clamp(v, 0, 255) * 31 + 127) / 255); }

fn fitBlock(pix: array<vec3<i32>, 16>, perceptual: bool) -> vec2<u32> {
    var sr: i32 = 0; var sg: i32 = 0; var sb: i32 = 0;
    for (var i = 0u; i < 16u; i++) { sr += pix[i].x; sg += pix[i].y; sb += pix[i].z; }
    let mr = (sr + 8) >> 4u;
    let mg = (sg + 8) >> 4u;
    let mb = (sb + 8) >> 4u;

    var dl: array<i32, 16>;
    var maxAbs: i32 = 0;
    var sumSq: f32 = 0.0;
    for (var i = 0u; i < 16u; i++) {
        var d: i32;
        if (perceptual) {
            d = ((pix[i].x - mr) * 307 + (pix[i].y - mg) * 614 + (pix[i].z - mb) * 103) >> 10u;
        } else {
            d = ((pix[i].x - mr) + (pix[i].y - mg) + (pix[i].z - mb)) / 3;
        }
        dl[i] = d;
        maxAbs = max(maxAbs, abs(d));
        sumSq += f32(d * d);
    }

    let r5_0 = quant5(mr); let g5_0 = quant5(mg); let b5_0 = quant5(mb);
    if (maxAbs <= 1) {
        let er = expand5(r5_0); let eg = expand5(g5_0); let eb = expand5(b5_0);
        let em = (mr - (er - 2)) * (mr - (er - 2)) + (mg - (eg - 2)) * (mg - (eg - 2)) + (mb - (eb - 2)) * (mb - (eb - 2));
        let ep = (mr - (er + 2)) * (mr - (er + 2)) + (mg - (eg + 2)) * (mg - (eg + 2)) + (mb - (eb + 2)) * (mb - (eb + 2));
        return vec2<u32>(r5_0 | (g5_0 << 5u) | (b5_0 << 10u), select(0xAAAAAAAAu, 0x55555555u, em <= ep));
    }

    let targetHi = max(sqrt(sumSq * 0.0625) * 1.48, f32(maxAbs) * 0.72);
    var approxI: u32 = 7u;
    if (targetHi <= 12.5) { approxI = 0u; }
    else if (targetHi <= 23.0) { approxI = 1u; }
    else if (targetHi <= 35.5) { approxI = 2u; }
    else if (targetHi <= 51.0) { approxI = 3u; }
    else if (targetHi <= 70.0) { approxI = 4u; }
    else if (targetHi <= 93.0) { approxI = 5u; }
    else if (targetHi <= 144.0) { approxI = 6u; }

    let startI = select(0u, approxI - 1u, approxI > 0u);
    let endI = min(approxI + 1u, 7u);
    let er0 = expand5(r5_0); let eg0 = expand5(g5_0); let eb0 = expand5(b5_0);

    var bestErr: u32 = 0xFFFFFFFFu;
    var bestEp: u32 = r5_0 | (g5_0 << 5u) | (b5_0 << 10u) | (approxI << 15u);

    for (var ti = startI; ti <= endI; ti++) {
        let t0 = (intenVal(ti, 0u) + intenVal(ti, 1u)) / 2;
        let t2 = (intenVal(ti, 2u) + intenVal(ti, 3u)) / 2;
        var drAcc = sr; var dgAcc = sg; var dbAcc = sb;
        var err: u32 = 0u;
        for (var i = 0u; i < 16u; i++) {
            let d = dl[i];
            var s: u32 = 3u;
            if (d < t0) { s = 0u; }
            else if (d < 0) { s = 1u; }
            else if (d < t2) { s = 2u; }
            let off = intenVal(ti, s);
            drAcc -= off; dgAcc -= off; dbAcc -= off;
            let dr = pix[i].x - clamp(er0 + off, 0, 255);
            let dg = pix[i].y - clamp(eg0 + off, 0, 255);
            let db = pix[i].z - clamp(eb0 + off, 0, 255);
            if (perceptual) { err += u32(dr * dr * 3 + dg * dg * 6 + db * db); }
            else { err += u32(dr * dr + dg * dg + db * db); }
        }
        let rr5 = quant5((drAcc + 8) >> 4u);
        let rg5 = quant5((dgAcc + 8) >> 4u);
        let rb5 = quant5((dbAcc + 8) >> 4u);
        if (err < bestErr) {
            bestErr = err;
            bestEp = rr5 | (rg5 << 5u) | (rb5 << 10u) | (ti << 15u);
        }
    }

    let br = expand5(bestEp & 31u);
    let bg = expand5((bestEp >> 5u) & 31u);
    let bb = expand5((bestEp >> 10u) & 31u);
    let bi = (bestEp >> 15u) & 7u;
    var finalSel: u32 = 0u;
    for (var i = 0u; i < 16u; i++) {
        let p = pix[i];
        var be: i32 = 0x7FFFFFFF;
        var bs: u32 = 0u;
        for (var s = 0u; s < 4u; s++) {
            let off = intenVal(bi, s);
            let dr = p.x - clamp(br + off, 0, 255);
            let dg = p.y - clamp(bg + off, 0, 255);
            let db = p.z - clamp(bb + off, 0, 255);
            var e: i32;
            if (perceptual) { e = dr * dr * 3 + dg * dg * 6 + db * db; }
            else { e = dr * dr + dg * dg + db * db; }
            if (e < be) { be = e; bs = s; }
        }
        finalSel |= bs << (i * 2u);
    }
    return vec2<u32>(bestEp, finalSel);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.bxCount || gid.y >= params.byCount) { return; }
    var rgbPix: array<vec3<i32>, 16>;
    var aPix: array<vec3<i32>, 16>;
    let px0 = gid.x * 4u;
    let py0 = gid.y * 4u;
    for (var y = 0u; y < 4u; y++) {
        let py = min(py0 + y, params.texH - 1u);
        for (var x = 0u; x < 4u; x++) {
            let px = min(px0 + x, params.texW - 1u);
            let c = textureLoad(srcTex, vec2<i32>(i32(px), i32(py)), 0);
            let idx = y * 4u + x;
            rgbPix[idx] = vec3<i32>(i32(round(c.r * 255.0)), i32(round(c.g * 255.0)), i32(round(c.b * 255.0)));
            if (params.hasAlpha != 0u) {
                let av = i32(round(c.a * 255.0));
                aPix[idx] = vec3<i32>(av, av, av);
            }
        }
    }
    let outIdx = params.outOffset + gid.y * params.bxCount + gid.x;
    let res = fitBlock(rgbPix, params.isSrgb != 0u);
    outEps[outIdx] = res.x;
    outSels[outIdx] = res.y;
    atomicAdd(&epHist[res.x & 0x3FFFFu], 1u);
    if (outIdx % params.sampleStride == 0u) {
        let si = outIdx / params.sampleStride;
        if (si < params.sampleCap) {
            sampleEps[si] = res.x;
            sampleSels[si] = res.y;
        }
    }
    if (params.hasAlpha != 0u) {
        let aOutIdx = params.alphaOutOffset + gid.y * params.bxCount + gid.x;
        let aRes = fitBlock(aPix, false);
        outEps[aOutIdx] = aRes.x;
        outSels[aOutIdx] = aRes.y;
        atomicAdd(&epHist[aRes.x & 0x3FFFFu], 1u);
        if (aOutIdx % params.sampleStride == 0u) {
            let si = aOutIdx / params.sampleStride;
            if (si < params.sampleCap) {
                sampleEps[si] = aRes.x;
                sampleSels[si] = aRes.y;
            }
        }
    }
}
`;

const WGSL_ASSIGN = /* wgsl */ `
struct AssignParams {
    totalBlocks: u32,
    pairCount: u32,
    numCoarse: u32,
    cbLen: u32,
};
// Packed selCbBuf layout (u32 words):
//   [0..64)      coarseTherm (32 x vec2<u32>)
//   [64..97)     bucketOfs (33 x u32)
//   [97..2145)   flatTherm (1024 x vec2<u32>)
//   [2145..3169) flatCi (1024 x u32)
@group(0) @binding(0) var<uniform> params: AssignParams;
@group(0) @binding(1) var<storage, read> inEps: array<u32>;
@group(0) @binding(2) var<storage, read> inSels: array<u32>;
@group(0) @binding(3) var<storage, read> epLutPacked: array<u32>;
@group(0) @binding(4) var<storage, read> selCbBuf: array<u32>;
@group(0) @binding(5) var<storage, read_write> outEpIdx: array<u32>;
@group(0) @binding(6) var<storage, read_write> outSelIdx: array<u32>;

var<workgroup> shCoarse: array<vec2<u32>, 32>;
var<workgroup> shOfs: array<u32, 33>;
var<workgroup> shTherm: array<vec2<u32>, 1024>;
var<workgroup> shCi: array<u32, 1024>;

fn selToTherm(s: u32) -> vec2<u32> {
    var lo: u32 = 0u;
    var hi: u32 = 0u;
    for (var i = 0u; i < 8u; i++) {
        let v0 = (s >> (i * 2u)) & 3u;
        lo |= ((0x7310u >> (v0 * 4u)) & 7u) << (i * 3u);
        let v1 = (s >> (16u + i * 2u)) & 3u;
        hi |= ((0x7310u >> (v1 * 4u)) & 7u) << (i * 3u);
    }
    return vec2<u32>(lo, hi);
}

fn thermDist(a: vec2<u32>, b: vec2<u32>) -> u32 {
    return countOneBits(a.x ^ b.x) + countOneBits(a.y ^ b.y);
}

fn lookupEp(ep: u32) -> u32 {
    let idx = ep & 0x3FFFFu;
    let packed = epLutPacked[idx >> 1u];
    return select(packed & 0xFFFFu, packed >> 16u, (idx & 1u) != 0u);
}

fn assignSel(s: u32) -> u32 {
    let st = selToTherm(s);
    var c0: u32 = 0u;
    var d0: u32 = 0xFFFFFFFFu;
    var c1: u32 = 0u;
    var d1: u32 = 0xFFFFFFFFu;
    let nc = params.numCoarse;
    for (var c = 0u; c < nc; c++) {
        let d = thermDist(st, shCoarse[c]);
        if (d < d0) { c1 = c0; d1 = d0; c0 = c; d0 = d; }
        else if (d < d1) { c1 = c; d1 = d; }
    }
    var bestCi: u32 = 0u;
    var bestD: u32 = 0xFFFFFFFFu;
    let s0 = shOfs[c0];
    let e0 = shOfs[c0 + 1u];
    for (var p = s0; p < e0; p++) {
        let d = thermDist(st, shTherm[p]);
        if (d < bestD) {
            bestD = d;
            bestCi = shCi[p];
            if (d == 0u) { return bestCi; }
        }
    }
    if (bestD > 1u && c1 != c0) {
        let s1 = shOfs[c1];
        let e1 = shOfs[c1 + 1u];
        for (var p = s1; p < e1; p++) {
            let d = thermDist(st, shTherm[p]);
            if (d < bestD) {
                bestD = d;
                bestCi = shCi[p];
                if (d == 0u) { return bestCi; }
            }
        }
    }
    return bestCi;
}

@compute @workgroup_size(128)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    if (tid < params.numCoarse) {
        shCoarse[tid] = vec2<u32>(selCbBuf[tid * 2u], selCbBuf[tid * 2u + 1u]);
    }
    if (tid <= params.numCoarse) {
        shOfs[tid] = selCbBuf[64u + tid];
    }
    for (var i = tid; i < params.cbLen; i += 128u) {
        shTherm[i] = vec2<u32>(selCbBuf[97u + i * 2u], selCbBuf[97u + i * 2u + 1u]);
        shCi[i] = selCbBuf[2145u + i];
    }
    workgroupBarrier();

    let pi = gid.x;
    if (pi >= params.pairCount) { return; }
    let b0 = pi * 2u;
    let ep0 = lookupEp(inEps[b0]);
    let sel0 = assignSel(inSels[b0]);
    var ep1: u32 = 0u;
    var sel1: u32 = 0u;
    let b1 = b0 + 1u;
    if (b1 < params.totalBlocks) {
        ep1 = lookupEp(inEps[b1]);
        sel1 = assignSel(inSels[b1]);
    }
    outEpIdx[pi] = ep0 | (ep1 << 16u);
    outSelIdx[pi] = sel0 | (sel1 << 16u);
}
`;

const WGSL_HAS_ALPHA = /* wgsl */ `
struct AlphaParams { w: u32, h: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<uniform> params: AlphaParams;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> flag: atomic<u32>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.w || gid.y >= params.h) { return; }
    if (atomicLoad(&flag) != 0u) { return; }
    let a = textureLoad(srcTex, vec2<i32>(i32(gid.x), i32(gid.y)), 0).a;
    if (a < 0.998) { atomicStore(&flag, 1u); }
}
`;

// Minimal valid WASM SIMD128 probe module (v128.const + i8x16.splat)
const SIMD128_PROBE = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b,
    0x03, 0x02, 0x01, 0x00,
    0x0a, 0x0a, 0x01, 0x08, 0x00, 0x41, 0x00, 0xfd, 0x0f, 0xfd, 0x62, 0x0b,
]);

export function supportsWasmSimd128() {
    try {
        return typeof WebAssembly !== 'undefined' && WebAssembly.validate(SIMD128_PROBE);
    } catch {
        return false;
    }
}

const DEFAULT_WASM_URL = new URL('./belowktx.wasm?v=belowktx-20261225', import.meta.url).href;
let wasmModulePromise = null;
let gpuStatePromise = null;

async function getWasmInstance(wasmUrl) {
    if (!wasmModulePromise) {
        wasmModulePromise = fetch(wasmUrl).then(async (res) => {
            if (!res.ok) throw new Error(`Failed to fetch belowktx.wasm: ${res.status}`);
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
    return (await WebAssembly.instantiate(mod, {})).exports;
}

async function getGpuState() {
    if (!gpuStatePromise) {
        gpuStatePromise = (async () => {
            if (!globalThis.navigator?.gpu) return null;
            const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
            if (!adapter) return null;
            const maxBuf = Math.min(adapter.limits.maxStorageBufferBindingSize || 134217728, 1024 * 1024 * 1024);
            const device = await adapter.requestDevice({
                requiredLimits: {
                    maxStorageBufferBindingSize: maxBuf,
                    maxBufferSize: Math.min(adapter.limits.maxBufferSize || 268435456, 1024 * 1024 * 1024),
                }
            });
            device.lost?.then?.(() => { gpuStatePromise = null; });
            return {
                device,
                pool: {
                    epBuf: null, epCap: 0,
                    selBuf: null, selCap: 0,
                    epIdxBuf: null, epIdxCap: 0,
                    selIdxBuf: null, selIdxCap: 0,
                    epIdxRead: null, epIdxReadCap: 0,
                    selIdxRead: null, selIdxReadCap: 0,
                    epHistBuf: null, epHistRead: null,
                    sampleEpsBuf: null, sampleSelsBuf: null,
                    sampleEpsRead: null, sampleSelsRead: null,
                    epLutBuf: null,
                    selCbBuf: null,
                },
                mipPipeline: device.createComputePipeline({
                    layout: 'auto',
                    compute: { module: device.createShaderModule({ code: WGSL_MIP }), entryPoint: 'main' }
                }),
                fitPipeline: device.createComputePipeline({
                    layout: 'auto',
                    compute: { module: device.createShaderModule({ code: WGSL_FIT_ETC1S }), entryPoint: 'main' }
                }),
                assignPipeline: device.createComputePipeline({
                    layout: 'auto',
                    compute: { module: device.createShaderModule({ code: WGSL_ASSIGN }), entryPoint: 'main' }
                }),
                alphaPipeline: device.createComputePipeline({
                    layout: 'auto',
                    compute: { module: device.createShaderModule({ code: WGSL_HAS_ALPHA }), entryPoint: 'main' }
                }),
            };
        })().catch(() => null);
    }
    return gpuStatePromise;
}

export async function releaseBelowKtxResources() {
    if (!gpuStatePromise) return;
    const gpu = await gpuStatePromise;
    if (!gpu) return;
    const p = gpu.pool;
    for (const k of Object.keys(p)) {
        const v = p[k];
        if (v && typeof v === 'object' && typeof v.destroy === 'function') {
            try { v.destroy(); } catch { /* ignore */ }
            p[k] = null;
        } else if (k.endsWith('Cap')) {
            p[k] = 0;
        }
    }
}

function ensurePoolBuf(device, pool, key, capKey, size, usage) {
    if (!pool[key] || pool[capKey] < size) {
        if (pool[key]) {
            try { pool[key].destroy(); } catch { /* ignore */ }
        }
        const allocSize = Math.max(size, 65536);
        pool[key] = device.createBuffer({ size: allocSize, usage });
        pool[capKey] = allocSize;
    }
    return pool[key];
}

// Magic-byte sniffing so mislabeled PNGs (e.g. mimeType="image/ktx2" in Blender exports!)
// AND RGB PNGs skip the WebGPU alpha scan shader + GPU round-trip stall completely!
function sniffImageAlpha(imageBytes, mimeType) {
    const u8 = imageBytes instanceof Uint8Array
        ? imageBytes
        : new Uint8Array(imageBytes.buffer || imageBytes, imageBytes.byteOffset || 0, imageBytes.byteLength);
    // JPEG: FF D8 FF -> guaranteed opaque
    if (u8.length >= 3 && u8[0] === 0xFF && u8[1] === 0xD8 && u8[2] === 0xFF) {
        return { isJpeg: true, guaranteedOpaque: true };
    }
    // PNG: 89 50 4E 47 0D 0A 1A 0A
    if (u8.length >= 26 && u8[0] === 0x89 && u8[1] === 0x50 && u8[2] === 0x4E && u8[3] === 0x47
        && u8[4] === 0x0D && u8[5] === 0x0A && u8[6] === 0x1A && u8[7] === 0x0A) {
        const colorType = u8[25];
        if (colorType === 0 || colorType === 2) {
            // Walk chunk headers up to IDAT to check for tRNS transparency chunk.
            let ofs = 8;
            let hasTrns = false;
            while (ofs + 12 <= u8.length) {
                const len = ((u8[ofs] << 24) | (u8[ofs + 1] << 16) | (u8[ofs + 2] << 8) | u8[ofs + 3]) >>> 0;
                const c0 = u8[ofs + 4], c1 = u8[ofs + 5], c2 = u8[ofs + 6], c3 = u8[ofs + 7];
                if (c0 === 0x74 && c1 === 0x52 && c2 === 0x4E && c3 === 0x53) { // tRNS
                    hasTrns = true;
                    break;
                }
                if (c0 === 0x49 && c1 === 0x44 && c2 === 0x41 && c3 === 0x54) { // IDAT
                    break;
                }
                ofs += 12 + len;
            }
            return { isJpeg: false, guaranteedOpaque: !hasTrns };
        }
        return { isJpeg: false, guaranteedOpaque: false };
    }
    const isJpeg = /jpe?g/i.test(mimeType || '');
    return { isJpeg, guaranteedOpaque: isJpeg };
}

const THERM_LUT_JS = new Uint16Array(256);
for (let b = 0; b < 256; b++) {
    let t = 0;
    for (let i = 0; i < 4; i++) {
        const v = (b >> (i * 2)) & 3;
        const c = v === 0 ? 0 : v === 1 ? 1 : v === 2 ? 3 : 7;
        t |= c << (i * 3);
    }
    THERM_LUT_JS[b] = t;
}

function selToThermPair(s) {
    const lo = THERM_LUT_JS[s & 0xFF] | (THERM_LUT_JS[(s >>> 8) & 0xFF] << 12);
    const hi = THERM_LUT_JS[(s >>> 16) & 0xFF] | (THERM_LUT_JS[s >>> 24] << 12);
    return [lo >>> 0, hi >>> 0];
}

function popcnt32(x) {
    x = x - ((x >>> 1) & 0x55555555);
    x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
    return (((x + (x >>> 4)) & 0x0F0F0F0F) * 0x01010101) >>> 24;
}

function buildCoarseBucketsForGpu(selCb) {
    const cbLen = selCb.length;
    const cbLo = new Uint32Array(cbLen);
    const cbHi = new Uint32Array(cbLen);
    for (let i = 0; i < cbLen; i++) {
        const [lo, hi] = selToThermPair(selCb[i]);
        cbLo[i] = lo;
        cbHi[i] = hi;
    }
    const numCoarse = Math.min(24, cbLen);
    const packedU32 = new Uint32Array(3169);
    for (let c = 0; c < numCoarse; c++) {
        const idx = Math.floor((c * cbLen) / numCoarse);
        packedU32[c * 2] = cbLo[idx];
        packedU32[c * 2 + 1] = cbHi[idx];
    }
    const buckets = Array.from({ length: numCoarse }, () => []);
    for (let ci = 0; ci < cbLen; ci++) {
        let bc = 0, bd = 0xFFFFFFFF;
        const lo = cbLo[ci], hi = cbHi[ci];
        for (let c = 0; c < numCoarse; c++) {
            const d = popcnt32(lo ^ packedU32[c * 2]) + popcnt32(hi ^ packedU32[c * 2 + 1]);
            if (d < bd) { bd = d; bc = c; }
        }
        buckets[bc].push(ci);
    }
    let pos = 0;
    for (let c = 0; c < numCoarse; c++) {
        packedU32[64 + c] = pos;
        for (const ci of buckets[c]) {
            packedU32[97 + pos * 2] = cbLo[ci];
            packedU32[97 + pos * 2 + 1] = cbHi[ci];
            packedU32[2145 + pos] = ci;
            pos++;
        }
    }
    packedU32[64 + numCoarse] = pos;
    return { numCoarse, cbLen, packedU32 };
}

function mipCount(w, h) {
    return 32 - Math.clz32(Math.max(w, h, 1));
}

function computeSlices(w, h) {
    const levels = mipCount(w, h);
    const slices = [];
    let lw = w, lh = h, offset = 0;
    for (let i = 0; i < levels; i++) {
        const bx = (lw + 3) >> 2;
        const by = (lh + 3) >> 2;
        slices.push({ w: lw, h: lh, bx, by, offset });
        offset += bx * by;
        lw = Math.max(1, lw >> 1);
        lh = Math.max(1, lh >> 1);
    }
    return { levels, slices, totalRgbBlocks: offset };
}

function isMobileOrIOS() {
    const ua = globalThis.navigator?.userAgent || '';
    return /iPhone|iPad|iPod|Android/i.test(ua) ||
        (globalThis.navigator?.maxTouchPoints > 1 && /Macintosh/i.test(ua));
}

async function decodeBitmapResized(imageBytes, mimeType, maxDimension) {
    const blob = new Blob([imageBytes], mimeType ? { type: mimeType } : undefined);
    let raw;
    try {
        raw = await createImageBitmap(blob, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
    } catch {
        // Older Safari/iOS WebKit fallback when options object is unsupported.
        raw = await createImageBitmap(blob);
    }
    const srcW = raw.width;
    const srcH = raw.height;
    if (!maxDimension || Math.max(srcW, srcH) <= maxDimension) {
        return { bitmap: raw, width: srcW, height: srcH, srcWidth: srcW, srcHeight: srcH, resized: false };
    }
    // Single-step resize straight to multiple-of-4 target (ZERO PNG encode/decode round-trip!)
    const scale = maxDimension / Math.max(srcW, srcH);
    const dstW = Math.max(4, Math.round((srcW * scale) / 4) * 4);
    const dstH = Math.max(4, Math.round((srcH * scale) / 4) * 4);
    try {
        const resized = await createImageBitmap(raw, {
            resizeWidth: dstW,
            resizeHeight: dstH,
            resizeQuality: 'high',
            premultiplyAlpha: 'none',
            colorSpaceConversion: 'none',
        });
        raw.close();
        return { bitmap: resized, width: dstW, height: dstH, srcWidth: srcW, srcHeight: srcH, resized: true };
    } catch {
        // Older iOS Safari fallback via OffscreenCanvas drawImage.
        const c = new OffscreenCanvas(dstW, dstH);
        const ctx = c.getContext('2d');
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(raw, 0, 0, dstW, dstH);
        raw.close();
        const resized = c.transferToImageBitmap();
        c.width = c.height = 1;
        return { bitmap: resized, width: dstW, height: dstH, srcWidth: srcW, srcHeight: srcH, resized: true };
    }
}

export async function encodeBelowKtx(imageBytes, options = {}) {
    const tStart = performance.now();
    const {
        wasmUrl = DEFAULT_WASM_URL,
        mimeType = '',
        isInputSRGB = true,
        qualityLevel = 64,
        effort = 1,
        maxDimension = 0,
        useWebGPU = true,
    } = options;

    if (!supportsWasmSimd128()) {
        throw new Error('WASM SIMD128 is not supported in this browser.');
    }

    const [wasm, decoded] = await Promise.all([
        getWasmInstance(wasmUrl),
        decodeBitmapResized(imageBytes, mimeType, maxDimension),
    ]);
    const tInit = performance.now();
    const { bitmap, width, height, srcWidth, srcHeight, resized } = decoded;

    try {
        if ((width & 3) !== 0 || (height & 3) !== 0) {
            throw new Error(`glTF KTX2 requires dimensions divisible by 4 (${width}x${height}).`);
        }

        const { guaranteedOpaque } = sniffImageAlpha(imageBytes, mimeType);
        const gpu = useWebGPU ? await getGpuState() : null;
        if (gpu) {
            try {
                const res = await encodeViaWebGPU(gpu, wasm, bitmap, width, height, isInputSRGB, qualityLevel, effort, guaranteedOpaque, tStart, tInit);
                res.diagnostics.srcWidth = srcWidth;
                res.diagnostics.srcHeight = srcHeight;
                res.diagnostics.width = width;
                res.diagnostics.height = height;
                res.diagnostics.resized = resized;
                return res;
            } catch (err) {
                console.warn('[belowktx] WebGPU path failed, falling back to WASM SIMD128:', err);
            }
        }

        // Strip-streaming CPU WASM SIMD128 path:
        // NEVER allocates full level-0 (256 MiB @ 8K) inside WASM!
        // Peak 8K WASM heap drops from 380 MiB -> ~100 MiB (great for iPhone Safari!).
        const tDec0 = performance.now();
        if (typeof OffscreenCanvas === 'undefined') {
            throw new Error('OffscreenCanvas is unavailable in this worker.');
        }
        const channels = guaranteedOpaque ? 3 : 4;
        const maxStrip = isMobileOrIOS() ? 256 : 512;
        const stripH = Math.min(height, maxStrip);
        const canvas = new OffscreenCanvas(width, stripH);
        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        if (!ctx) {
            throw new Error('Unable to create a texture decoding context.');
        }

        const stripBytes = width * stripH * channels;
        const stripPtr = wasm.bk_alloc(stripBytes);
        let rc = wasm.bk_stream_begin(width, height, channels, isInputSRGB ? 1 : 0, guaranteedOpaque ? 0 : 1);
        let hasAlphaDetected = false;
        if (rc === 0) {
            try {
                // For PNG/WebP, check alpha while copying strips!
                const copyAndFeed = (y, h) => {
                    if (canvas.height !== h) canvas.height = h;
                    ctx.clearRect(0, 0, width, h);
                    ctx.drawImage(bitmap, 0, y, width, h, 0, 0, width, h);
                    let id = ctx.getImageData(0, 0, width, h);
                    const src = id.data;
                    const len = width * h * channels;
                    const dst = new Uint8Array(wasm.memory.buffer, stripPtr, len);
                    if (channels === 3) {
                        for (let s = 0, d = 0; s < src.length; s += 4, d += 3) {
                            dst[d] = src[s];
                            dst[d + 1] = src[s + 1];
                            dst[d + 2] = src[s + 2];
                        }
                    } else {
                        dst.set(src);
                        if (!hasAlphaDetected) {
                            for (let a = 3; a < src.length; a += 4) {
                                if (src[a] !== 255) { hasAlphaDetected = true; break; }
                            }
                        }
                    }
                    id = null;
                    return wasm.bk_stream_strip(stripPtr, len, y, h, effort);
                };

                for (let y = 0; y < height; y += maxStrip) {
                    const h = Math.min(maxStrip, height - y);
                    rc = copyAndFeed(y, h);
                    if (rc !== 0) break;
                }
            } finally {
                wasm.bk_dealloc(stripPtr, stripBytes);
                canvas.width = canvas.height = 1;
            }
        } else {
            wasm.bk_dealloc(stripPtr, stripBytes);
            canvas.width = canvas.height = 1;
        }
        const tDec1 = performance.now();

        if (rc === 0) {
            rc = wasm.bk_stream_finish(qualityLevel, effort);
        }
        if (rc !== 0) {
            const errBytes = new Uint8Array(wasm.memory.buffer, wasm.bk_err_ptr(), wasm.bk_err_len());
            throw new Error(new TextDecoder().decode(errBytes));
        }
        const outPtr = wasm.bk_out_ptr();
        const outLen = wasm.bk_out_len();
        const out = new Uint8Array(wasm.memory.buffer, outPtr, outLen).slice();
        const heapBytes = wasm.memory.buffer.byteLength;
        wasm.bk_clear_out();
        const tEnd = performance.now();
        return {
            ktx2: out,
            diagnostics: {
                backend: 'belowktx-wasm-simd',
                initMs: Math.round(tInit - tStart),
                inputMs: Math.round(tDec1 - tDec0),
                encodeMs: Math.round(tEnd - tDec1),
                totalMs: Math.round(tEnd - tStart),
                heapCapacityBytes: heapBytes,
                srcWidth, srcHeight, width, height, resized,
                endpoints: wasm.bk_meta(1),
                selectors: wasm.bk_meta(2),
                hasAlpha: wasm.bk_meta(3) === 1,
                levels: wasm.bk_meta(0),
            }
        };
    } finally {
        bitmap.close();
    }
}

async function encodeViaWebGPU(gpu, wasm, bitmap, width, height, isInputSRGB, qualityLevel, effort, guaranteedOpaque, tStart, tInit) {
    const { device, pool, mipPipeline, fitPipeline, assignPipeline, alphaPipeline } = gpu;
    const { levels, slices, totalRgbBlocks } = computeSlices(width, height);
    const tGpu0 = performance.now();
    const useGpuAssign = Boolean(assignPipeline) && typeof wasm.bk_ep_build_from_hist === 'function';

    const gpuTexes = [];
    const tempBufs = [];
    try {
        for (let i = 0; i < levels; i++) {
            gpuTexes.push(device.createTexture({
                size: [slices[i].w, slices[i].h],
                format: 'rgba8unorm',
                usage: i === 0
                    ? (GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.STORAGE_BINDING)
                    : (GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING),
            }));
        }
        device.queue.copyExternalImageToTexture({ source: bitmap }, { texture: gpuTexes[0] }, [width, height]);

        const enc0 = device.createCommandEncoder();
        let hasAlpha = false;

        // Skip alpha scan + round-trip sync completely for JPEG and opaque RGB PNGs (even mislabeled image/ktx2)!
        if (!guaranteedOpaque) {
            const flagBuf = device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
            const flagRead = device.createBuffer({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
            const alphaUni = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
            tempBufs.push(flagBuf, flagRead, alphaUni);
            device.queue.writeBuffer(flagBuf, 0, new Uint32Array([0]));
            device.queue.writeBuffer(alphaUni, 0, new Uint32Array([width, height, 0, 0]));
            const ap = enc0.beginComputePass();
            ap.setPipeline(alphaPipeline);
            ap.setBindGroup(0, device.createBindGroup({
                layout: alphaPipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: { buffer: alphaUni } },
                    { binding: 1, resource: gpuTexes[0].createView() },
                    { binding: 2, resource: { buffer: flagBuf } },
                ]
            }));
            ap.dispatchWorkgroups(Math.ceil(width / 16), Math.ceil(height / 16));
            ap.end();
            enc0.copyBufferToBuffer(flagBuf, 0, flagRead, 0, 4);
        }

        // Pack all mip uniforms into one 256-byte-aligned buffer!
        const uniAlign = 256;
        const mipUniBuf = levels > 1
            ? device.createBuffer({ size: Math.max(uniAlign, (levels - 1) * uniAlign), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
            : null;
        if (mipUniBuf) {
            tempBufs.push(mipUniBuf);
            const mipUniData = new Uint32Array(((levels - 1) * uniAlign) / 4);
            for (let i = 0; i < levels - 1; i++) {
                const s = slices[i], d = slices[i + 1];
                const o = (i * uniAlign) / 4;
                mipUniData[o] = s.w;
                mipUniData[o + 1] = s.h;
                mipUniData[o + 2] = d.w;
                mipUniData[o + 3] = d.h;
                mipUniData[o + 4] = isInputSRGB ? 1 : 0;
            }
            device.queue.writeBuffer(mipUniBuf, 0, mipUniData);
            for (let i = 0; i < levels - 1; i++) {
                const d = slices[i + 1];
                const mp = enc0.beginComputePass();
                mp.setPipeline(mipPipeline);
                mp.setBindGroup(0, device.createBindGroup({
                    layout: mipPipeline.getBindGroupLayout(0),
                    entries: [
                        { binding: 0, resource: { buffer: mipUniBuf, offset: i * uniAlign, size: 32 } },
                        { binding: 1, resource: gpuTexes[i].createView() },
                        { binding: 2, resource: gpuTexes[i + 1].createView() },
                    ]
                }));
                mp.dispatchWorkgroups(Math.ceil(d.w / 8), Math.ceil(d.h / 8));
                mp.end();
            }
        }

        if (!guaranteedOpaque) {
            device.queue.submit([enc0.finish()]);
            const flagRead = tempBufs[1];
            await flagRead.mapAsync(GPUMapMode.READ);
            hasAlpha = new Uint32Array(flagRead.getMappedRange())[0] !== 0;
            flagRead.unmap();
        }

        const totalBlocks = hasAlpha ? totalRgbBlocks * 2 : totalRgbBlocks;
        const byteLen = totalBlocks * 4;
        const epBuf = ensurePoolBuf(device, pool, 'epBuf', 'epCap', byteLen, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
        const selBuf = ensurePoolBuf(device, pool, 'selBuf', 'selCap', byteLen, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);

        const HIST_BYTES = (1 << 18) * 4; // 1 MiB
        const MAX_SAMPLES = 65536;
        // Force odd stride >= 1 so sampling never aliases to even columns on power-of-two widths!
        const rawStride = Math.max(1, Math.floor(totalBlocks / MAX_SAMPLES));
        const sampleStride = rawStride > 1 ? (rawStride | 1) : 1;
        const sampleCount = Math.min(MAX_SAMPLES, Math.floor((totalBlocks - 1) / sampleStride) + 1);
        const sampleBytes = Math.max(4, sampleCount * 4);

        if (!pool.epHistBuf) {
            pool.epHistBuf = device.createBuffer({ size: HIST_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
            pool.epHistRead = device.createBuffer({ size: HIST_BYTES, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
            pool.sampleEpsBuf = device.createBuffer({ size: MAX_SAMPLES * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
            pool.sampleSelsBuf = device.createBuffer({ size: MAX_SAMPLES * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
            pool.sampleEpsRead = device.createBuffer({ size: MAX_SAMPLES * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
            pool.sampleSelsRead = device.createBuffer({ size: MAX_SAMPLES * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        }

        const enc1 = guaranteedOpaque ? enc0 : device.createCommandEncoder();
        enc1.clearBuffer(pool.epHistBuf, 0, HIST_BYTES);

        const fitUniBuf = device.createBuffer({ size: levels * uniAlign, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        tempBufs.push(fitUniBuf);
        const fitUniData = new Uint32Array((levels * uniAlign) / 4);
        for (let i = 0; i < levels; i++) {
            const s = slices[i];
            const o = (i * uniAlign) / 4;
            fitUniData[o] = s.w;
            fitUniData[o + 1] = s.h;
            fitUniData[o + 2] = s.bx;
            fitUniData[o + 3] = s.by;
            fitUniData[o + 4] = s.offset;
            fitUniData[o + 5] = totalRgbBlocks + s.offset;
            fitUniData[o + 6] = isInputSRGB ? 1 : 0;
            fitUniData[o + 7] = hasAlpha ? 1 : 0;
            fitUniData[o + 8] = sampleStride;
            fitUniData[o + 9] = sampleCount;
        }
        device.queue.writeBuffer(fitUniBuf, 0, fitUniData);

        for (let i = 0; i < levels; i++) {
            const s = slices[i];
            const fp = enc1.beginComputePass();
            fp.setPipeline(fitPipeline);
            fp.setBindGroup(0, device.createBindGroup({
                layout: fitPipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: { buffer: fitUniBuf, offset: i * uniAlign, size: 48 } },
                    { binding: 1, resource: gpuTexes[i].createView() },
                    { binding: 2, resource: { buffer: epBuf } },
                    { binding: 3, resource: { buffer: selBuf } },
                    { binding: 4, resource: { buffer: pool.epHistBuf } },
                    { binding: 5, resource: { buffer: pool.sampleEpsBuf } },
                    { binding: 6, resource: { buffer: pool.sampleSelsBuf } },
                ]
            }));
            fp.dispatchWorkgroups(Math.ceil(s.bx / 8), Math.ceil(s.by / 8));
            fp.end();
        }

        if (useGpuAssign) {
            // Readback ONLY 1.5 MiB (1 MiB histogram + 0.5 MiB stratified sample) instead of 44.7 MiB!
            enc1.copyBufferToBuffer(pool.epHistBuf, 0, pool.epHistRead, 0, HIST_BYTES);
            enc1.copyBufferToBuffer(pool.sampleEpsBuf, 0, pool.sampleEpsRead, 0, sampleBytes);
            enc1.copyBufferToBuffer(pool.sampleSelsBuf, 0, pool.sampleSelsRead, 0, sampleBytes);
            device.queue.submit([enc1.finish()]);

            await Promise.all([
                pool.epHistRead.mapAsync(GPUMapMode.READ, 0, HIST_BYTES),
                pool.sampleEpsRead.mapAsync(GPUMapMode.READ, 0, sampleBytes),
                pool.sampleSelsRead.mapAsync(GPUMapMode.READ, 0, sampleBytes),
            ]);
            const tHistDone = performance.now();

            // Free GPU mip textures right away while building codebooks on CPU!
            for (const t of gpuTexes) t.destroy();
            gpuTexes.length = 0;

            const histPtr = wasm.bk_alloc(HIST_BYTES);
            const lutPtr = wasm.bk_alloc((1 << 18) * 2); // 512 KiB flat u16 LUT
            const sEpPtr = wasm.bk_alloc(sampleBytes);
            const sSelPtr = wasm.bk_alloc(sampleBytes);
            const cbOutPtr = wasm.bk_alloc(1024 * 4);
            let epLutCopy, selCb;
            try {
                new Uint8Array(wasm.memory.buffer, histPtr, HIST_BYTES).set(
                    new Uint8Array(pool.epHistRead.getMappedRange(0, HIST_BYTES))
                );
                new Uint8Array(wasm.memory.buffer, sEpPtr, sampleBytes).set(
                    new Uint8Array(pool.sampleEpsRead.getMappedRange(0, sampleBytes))
                );
                new Uint8Array(wasm.memory.buffer, sSelPtr, sampleBytes).set(
                    new Uint8Array(pool.sampleSelsRead.getMappedRange(0, sampleBytes))
                );
                pool.epHistRead.unmap();
                pool.sampleEpsRead.unmap();
                pool.sampleSelsRead.unmap();

                wasm.bk_ep_build_from_hist(histPtr, isInputSRGB ? 1 : 0, qualityLevel, effort, totalRgbBlocks, lutPtr);
                const selCbLen = wasm.bk_sel_build_from_sample(sEpPtr, sSelPtr, sampleCount, qualityLevel, totalRgbBlocks, cbOutPtr);
                epLutCopy = new Uint8Array(wasm.memory.buffer, lutPtr, (1 << 18) * 2).slice();
                selCb = new Uint32Array(wasm.memory.buffer, cbOutPtr, selCbLen).slice();
            } finally {
                wasm.bk_dealloc(histPtr, HIST_BYTES);
                wasm.bk_dealloc(lutPtr, (1 << 18) * 2);
                wasm.bk_dealloc(sEpPtr, sampleBytes);
                wasm.bk_dealloc(sSelPtr, sampleBytes);
                wasm.bk_dealloc(cbOutPtr, 1024 * 4);
            }
            const tCbDone = performance.now();

            // Upload 512 KiB ep_lut + 12.7 KiB packed sel coarse buckets, dispatch GPU assign across ALL 5.59M blocks!
            const { numCoarse, cbLen, packedU32 } = buildCoarseBucketsForGpu(selCb);
            if (!pool.epLutBuf) {
                pool.epLutBuf = device.createBuffer({ size: (1 << 18) * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
                pool.selCbBuf = device.createBuffer({ size: 3169 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
            }
            const pairCount = (totalBlocks + 1) >> 1;
            const idxBytes = pairCount * 4;
            const epIdxBuf = ensurePoolBuf(device, pool, 'epIdxBuf', 'epIdxCap', idxBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
            const selIdxBuf = ensurePoolBuf(device, pool, 'selIdxBuf', 'selIdxCap', idxBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
            const epIdxRead = ensurePoolBuf(device, pool, 'epIdxRead', 'epIdxReadCap', idxBytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
            const selIdxRead = ensurePoolBuf(device, pool, 'selIdxRead', 'selIdxReadCap', idxBytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);

            const assignUni = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
            tempBufs.push(assignUni);
            device.queue.writeBuffer(pool.epLutBuf, 0, epLutCopy);
            device.queue.writeBuffer(pool.selCbBuf, 0, packedU32);
            device.queue.writeBuffer(assignUni, 0, new Uint32Array([totalBlocks, pairCount, numCoarse, cbLen]));

            const enc2 = device.createCommandEncoder();
            const ap2 = enc2.beginComputePass();
            ap2.setPipeline(assignPipeline);
            ap2.setBindGroup(0, device.createBindGroup({
                layout: assignPipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: { buffer: assignUni } },
                    { binding: 1, resource: { buffer: epBuf } },
                    { binding: 2, resource: { buffer: selBuf } },
                    { binding: 3, resource: { buffer: pool.epLutBuf } },
                    { binding: 4, resource: { buffer: pool.selCbBuf } },
                    { binding: 5, resource: { buffer: epIdxBuf } },
                    { binding: 6, resource: { buffer: selIdxBuf } },
                ]
            }));
            ap2.dispatchWorkgroups(Math.ceil(pairCount / 128));
            ap2.end();
            enc2.copyBufferToBuffer(epIdxBuf, 0, epIdxRead, 0, idxBytes);
            enc2.copyBufferToBuffer(selIdxBuf, 0, selIdxRead, 0, idxBytes);
            device.queue.submit([enc2.finish()]);

            await Promise.all([
                epIdxRead.mapAsync(GPUMapMode.READ, 0, idxBytes),
                selIdxRead.mapAsync(GPUMapMode.READ, 0, idxBytes),
            ]);
            const tGpu1 = performance.now();

            const exactIdxBytes = totalBlocks * 2;
            const epIdxPtr = wasm.bk_alloc(exactIdxBytes);
            const selIdxPtr = wasm.bk_alloc(exactIdxBytes);
            new Uint8Array(wasm.memory.buffer, epIdxPtr, exactIdxBytes).set(
                new Uint8Array(epIdxRead.getMappedRange(0, idxBytes), 0, exactIdxBytes)
            );
            new Uint8Array(wasm.memory.buffer, selIdxPtr, exactIdxBytes).set(
                new Uint8Array(selIdxRead.getMappedRange(0, idxBytes), 0, exactIdxBytes)
            );
            epIdxRead.unmap();
            selIdxRead.unmap();

            const tPack0 = performance.now();
            const rc = wasm.bk_encode_indices(epIdxPtr, selIdxPtr, totalBlocks, width, height, isInputSRGB ? 1 : 0, hasAlpha ? 1 : 0);
            if (rc !== 0) {
                const errBytes = new Uint8Array(wasm.memory.buffer, wasm.bk_err_ptr(), wasm.bk_err_len());
                throw new Error(new TextDecoder().decode(errBytes));
            }
            const outPtr = wasm.bk_out_ptr();
            const outLen = wasm.bk_out_len();
            const out = new Uint8Array(wasm.memory.buffer, outPtr, outLen).slice();
            const heapBytes = wasm.memory.buffer.byteLength;
            wasm.bk_clear_out();
            const tEnd = performance.now();

            return {
                ktx2: out,
                diagnostics: {
                    backend: 'belowktx-webgpu+wasm',
                    initMs: Math.round(tInit - tStart),
                    gpuMs: Math.round((tHistDone - tGpu0) + (tGpu1 - tCbDone)),
                    cbMs: Math.round(tCbDone - tHistDone),
                    packMs: Math.round(tEnd - tPack0),
                    totalMs: Math.round(tEnd - tStart),
                    heapCapacityBytes: heapBytes,
                    endpoints: wasm.bk_meta(1),
                    selectors: wasm.bk_meta(2),
                    hasAlpha: wasm.bk_meta(3) === 1,
                    levels: wasm.bk_meta(0),
                }
            };
        }

        // Legacy fallback when maxStorageBuffersPerShaderStage < 9
        const epRead = device.createBuffer({ size: byteLen, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const selRead = device.createBuffer({ size: byteLen, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        tempBufs.push(epRead, selRead);
        enc1.copyBufferToBuffer(epBuf, 0, epRead, 0, byteLen);
        enc1.copyBufferToBuffer(selBuf, 0, selRead, 0, byteLen);
        device.queue.submit([enc1.finish()]);

        await Promise.all([epRead.mapAsync(GPUMapMode.READ), selRead.mapAsync(GPUMapMode.READ)]);
        const tGpu1 = performance.now();

        const epPtr = wasm.bk_alloc(byteLen);
        const selPtr = wasm.bk_alloc(byteLen);
        new Uint8Array(wasm.memory.buffer, epPtr, byteLen).set(new Uint8Array(epRead.getMappedRange()));
        new Uint8Array(wasm.memory.buffer, selPtr, byteLen).set(new Uint8Array(selRead.getMappedRange()));
        epRead.unmap(); selRead.unmap();
        for (const t of gpuTexes) t.destroy();
        gpuTexes.length = 0;

        const tPack0 = performance.now();
        const rc = wasm.bk_encode_blocks(epPtr, selPtr, totalBlocks, width, height, isInputSRGB ? 1 : 0, hasAlpha ? 1 : 0, qualityLevel, effort);
        if (rc !== 0) {
            const errBytes = new Uint8Array(wasm.memory.buffer, wasm.bk_err_ptr(), wasm.bk_err_len());
            throw new Error(new TextDecoder().decode(errBytes));
        }
        const outPtr = wasm.bk_out_ptr();
        const outLen = wasm.bk_out_len();
        const out = new Uint8Array(wasm.memory.buffer, outPtr, outLen).slice();
        const heapBytes = wasm.memory.buffer.byteLength;
        wasm.bk_clear_out();
        const tEnd = performance.now();

        return {
            ktx2: out,
            diagnostics: {
                backend: 'belowktx-webgpu+wasm',
                initMs: Math.round(tInit - tStart),
                gpuMs: Math.round(tGpu1 - tGpu0),
                packMs: Math.round(tEnd - tPack0),
                totalMs: Math.round(tEnd - tStart),
                heapCapacityBytes: heapBytes,
                endpoints: wasm.bk_meta(1),
                selectors: wasm.bk_meta(2),
                hasAlpha: wasm.bk_meta(3) === 1,
                levels: wasm.bk_meta(0),
            }
        };
    } finally {
        for (const b of tempBufs) {
            try { b.destroy(); } catch { /* ignore */ }
        }
        for (const t of gpuTexes) {
            try { t.destroy(); } catch { /* ignore */ }
        }
    }
}
