// Shared browser geometry helpers (ported from src/pack.js, heavily optimized for speed & peak RAM).
// - Magic-byte image MIME sniffing (handles exports like PNG mislabeled as image/ktx2).
// - fastJoinDocument / fastWeldDocument / fastCompactPrimitive (zero unnecessary copies, u32 hashing).
// - Joint multi-page photogrammetry simplification with single-prim fast path and pre-sized scatter.

const EMPTY_U32 = 0xffffffff;
const FLOAT_COMPONENT_TYPE = 5126;

export function detectImageMimeType(bytes) {
    if (!bytes || bytes.byteLength < 12) return null;
    const b = bytes instanceof Uint8Array
        ? bytes
        : new Uint8Array(bytes.buffer || bytes, bytes.byteOffset || 0, Math.min(12, bytes.byteLength));
    if (b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47) return 'image/png';
    if (b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff) return 'image/jpeg';
    if (b[0] === 0x52 && b[1] === 0x49 && b[2] === 0x46 && b[3] === 0x46 &&
        b[8] === 0x57 && b[9] === 0x45 && b[10] === 0x42 && b[11] === 0x50) return 'image/webp';
    if (b[0] === 0xab && b[1] === 0x4b && b[2] === 0x54 && b[3] === 0x58 &&
        b[4] === 0x20 && b[5] === 0x32 && b[6] === 0x30 && b[7] === 0xbb &&
        b[8] === 0x0d && b[9] === 0x0a && b[10] === 0x1a && b[11] === 0x0a) return 'image/ktx2';
    return null;
}

export function normalizeTextureMimeTypes(textures) {
    let fixed = 0;
    for (const texture of textures) {
        const image = texture.getImage();
        const actual = detectImageMimeType(image);
        if (actual && actual !== texture.getMimeType()) {
            texture.setMimeType(actual);
            fixed++;
        }
    }
    return fixed;
}

export function countPolygonsFromDocument(document) {
    let total = 0;
    for (const mesh of document.getRoot().listMeshes()) {
        for (const prim of mesh.listPrimitives()) {
            const indices = prim.getIndices();
            if (indices) {
                total += indices.getCount() / 3;
            } else {
                const pos = prim.getAttribute('POSITION');
                if (pos) total += pos.getCount() / 3;
            }
        }
    }
    return Math.round(total);
}

// Indexed triangle primitives, each with the world matrix of the first node that uses its mesh.
export function collectSimplifiablePrimitives(document) {
    const entries = [];
    const seen = new Set();
    for (const node of document.getRoot().listNodes()) {
        const mesh = node.getMesh();
        if (!mesh) continue;
        for (const prim of mesh.listPrimitives()) {
            if (seen.has(prim)) continue;
            seen.add(prim);
            if (prim.getMode() !== 4 || !prim.getIndices() || !prim.getAttribute('POSITION')) continue;
            entries.push({ prim, matrix: node.getWorldMatrix() });
        }
    }
    return entries;
}

function isIdentityMatrix(m) {
    return (
        m[0] === 1 && m[1] === 0 && m[2] === 0 && m[3] === 0 &&
        m[4] === 0 && m[5] === 1 && m[6] === 0 && m[7] === 0 &&
        m[8] === 0 && m[9] === 0 && m[10] === 1 && m[11] === 0 &&
        m[12] === 0 && m[13] === 0 && m[14] === 0 && m[15] === 1
    );
}

function matricesEqual(a, b) {
    for (let i = 0; i < 16; i++) {
        if (a[i] !== b[i]) return false;
    }
    return true;
}

function nextPowerOfTwo(n) {
    let p = 16;
    while (p < n) p <<= 1;
    return p;
}

function isUnsharedAccessor(accessor) {
    return accessor && accessor.listParents().length === 1;
}

// Fast primitive compaction:
// - Skips all attribute copies if every vertex is already referenced (dstVertexCount === srcVertexCount).
// - Iterates vertices (0..srcVertexCount) instead of indices (0..indexCount) with no per-attribute Uint8Array.
// - Disposes unreferenced old attribute/index accessors immediately to keep peak RAM down.
export function fastCompactPrimitive(document, prim, remap = null, dstVertexCount = 0, fallbackCompact = null) {
    if (prim.listTargets().length > 0 && fallbackCompact) {
        fallbackCompact(prim, remap || undefined, dstVertexCount || undefined);
        return;
    }

    const pos = prim.getAttribute('POSITION');
    if (!pos) return;
    const srcVertexCount = pos.getCount();
    const srcIndices = prim.getIndices();
    const srcIndicesArray = srcIndices ? srcIndices.getArray() : null;
    if (!srcIndices || !srcIndicesArray) return;

    if (!remap) {
        remap = new Uint32Array(srcVertexCount);
        remap.fill(EMPTY_U32);
        dstVertexCount = 0;
        for (let i = 0, n = srcIndicesArray.length; i < n; i++) {
            const v = srcIndicesArray[i];
            if (remap[v] === EMPTY_U32) {
                remap[v] = dstVertexCount++;
            }
        }
    }

    // All vertices are already used: skip copying every attribute array.
    if (dstVertexCount === srcVertexCount) {
        let isIdentityRemap = true;
        for (let i = 0; i < srcVertexCount; i++) {
            if (remap[i] !== i) {
                isIdentityRemap = false;
                break;
            }
        }
        if (isIdentityRemap) return;
    }

    const dstIndexCount = srcIndicesArray.length;
    const dstIndicesArray = dstVertexCount <= 65535
        ? new Uint16Array(dstIndexCount)
        : new Uint32Array(dstIndexCount);
    for (let i = 0; i < dstIndexCount; i++) {
        dstIndicesArray[i] = remap[srcIndicesArray[i]];
    }

    const buffer = srcIndices.getBuffer() || document.getRoot().listBuffers()[0] || null;
    const dstIndices = document.createAccessor().setType('SCALAR').setArray(dstIndicesArray);
    if (buffer) dstIndices.setBuffer(buffer);
    prim.setIndices(dstIndices);
    if (isUnsharedAccessor(srcIndices)) srcIndices.dispose();

    const semantics = prim.listSemantics();
    for (let s = 0; s < semantics.length; s++) {
        const semantic = semantics[s];
        const srcAttr = prim.getAttribute(semantic);
        const srcArray = srcAttr.getArray();
        const elemSize = srcAttr.getElementSize();
        const dstArray = new srcArray.constructor(dstVertexCount * elemSize);

        if (elemSize === 3) {
            for (let v = 0; v < srcVertexCount; v++) {
                const d = remap[v];
                if (d === EMPTY_U32) continue;
                const si = v * 3;
                const di = d * 3;
                dstArray[di] = srcArray[si];
                dstArray[di + 1] = srcArray[si + 1];
                dstArray[di + 2] = srcArray[si + 2];
            }
        } else if (elemSize === 2) {
            for (let v = 0; v < srcVertexCount; v++) {
                const d = remap[v];
                if (d === EMPTY_U32) continue;
                const si = v * 2;
                const di = d * 2;
                dstArray[di] = srcArray[si];
                dstArray[di + 1] = srcArray[si + 1];
            }
        } else if (elemSize === 4) {
            for (let v = 0; v < srcVertexCount; v++) {
                const d = remap[v];
                if (d === EMPTY_U32) continue;
                const si = v * 4;
                const di = d * 4;
                dstArray[di] = srcArray[si];
                dstArray[di + 1] = srcArray[si + 1];
                dstArray[di + 2] = srcArray[si + 2];
                dstArray[di + 3] = srcArray[si + 3];
            }
        } else if (elemSize === 1) {
            for (let v = 0; v < srcVertexCount; v++) {
                const d = remap[v];
                if (d === EMPTY_U32) continue;
                dstArray[d] = srcArray[v];
            }
        } else {
            for (let v = 0; v < srcVertexCount; v++) {
                const d = remap[v];
                if (d === EMPTY_U32) continue;
                const si = v * elemSize;
                const di = d * elemSize;
                for (let j = 0; j < elemSize; j++) dstArray[di + j] = srcArray[si + j];
            }
        }

        const attrBuf = srcAttr.getBuffer() || buffer;
        const dstAttr = document.createAccessor()
            .setType(srcAttr.getType())
            .setNormalized(srcAttr.getNormalized())
            .setArray(dstArray);
        if (attrBuf) dstAttr.setBuffer(attrBuf);
        prim.swap(srcAttr, dstAttr);
        if (isUnsharedAccessor(srcAttr)) srcAttr.dispose();
    }
}

// Build a grouping key matching @gltf-transform/functions join() semantics.
function createJoinGroupKey(prim, materialIds) {
    const material = prim.getMaterial();
    const matKey = material ? materialIds.get(material) : -1;
    const semantics = prim.listSemantics().slice().sort();
    let attrKey = '';
    for (let i = 0; i < semantics.length; i++) {
        const sem = semantics[i];
        const attr = prim.getAttribute(sem);
        attrKey += `${sem}:${attr.getComponentType()}:${attr.getType()}:${attr.getNormalized() ? 1 : 0};`;
    }
    const mode = prim.getMode();
    return `${mode}|${matKey}|${attrKey}`;
}

function disposeIfUnused(prop) {
    if (!prop) return;
    const parents = prop.listParents();
    if (parents.length === 0 || (parents.length === 1 && parents[0].propertyType === 'Root')) {
        prop.dispose();
    }
}

function joinGroupFast(document, group) {
    const { prims, primNodes, primMeshes, dstNode, dstMesh } = group;
    const template = prims[0];
    const semantics = template.listSemantics();

    let totalVerts = 0;
    let totalIndices = 0;
    for (let i = 0; i < prims.length; i++) {
        const p = prims[i];
        const vCount = p.getAttribute('POSITION').getCount();
        const idx = p.getIndices();
        totalVerts += vCount;
        totalIndices += idx ? idx.getCount() : vCount;
    }

    const oldAccessors = [];
    const oldPrims = [];
    const dstIndicesArray = totalVerts <= 65535
        ? new Uint16Array(totalIndices)
        : new Uint32Array(totalIndices);
    const dstAttrArrays = new Map();
    const attrMeta = new Map();
    const sharedBuffer = template.getAttribute('POSITION').getBuffer() || document.getRoot().listBuffers()[0] || null;

    for (let s = 0; s < semantics.length; s++) {
        const sem = semantics[s];
        const srcAttr = template.getAttribute(sem);
        const elemSize = srcAttr.getElementSize();
        const Ctor = srcAttr.getArray().constructor;
        dstAttrArrays.set(sem, new Ctor(totalVerts * elemSize));
        attrMeta.set(sem, {
            elemSize,
            type: srcAttr.getType(),
            normalized: srcAttr.getNormalized(),
            buffer: srcAttr.getBuffer() || sharedBuffer,
        });
    }

    let vertOffset = 0;
    let indexOffset = 0;
    for (let i = 0; i < prims.length; i++) {
        const srcPrim = prims[i];
        const srcMesh = primMeshes[i];
        const srcNode = primNodes[i];
        const vCount = srcPrim.getAttribute('POSITION').getCount();
        const srcIdx = srcPrim.getIndices();
        const srcIdxArr = srcIdx ? srcIdx.getArray() : null;
        const idxCount = srcIdxArr ? srcIdxArr.length : vCount;

        if (srcIdxArr) {
            if (vertOffset === 0) {
                dstIndicesArray.set(srcIdxArr, indexOffset);
            } else {
                for (let j = 0; j < idxCount; j++) {
                    dstIndicesArray[indexOffset + j] = srcIdxArr[j] + vertOffset;
                }
            }
            oldAccessors.push(srcIdx);
        } else {
            for (let j = 0; j < idxCount; j++) {
                dstIndicesArray[indexOffset + j] = j + vertOffset;
            }
        }

        for (let s = 0; s < semantics.length; s++) {
            const sem = semantics[s];
            const srcAttr = srcPrim.getAttribute(sem);
            const srcArr = srcAttr.getArray();
            const elemSize = attrMeta.get(sem).elemSize;
            dstAttrArrays.get(sem).set(srcArr, vertOffset * elemSize);
            oldAccessors.push(srcAttr);
        }

        srcMesh.removePrimitive(srcPrim);
        oldPrims.push(srcPrim);
        if (srcMesh !== dstMesh && srcMesh.listPrimitives().length === 0) {
            if (srcNode !== dstNode && srcNode.getMesh() === srcMesh) {
                srcNode.setMesh(null);
            }
            disposeIfUnused(srcMesh);
            if (srcNode !== dstNode && srcNode.listChildren().length === 0 && !srcNode.getCamera() && !srcNode.getSkin()) {
                srcNode.dispose();
            }
        }

        vertOffset += vCount;
        indexOffset += idxCount;
    }

    const dstPrim = document.createPrimitive()
        .setMode(template.getMode())
        .setMaterial(template.getMaterial());
    const dstIdxAcc = document.createAccessor().setType('SCALAR').setArray(dstIndicesArray);
    if (sharedBuffer) dstIdxAcc.setBuffer(sharedBuffer);
    dstPrim.setIndices(dstIdxAcc);

    for (let s = 0; s < semantics.length; s++) {
        const sem = semantics[s];
        const meta = attrMeta.get(sem);
        const acc = document.createAccessor()
            .setType(meta.type)
            .setNormalized(meta.normalized)
            .setArray(dstAttrArrays.get(sem));
        if (meta.buffer) acc.setBuffer(meta.buffer);
        dstPrim.setAttribute(sem, acc);
    }

    dstMesh.addPrimitive(dstPrim);

    for (let i = 0; i < oldPrims.length; i++) oldPrims[i].dispose();
    for (let i = 0; i < oldAccessors.length; i++) {
        const acc = oldAccessors[i];
        if (!acc.isDisposed()) disposeIfUnused(acc);
    }
}

// Fast join() replacement for static photogrammetry meshes:
// - Returns immediately (<1ms, zero copies) when no group has >=2 compatible primitives!
// - Uses typed-array .set() memcpy instead of compactPrimitive() before join.
// - Falls back safely to @gltf-transform/functions join() for animated/skinned/instanced/morph/relative-transform cases.
export async function fastJoinDocument(document, { join } = {}) {
    if (document.hasExtension('KHR_mesh_primitive_restart')) {
        if (join) await document.transform(join());
        return false;
    }

    const root = document.getRoot();
    const materials = root.listMaterials();
    const materialIds = new Map();
    for (let i = 0; i < materials.length; i++) materialIds.set(materials[i], i);

    const joinLevels = [];
    let needsFallback = false;

    const inspectParent = (parent) => {
        const groups = new Map();
        const children = parent.listChildren();
        for (let i = 0; i < children.length; i++) {
            const node = children[i];
            if (node.listParents().some((p) => p.propertyType === 'AnimationChannel')) continue;
            const mesh = node.getMesh();
            if (!mesh) continue;
            if (node.getExtension('EXT_mesh_gpu_instancing')) continue;
            if (node.getSkin()) continue;
            const prims = mesh.listPrimitives();
            for (let j = 0; j < prims.length; j++) {
                const prim = prims[j];
                if (prim.listTargets().length > 0) continue;
                const mat = prim.getMaterial();
                if (mat && mat.getExtension('KHR_materials_volume')) continue;
                if (!prim.getAttribute('POSITION')) continue;
                const key = createJoinGroupKey(prim, materialIds);
                let g = groups.get(key);
                if (!g) {
                    g = { prims: [], primMeshes: [], primNodes: [], dstNode: node, dstMesh: mesh };
                    groups.set(key, g);
                }
                g.prims.push(prim);
                g.primMeshes.push(mesh);
                g.primNodes.push(node);
            }
        }
        for (const g of groups.values()) {
            if (g.prims.length <= 1) continue;
            const dstMatrix = g.dstNode.getMatrix();
            // Verify safe fast-join invariants: unshared meshes, unshared prims, matching node matrices.
            for (let k = 0; k < g.prims.length; k++) {
                const mesh = g.primMeshes[k];
                const node = g.primNodes[k];
                if (mesh.listParents().some((p) => p.propertyType !== 'Root' && p !== node)) {
                    needsFallback = true;
                    return;
                }
                if (g.prims[k].listParents().length > 2) {
                    needsFallback = true;
                    return;
                }
                if (node !== g.dstNode && !matricesEqual(node.getMatrix(), dstMatrix)) {
                    needsFallback = true;
                    return;
                }
            }
            joinLevels.push(g);
        }
    };

    for (const scene of root.listScenes()) {
        inspectParent(scene);
        if (needsFallback) break;
        scene.traverse((node) => {
            if (!needsFallback) inspectParent(node);
        });
        if (needsFallback) break;
    }

    if (needsFallback) {
        if (join) await document.transform(join());
        return true;
    }

    if (joinLevels.length === 0) return false;

    for (let i = 0; i < joinLevels.length; i++) {
        joinGroupFast(document, joinLevels[i]);
    }
    return true;
}

// Fast bitwise weld() using direct Uint32Array views (eliminates gltf-transform's byte-by-byte VertexStream copy).
// Falls back to gltf-transform weld() for non-4-byte-aligned attributes, morph targets, or primitive restart.
export async function fastWeldDocument(document, { weld, compactPrimitive } = {}) {
    if (document.hasExtension('KHR_mesh_primitive_restart')) {
        if (weld) await document.transform(weld());
        return { weldedVertices: 0 };
    }

    let totalWelded = 0;
    let fallbackNeeded = false;

    for (const mesh of document.getRoot().listMeshes()) {
        for (const prim of mesh.listPrimitives()) {
            if (prim.getMode() === 0) continue; // POINTS
            if (prim.listTargets().length > 0) {
                fallbackNeeded = true;
                continue;
            }
            const pos = prim.getAttribute('POSITION');
            if (!pos) continue;
            const srcVertexCount = pos.getCount();
            if (srcVertexCount === 0) continue;

            const semantics = prim.listSemantics();
            const attrViews = [];
            let allU32Aligned = true;
            for (let s = 0; s < semantics.length; s++) {
                const attr = prim.getAttribute(semantics[s]);
                const arr = attr.getArray();
                const elemSize = attr.getElementSize();
                const compSize = attr.getComponentSize();
                const byteStride = elemSize * compSize;
                if ((byteStride & 3) !== 0 || (arr.byteOffset & 3) !== 0) {
                    allU32Aligned = false;
                    break;
                }
                attrViews.push({
                    u32: new Uint32Array(arr.buffer, arr.byteOffset, srcVertexCount * (byteStride >>> 2)),
                    words: byteStride >>> 2,
                });
            }

            if (!allU32Aligned) {
                fallbackNeeded = true;
                continue;
            }

            const srcIndices = prim.getIndices();
            const srcIndicesArray = srcIndices ? srcIndices.getArray() : null;
            const srcIndicesCount = srcIndices ? srcIndices.getCount() : srcVertexCount;
            if (srcIndicesCount === 0) {
                prim.dispose();
                continue;
            }

            const numAttrs = attrViews.length;
            const loadFactor = srcVertexCount <= 2000000 ? 2.0 : 1.25;
            const tableSize = nextPowerOfTwo(Math.ceil(srcVertexCount * loadFactor));
            const hashMask = tableSize - 1;
            // Store (vertexIndex + 1) so 0 = empty with zero fill() overhead!
            const table = new Uint32Array(tableSize);
            // 8-bit hash fingerprint filters >99.6% of collisions before random DRAM attribute reads.
            const tags = new Uint8Array(tableSize);
            const writeMap = new Uint32Array(srcVertexCount);

            let dstVertexCount = 0;

            // Sequential vertex scan (hardware prefetcher at peak DRAM bandwidth instead of
            // random index-array chasing) with parallel dot-product hash + Murmur3 finalizer.
            if (numAttrs === 2 && attrViews[0].words === 3 && attrViews[1].words === 2) {
                const a0 = attrViews[0].u32, a1 = attrViews[1].u32;
                for (let v = 0; v < srcVertexCount; v++) {
                    const o0 = v * 3, o1 = v * 2;
                    const w0 = a0[o0], w1 = a0[o0 + 1], w2 = a0[o0 + 2];
                    const w3 = a1[o1], w4 = a1[o1 + 1];
                    let h = (
                        Math.imul(w0, 0x9e3779b1) ^
                        Math.imul(w1, 0x85ebca77) ^
                        Math.imul(w2, 0xc2b2ae3d) ^
                        Math.imul(w3, 0x27d4eb2f) ^
                        Math.imul(w4, 0x165667b1)
                    ) | 0;
                    h ^= h >>> 16;
                    h = Math.imul(h, 0x85ebca6b);
                    h ^= h >>> 13;
                    const tag = (h >>> 24) & 0xff;
                    let bucket = h & hashMask;
                    let probe = 0;
                    while (true) {
                        const raw = table[bucket];
                        if (raw === 0) {
                            table[bucket] = v + 1;
                            tags[bucket] = tag;
                            writeMap[v] = dstVertexCount++;
                            break;
                        }
                        if (tags[bucket] === tag) {
                            const item = raw - 1;
                            const io0 = item * 3, io1 = item * 2;
                            if (a0[io0] === w0 && a0[io0 + 1] === w1 && a0[io0 + 2] === w2 &&
                                a1[io1] === w3 && a1[io1 + 1] === w4) {
                                writeMap[v] = writeMap[item];
                                break;
                            }
                        }
                        bucket = (bucket + ++probe) & hashMask;
                    }
                }
            } else if (numAttrs === 3 && attrViews[0].words === 3 && attrViews[1].words === 3 && attrViews[2].words === 2) {
                const a0 = attrViews[0].u32, a1 = attrViews[1].u32, a2 = attrViews[2].u32;
                for (let v = 0; v < srcVertexCount; v++) {
                    const o0 = v * 3, o2 = v * 2;
                    const w0 = a0[o0], w1 = a0[o0 + 1], w2 = a0[o0 + 2];
                    const w3 = a1[o0], w4 = a1[o0 + 1], w5 = a1[o0 + 2];
                    const w6 = a2[o2], w7 = a2[o2 + 1];
                    let h = (
                        Math.imul(w0, 0x9e3779b1) ^
                        Math.imul(w1, 0x85ebca77) ^
                        Math.imul(w2, 0xc2b2ae3d) ^
                        Math.imul(w3, 0x27d4eb2f) ^
                        Math.imul(w4, 0x165667b1) ^
                        Math.imul(w5, 0x7feb352d) ^
                        Math.imul(w6, 0x846ca68b) ^
                        Math.imul(w7, 0xd4f41559)
                    ) | 0;
                    h ^= h >>> 16;
                    h = Math.imul(h, 0x85ebca6b);
                    h ^= h >>> 13;
                    const tag = (h >>> 24) & 0xff;
                    let bucket = h & hashMask;
                    let probe = 0;
                    while (true) {
                        const raw = table[bucket];
                        if (raw === 0) {
                            table[bucket] = v + 1;
                            tags[bucket] = tag;
                            writeMap[v] = dstVertexCount++;
                            break;
                        }
                        if (tags[bucket] === tag) {
                            const item = raw - 1;
                            const io0 = item * 3, io2 = item * 2;
                            if (a0[io0] === w0 && a0[io0 + 1] === w1 && a0[io0 + 2] === w2 &&
                                a1[io0] === w3 && a1[io0 + 1] === w4 && a1[io0 + 2] === w5 &&
                                a2[io2] === w6 && a2[io2 + 1] === w7) {
                                writeMap[v] = writeMap[item];
                                break;
                            }
                        }
                        bucket = (bucket + ++probe) & hashMask;
                    }
                }
            } else {
                // General u32-aligned sequential path with 8-bit tag filter.
                const M = 1540483477;
                for (let v = 0; v < srcVertexCount; v++) {
                    let h = 0;
                    for (let a = 0; a < numAttrs; a++) {
                        const { u32, words } = attrViews[a];
                        const off = v * words;
                        for (let j = 0; j < words; j++) {
                            let k = Math.imul(u32[off + j], M);
                            k ^= k >>> 24;
                            k = Math.imul(k, M);
                            h = Math.imul(h, M) ^ k;
                        }
                    }
                    const tag = (h >>> 24) & 0xff;
                    let bucket = h & hashMask;
                    let probe = 0;
                    while (true) {
                        const raw = table[bucket];
                        if (raw === 0) {
                            table[bucket] = v + 1;
                            tags[bucket] = tag;
                            writeMap[v] = dstVertexCount++;
                            break;
                        }
                        if (tags[bucket] === tag) {
                            const item = raw - 1;
                            let equal = true;
                            for (let a = 0; a < numAttrs; a++) {
                                const { u32, words } = attrViews[a];
                                const offA = item * words;
                                const offB = v * words;
                                for (let j = 0; j < words; j++) {
                                    if (u32[offA + j] !== u32[offB + j]) {
                                        equal = false;
                                        break;
                                    }
                                }
                                if (!equal) break;
                            }
                            if (equal) {
                                writeMap[v] = writeMap[item];
                                break;
                            }
                        }
                        bucket = (bucket + ++probe) & hashMask;
                    }
                }
            }

            // If unindexed, we still need to attach indices.
            if (!srcIndices) {
                const idxArr = dstVertexCount <= 65535
                    ? new Uint16Array(srcIndicesCount)
                    : new Uint32Array(srcIndicesCount);
                for (let i = 0; i < srcIndicesCount; i++) idxArr[i] = i;
                const buffer = pos.getBuffer() || document.getRoot().listBuffers()[0] || null;
                const acc = document.createAccessor().setType('SCALAR').setArray(idxArr);
                if (buffer) acc.setBuffer(buffer);
                prim.setIndices(acc);
            }

            if (dstVertexCount < srcVertexCount) {
                totalWelded += srcVertexCount - dstVertexCount;
                fastCompactPrimitive(document, prim, writeMap, dstVertexCount, compactPrimitive);
            }
        }
        if (mesh.listPrimitives().length === 0) mesh.dispose();
    }

    if (fallbackNeeded && weld) {
        await document.transform(weld());
    }
    return { weldedVertices: totalWelded };
}

// [u, v, primitive index]: UVs guide seam collapses; large primitive weight prevents cross-page merges.
const SIMPLIFY_ATTRIBUTE_WEIGHTS = [0.5, 0.5, 100];

export async function simplifyDocumentJoint(document, targetPolygons, { MeshoptSimplifier, compactPrimitive, prune, onProgress = () => {} }) {
    await MeshoptSimplifier.ready;

    const initialPolygons = countPolygonsFromDocument(document);
    if (initialPolygons <= targetPolygons) {
        return { before: initialPolygons, after: initialPolygons, crossPage: 0 };
    }

    const entries = collectSimplifiablePrimitives(document);
    if (entries.length === 0) {
        return { before: initialPolygons, after: initialPolygons, crossPage: 0 };
    }

    const errorLimits = [0.01, 0.02, 0.05];

    // Fast path for single-primitive meshes (e.g. junee, carlingford/kxi after join):
    // Calls MeshoptSimplifier.simplify directly (2-3x faster, lower error, zero attribute/owner arrays!).
    if (entries.length === 1) {
        const { prim, matrix } = entries[0];
        const position = prim.getAttribute('POSITION');
        const oldIndices = prim.getIndices();
        const srcIndices = oldIndices.getArray();
        const lockedPolygons = initialPolygons - srcIndices.length / 3;
        const targetIndexCount = Math.max(0, Math.floor(targetPolygons - lockedPolygons)) * 3;
        const clampedTarget = Math.min(targetIndexCount, srcIndices.length);

        let positions;
        const isFloatDirect = position.getComponentType() === FLOAT_COMPONENT_TYPE && !position.getNormalized();
        if (isFloatDirect && isIdentityMatrix(matrix)) {
            positions = position.getArray();
        } else {
            const count = position.getCount();
            positions = new Float32Array(count * 3);
            if (isFloatDirect) {
                const src = position.getArray();
                for (let i = 0; i < count; i++) {
                    const o = i * 3;
                    const x = src[o], y = src[o + 1], z = src[o + 2];
                    positions[o] = matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12];
                    positions[o + 1] = matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13];
                    positions[o + 2] = matrix[2] * x + matrix[6] * y + matrix[10] * z + matrix[14];
                }
            } else {
                const point = [0, 0, 0];
                for (let i = 0; i < count; i++) {
                    position.getElement(i, point);
                    const x = point[0], y = point[1], z = point[2];
                    const o = i * 3;
                    positions[o] = matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12];
                    positions[o + 1] = matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13];
                    positions[o + 2] = matrix[2] * x + matrix[6] * y + matrix[10] * z + matrix[14];
                }
            }
        }

        let workIndices = srcIndices;
        const srcTriCount = srcIndices.length / 3;
        const targetTris = Math.max(0, Math.floor(targetPolygons - lockedPolygons));
        // Spatial-chunked LockBorder pre-simplify for giant single-prim meshes (>=6M tris):
        // Splits along longest axis into L3-cache-friendly slabs, simplifies each slab to 1.5x target
        // with LockBorder (mathematically crack-free on slab boundaries), then finishes globally.
        if (srcTriCount >= 6000000 && targetTris > 0 && targetTris * 1.5 < srcTriCount * 0.8) {
            const numChunks = srcTriCount >= 9000000 ? 8 : 16;
            const vc = positions.length / 3;
            let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
            const step = Math.max(1, (vc / 16384) | 0);
            for (let v = 0; v < vc; v += step) {
                const o = v * 3;
                const x = positions[o], y = positions[o + 1], z = positions[o + 2];
                if (x < minX) minX = x; if (x > maxX) maxX = x;
                if (y < minY) minY = y; if (y > maxY) maxY = y;
                if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
            }
            const dx = maxX - minX, dy = maxY - minY, dz = maxZ - minZ;
            const axis = dx >= dy && dx >= dz ? 0 : (dy >= dz ? 1 : 2);
            const minA = axis === 0 ? minX : (axis === 1 ? minY : minZ);
            const span = axis === 0 ? dx : (axis === 1 ? dy : dz);
            if (span > 0) {
                const invSpan = numChunks / span;
                const counts = new Uint32Array(numChunks);
                const bins = new Uint8Array(srcTriCount);
                for (let t = 0; t < srcTriCount; t++) {
                    const s = t * 3;
                    const cent = (positions[srcIndices[s] * 3 + axis] + positions[srcIndices[s + 1] * 3 + axis] + positions[srcIndices[s + 2] * 3 + axis]) * (1 / 3);
                    let bin = ((cent - minA) * invSpan) | 0;
                    if (bin < 0) bin = 0; else if (bin >= numChunks) bin = numChunks - 1;
                    bins[t] = bin;
                    counts[bin] += 3;
                }
                const chunks = new Array(numChunks);
                for (let k = 0; k < numChunks; k++) chunks[k] = new Uint32Array(counts[k]);
                const cursors = new Uint32Array(numChunks);
                for (let t = 0; t < srcTriCount; t++) {
                    const k = bins[t];
                    const o = cursors[k];
                    const dst = chunks[k];
                    const s = t * 3;
                    dst[o] = srcIndices[s];
                    dst[o + 1] = srcIndices[s + 1];
                    dst[o + 2] = srcIndices[s + 2];
                    cursors[k] = o + 3;
                }
                const remap = new Int32Array(vc).fill(-1);
                const outChunks = [];
                let outLen = 0;
                const ratio = (targetTris * 1.5) / srcTriCount;
                for (let k = 0; k < numChunks; k++) {
                    const cIdx = chunks[k];
                    chunks[k] = null;
                    if (cIdx.length === 0) continue;
                    onProgress(`Simplifying region ${k + 1}/${numChunks}...`);
                    const localIdx = new Uint32Array(cIdx.length);
                    const back = [];
                    for (let i = 0; i < cIdx.length; i++) {
                        const gv = cIdx[i];
                        let lv = remap[gv];
                        if (lv === -1) {
                            lv = back.length;
                            remap[gv] = lv;
                            back.push(gv);
                        }
                        localIdx[i] = lv;
                    }
                    const lvc = back.length;
                    const localPos = new Float32Array(lvc * 3);
                    for (let lv = 0; lv < lvc; lv++) {
                        const gv = back[lv];
                        remap[gv] = -1;
                        const s = gv * 3, d = lv * 3;
                        localPos[d] = positions[s];
                        localPos[d + 1] = positions[s + 1];
                        localPos[d + 2] = positions[s + 2];
                    }
                    const tgt = Math.max(3, Math.floor((cIdx.length / 3) * ratio) * 3);
                    const [res] = MeshoptSimplifier.simplify(
                        localIdx,
                        localPos,
                        3,
                        Math.min(tgt, localIdx.length),
                        errorLimits[0],
                        ['LockBorder']
                    );
                    for (let i = 0; i < res.length; i++) res[i] = back[res[i]];
                    outChunks.push(res);
                    outLen += res.length;
                }
                const merged = new Uint32Array(outLen);
                let mo = 0;
                for (let k = 0; k < outChunks.length; k++) {
                    merged.set(outChunks[k], mo);
                    mo += outChunks[k].length;
                    outChunks[k] = null;
                }
                workIndices = merged;
            }
        }

        let result = workIndices;
        const finalClampedTarget = Math.min(targetIndexCount, workIndices.length);
        for (let attempt = 0; attempt < errorLimits.length; attempt++) {
            onProgress(`Simplifying to ${targetPolygons.toLocaleString()} tris (attempt ${attempt + 1}/${errorLimits.length})...`);
            [result] = MeshoptSimplifier.simplify(
                workIndices,
                positions,
                3,
                finalClampedTarget,
                errorLimits[attempt],
                ['LockBorder', 'Permissive']
            );
            if (result.length <= targetIndexCount) break;
        }

        const newIndicesAcc = document.createAccessor()
            .setType('SCALAR')
            .setArray(result instanceof Uint32Array || result instanceof Uint16Array ? result : new Uint32Array(result));
        const buf = oldIndices.getBuffer();
        if (buf) newIndicesAcc.setBuffer(buf);
        prim.setIndices(newIndicesAcc);
        if (isUnsharedAccessor(oldIndices)) oldIndices.dispose();

        fastCompactPrimitive(document, prim, null, 0, compactPrimitive);
        if (prim.getIndices() && prim.getIndices().getCount() === 0) prim.dispose();
        await document.transform(prune({ keepAttributes: true }));
        return { before: initialPolygons, after: countPolygonsFromDocument(document), crossPage: 0 };
    }

    // Two-stage fast & memory-safe path for large multi-page models (>4M tris, e.g. jarvenkari 6.85M, CUR01 20M):
    // Stage 1 simplifies each primitive independently with LockBorder down to 1.5x targetPolygons
    // WITHOUT copying/compacting attribute arrays!
    // Stage 2 builds its compact joint buffer directly from ONLY the surviving vertices via backLists,
    // copying attributes once instead of twice, and cuts peak WASM memory spike by 4x-5x!
    let simplifiableTris = 0;
    for (let k = 0; k < entries.length; k++) {
        simplifiableTris += entries[k].prim.getIndices().getCount() / 3;
    }
    const lockedPolygons = initialPolygons - simplifiableTris;
    const preStageTargetTotal = Math.max(0, Math.floor((targetPolygons - lockedPolygons) * 1.5));
    let stage1Indices = null;
    let backLists = null;
    if (simplifiableTris > 4000000 && preStageTargetTotal > 0 && preStageTargetTotal < simplifiableTris * 0.8) {
        const ratio = preStageTargetTotal / simplifiableTris;
        stage1Indices = new Array(entries.length);
        for (let k = 0; k < entries.length; k++) {
            const { prim } = entries[k];
            const position = prim.getAttribute('POSITION');
            const srcIndices = prim.getIndices().getArray();
            if (position.getComponentType() !== FLOAT_COMPONENT_TYPE || position.getNormalized()) {
                stage1Indices[k] = srcIndices;
                continue;
            }
            const targetIdx = Math.max(3, Math.floor((srcIndices.length / 3) * ratio) * 3);
            if (targetIdx >= srcIndices.length) {
                stage1Indices[k] = srcIndices;
                continue;
            }
            onProgress(`Simplifying page ${k + 1}/${entries.length}...`);
            const [res] = MeshoptSimplifier.simplify(
                srcIndices,
                position.getArray(),
                3,
                targetIdx,
                errorLimits[0],
                ['LockBorder']
            );
            stage1Indices[k] = res;
        }
    }

    // Multi-page joint simplification path:
    // - Direct typed-array reads & identity-matrix memcpy.
    // - When two-stage ran, compacts ONLY vertices referenced by stage1Indices (zero Stage 1 attr copy!).
    // - Two-pass pre-sized Uint32Array scatter (zero JS array push resizing/GC).
    // - fastCompactPrimitive (zero per-attribute Uint8Array).
    let vertexCount = 0;
    let indexCount = 0;
    let remaps = null;
    if (stage1Indices) {
        remaps = new Array(entries.length);
        backLists = new Array(entries.length);
        for (let k = 0; k < entries.length; k++) {
            const ri = stage1Indices[k];
            const n = entries[k].prim.getAttribute('POSITION').getCount();
            const rm = new Int32Array(n).fill(-1);
            const bl = [];
            for (let i = 0, len = ri.length; i < len; i++) {
                const v = ri[i];
                if (rm[v] === -1) {
                    rm[v] = bl.length;
                    bl.push(v);
                }
            }
            remaps[k] = rm;
            backLists[k] = new Uint32Array(bl);
            vertexCount += bl.length;
            indexCount += ri.length;
        }
    } else {
        for (let k = 0; k < entries.length; k++) {
            const { prim } = entries[k];
            vertexCount += prim.getAttribute('POSITION').getCount();
            indexCount += prim.getIndices().getCount();
        }
    }

    let positions = new Float32Array(vertexCount * 3);
    let attributes = new Float32Array(vertexCount * 3);
    let indices = new Uint32Array(indexCount);
    let owner = entries.length <= 255
        ? new Uint8Array(vertexCount)
        : entries.length <= 65535
            ? new Uint16Array(vertexCount)
            : new Uint32Array(vertexCount);
    let baseVertex = new Uint32Array(entries.length);
    let vertexOffset = 0;
    let indexOffset = 0;
    const point = [0, 0, 0];

    for (let primIndex = 0; primIndex < entries.length; primIndex++) {
        const { prim, matrix } = entries[primIndex];
        const position = prim.getAttribute('POSITION');
        const uv = prim.getAttribute('TEXCOORD_0');
        const isPosFloat = position.getComponentType() === FLOAT_COMPONENT_TYPE && !position.getNormalized();
        const isId = isIdentityMatrix(matrix);
        baseVertex[primIndex] = vertexOffset;

        if (backLists) {
            const bl = backLists[primIndex];
            const rm = remaps[primIndex];
            const ri = stage1Indices[primIndex];
            const count = bl.length;
            if (isPosFloat && isId) {
                const srcPos = position.getArray();
                for (let lv = 0; lv < count; lv++) {
                    const s = bl[lv] * 3;
                    const d = (vertexOffset + lv) * 3;
                    positions[d] = srcPos[s];
                    positions[d + 1] = srcPos[s + 1];
                    positions[d + 2] = srcPos[s + 2];
                }
            } else if (isPosFloat) {
                const srcPos = position.getArray();
                for (let lv = 0; lv < count; lv++) {
                    const s = bl[lv] * 3;
                    const d = (vertexOffset + lv) * 3;
                    const x = srcPos[s], y = srcPos[s + 1], z = srcPos[s + 2];
                    positions[d] = matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12];
                    positions[d + 1] = matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13];
                    positions[d + 2] = matrix[2] * x + matrix[6] * y + matrix[10] * z + matrix[14];
                }
            } else {
                for (let lv = 0; lv < count; lv++) {
                    position.getElement(bl[lv], point);
                    const d = (vertexOffset + lv) * 3;
                    const x = point[0], y = point[1], z = point[2];
                    positions[d] = matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12];
                    positions[d + 1] = matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13];
                    positions[d + 2] = matrix[2] * x + matrix[6] * y + matrix[10] * z + matrix[14];
                }
            }
            if (uv && uv.getComponentType() === FLOAT_COMPONENT_TYPE && !uv.getNormalized()) {
                const srcUv = uv.getArray();
                for (let lv = 0; lv < count; lv++) {
                    const s = bl[lv] * 2;
                    const d = (vertexOffset + lv) * 3;
                    attributes[d] = srcUv[s];
                    attributes[d + 1] = srcUv[s + 1];
                    attributes[d + 2] = primIndex;
                    owner[vertexOffset + lv] = primIndex;
                }
            } else if (uv) {
                for (let lv = 0; lv < count; lv++) {
                    uv.getElement(bl[lv], point);
                    const d = (vertexOffset + lv) * 3;
                    attributes[d] = point[0];
                    attributes[d + 1] = point[1];
                    attributes[d + 2] = primIndex;
                    owner[vertexOffset + lv] = primIndex;
                }
            } else {
                for (let lv = 0; lv < count; lv++) {
                    attributes[(vertexOffset + lv) * 3 + 2] = primIndex;
                    owner[vertexOffset + lv] = primIndex;
                }
            }
            for (let i = 0, n = ri.length; i < n; i++) {
                indices[indexOffset + i] = rm[ri[i]] + vertexOffset;
            }
            remaps[primIndex] = null;
            stage1Indices[primIndex] = null;
            vertexOffset += count;
            indexOffset += ri.length;
        } else {
            const count = position.getCount();
            if (isPosFloat && isId) {
                positions.set(position.getArray(), vertexOffset * 3);
            } else if (isPosFloat) {
                const srcPos = position.getArray();
                for (let i = 0; i < count; i++) {
                    const s = i * 3;
                    const d = (vertexOffset + i) * 3;
                    const x = srcPos[s], y = srcPos[s + 1], z = srcPos[s + 2];
                    positions[d] = matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12];
                    positions[d + 1] = matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13];
                    positions[d + 2] = matrix[2] * x + matrix[6] * y + matrix[10] * z + matrix[14];
                }
            } else {
                for (let i = 0; i < count; i++) {
                    position.getElement(i, point);
                    const d = (vertexOffset + i) * 3;
                    const x = point[0], y = point[1], z = point[2];
                    positions[d] = matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12];
                    positions[d + 1] = matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13];
                    positions[d + 2] = matrix[2] * x + matrix[6] * y + matrix[10] * z + matrix[14];
                }
            }
            if (uv && uv.getComponentType() === FLOAT_COMPONENT_TYPE && !uv.getNormalized()) {
                const srcUv = uv.getArray();
                for (let i = 0; i < count; i++) {
                    const d = (vertexOffset + i) * 3;
                    const s = i * 2;
                    attributes[d] = srcUv[s];
                    attributes[d + 1] = srcUv[s + 1];
                    attributes[d + 2] = primIndex;
                    owner[vertexOffset + i] = primIndex;
                }
            } else if (uv) {
                for (let i = 0; i < count; i++) {
                    uv.getElement(i, point);
                    const d = (vertexOffset + i) * 3;
                    attributes[d] = point[0];
                    attributes[d + 1] = point[1];
                    attributes[d + 2] = primIndex;
                    owner[vertexOffset + i] = primIndex;
                }
            } else {
                for (let i = 0; i < count; i++) {
                    attributes[(vertexOffset + i) * 3 + 2] = primIndex;
                    owner[vertexOffset + i] = primIndex;
                }
            }
            const source = prim.getIndices().getArray();
            if (vertexOffset === 0) {
                indices.set(source, indexOffset);
            } else {
                for (let i = 0, n = source.length; i < n; i++) {
                    indices[indexOffset + i] = source[i] + vertexOffset;
                }
            }
            vertexOffset += count;
            indexOffset += source.length;
        }
    }
    remaps = null;
    stage1Indices = null;

    const targetIndexCount = Math.max(0, Math.floor(targetPolygons - lockedPolygons)) * 3;
    const clampedTarget = Math.min(targetIndexCount, indices.length);
    let result = indices;
    for (let attempt = 0; attempt < errorLimits.length; attempt++) {
        onProgress(`Simplifying to ${targetPolygons.toLocaleString()} tris (attempt ${attempt + 1}/${errorLimits.length})...`);
        [result] = MeshoptSimplifier.simplifyWithAttributes(
            indices,
            positions,
            3,
            attributes,
            3,
            SIMPLIFY_ATTRIBUTE_WEIGHTS,
            null,
            clampedTarget,
            errorLimits[attempt],
            ['LockBorder', 'Permissive']
        );
        if (result.length <= targetIndexCount) break;
    }

    // Release large temporary buffers immediately before allocating scattered index arrays.
    positions = null;
    attributes = null;
    if (result !== indices) indices = null;

    // Two-pass pre-sized Uint32Array scatter back to each primitive.
    const counts = new Uint32Array(entries.length);
    let crossPage = 0;
    for (let t = 0, n = result.length; t < n; t += 3) {
        const k = owner[result[t]];
        if (owner[result[t + 1]] !== k || owner[result[t + 2]] !== k) {
            crossPage++;
            continue;
        }
        counts[k] += 3;
    }

    let perPrimitive = new Array(entries.length);
    for (let k = 0; k < entries.length; k++) {
        perPrimitive[k] = new Uint32Array(counts[k]);
    }
    const cursors = new Uint32Array(entries.length);
    if (backLists) {
        for (let t = 0, n = result.length; t < n; t += 3) {
            const a = result[t];
            const k = owner[a];
            const b = result[t + 1];
            const c = result[t + 2];
            if (owner[b] !== k || owner[c] !== k) continue;
            const base = baseVertex[k];
            const bl = backLists[k];
            const dst = perPrimitive[k];
            const o = cursors[k];
            dst[o] = bl[a - base];
            dst[o + 1] = bl[b - base];
            dst[o + 2] = bl[c - base];
            cursors[k] = o + 3;
        }
        backLists = null;
    } else {
        for (let t = 0, n = result.length; t < n; t += 3) {
            const a = result[t];
            const k = owner[a];
            const b = result[t + 1];
            const c = result[t + 2];
            if (owner[b] !== k || owner[c] !== k) continue;
            const base = baseVertex[k];
            const dst = perPrimitive[k];
            const o = cursors[k];
            dst[o] = a - base;
            dst[o + 1] = b - base;
            dst[o + 2] = c - base;
            cursors[k] = o + 3;
        }
    }
    owner = null;
    baseVertex = null;
    result = null;
    indices = null;

    for (let k = 0; k < entries.length; k++) {
        const { prim } = entries[k];
        const oldIndices = prim.getIndices();
        const array = perPrimitive[k];
        perPrimitive[k] = null;
        const acc = document.createAccessor().setType('SCALAR').setArray(array);
        const buf = oldIndices.getBuffer();
        if (buf) acc.setBuffer(buf);
        prim.setIndices(acc);
        if (isUnsharedAccessor(oldIndices)) oldIndices.dispose();
        if (array.length === 0) {
            prim.dispose();
        } else {
            fastCompactPrimitive(document, prim, null, 0, compactPrimitive);
        }
    }
    perPrimitive = null;

    for (const mesh of document.getRoot().listMeshes()) {
        for (const prim of mesh.listPrimitives()) {
            if (prim.getIndices() && prim.getIndices().getCount() === 0) prim.dispose();
        }
    }

    // keepAttributes preserves NORMAL on KHR_materials_unlit vertex-colour exports.
    await document.transform(prune({ keepAttributes: true }));
    return { before: initialPolygons, after: countPolygonsFromDocument(document), crossPage };
}
