import assert from 'node:assert/strict';
import test from 'node:test';
import { Document } from '@gltf-transform/core';
import { KHRMaterialsUnlit } from '@gltf-transform/extensions';
import { simplifyDocument } from '../src/pack.js';

// A smooth terrain split into two primitives by an interleaved patchwork, the
// way photogrammetry exports split meshes by texture page.
function patchworkTerrain(size = 160, patch = 8) {
  const document = new Document();
  const buffer = document.createBuffer();
  const mesh = document.createMesh();
  const height = (x, y) => Math.sin(x * 0.05) * 2 + Math.cos(y * 0.07) * 1.5;
  for (let page = 0; page < 2; page++) {
    const positions = [];
    const uvs = [];
    const indices = [];
    const vertexIds = new Map();
    const vertex = (x, y) => {
      const key = x * 100000 + y;
      if (!vertexIds.has(key)) {
        vertexIds.set(key, positions.length / 3);
        positions.push(x, height(x, y), y);
        uvs.push(x / size, y / size);
      }
      return vertexIds.get(key);
    };
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        if (((Math.floor(x / patch) + Math.floor(y / patch)) % 2) !== page) continue;
        const a = vertex(x, y), b = vertex(x + 1, y), c = vertex(x, y + 1), d = vertex(x + 1, y + 1);
        indices.push(a, c, b, b, c, d);
      }
    }
    const prim = document.createPrimitive()
      .setAttribute('POSITION', document.createAccessor().setType('VEC3').setArray(new Float32Array(positions)).setBuffer(buffer))
      .setAttribute('TEXCOORD_0', document.createAccessor().setType('VEC2').setArray(new Float32Array(uvs)).setBuffer(buffer))
      .setIndices(document.createAccessor().setType('SCALAR').setArray(new Uint32Array(indices)).setBuffer(buffer))
      .setMaterial(document.createMaterial(`page-${page}`).setBaseColorFactor([page, 1 - page, 0, 1]));
    mesh.addPrimitive(prim);
  }
  document.createScene().addChild(document.createNode().setMesh(mesh));
  return document;
}

// Open edges after welding by position across all primitives: cracks between
// texture pages show up here; the terrain's own outline does not change.
function openEdgeCount(document) {
  const ids = new Map();
  const edges = new Map();
  for (const prim of document.getRoot().listMeshes().flatMap((mesh) => mesh.listPrimitives())) {
    const position = prim.getAttribute('POSITION').getArray();
    const index = prim.getIndices().getArray();
    const id = (i) => {
      const key = `${position[i * 3]},${position[i * 3 + 1]},${position[i * 3 + 2]}`;
      if (!ids.has(key)) ids.set(key, ids.size);
      return ids.get(key);
    };
    for (let t = 0; t < index.length; t += 3) {
      const v = [id(index[t]), id(index[t + 1]), id(index[t + 2])];
      for (let e = 0; e < 3; e++) {
        const a = Math.min(v[e], v[(e + 1) % 3]);
        const b = Math.max(v[e], v[(e + 1) % 3]);
        edges.set(`${a}:${b}`, (edges.get(`${a}:${b}`) || 0) + 1);
      }
    }
  }
  return [...edges.values()].filter((count) => count === 1).length;
}

test('interleaved texture pages simplify to the target without cracks', async () => {
  const document = patchworkTerrain();
  const outlineBefore = openEdgeCount(document);
  const target = 5000;
  const result = await simplifyDocument(document, target);
  assert.equal(result.before, 160 * 160 * 2);
  assert.ok(result.after <= target, `expected at most ${target} polygons, got ${result.after}`);
  assert.equal(result.crossPage, 0, 'no triangle may span two texture pages');
  assert.ok(openEdgeCount(document) <= outlineBefore, 'simplification must not open cracks between pages');
  assert.equal(document.getRoot().listMeshes()[0].listPrimitives().length, 2);
});

// Sketchfab vertex-colour exports are unlit, and prune() drops NORMAL from unlit
// primitives by default. Below.js lights every model, so it would rebuild
// normals from the simplified mesh and show stripes.
test('unlit vertex-colour primitives keep NORMAL after simplification', async () => {
  const document = new Document();
  const buffer = document.createBuffer();
  const size = 80;
  const positions = [];
  const normals = [];
  const colors = [];
  const indices = [];
  for (let y = 0; y <= size; y++) {
    for (let x = 0; x <= size; x++) {
      positions.push(x, Math.sin(x * 0.1) * 2, y);
      const slope = Math.cos(x * 0.1) * 0.2;
      const length = Math.hypot(slope, 1);
      normals.push(-slope / length, 1 / length, 0);
      colors.push(x / size, y / size, 0.5);
    }
  }
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const a = y * (size + 1) + x;
      const b = a + 1;
      const c = a + size + 1;
      const d = c + 1;
      indices.push(a, c, b, b, c, d);
    }
  }
  const unlit = document.createExtension(KHRMaterialsUnlit);
  const material = document.createMaterial('vertex-colour').setExtension('KHR_materials_unlit', unlit.createUnlit());
  const prim = document.createPrimitive()
    .setAttribute('POSITION', document.createAccessor().setType('VEC3').setArray(new Float32Array(positions)).setBuffer(buffer))
    .setAttribute('NORMAL', document.createAccessor().setType('VEC3').setArray(new Float32Array(normals)).setBuffer(buffer))
    .setAttribute('COLOR_0', document.createAccessor().setType('VEC3').setArray(new Float32Array(colors)).setBuffer(buffer))
    .setIndices(document.createAccessor().setType('SCALAR').setArray(new Uint32Array(indices)).setBuffer(buffer))
    .setMaterial(material);
  document.createScene().addChild(document.createNode().setMesh(document.createMesh().addPrimitive(prim)));

  const result = await simplifyDocument(document, 2000);
  assert.ok(result.after <= 2000, `expected at most 2000 polygons, got ${result.after}`);
  const [simplified] = document.getRoot().listMeshes()[0].listPrimitives();
  assert.ok(simplified.getMaterial().getExtension('KHR_materials_unlit'), 'material must stay unlit');
  const normal = simplified.getAttribute('NORMAL');
  assert.ok(normal, 'NORMAL must survive simplification of an unlit primitive');
  assert.equal(normal.getCount(), simplified.getAttribute('POSITION').getCount());
  assert.ok(simplified.getAttribute('COLOR_0'), 'COLOR_0 must survive');
});
