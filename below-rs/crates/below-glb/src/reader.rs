//! Zero-copy GLB 2.0 parser with full glTF 2.0 scene graph, accessor, material, and extension hooks.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::json::{parse_json, JsonValue};
use crate::math::Mat4;
use crate::types::{
    sniff_image_mime, AlphaMode, GlbError, ImageData, Material, MeshPrim, NormalTextureInfo,
    OcclusionTextureInfo, PbrMetallicRoughness, Sampler, Scene, Texture, TextureInfo,
    TextureTransform,
};

pub const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
pub const GLB_VERSION: u32 = 2;
pub const CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
pub const CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"

/// Zero-copy slice view into a GLB binary's JSON and BIN chunks.
#[derive(Debug, Clone, Copy)]
pub struct GlbChunks<'a> {
    pub json: &'a [u8],
    pub bin: &'a [u8],
}

/// Parse the 12-byte GLB header and slice the JSON and optional BIN chunks without copying.
pub fn parse_glb_chunks(bytes: &[u8]) -> Result<GlbChunks<'_>, GlbError> {
    if bytes.len() < 20 {
        return Err(GlbError::InvalidHeader(format!(
            "GLB too short ({} bytes)",
            bytes.len()
        )));
    }
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if magic != GLB_MAGIC {
        return Err(GlbError::InvalidHeader(format!(
            "invalid magic 0x{:08x}, expected 0x{:08x}",
            magic, GLB_MAGIC
        )));
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != GLB_VERSION {
        return Err(GlbError::InvalidHeader(format!(
            "unsupported GLB version {}",
            version
        )));
    }
    let total_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let effective_len = total_len.min(bytes.len());

    let mut offset = 12usize;
    let mut json_slice: Option<&[u8]> = None;
    let mut bin_slice: &[u8] = &[];

    while offset + 8 <= effective_len {
        let chunk_len = u32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ]) as usize;
        let chunk_type = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]);
        offset += 8;
        if offset + chunk_len > effective_len {
            return Err(GlbError::InvalidChunk(format!(
                "chunk 0x{:08x} extends past end of file ({} + {} > {})",
                chunk_type, offset, chunk_len, effective_len
            )));
        }
        let data = &bytes[offset..offset + chunk_len];
        match chunk_type {
            CHUNK_JSON if json_slice.is_none() => json_slice = Some(data),
            CHUNK_BIN if bin_slice.is_empty() => bin_slice = data,
            _ => {}
        }
        offset += chunk_len;
    }

    let json = json_slice.ok_or_else(|| GlbError::InvalidChunk("missing JSON chunk".into()))?;
    Ok(GlbChunks {
        json,
        bin: bin_slice,
    })
}

/// Metadata extracted from a `bufferView.extensions.EXT_meshopt_compression` object.
#[derive(Debug, Clone)]
pub struct MeshoptBufferViewInfo {
    pub buffer: usize,
    pub byte_offset: usize,
    pub byte_length: usize,
    pub byte_stride: usize,
    pub count: usize,
    pub mode: String,
    pub filter: Option<String>,
}

/// Metadata extracted from a `primitive.extensions.KHR_draco_mesh_compression` object.
#[derive(Debug, Clone)]
pub struct DracoPrimitiveInfo {
    pub buffer_view: usize,
    pub byte_offset: usize,
    pub byte_length: usize,
    pub attributes: Vec<(String, u32)>,
    pub material_idx: usize,
}

/// Optional decoder callbacks for compressed glTF extensions (`EXT_meshopt_compression`, `KHR_draco_mesh_compression`).
pub struct ReadHooks<'a> {
    pub decode_meshopt: Option<&'a (dyn Fn(&MeshoptBufferViewInfo, &[u8]) -> Result<Vec<u8>, GlbError> + Sync)>,
    pub decode_draco: Option<&'a (dyn Fn(&DracoPrimitiveInfo, &[u8]) -> Result<MeshPrim, GlbError> + Sync)>,
}

impl<'a> Default for ReadHooks<'a> {
    fn default() -> Self {
        Self {
            decode_meshopt: None,
            decode_draco: None,
        }
    }
}

/// Read a GLB file from disk into a flat `Scene`.
pub fn read_glb_file(path: &Path) -> Result<Scene, GlbError> {
    let mut file = File::open(path)?;
    let meta = file.metadata()?;
    let mut buf = Vec::with_capacity(meta.len() as usize);
    file.read_to_end(&mut buf)?;
    read_glb(&buf)
}

/// Read a GLB from an in-memory byte slice into a flat `Scene`.
pub fn read_glb(bytes: &[u8]) -> Result<Scene, GlbError> {
    read_glb_with_hooks(bytes, &ReadHooks::default())
}

/// Read a GLB with optional extension decoder hooks (`EXT_meshopt_compression` / `KHR_draco_mesh_compression`).
pub fn read_glb_with_hooks(bytes: &[u8], hooks: &ReadHooks<'_>) -> Result<Scene, GlbError> {
    let chunks = parse_glb_chunks(bytes)?;
    let root = parse_json(chunks.json).map_err(|e| GlbError::InvalidJson(e.to_string()))?;

    let asset = root.get("asset");
    let asset_copyright = asset
        .and_then(|a| a.get_str("copyright"))
        .map(|s| s.to_owned());
    let asset_extras = asset.and_then(|a| a.get("extras")).cloned();
    let asset_generator = root
        .get("asset")
        .and_then(|a| a.get_str("generator"))
        .map(|s| s.to_owned());

    // 1. Parse bufferViews & decode any EXT_meshopt_compression views
    let bv_json = root.get_array("bufferViews").unwrap_or(&[]);
    let mut raw_bvs = Vec::with_capacity(bv_json.len());
    let mut decoded_meshopt_bvs: Vec<Option<Vec<u8>>> = vec![None; bv_json.len()];

    struct RawBufferView {
        byte_offset: usize,
        byte_length: usize,
        byte_stride: Option<usize>,
        meshopt: Option<MeshoptBufferViewInfo>,
    }

    for bv in bv_json {
        let byte_offset = bv.get_usize("byteOffset").unwrap_or(0);
        let byte_length = bv.get_usize("byteLength").unwrap_or(0);
        let byte_stride = bv.get_usize("byteStride");
        let meshopt = bv
            .get("extensions")
            .and_then(|e| e.get("EXT_meshopt_compression"))
            .map(|m| MeshoptBufferViewInfo {
                buffer: m.get_usize("buffer").unwrap_or(0),
                byte_offset: m.get_usize("byteOffset").unwrap_or(0),
                byte_length: m.get_usize("byteLength").unwrap_or(0),
                byte_stride: m.get_usize("byteStride").unwrap_or(0),
                count: m.get_usize("count").unwrap_or(0),
                mode: m.get_str("mode").unwrap_or("ATTRIBUTES").to_owned(),
                filter: m.get_str("filter").map(|s| s.to_owned()),
            });
        raw_bvs.push(RawBufferView {
            byte_offset,
            byte_length,
            byte_stride,
            meshopt,
        });
    }

    // Decode EXT_meshopt_compression bufferViews if present
    let meshopt_indices: Vec<usize> = raw_bvs
        .iter()
        .enumerate()
        .filter_map(|(i, bv)| bv.meshopt.as_ref().map(|_| i))
        .collect();

    if !meshopt_indices.is_empty() {
        let decoder = hooks.decode_meshopt.ok_or_else(|| {
            GlbError::UnsupportedExtension(
                "EXT_meshopt_compression requires decode_meshopt hook (use below_meshopt::read_glb)"
                    .into(),
            )
        })?;
        #[cfg(not(target_arch = "wasm32"))]
        {
            if meshopt_indices.len() > 1 {
                let mut results: Vec<Result<(usize, Vec<u8>), GlbError>> = Vec::new();
                std::thread::scope(|s| {
                    let handles: Vec<_> = meshopt_indices
                        .iter()
                        .map(|&idx| {
                            let info = raw_bvs[idx].meshopt.as_ref().unwrap();
                            let bin = chunks.bin;
                            s.spawn(move || {
                                let end = info.byte_offset.saturating_add(info.byte_length);
                                if end > bin.len() {
                                    return Err(GlbError::InvalidGltf(
                                        "meshopt bufferView out of BIN bounds".into(),
                                    ));
                                }
                                let src = &bin[info.byte_offset..end];
                                let dec = decoder(info, src)?;
                                Ok((idx, dec))
                            })
                        })
                        .collect();
                    for h in handles {
                        results.push(h.join().unwrap());
                    }
                });
                for r in results {
                    let (idx, dec) = r?;
                    decoded_meshopt_bvs[idx] = Some(dec);
                }
            } else {
                let idx = meshopt_indices[0];
                let info = raw_bvs[idx].meshopt.as_ref().unwrap();
                let end = info.byte_offset.saturating_add(info.byte_length);
                if end > chunks.bin.len() {
                    return Err(GlbError::InvalidGltf(
                        "meshopt bufferView out of BIN bounds".into(),
                    ));
                }
                decoded_meshopt_bvs[idx] = Some(decoder(info, &chunks.bin[info.byte_offset..end])?);
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            for &idx in &meshopt_indices {
                let info = raw_bvs[idx].meshopt.as_ref().unwrap();
                let end = info.byte_offset.saturating_add(info.byte_length);
                if end > chunks.bin.len() {
                    return Err(GlbError::InvalidGltf(
                        "meshopt bufferView out of BIN bounds".into(),
                    ));
                }
                decoded_meshopt_bvs[idx] = Some(decoder(info, &chunks.bin[info.byte_offset..end])?);
            }
        }
    }

    let get_bv_slice = |bv_idx: usize| -> Result<(&[u8], Option<usize>), GlbError> {
        let bv = raw_bvs.get(bv_idx).ok_or_else(|| {
            GlbError::InvalidGltf(format!("bufferView {} out of range", bv_idx))
        })?;
        if let Some(ref dec) = decoded_meshopt_bvs[bv_idx] {
            return Ok((dec.as_slice(), bv.byte_stride));
        }
        let end = bv.byte_offset.saturating_add(bv.byte_length);
        if end > chunks.bin.len() {
            return Err(GlbError::InvalidGltf(format!(
                "bufferView {} ({}..{}) exceeds BIN length {}",
                bv_idx,
                bv.byte_offset,
                end,
                chunks.bin.len()
            )));
        }
        Ok((&chunks.bin[bv.byte_offset..end], bv.byte_stride))
    };

    // 2. Parse samplers, images, textures, materials
    let samplers = parse_samplers(root.get_array("samplers").unwrap_or(&[]));
    let images = parse_images(root.get_array("images").unwrap_or(&[]), &get_bv_slice)?;
    let textures = parse_textures(root.get_array("textures").unwrap_or(&[]))?;
    let mut materials = parse_materials(root.get_array("materials").unwrap_or(&[]));

    // 3. Parse accessors metadata
    let acc_json = root.get_array("accessors").unwrap_or(&[]);
    let mut accessors = Vec::with_capacity(acc_json.len());
    for acc in acc_json {
        accessors.push(RawAccessor {
            buffer_view: acc.get_usize("bufferView"),
            byte_offset: acc.get_usize("byteOffset").unwrap_or(0),
            component_type: acc.get_u32("componentType").unwrap_or(5126),
            normalized: acc.get_bool("normalized").unwrap_or(false),
            count: acc.get_usize("count").unwrap_or(0),
            acc_type: acc.get_str("type").unwrap_or("SCALAR").to_owned(),
        });
    }

    // 4. Traverse scene graph to collect (mesh_idx, world_matrix) instances
    let nodes_json = root.get_array("nodes").unwrap_or(&[]);
    let mut mesh_instances: Vec<(usize, Mat4)> = Vec::new();
    if !nodes_json.is_empty() {
        let root_nodes = collect_root_nodes(&root, nodes_json);
        for &node_idx in &root_nodes {
            traverse_node(node_idx, &Mat4::IDENTITY, nodes_json, &mut mesh_instances);
        }
    } else if let Some(meshes) = root.get_array("meshes") {
        for i in 0..meshes.len() {
            mesh_instances.push((i, Mat4::IDENTITY));
        }
    }

    let viewer_centre = viewer_centre(&root, acc_json, &mesh_instances);

    // 5. Collect primitive decode tasks
    let meshes_json = root.get_array("meshes").unwrap_or(&[]);
    struct PrimTask<'a> {
        prim_json: &'a JsonValue,
        world: Mat4,
        material_idx: usize,
    }

    let mut default_material_idx: Option<usize> = None;
    let mut tasks: Vec<PrimTask<'_>> = Vec::new();

    for &(mesh_idx, world) in &mesh_instances {
        let mesh = meshes_json.get(mesh_idx).ok_or_else(|| {
            GlbError::InvalidGltf(format!("mesh {} out of range", mesh_idx))
        })?;
        let prims = mesh.get_array("primitives").unwrap_or(&[]);
        for prim in prims {
            let mat_idx = match prim.get_usize("material") {
                Some(idx) if idx < materials.len() => idx,
                _ => {
                    if let Some(d) = default_material_idx {
                        d
                    } else {
                        let idx = materials.len();
                        materials.push(Material::default());
                        default_material_idx = Some(idx);
                        idx
                    }
                }
            };
            tasks.push(PrimTask {
                prim_json: prim,
                world,
                material_idx: mat_idx,
            });
        }
    }

    // 6. Decode primitives (parallel on native when multiple primitives exist!)
    let decode_one = |task: &PrimTask<'_>| -> Result<MeshPrim, GlbError> {
        let prim_json = task.prim_json;

        // Check KHR_draco_mesh_compression first
        if let Some(draco) = prim_json
            .get("extensions")
            .and_then(|e| e.get("KHR_draco_mesh_compression"))
        {
            let decoder = hooks.decode_draco.ok_or_else(|| {
                GlbError::UnsupportedExtension(
                    "KHR_draco_mesh_compression requires decode_draco hook".into(),
                )
            })?;
            let bv_idx = draco.get_usize("bufferView").ok_or_else(|| {
                GlbError::InvalidGltf("Draco extension missing bufferView".into())
            })?;
            let (bv_bytes, _) = get_bv_slice(bv_idx)?;
            let bv = &raw_bvs[bv_idx];
            let mut attrs = Vec::new();
            if let Some(obj) = draco.get("attributes").and_then(|a| a.as_object()) {
                for (k, v) in obj {
                    if let Some(id) = v.as_u32() {
                        attrs.push((k.clone(), id));
                    }
                }
            }
            let info = DracoPrimitiveInfo {
                buffer_view: bv_idx,
                byte_offset: bv.byte_offset,
                byte_length: bv.byte_length,
                attributes: attrs,
                material_idx: task.material_idx,
            };
            let mut prim = decoder(&info, bv_bytes)?;
            prim.material_idx = task.material_idx;
            apply_world_transform(&mut prim, &task.world);
            return Ok(prim);
        }

        let mode = prim_json.get_u32("mode").unwrap_or(4);
        let attrs = prim_json.get("attributes").ok_or_else(|| {
            GlbError::InvalidGltf("primitive missing attributes".into())
        })?;

        let pos_acc_idx = attrs.get_usize("POSITION").ok_or_else(|| {
            GlbError::InvalidGltf("primitive missing POSITION attribute".into())
        })?;
        let positions = read_vec3_accessor(pos_acc_idx, &accessors, &get_bv_slice)?;
        let vcount = positions.len();

        let normals = match attrs.get_usize("NORMAL") {
            Some(idx) => Some(read_vec3_accessor(idx, &accessors, &get_bv_slice)?),
            None => None,
        };
        let uvs = match attrs.get_usize("TEXCOORD_0") {
            Some(idx) => Some(read_vec2_accessor(idx, &accessors, &get_bv_slice)?),
            None => None,
        };
        let colors = match attrs.get_usize("COLOR_0") {
            Some(idx) => Some(read_color_accessor(idx, &accessors, &get_bv_slice)?),
            None => None,
        };

        let raw_indices = match prim_json.get_usize("indices") {
            Some(idx) => read_indices_accessor(idx, &accessors, &get_bv_slice)?,
            None => (0..vcount as u32).collect(),
        };
        let indices = triangulate_indices(raw_indices, mode)?;

        let mut prim = MeshPrim {
            positions,
            normals,
            uvs,
            colors,
            indices,
            material_idx: task.material_idx,
        };
        apply_world_transform(&mut prim, &task.world);
        Ok(prim)
    };

    let primitives = {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if tasks.len() >= 2 {
                let nthreads = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(tasks.len());
                if nthreads > 1 {
                    let mut out: Vec<Option<Result<MeshPrim, GlbError>>> =
                        (0..tasks.len()).map(|_| None).collect();
                    let chunk_size = (tasks.len() + nthreads - 1) / nthreads;
                    std::thread::scope(|s| {
                        let mut handles = Vec::new();
                        let mut out_rest = out.as_mut_slice();
                        let mut start = 0usize;
                        while start < tasks.len() {
                            let len = chunk_size.min(tasks.len() - start);
                            let (out_chunk, next_rest) = out_rest.split_at_mut(len);
                            out_rest = next_rest;
                            let task_slice = &tasks[start..start + len];
                            let decode_ref = &decode_one;
                            handles.push(s.spawn(move || {
                                for (slot, t) in out_chunk.iter_mut().zip(task_slice.iter()) {
                                    *slot = Some(decode_ref(t));
                                }
                            }));
                            start += len;
                        }
                        for h in handles {
                            h.join().unwrap();
                        }
                    });
                    let mut prims = Vec::with_capacity(tasks.len());
                    for item in out {
                        prims.push(item.unwrap()?);
                    }
                    prims
                } else {
                    tasks.iter().map(decode_one).collect::<Result<Vec<_>, _>>()?
                }
            } else {
                tasks.iter().map(decode_one).collect::<Result<Vec<_>, _>>()?
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            tasks.iter().map(decode_one).collect::<Result<Vec<_>, _>>()?
        }
    };

    Ok(Scene {
        primitives,
        materials,
        textures,
        images,
        samplers,
        asset_generator,
        asset_copyright,
        asset_extras,
        viewer_centre,
    })
}

fn apply_world_transform(prim: &mut MeshPrim, world: &Mat4) {
    if world.is_identity() {
        return;
    }
    for p in &mut prim.positions {
        *p = world.transform_point(*p);
    }
    if let Some(ref mut normals) = prim.normals {
        let nm = world.normal_matrix();
        for n in normals.iter_mut() {
            *n = Mat4::transform_normal(&nm, *n);
        }
    }
    // Negative-determinant (mirrored) transform flips triangle winding
    if world.det3() < 0.0 {
        for tri in prim.indices.chunks_exact_mut(3) {
            tri.swap(1, 2);
        }
    }
}

fn collect_root_nodes(root: &JsonValue, nodes_json: &[JsonValue]) -> Vec<usize> {
    if let Some(scenes) = root.get_array("scenes") {
        let scene_idx = root.get_usize("scene").unwrap_or(0);
        if let Some(sc) = scenes.get(scene_idx) {
            if let Some(nodes) = sc.get_array("nodes") {
                return nodes.iter().filter_map(|v| v.as_usize()).collect();
            }
        }
    }
    // Fallback: all nodes that are not children of any other node
    let mut is_child = vec![false; nodes_json.len()];
    for node in nodes_json {
        if let Some(children) = node.get_array("children") {
            for c in children {
                if let Some(ci) = c.as_usize() {
                    if ci < is_child.len() {
                        is_child[ci] = true;
                    }
                }
            }
        }
    }
    (0..nodes_json.len()).filter(|&i| !is_child[i]).collect()
}

fn node_local_matrix(node: &JsonValue) -> Mat4 {
    if let Some(arr) = node.get_array("matrix") {
        if arr.len() == 16 {
            let mut m = [0.0f64; 16];
            for i in 0..16 {
                m[i] = arr[i].as_f64().unwrap_or(0.0);
            }
            return Mat4(m);
        }
    }
    let t = node
        .get_array("translation")
        .filter(|a| a.len() >= 3)
        .map(|a| {
            [
                a[0].as_f64().unwrap_or(0.0),
                a[1].as_f64().unwrap_or(0.0),
                a[2].as_f64().unwrap_or(0.0),
            ]
        })
        .unwrap_or([0.0, 0.0, 0.0]);
    let r = node
        .get_array("rotation")
        .filter(|a| a.len() >= 4)
        .map(|a| {
            [
                a[0].as_f64().unwrap_or(0.0),
                a[1].as_f64().unwrap_or(0.0),
                a[2].as_f64().unwrap_or(0.0),
                a[3].as_f64().unwrap_or(1.0),
            ]
        })
        .unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let s = node
        .get_array("scale")
        .filter(|a| a.len() >= 3)
        .map(|a| {
            [
                a[0].as_f64().unwrap_or(1.0),
                a[1].as_f64().unwrap_or(1.0),
                a[2].as_f64().unwrap_or(1.0),
            ]
        })
        .unwrap_or([1.0, 1.0, 1.0]);
    Mat4::from_trs(t, r, s)
}

/// Centre of the box three.js puts around a file: every part's own bounds from the file, turned by
/// its node, and joined. `None` if any part comes without bounds.
fn viewer_centre(root: &JsonValue, accessors: &[JsonValue], instances: &[(usize, Mat4)]) -> Option<[f64; 3]> {
    let (mut low, mut high) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for (mesh, world) in instances {
        for prim in root.get_array("meshes")?.get(*mesh)?.get_array("primitives")? {
            let accessor = accessors.get(prim.get("attributes")?.get_usize("POSITION")?)?;
            let unit = match (accessor.get_bool("normalized"), accessor.get_u32("componentType")) {
                (Some(true), Some(5120)) => 1.0 / 127.0,
                (Some(true), Some(5121)) => 1.0 / 255.0,
                (Some(true), Some(5122)) => 1.0 / 32767.0,
                (Some(true), Some(5123)) => 1.0 / 65535.0,
                _ => 1.0,
            };
            let ends = [accessor.get_array("min")?, accessor.get_array("max")?];
            for corner in 0..8usize {
                let mut p = [0.0f64; 3];
                for (axis, v) in p.iter_mut().enumerate() {
                    *v = ends[corner >> axis & 1].get(axis)?.as_f64()? * unit;
                }
                for axis in 0..3 {
                    let m = &world.0;
                    let v = m[axis] * p[0] + m[4 + axis] * p[1] + m[8 + axis] * p[2] + m[12 + axis];
                    low[axis] = low[axis].min(v);
                    high[axis] = high[axis].max(v);
                }
            }
        }
    }
    let centre = [0, 1, 2].map(|i| (low[i] + high[i]) / 2.0);
    centre.iter().all(|v| v.is_finite()).then_some(centre)
}

fn traverse_node(
    node_idx: usize,
    parent_world: &Mat4,
    nodes_json: &[JsonValue],
    out: &mut Vec<(usize, Mat4)>,
) {
    let Some(node) = nodes_json.get(node_idx) else {
        return;
    };
    let local = node_local_matrix(node);
    let world = parent_world.mul(&local);
    if let Some(mesh_idx) = node.get_usize("mesh") {
        out.push((mesh_idx, world));
    }
    if let Some(children) = node.get_array("children") {
        for c in children {
            if let Some(ci) = c.as_usize() {
                traverse_node(ci, &world, nodes_json, out);
            }
        }
    }
}

struct RawAccessor {
    buffer_view: Option<usize>,
    byte_offset: usize,
    component_type: u32,
    normalized: bool,
    count: usize,
    acc_type: String,
}

#[inline]
fn component_size(comp_type: u32) -> Result<usize, GlbError> {
    match comp_type {
        5120 | 5121 => Ok(1),
        5122 | 5123 => Ok(2),
        5125 | 5126 => Ok(4),
        _ => Err(GlbError::InvalidGltf(format!(
            "unknown componentType {}",
            comp_type
        ))),
    }
}

#[inline]
fn type_components(t: &str) -> Result<usize, GlbError> {
    match t {
        "SCALAR" => Ok(1),
        "VEC2" => Ok(2),
        "VEC3" => Ok(3),
        "VEC4" | "MAT2" => Ok(4),
        "MAT3" => Ok(9),
        "MAT4" => Ok(16),
        _ => Err(GlbError::InvalidGltf(format!("unknown accessor type {}", t))),
    }
}

#[inline]
fn read_component_f32(bytes: &[u8], comp_type: u32, normalized: bool) -> f32 {
    match comp_type {
        5126 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        5120 => {
            let v = bytes[0] as i8 as f32;
            if normalized { (v / 127.0).max(-1.0) } else { v }
        }
        5121 => {
            let v = bytes[0] as f32;
            if normalized { v / 255.0 } else { v }
        }
        5122 => {
            let v = i16::from_le_bytes([bytes[0], bytes[1]]) as f32;
            if normalized { (v / 32767.0).max(-1.0) } else { v }
        }
        5123 => {
            let v = u16::from_le_bytes([bytes[0], bytes[1]]) as f32;
            if normalized { v / 65535.0 } else { v }
        }
        5125 => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32,
        _ => 0.0,
    }
}

fn read_vec3_accessor<'a>(
    acc_idx: usize,
    accessors: &[RawAccessor],
    get_bv: &dyn Fn(usize) -> Result<(&'a [u8], Option<usize>), GlbError>,
) -> Result<Vec<[f32; 3]>, GlbError> {
    let acc = accessors
        .get(acc_idx)
        .ok_or_else(|| GlbError::InvalidGltf(format!("accessor {} out of range", acc_idx)))?;
    let count = acc.count;
    let Some(bv_idx) = acc.buffer_view else {
        return Ok(vec![[0.0; 3]; count]);
    };
    let (bv_bytes, bv_stride) = get_bv(bv_idx)?;
    let csize = component_size(acc.component_type)?;
    let ncomp = type_components(&acc.acc_type)?;
    let elem_size = csize * ncomp;
    let stride = bv_stride.unwrap_or(elem_size);
    let base = acc.byte_offset;

    if count == 0 {
        return Ok(Vec::new());
    }
    let last_end = base + (count - 1) * stride + csize * 3;
    if last_end > bv_bytes.len() {
        return Err(GlbError::InvalidGltf(format!(
            "VEC3 accessor {} out of bounds ({} > {})",
            acc_idx,
            last_end,
            bv_bytes.len()
        )));
    }

    let mut out = Vec::with_capacity(count);
    // Tightly packed f32 fast path
    if acc.component_type == 5126 && stride == 12 {
        let slice = &bv_bytes[base..base + count * 12];
        for chunk in slice.chunks_exact(12) {
            out.push([
                f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
                f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
            ]);
        }
        return Ok(out);
    }

    for i in 0..count {
        let off = base + i * stride;
        let x = read_component_f32(&bv_bytes[off..], acc.component_type, acc.normalized);
        let y = read_component_f32(&bv_bytes[off + csize..], acc.component_type, acc.normalized);
        let z = read_component_f32(&bv_bytes[off + csize * 2..], acc.component_type, acc.normalized);
        out.push([x, y, z]);
    }
    Ok(out)
}

fn read_vec2_accessor<'a>(
    acc_idx: usize,
    accessors: &[RawAccessor],
    get_bv: &dyn Fn(usize) -> Result<(&'a [u8], Option<usize>), GlbError>,
) -> Result<Vec<[f32; 2]>, GlbError> {
    let acc = accessors
        .get(acc_idx)
        .ok_or_else(|| GlbError::InvalidGltf(format!("accessor {} out of range", acc_idx)))?;
    let count = acc.count;
    let Some(bv_idx) = acc.buffer_view else {
        return Ok(vec![[0.0; 2]; count]);
    };
    let (bv_bytes, bv_stride) = get_bv(bv_idx)?;
    let csize = component_size(acc.component_type)?;
    let ncomp = type_components(&acc.acc_type)?;
    let elem_size = csize * ncomp;
    let stride = bv_stride.unwrap_or(elem_size);
    let base = acc.byte_offset;

    if count == 0 {
        return Ok(Vec::new());
    }
    let last_end = base + (count - 1) * stride + csize * 2;
    if last_end > bv_bytes.len() {
        return Err(GlbError::InvalidGltf(format!(
            "VEC2 accessor {} out of bounds",
            acc_idx
        )));
    }

    let mut out = Vec::with_capacity(count);
    if acc.component_type == 5126 && stride == 8 {
        let slice = &bv_bytes[base..base + count * 8];
        for chunk in slice.chunks_exact(8) {
            out.push([
                f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
            ]);
        }
        return Ok(out);
    }

    for i in 0..count {
        let off = base + i * stride;
        let u = read_component_f32(&bv_bytes[off..], acc.component_type, acc.normalized);
        let v = read_component_f32(&bv_bytes[off + csize..], acc.component_type, acc.normalized);
        out.push([u, v]);
    }
    Ok(out)
}

fn read_color_accessor<'a>(
    acc_idx: usize,
    accessors: &[RawAccessor],
    get_bv: &dyn Fn(usize) -> Result<(&'a [u8], Option<usize>), GlbError>,
) -> Result<Vec<[f32; 4]>, GlbError> {
    let acc = accessors
        .get(acc_idx)
        .ok_or_else(|| GlbError::InvalidGltf(format!("accessor {} out of range", acc_idx)))?;
    let count = acc.count;
    let Some(bv_idx) = acc.buffer_view else {
        return Ok(vec![[1.0; 4]; count]);
    };
    let (bv_bytes, bv_stride) = get_bv(bv_idx)?;
    let csize = component_size(acc.component_type)?;
    let ncomp = type_components(&acc.acc_type)?;
    let elem_size = csize * ncomp;
    let stride = bv_stride.unwrap_or(elem_size);
    let base = acc.byte_offset;

    if count == 0 {
        return Ok(Vec::new());
    }
    let last_end = base + (count - 1) * stride + elem_size;
    if last_end > bv_bytes.len() {
        return Err(GlbError::InvalidGltf(format!(
            "COLOR accessor {} out of bounds",
            acc_idx
        )));
    }

    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = base + i * stride;
        let r = read_component_f32(&bv_bytes[off..], acc.component_type, acc.normalized);
        let g = read_component_f32(&bv_bytes[off + csize..], acc.component_type, acc.normalized);
        let b = read_component_f32(&bv_bytes[off + csize * 2..], acc.component_type, acc.normalized);
        let a = if ncomp >= 4 {
            read_component_f32(&bv_bytes[off + csize * 3..], acc.component_type, acc.normalized)
        } else {
            1.0
        };
        out.push([r, g, b, a]);
    }
    Ok(out)
}

fn read_indices_accessor<'a>(
    acc_idx: usize,
    accessors: &[RawAccessor],
    get_bv: &dyn Fn(usize) -> Result<(&'a [u8], Option<usize>), GlbError>,
) -> Result<Vec<u32>, GlbError> {
    let acc = accessors
        .get(acc_idx)
        .ok_or_else(|| GlbError::InvalidGltf(format!("index accessor {} out of range", acc_idx)))?;
    let count = acc.count;
    let Some(bv_idx) = acc.buffer_view else {
        return Ok(vec![0; count]);
    };
    let (bv_bytes, bv_stride) = get_bv(bv_idx)?;
    let csize = component_size(acc.component_type)?;
    let stride = bv_stride.unwrap_or(csize);
    let base = acc.byte_offset;

    if count == 0 {
        return Ok(Vec::new());
    }
    let last_end = base + (count - 1) * stride + csize;
    if last_end > bv_bytes.len() {
        return Err(GlbError::InvalidGltf(format!(
            "index accessor {} out of bounds",
            acc_idx
        )));
    }

    let mut out = Vec::with_capacity(count);
    match (acc.component_type, stride) {
        (5125, 4) => {
            for chunk in bv_bytes[base..base + count * 4].chunks_exact(4) {
                out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
        (5123, 2) => {
            for chunk in bv_bytes[base..base + count * 2].chunks_exact(2) {
                out.push(u16::from_le_bytes([chunk[0], chunk[1]]) as u32);
            }
        }
        (5121, 1) => {
            for &b in &bv_bytes[base..base + count] {
                out.push(b as u32);
            }
        }
        (5125, _) => {
            for i in 0..count {
                let o = base + i * stride;
                out.push(u32::from_le_bytes([
                    bv_bytes[o],
                    bv_bytes[o + 1],
                    bv_bytes[o + 2],
                    bv_bytes[o + 3],
                ]));
            }
        }
        (5123, _) => {
            for i in 0..count {
                let o = base + i * stride;
                out.push(u16::from_le_bytes([bv_bytes[o], bv_bytes[o + 1]]) as u32);
            }
        }
        (5121, _) => {
            for i in 0..count {
                out.push(bv_bytes[base + i * stride] as u32);
            }
        }
        _ => {
            return Err(GlbError::InvalidGltf(format!(
                "unsupported index componentType {}",
                acc.component_type
            )));
        }
    }
    Ok(out)
}

fn triangulate_indices(indices: Vec<u32>, mode: u32) -> Result<Vec<u32>, GlbError> {
    match mode {
        4 => Ok(indices), // TRIANGLES
        5 => {
            // TRIANGLE_STRIP
            if indices.len() < 3 {
                return Ok(Vec::new());
            }
            let mut out = Vec::with_capacity((indices.len() - 2) * 3);
            for i in 0..indices.len() - 2 {
                if i & 1 == 0 {
                    out.push(indices[i]);
                    out.push(indices[i + 1]);
                    out.push(indices[i + 2]);
                } else {
                    out.push(indices[i]);
                    out.push(indices[i + 2]);
                    out.push(indices[i + 1]);
                }
            }
            Ok(out)
        }
        6 => {
            // TRIANGLE_FAN
            if indices.len() < 3 {
                return Ok(Vec::new());
            }
            let mut out = Vec::with_capacity((indices.len() - 2) * 3);
            let v0 = indices[0];
            for i in 1..indices.len() - 1 {
                out.push(v0);
                out.push(indices[i]);
                out.push(indices[i + 1]);
            }
            Ok(out)
        }
        _ => Err(GlbError::InvalidGltf(format!(
            "unsupported primitive mode {}",
            mode
        ))),
    }
}

fn parse_samplers(arr: &[JsonValue]) -> Vec<Sampler> {
    arr.iter()
        .map(|s| Sampler {
            mag_filter: s.get_u32("magFilter"),
            min_filter: s.get_u32("minFilter"),
            wrap_s: s.get_u32("wrapS"),
            wrap_t: s.get_u32("wrapT"),
        })
        .collect()
}

fn parse_images<'a>(
    arr: &[JsonValue],
    get_bv: &dyn Fn(usize) -> Result<(&'a [u8], Option<usize>), GlbError>,
) -> Result<Vec<ImageData>, GlbError> {
    let mut out = Vec::with_capacity(arr.len());
    for img in arr {
        let name = img.get_str("name").map(|s| s.to_owned());
        let declared_mime = img.get_str("mimeType");
        if let Some(bv_idx) = img.get_usize("bufferView") {
            let (slice, _) = get_bv(bv_idx)?;
            let mime_type = sniff_image_mime(slice, declared_mime);
            out.push(ImageData {
                name,
                mime_type,
                data: slice.to_vec(),
                uri: None,
            });
        } else if let Some(uri) = img.get_str("uri") {
            if let Some(rest) = uri.strip_prefix("data:") {
                let (meta, payload) = rest.split_once(',').unwrap_or(("", rest));
                let data = if meta.ends_with(";base64") {
                    decode_base64(payload)
                } else {
                    payload.as_bytes().to_vec()
                };
                let mime_type = sniff_image_mime(&data, declared_mime);
                out.push(ImageData {
                    name,
                    mime_type,
                    data,
                    uri: None,
                });
            } else {
                let mime_type = declared_mime
                    .map(|s| s.to_owned())
                    .unwrap_or_else(|| guess_mime_from_uri(uri));
                out.push(ImageData {
                    name,
                    mime_type,
                    data: Vec::new(),
                    uri: Some(uri.to_owned()),
                });
            }
        } else {
            out.push(ImageData {
                name,
                mime_type: declared_mime.unwrap_or("application/octet-stream").to_owned(),
                data: Vec::new(),
                uri: None,
            });
        }
    }
    Ok(out)
}

fn guess_mime_from_uri(uri: &str) -> String {
    let lower = uri.to_ascii_lowercase();
    if lower.ends_with(".ktx2") {
        "image/ktx2".to_owned()
    } else if lower.ends_with(".png") {
        "image/png".to_owned()
    } else if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
        "image/jpeg".to_owned()
    } else if lower.ends_with(".webp") {
        "image/webp".to_owned()
    } else {
        "application/octet-stream".to_owned()
    }
}

fn decode_base64(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in s.bytes() {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            _ => continue,
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    out
}

fn parse_textures(arr: &[JsonValue]) -> Result<Vec<Texture>, GlbError> {
    arr.iter()
        .map(|t| {
            let extensions = t.get("extensions");
            let from = |name: &str| extensions?.get(name)?.get_usize("source");
            let source = from("KHR_texture_basisu")
                .or_else(|| t.get_usize("source"))
                .or_else(|| from("EXT_texture_webp"));
            // Leaving the picture out would make a model that looks fine here and breaks in viewers.
            if let (None, Some(JsonValue::Object(fields))) = (source, extensions) {
                if let Some((name, _)) = fields.iter().find(|(_, e)| e.get("source").is_some()) {
                    return Err(GlbError::UnsupportedExtension(format!("textures using {name}")));
                }
            }
            Ok(Texture {
                name: t.get_str("name").map(|s| s.to_owned()),
                sampler: t.get_usize("sampler"),
                source,
            })
        })
        .collect()
}

fn parse_tex_transform(v: &JsonValue) -> Option<TextureTransform> {
    let tr = v.get("extensions")?.get("KHR_texture_transform")?;
    let mut out = TextureTransform::default();
    if let Some(arr) = tr.get_array("offset") {
        if arr.len() >= 2 {
            out.offset = [arr[0].as_f32().unwrap_or(0.0), arr[1].as_f32().unwrap_or(0.0)];
        }
    }
    if let Some(rot) = tr.get_f32("rotation") {
        out.rotation = rot;
    }
    if let Some(arr) = tr.get_array("scale") {
        if arr.len() >= 2 {
            out.scale = [arr[0].as_f32().unwrap_or(1.0), arr[1].as_f32().unwrap_or(1.0)];
        }
    }
    out.tex_coord = tr.get_u32("texCoord");
    Some(out)
}

fn parse_tex_info(v: &JsonValue) -> Option<TextureInfo> {
    Some(TextureInfo {
        index: v.get_usize("index")?,
        tex_coord: v.get_u32("texCoord").unwrap_or(0),
        transform: parse_tex_transform(v),
    })
}

fn parse_materials(arr: &[JsonValue]) -> Vec<Material> {
    arr.iter()
        .map(|m| {
            let mut mat = Material::default();
            mat.name = m.get_str("name").map(|s| s.to_owned());
            if let Some(pbr) = m.get("pbrMetallicRoughness") {
                if let Some(arr) = pbr.get_array("baseColorFactor") {
                    if arr.len() >= 4 {
                        mat.pbr.base_color_factor = [
                            arr[0].as_f32().unwrap_or(1.0),
                            arr[1].as_f32().unwrap_or(1.0),
                            arr[2].as_f32().unwrap_or(1.0),
                            arr[3].as_f32().unwrap_or(1.0),
                        ];
                    }
                }
                if let Some(tex) = pbr.get("baseColorTexture") {
                    mat.pbr.base_color_texture = parse_tex_info(tex);
                }
                if let Some(mf) = pbr.get_f32("metallicFactor") {
                    mat.pbr.metallic_factor = mf;
                }
                if let Some(rf) = pbr.get_f32("roughnessFactor") {
                    mat.pbr.roughness_factor = rf;
                }
                if let Some(tex) = pbr.get("metallicRoughnessTexture") {
                    mat.pbr.metallic_roughness_texture = parse_tex_info(tex);
                }
            }
            // An older way to describe materials that viewers have dropped. Its colour carries over
            // as it is; shine carries over unless it comes from a texture, which is left matt.
            if let Some(old) = m
                .get("extensions")
                .and_then(|e| e.get("KHR_materials_pbrSpecularGlossiness"))
            {
                mat.pbr = PbrMetallicRoughness {
                    metallic_factor: 0.0,
                    roughness_factor: match old.get("specularGlossinessTexture") {
                        Some(_) => 1.0,
                        None => 1.0 - old.get_f32("glossinessFactor").unwrap_or(1.0).clamp(0.0, 1.0),
                    },
                    base_color_texture: old.get("diffuseTexture").and_then(parse_tex_info),
                    ..Default::default()
                };
                if let Some(f) = old.get_array("diffuseFactor").filter(|f| f.len() >= 4) {
                    for (to, from) in mat.pbr.base_color_factor.iter_mut().zip(f) {
                        *to = from.as_f32().unwrap_or(1.0);
                    }
                }
            }
            if let Some(nt) = m.get("normalTexture") {
                if let Some(idx) = nt.get_usize("index") {
                    mat.normal_texture = Some(NormalTextureInfo {
                        index: idx,
                        tex_coord: nt.get_u32("texCoord").unwrap_or(0),
                        scale: nt.get_f32("scale").unwrap_or(1.0),
                        transform: parse_tex_transform(nt),
                    });
                }
            }
            if let Some(ot) = m.get("occlusionTexture") {
                if let Some(idx) = ot.get_usize("index") {
                    mat.occlusion_texture = Some(OcclusionTextureInfo {
                        index: idx,
                        tex_coord: ot.get_u32("texCoord").unwrap_or(0),
                        strength: ot.get_f32("strength").unwrap_or(1.0),
                        transform: parse_tex_transform(ot),
                    });
                }
            }
            if let Some(et) = m.get("emissiveTexture") {
                mat.emissive_texture = parse_tex_info(et);
            }
            if let Some(ef) = m.get_array("emissiveFactor") {
                if ef.len() >= 3 {
                    mat.emissive_factor = [
                        ef[0].as_f32().unwrap_or(0.0),
                        ef[1].as_f32().unwrap_or(0.0),
                        ef[2].as_f32().unwrap_or(0.0),
                    ];
                }
            }
            if let Some(am) = m.get_str("alphaMode") {
                mat.alpha_mode = AlphaMode::from_str(am);
            }
            if let Some(ac) = m.get_f32("alphaCutoff") {
                mat.alpha_cutoff = ac;
            }
            if let Some(ds) = m.get_bool("doubleSided") {
                mat.double_sided = ds;
            }
            if m.get("extensions")
                .and_then(|e| e.get("KHR_materials_unlit"))
                .is_some()
            {
                mat.unlit = true;
            }
            mat
        })
        .collect()
}
