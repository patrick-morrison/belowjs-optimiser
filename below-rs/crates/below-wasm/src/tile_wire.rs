//! Shared 3D Tiles 1.1 (`.3tz`) tile processor + compact binary wire serialization for
//! zero-overhead multi-worker parallel tiling (`META_BLOB` + concatenable `SLICE_BLOB`).

use std::collections::HashMap;

use below_3tz::{
    compact_slice, compute_slices_bounds, Bounds3, EncodedTile, PrimSlice, SimplifiedTile,
    TextureMode, TileCodec, TileProcessor,
};
use below_glb::{
    AlphaMode, ImageData, Material, MeshPrim, NormalTextureInfo, OcclusionTextureInfo,
    PbrMetallicRoughness, Sampler, Scene, Texture, TextureInfo, TextureTransform,
};
use below_simplify::{simplify_escalating, SimplifyOptions};

use crate::codec::{write_scene_glb, BelowCodec};

pub const META_MAGIC: &[u8; 4] = b"BWM1";
pub const SLICE_MAGIC: &[u8; 4] = b"BWS1";

#[derive(Clone, Debug)]
pub struct TileImageMeta {
    pub name: Option<String>,
    pub uri: String,
    pub mime_type: String,
    /// Only populated for `TextureMode::Embedded` (empty in `External` mode!).
    pub embedded_bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct TileSceneMeta {
    pub materials: Vec<Material>,
    pub samplers: Vec<Sampler>,
    pub textures: Vec<Texture>,
    pub images: Vec<TileImageMeta>,
}

/// Shared tile simplifier & GLB encoder used by BOTH single-worker `bw_scene_build_3tz`
/// and stateless parallel tile workers (`bw_tile_encode_job`).
pub struct WasmTileProcessor<'a> {
    pub meta: &'a TileSceneMeta,
    pub codec: BelowCodec,
}

impl<'a> WasmTileProcessor<'a> {
    pub fn build_tile_scene(
        &self,
        slices: &[PrimSlice],
        texture_mode: TextureMode,
    ) -> (Scene, Vec<usize>, Bounds3) {
        let mut tile_scene = Scene {
            asset_generator: Some("below-rs/below-wasm".to_string()),
            ..Default::default()
        };
        let mut mat_map: HashMap<usize, usize> = HashMap::new();
        let mut tex_map: HashMap<usize, usize> = HashMap::new();
        let mut img_map: HashMap<usize, usize> = HashMap::new();
        let mut sampler_map: HashMap<usize, usize> = HashMap::new();
        let mut used_img_ids: Vec<usize> = Vec::new();

        let mut map_sampler = |s_idx: usize, tile_scene: &mut Scene| -> usize {
            if let Some(&mapped) = sampler_map.get(&s_idx) {
                return mapped;
            }
            let mapped = tile_scene.samplers.len();
            if let Some(s) = self.meta.samplers.get(s_idx) {
                tile_scene.samplers.push(*s);
            } else {
                tile_scene.samplers.push(Sampler::default());
            }
            sampler_map.insert(s_idx, mapped);
            mapped
        };

        let mut map_tex = |t_idx: usize, tile_scene: &mut Scene| -> usize {
            if let Some(&mapped) = tex_map.get(&t_idx) {
                return mapped;
            }
            let Some(src_tex) = self.meta.textures.get(t_idx) else {
                let mapped = tile_scene.textures.len();
                tile_scene.textures.push(Texture {
                    name: None,
                    sampler: None,
                    source: None,
                });
                tex_map.insert(t_idx, mapped);
                return mapped;
            };
            let mapped_sampler = src_tex.sampler.map(|si| map_sampler(si, tile_scene));
            let mapped_source = src_tex.source.and_then(|img_id| {
                if img_id >= self.meta.images.len() {
                    return None;
                }
                if let Some(&mi) = img_map.get(&img_id) {
                    Some(mi)
                } else {
                    let mi = tile_scene.images.len();
                    let src_img = &self.meta.images[img_id];
                    let img_data = match texture_mode {
                        TextureMode::External => ImageData {
                            name: src_img.name.clone(),
                            mime_type: src_img.mime_type.clone(),
                            data: Vec::new(),
                            uri: Some(src_img.uri.clone()),
                        },
                        TextureMode::Embedded => ImageData {
                            name: src_img.name.clone(),
                            mime_type: src_img.mime_type.clone(),
                            data: src_img.embedded_bytes.clone(),
                            uri: None,
                        },
                    };
                    tile_scene.images.push(img_data);
                    img_map.insert(img_id, mi);
                    used_img_ids.push(img_id);
                    Some(mi)
                }
            });
            let mapped = tile_scene.textures.len();
            tile_scene.textures.push(Texture {
                name: src_tex.name.clone(),
                sampler: mapped_sampler,
                source: mapped_source,
            });
            tex_map.insert(t_idx, mapped);
            mapped
        };

        let mut map_mat = |m_idx: usize, tile_scene: &mut Scene| -> usize {
            if let Some(&mapped) = mat_map.get(&m_idx) {
                return mapped;
            }
            let mut m = self
                .meta
                .materials
                .get(m_idx)
                .cloned()
                .unwrap_or_default();
            if let Some(ref mut t) = m.pbr.base_color_texture {
                t.index = map_tex(t.index, tile_scene);
            }
            if let Some(ref mut t) = m.pbr.metallic_roughness_texture {
                t.index = map_tex(t.index, tile_scene);
            }
            if let Some(ref mut t) = m.normal_texture {
                t.index = map_tex(t.index, tile_scene);
            }
            if let Some(ref mut t) = m.occlusion_texture {
                t.index = map_tex(t.index, tile_scene);
            }
            if let Some(ref mut t) = m.emissive_texture {
                t.index = map_tex(t.index, tile_scene);
            }
            let mapped = tile_scene.materials.len();
            tile_scene.materials.push(m);
            mat_map.insert(m_idx, mapped);
            mapped
        };

        let mut bounds = Bounds3::EMPTY;
        for s in slices {
            for &p in &s.positions {
                bounds.expand_point(p);
            }
            let mat_idx = match s.material_id {
                Some(mid) => map_mat(mid, &mut tile_scene),
                None => {
                    if tile_scene.materials.is_empty() {
                        tile_scene.materials.push(Material::default());
                    }
                    0
                }
            };
            tile_scene.primitives.push(MeshPrim {
                positions: s.positions.clone(),
                normals: s.normals.clone(),
                uvs: s.uv0.clone(),
                colors: s.colors.clone(),
                indices: s.indices.clone(),
                material_idx: mat_idx,
            });
        }

        (tile_scene, used_img_ids, bounds)
    }

    pub fn simplify_slices(
        slices: Vec<PrimSlice>,
        target_tris: usize,
        error_limit: f32,
    ) -> Result<SimplifiedTile, String> {
        let total: usize = slices.iter().map(|s| s.tri_count()).sum();
        if total <= target_tris || slices.is_empty() {
            return Ok(SimplifiedTile {
                slices,
                world_error: 0.0,
            });
        }
        let bounds = compute_slices_bounds(&slices);
        let extent = bounds.max_extent().max(1e-12);
        let limits: &[f32] = if error_limit > 0.02 {
            &[0.01, 0.02, error_limit]
        } else {
            &[error_limit]
        };
        let opts = SimplifyOptions {
            lock_border: true,
            permissive: true,
            uv_weight: 0.0, // seams are kept by topology; weighing UVs as well only costs shape
            page_weight: 100.0,
            strict_page_preservation: true,
            error_absolute: false,
            vertex_lock: None,
            threads: 1,
        };

        if slices.len() == 1 {
            let s = &slices[0];
            let (new_idx, rel_err) =
                simplify_escalating(&s.positions, s.uv0.as_deref(), None, &s.indices, target_tris, limits, &opts);
            let out = if !new_idx.is_empty() {
                vec![compact_slice(s, &new_idx)]
            } else {
                slices
            };
            return Ok(SimplifiedTile {
                slices: out,
                world_error: (rel_err as f64) * extent,
            });
        }

        let total_v: usize = slices.iter().map(|s| s.positions.len()).sum();
        let total_i: usize = slices.iter().map(|s| s.indices.len()).sum();
        let mut positions = Vec::with_capacity(total_v);
        let mut uvs = Vec::with_capacity(total_v);
        let mut page_ids = Vec::with_capacity(total_v);
        let mut indices = Vec::with_capacity(total_i);
        let mut base_vertex = Vec::with_capacity(slices.len());

        for (k, s) in slices.iter().enumerate() {
            let base = positions.len() as u32;
            base_vertex.push(base);
            positions.extend_from_slice(&s.positions);
            if let Some(ref u) = s.uv0 {
                uvs.extend_from_slice(u);
            } else {
                uvs.resize(uvs.len() + s.positions.len(), [0.0, 0.0]);
            }
            page_ids.resize(page_ids.len() + s.positions.len(), k as u32);
            for &idx in &s.indices {
                indices.push(idx + base);
            }
        }

        let (result_idx, rel_err) = simplify_escalating(
            &positions,
            Some(&uvs),
            Some(&page_ids),
            &indices,
            target_tris,
            limits,
            &opts,
        );
        drop(positions);
        drop(uvs);
        drop(indices);

        let mut per_slice: Vec<Vec<u32>> = vec![Vec::new(); slices.len()];
        for tri in result_idx.chunks_exact(3) {
            let k = page_ids[tri[0] as usize] as usize;
            if page_ids[tri[1] as usize] as usize == k && page_ids[tri[2] as usize] as usize == k {
                let base = base_vertex[k];
                let dst = &mut per_slice[k];
                dst.push(tri[0] - base);
                dst.push(tri[1] - base);
                dst.push(tri[2] - base);
            }
        }
        drop(page_ids);
        drop(result_idx);

        let mut out = Vec::with_capacity(slices.len());
        for (s, new_idx) in slices.iter().zip(per_slice.iter()) {
            if new_idx.is_empty() {
                continue;
            }
            out.push(compact_slice(s, new_idx));
        }
        if out.is_empty() {
            return Ok(SimplifiedTile {
                slices,
                world_error: 0.0,
            });
        }
        Ok(SimplifiedTile {
            slices: out,
            world_error: (rel_err as f64) * extent,
        })
    }

    pub fn encode_slices_glb(
        &self,
        slices: &[PrimSlice],
        texture_mode: TextureMode,
    ) -> Result<EncodedTile, String> {
        let (tile_scene, used_texture_ids, bounds) = self.build_tile_scene(slices, texture_mode);
        let mut glb_bytes = Vec::new();
        write_scene_glb(&tile_scene, self.codec, true, false, &mut glb_bytes)?;
        Ok(EncodedTile {
            glb_bytes,
            used_texture_ids,
            bounds,
        })
    }
}

impl<'a> TileProcessor for WasmTileProcessor<'a> {
    fn simplify(
        &self,
        slices: Vec<PrimSlice>,
        target_tris: usize,
        error_limit: f32,
    ) -> Result<SimplifiedTile, String> {
        Self::simplify_slices(slices, target_tris, error_limit)
    }

    fn encode_tile(
        &self,
        slices: &[PrimSlice],
        _codec: TileCodec,
        texture_mode: TextureMode,
    ) -> Result<EncodedTile, String> {
        self.encode_slices_glb(slices, texture_mode)
    }
}

// ===========================================================================
// Compact Little-Endian Binary Serialization: META_BLOB (`BWM1`)
// ===========================================================================

fn put_u8(out: &mut Vec<u8>, v: u8) {
    out.push(v);
}
fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_opt_u32(out: &mut Vec<u8>, v: Option<usize>) {
    put_u32(out, v.map_or(u32::MAX, |x| x as u32));
}
fn put_opt_u32_raw(out: &mut Vec<u8>, v: Option<u32>) {
    put_u32(out, v.unwrap_or(u32::MAX));
}
fn put_str(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    put_u32(out, b.len() as u32);
    out.extend_from_slice(b);
}
fn put_opt_str(out: &mut Vec<u8>, s: Option<&str>) {
    match s {
        None => put_u32(out, u32::MAX),
        Some(st) => put_str(out, st),
    }
}
fn put_transform(out: &mut Vec<u8>, tr: Option<&TextureTransform>) {
    match tr {
        None => put_u8(out, 0),
        Some(t) => {
            put_u8(out, 1);
            put_f32(out, t.offset[0]);
            put_f32(out, t.offset[1]);
            put_f32(out, t.rotation);
            put_f32(out, t.scale[0]);
            put_f32(out, t.scale[1]);
            put_opt_u32_raw(out, t.tex_coord);
        }
    }
}
fn put_tex_info(out: &mut Vec<u8>, ti: Option<&TextureInfo>) {
    match ti {
        None => put_u8(out, 0),
        Some(t) => {
            put_u8(out, 1);
            put_u32(out, t.index as u32);
            put_u32(out, t.tex_coord);
            put_transform(out, t.transform.as_ref());
        }
    }
}

pub fn serialize_meta(meta: &TileSceneMeta, out: &mut Vec<u8>) {
    out.clear();
    out.extend_from_slice(META_MAGIC);

    put_u32(out, meta.materials.len() as u32);
    for m in &meta.materials {
        put_opt_str(out, m.name.as_deref());
        for &v in &m.pbr.base_color_factor {
            put_f32(out, v);
        }
        put_f32(out, m.pbr.metallic_factor);
        put_f32(out, m.pbr.roughness_factor);
        for &v in &m.emissive_factor {
            put_f32(out, v);
        }
        put_u8(
            out,
            match m.alpha_mode {
                AlphaMode::Opaque => 0,
                AlphaMode::Mask => 1,
                AlphaMode::Blend => 2,
            },
        );
        put_f32(out, m.alpha_cutoff);
        put_u8(out, u8::from(m.double_sided));
        put_u8(out, u8::from(m.unlit));
        put_tex_info(out, m.pbr.base_color_texture.as_ref());
        put_tex_info(out, m.pbr.metallic_roughness_texture.as_ref());
        match m.normal_texture.as_ref() {
            None => put_u8(out, 0),
            Some(nt) => {
                put_u8(out, 1);
                put_u32(out, nt.index as u32);
                put_u32(out, nt.tex_coord);
                put_f32(out, nt.scale);
                put_transform(out, nt.transform.as_ref());
            }
        }
        match m.occlusion_texture.as_ref() {
            None => put_u8(out, 0),
            Some(ot) => {
                put_u8(out, 1);
                put_u32(out, ot.index as u32);
                put_u32(out, ot.tex_coord);
                put_f32(out, ot.strength);
                put_transform(out, ot.transform.as_ref());
            }
        }
        put_tex_info(out, m.emissive_texture.as_ref());
    }

    put_u32(out, meta.samplers.len() as u32);
    for s in &meta.samplers {
        put_opt_u32_raw(out, s.mag_filter);
        put_opt_u32_raw(out, s.min_filter);
        put_opt_u32_raw(out, s.wrap_s);
        put_opt_u32_raw(out, s.wrap_t);
    }

    put_u32(out, meta.textures.len() as u32);
    for t in &meta.textures {
        put_opt_str(out, t.name.as_deref());
        put_opt_u32(out, t.sampler);
        put_opt_u32(out, t.source);
    }

    put_u32(out, meta.images.len() as u32);
    for img in &meta.images {
        put_opt_str(out, img.name.as_deref());
        put_str(out, &img.uri);
        put_str(out, &img.mime_type);
        put_u32(out, img.embedded_bytes.len() as u32);
        out.extend_from_slice(&img.embedded_bytes);
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "wire buffer overflow".to_string())?;
        if end > self.buf.len() {
            return Err("unexpected EOF in wire buffer".to_string());
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }
    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn read_f32(&mut self) -> Result<f32, String> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn read_opt_usize(&mut self) -> Result<Option<usize>, String> {
        let v = self.read_u32()?;
        Ok(if v == u32::MAX { None } else { Some(v as usize) })
    }
    fn read_opt_u32(&mut self) -> Result<Option<u32>, String> {
        let v = self.read_u32()?;
        Ok(if v == u32::MAX { None } else { Some(v) })
    }
    fn read_str(&mut self) -> Result<String, String> {
        let len = self.read_u32()? as usize;
        let b = self.read_bytes(len)?;
        std::str::from_utf8(b)
            .map(|s| s.to_owned())
            .map_err(|_| "invalid UTF-8 in wire string".to_string())
    }
    fn read_opt_str(&mut self) -> Result<Option<String>, String> {
        let len = self.read_u32()?;
        if len == u32::MAX {
            return Ok(None);
        }
        let b = self.read_bytes(len as usize)?;
        std::str::from_utf8(b)
            .map(|s| Some(s.to_owned()))
            .map_err(|_| "invalid UTF-8 in wire opt string".to_string())
    }
    fn read_transform(&mut self) -> Result<Option<TextureTransform>, String> {
        if self.read_u8()? == 0 {
            return Ok(None);
        }
        Ok(Some(TextureTransform {
            offset: [self.read_f32()?, self.read_f32()?],
            rotation: self.read_f32()?,
            scale: [self.read_f32()?, self.read_f32()?],
            tex_coord: self.read_opt_u32()?,
        }))
    }
    fn read_tex_info(&mut self) -> Result<Option<TextureInfo>, String> {
        if self.read_u8()? == 0 {
            return Ok(None);
        }
        Ok(Some(TextureInfo {
            index: self.read_u32()? as usize,
            tex_coord: self.read_u32()?,
            transform: self.read_transform()?,
        }))
    }
}

pub fn deserialize_meta(buf: &[u8]) -> Result<TileSceneMeta, String> {
    let mut r = Reader::new(buf);
    if r.read_bytes(4)? != META_MAGIC {
        return Err("invalid META_BLOB magic".to_string());
    }
    let mat_n = r.read_u32()? as usize;
    let mut materials = Vec::with_capacity(mat_n);
    for _ in 0..mat_n {
        let name = r.read_opt_str()?;
        let base_color_factor = [r.read_f32()?, r.read_f32()?, r.read_f32()?, r.read_f32()?];
        let metallic_factor = r.read_f32()?;
        let roughness_factor = r.read_f32()?;
        let emissive_factor = [r.read_f32()?, r.read_f32()?, r.read_f32()?];
        let alpha_mode = match r.read_u8()? {
            1 => AlphaMode::Mask,
            2 => AlphaMode::Blend,
            _ => AlphaMode::Opaque,
        };
        let alpha_cutoff = r.read_f32()?;
        let double_sided = r.read_u8()? != 0;
        let unlit = r.read_u8()? != 0;
        let base_color_texture = r.read_tex_info()?;
        let metallic_roughness_texture = r.read_tex_info()?;
        let normal_texture = if r.read_u8()? == 0 {
            None
        } else {
            Some(NormalTextureInfo {
                index: r.read_u32()? as usize,
                tex_coord: r.read_u32()?,
                scale: r.read_f32()?,
                transform: r.read_transform()?,
            })
        };
        let occlusion_texture = if r.read_u8()? == 0 {
            None
        } else {
            Some(OcclusionTextureInfo {
                index: r.read_u32()? as usize,
                tex_coord: r.read_u32()?,
                strength: r.read_f32()?,
                transform: r.read_transform()?,
            })
        };
        let emissive_texture = r.read_tex_info()?;
        materials.push(Material {
            name,
            pbr: PbrMetallicRoughness {
                base_color_factor,
                base_color_texture,
                metallic_factor,
                roughness_factor,
                metallic_roughness_texture,
            },
            normal_texture,
            occlusion_texture,
            emissive_texture,
            emissive_factor,
            alpha_mode,
            alpha_cutoff,
            double_sided,
            unlit,
        });
    }

    let samp_n = r.read_u32()? as usize;
    let mut samplers = Vec::with_capacity(samp_n);
    for _ in 0..samp_n {
        samplers.push(Sampler {
            mag_filter: r.read_opt_u32()?,
            min_filter: r.read_opt_u32()?,
            wrap_s: r.read_opt_u32()?,
            wrap_t: r.read_opt_u32()?,
        });
    }

    let tex_n = r.read_u32()? as usize;
    let mut textures = Vec::with_capacity(tex_n);
    for _ in 0..tex_n {
        textures.push(Texture {
            name: r.read_opt_str()?,
            sampler: r.read_opt_usize()?,
            source: r.read_opt_usize()?,
        });
    }

    let img_n = r.read_u32()? as usize;
    let mut images = Vec::with_capacity(img_n);
    for _ in 0..img_n {
        let name = r.read_opt_str()?;
        let uri = r.read_str()?;
        let mime_type = r.read_str()?;
        let blen = r.read_u32()? as usize;
        let embedded_bytes = r.read_bytes(blen)?.to_vec();
        images.push(TileImageMeta {
            name,
            uri,
            mime_type,
            embedded_bytes,
        });
    }

    Ok(TileSceneMeta {
        materials,
        samplers,
        textures,
        images,
    })
}

// ===========================================================================
// Compact Little-Endian Binary Serialization: SLICE_BLOB (`BWS1`)
// ===========================================================================

#[inline]
fn extend_pod_slice<T>(out: &mut Vec<u8>, data: &[T]) {
    #[cfg(target_endian = "little")]
    {
        let byte_len = std::mem::size_of_val(data);
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, byte_len) };
        out.extend_from_slice(bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        compile_error!("below-wasm requires a little-endian target");
    }
}

pub fn serialized_slices_byte_len(slices: &[PrimSlice]) -> usize {
    let mut total = 8usize;
    for s in slices {
        let v = s.positions.len();
        total += 20;
        total += v * 12;
        if s.normals.is_some() {
            total += v * 12;
        }
        if s.uv0.is_some() {
            total += v * 8;
        }
        if s.uv1.is_some() {
            total += v * 8;
        }
        if s.colors.is_some() {
            total += v * 16;
        }
        total += s.indices.len() * 4;
    }
    total
}

/// Append a `SLICE_BLOB` (`BWS1`) representing `slices` onto `out`.
pub fn append_slices_blob(slices: &[PrimSlice], out: &mut Vec<u8>) {
    out.reserve(serialized_slices_byte_len(slices));
    out.extend_from_slice(SLICE_MAGIC);
    put_u32(out, slices.len() as u32);
    for s in slices {
        let mut flags = 0u32;
        if s.normals.is_some() {
            flags |= 1;
        }
        if s.uv0.is_some() {
            flags |= 2;
        }
        if s.uv1.is_some() {
            flags |= 4;
        }
        if s.colors.is_some() {
            flags |= 8;
        }
        put_u32(out, s.prim_index as u32);
        put_opt_u32(out, s.material_id);
        put_u32(out, flags);
        put_u32(out, s.positions.len() as u32);
        put_u32(out, s.indices.len() as u32);
        extend_pod_slice(out, &s.positions);
        if let Some(ref n) = s.normals {
            extend_pod_slice(out, n);
        }
        if let Some(ref u0) = s.uv0 {
            extend_pod_slice(out, u0);
        }
        if let Some(ref u1) = s.uv1 {
            extend_pod_slice(out, u1);
        }
        if let Some(ref c) = s.colors {
            extend_pod_slice(out, c);
        }
        extend_pod_slice(out, &s.indices);
    }
}

fn read_vec_pod<T: Copy>(r: &mut Reader<'_>, count: usize) -> Result<Vec<T>, String> {
    let byte_len = count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| "slice array length overflow".to_string())?;
    let bytes = r.read_bytes(byte_len)?;
    let mut out = Vec::<T>::with_capacity(count);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr() as *mut u8, byte_len);
        out.set_len(count);
    }
    Ok(out)
}

/// Deserialize one or more concatenated `SLICE_BLOB` (`BWS1`) messages from `buf`.
pub fn deserialize_concat_slices(buf: &[u8]) -> Result<Vec<Vec<PrimSlice>>, String> {
    let mut r = Reader::new(buf);
    let mut lists = Vec::new();
    while r.pos < buf.len() {
        if r.read_bytes(4)? != SLICE_MAGIC {
            return Err("invalid SLICE_BLOB magic".to_string());
        }
        let prim_count = r.read_u32()? as usize;
        let mut slices = Vec::with_capacity(prim_count);
        for _ in 0..prim_count {
            let prim_index = r.read_u32()? as usize;
            let material_id = r.read_opt_usize()?;
            let flags = r.read_u32()?;
            let vert_count = r.read_u32()? as usize;
            let idx_count = r.read_u32()? as usize;

            let positions = read_vec_pod::<[f32; 3]>(&mut r, vert_count)?;
            let normals = if (flags & 1) != 0 {
                Some(read_vec_pod::<[f32; 3]>(&mut r, vert_count)?)
            } else {
                None
            };
            let uv0 = if (flags & 2) != 0 {
                Some(read_vec_pod::<[f32; 2]>(&mut r, vert_count)?)
            } else {
                None
            };
            let uv1 = if (flags & 4) != 0 {
                Some(read_vec_pod::<[f32; 2]>(&mut r, vert_count)?)
            } else {
                None
            };
            let colors = if (flags & 8) != 0 {
                Some(read_vec_pod::<[f32; 4]>(&mut r, vert_count)?)
            } else {
                None
            };
            let indices = read_vec_pod::<u32>(&mut r, idx_count)?;

            slices.push(PrimSlice {
                prim_index,
                material_id,
                positions,
                normals,
                uv0,
                uv1,
                colors,
                indices,
            });
        }
        lists.push(slices);
    }
    Ok(lists)
}
