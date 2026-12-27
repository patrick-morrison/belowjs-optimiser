//! Flat glTF 2.0 scene data structures and MIME sniffing.

use crate::json::JsonValue;
use std::fmt;

/// Errors produced while reading or writing GLB files.
#[derive(Debug, Clone)]
pub enum GlbError {
    InvalidHeader(String),
    InvalidChunk(String),
    InvalidJson(String),
    InvalidGltf(String),
    UnsupportedExtension(String),
    Io(String),
}

impl fmt::Display for GlbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GlbError::InvalidHeader(s) => write!(f, "GLB header error: {}", s),
            GlbError::InvalidChunk(s) => write!(f, "GLB chunk error: {}", s),
            GlbError::InvalidJson(s) => write!(f, "GLB JSON error: {}", s),
            GlbError::InvalidGltf(s) => write!(f, "glTF error: {}", s),
            GlbError::UnsupportedExtension(s) => write!(f, "Unsupported glTF extension: {}", s),
            GlbError::Io(s) => write!(f, "I/O error: {}", s),
        }
    }
}

impl std::error::Error for GlbError {}

impl From<std::io::Error> for GlbError {
    fn from(e: std::io::Error) -> Self {
        GlbError::Io(e.to_string())
    }
}

/// Complete flat scene decoded from a GLB 2.0 file (all node world transforms baked into primitives).
#[derive(Debug, Clone, Default)]
pub struct Scene {
    pub primitives: Vec<MeshPrim>,
    pub materials: Vec<Material>,
    pub textures: Vec<Texture>,
    pub images: Vec<ImageData>,
    pub samplers: Vec<Sampler>,
    pub asset_generator: Option<String>,
    /// `asset.copyright` and `asset.extras`: where model sites put the author, licence and source.
    pub asset_copyright: Option<String>,
    pub asset_extras: Option<JsonValue>,
    /// Centre of the box a viewer draws around the file as read (see [`Scene::record_centre`]).
    pub viewer_centre: Option<[f64; 3]>,
}

impl Scene {
    /// Note in `asset.extras.belowCentre` where viewers centre the source model.
    ///
    /// three.js boxes each part of a model by its own bounds, turned by its node. On a turned
    /// node that box is looser than the geometry, and off to one side. Baking the nodes into the
    /// vertices tightens it, so a viewer that centres models would put source and output up to a
    /// metre apart. A file that already has a record keeps it: that is the original source's.
    pub fn record_centre(&mut self, scale: f64) {
        const KEY: &str = "belowCentre";
        let Some(centre) = self.viewer_centre else {
            return;
        };
        let place = |v: [f64; 3]| JsonValue::Array(v.map(|n| JsonValue::Number(n * scale)).to_vec());
        let extras = self.asset_extras.get_or_insert_with(|| JsonValue::Object(Vec::new()));
        let JsonValue::Object(fields) = extras else {
            return; // Credits in some other form are worth more than this.
        };
        match fields.iter_mut().find(|(key, _)| key == KEY) {
            Some((_, kept)) => {
                let kept_centre: Option<Vec<f64>> = kept.as_array().map(|a| a.iter().filter_map(|n| n.as_f64()).collect());
                *kept = place(kept_centre.and_then(|v| v.try_into().ok()).unwrap_or(centre));
            }
            None => fields.push((KEY.to_string(), place(centre))),
        }
    }

    /// The credits as one JSON value for a tileset, whose `asset` has `extras` but no `copyright`.
    pub fn credits_json(&self) -> Option<String> {
        let extras = match (&self.asset_extras, &self.asset_copyright) {
            (None, None) => return None,
            (Some(extras), None) => extras.clone(),
            (extras, Some(copyright)) => {
                let mut fields = match extras {
                    Some(JsonValue::Object(fields)) => fields.clone(),
                    Some(other) => vec![("extras".to_string(), other.clone())],
                    None => Vec::new(),
                };
                if !fields.iter().any(|(key, _)| key == "copyright") {
                    fields.push(("copyright".to_string(), JsonValue::String(copyright.clone())));
                }
                JsonValue::Object(fields)
            }
        };
        Some(extras.to_json_string())
    }

    pub fn total_vertices(&self) -> usize {
        self.primitives.iter().map(|p| p.positions.len()).sum()
    }

    pub fn total_triangles(&self) -> usize {
        self.primitives.iter().map(|p| p.indices.len() / 3).sum()
    }

    /// World-space AABB across all primitives: `(min, max)`.
    pub fn bounds(&self) -> Option<([f32; 3], [f32; 3])> {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        let mut any = false;
        for prim in &self.primitives {
            for p in &prim.positions {
                any = true;
                if p[0] < min[0] { min[0] = p[0]; }
                if p[1] < min[1] { min[1] = p[1]; }
                if p[2] < min[2] { min[2] = p[2]; }
                if p[0] > max[0] { max[0] = p[0]; }
                if p[1] > max[1] { max[1] = p[1]; }
                if p[2] > max[2] { max[2] = p[2]; }
            }
        }
        if any { Some((min, max)) } else { None }
    }
}

/// The box positions are quantized over: its lowest corner and its longest side.
///
/// Primitives that touch must share one. Over separate boxes, the two copies of a shared vertex
/// round to different places and pinholes open along the join.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PositionGrid {
    pub origin: [f32; 3],
    pub size: f32,
}

impl PositionGrid {
    /// The tightest box around the whole scene, for a file that stands alone.
    pub fn around(scene: &Scene) -> Self {
        let (min, max) = scene.bounds().unwrap_or(([0.0; 3], [0.0; 3]));
        let size = (0..3).map(|k| max[k] - min[k]).fold(0.0f32, f32::max);
        Self { origin: min, size: size.max(1e-6) }
    }

    /// A box whose steps are a power of two and count from the world origin, for one tile of many.
    /// Neighbouring tiles of similar size then land on the same grid without knowing of each other.
    pub fn aligned(scene: &Scene, bits: u32) -> Self {
        let (min, max) = scene.bounds().unwrap_or(([0.0; 3], [0.0; 3]));
        let steps = ((1u64 << bits) - 1) as f64;
        let size = (0..3).map(|k| max[k] as f64 - min[k] as f64).fold(1e-6, f64::max);
        let mut step = (size / steps).log2().ceil().exp2();
        loop {
            let origin = min.map(|v| (v as f64 / step).floor() * step);
            if (0..3).all(|k| max[k] as f64 - origin[k] <= step * steps) {
                return Self { origin: origin.map(|v| v as f32), size: (step * steps) as f32 };
            }
            step *= 2.0;
        }
    }
}

/// Single flat triangle-mesh primitive in world space.
#[derive(Debug, Clone)]
pub struct MeshPrim {
    pub positions: Vec<[f32; 3]>,
    pub normals: Option<Vec<[f32; 3]>>,
    pub uvs: Option<Vec<[f32; 2]>>,
    pub colors: Option<Vec<[f32; 4]>>,
    pub indices: Vec<u32>,
    pub material_idx: usize,
}

impl MeshPrim {
    pub fn new(material_idx: usize) -> Self {
        Self {
            positions: Vec::new(),
            normals: None,
            uvs: None,
            colors: None,
            indices: Vec::new(),
            material_idx,
        }
    }

    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    pub fn bounds(&self) -> Option<([f32; 3], [f32; 3])> {
        if self.positions.is_empty() {
            return None;
        }
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for p in &self.positions {
            if p[0] < min[0] { min[0] = p[0]; }
            if p[1] < min[1] { min[1] = p[1]; }
            if p[2] < min[2] { min[2] = p[2]; }
            if p[0] > max[0] { max[0] = p[0]; }
            if p[1] > max[1] { max[1] = p[1]; }
            if p[2] > max[2] { max[2] = p[2]; }
        }
        Some((min, max))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlphaMode {
    Opaque,
    Mask,
    Blend,
}

impl Default for AlphaMode {
    fn default() -> Self {
        AlphaMode::Opaque
    }
}

impl AlphaMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            AlphaMode::Opaque => "OPAQUE",
            AlphaMode::Mask => "MASK",
            AlphaMode::Blend => "BLEND",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s {
            "MASK" => AlphaMode::Mask,
            "BLEND" => AlphaMode::Blend,
            _ => AlphaMode::Opaque,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TextureTransform {
    pub offset: [f32; 2],
    pub rotation: f32,
    pub scale: [f32; 2],
    pub tex_coord: Option<u32>,
}

impl Default for TextureTransform {
    fn default() -> Self {
        Self {
            offset: [0.0, 0.0],
            rotation: 0.0,
            scale: [1.0, 1.0],
            tex_coord: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TextureInfo {
    pub index: usize,
    pub tex_coord: u32,
    pub transform: Option<TextureTransform>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NormalTextureInfo {
    pub index: usize,
    pub tex_coord: u32,
    pub scale: f32,
    pub transform: Option<TextureTransform>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OcclusionTextureInfo {
    pub index: usize,
    pub tex_coord: u32,
    pub strength: f32,
    pub transform: Option<TextureTransform>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PbrMetallicRoughness {
    pub base_color_factor: [f32; 4],
    pub base_color_texture: Option<TextureInfo>,
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub metallic_roughness_texture: Option<TextureInfo>,
}

impl Default for PbrMetallicRoughness {
    fn default() -> Self {
        Self {
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            base_color_texture: None,
            metallic_factor: 1.0,
            roughness_factor: 1.0,
            metallic_roughness_texture: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Material {
    pub name: Option<String>,
    pub pbr: PbrMetallicRoughness,
    pub normal_texture: Option<NormalTextureInfo>,
    pub occlusion_texture: Option<OcclusionTextureInfo>,
    pub emissive_texture: Option<TextureInfo>,
    pub emissive_factor: [f32; 3],
    pub alpha_mode: AlphaMode,
    pub alpha_cutoff: f32,
    pub double_sided: bool,
    pub unlit: bool,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            name: None,
            pbr: PbrMetallicRoughness::default(),
            normal_texture: None,
            occlusion_texture: None,
            emissive_texture: None,
            emissive_factor: [0.0, 0.0, 0.0],
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
            unlit: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Texture {
    pub name: Option<String>,
    pub sampler: Option<usize>,
    /// Index into `Scene::images` (resolved from `extensions.KHR_texture_basisu.source` or `source`).
    pub source: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Sampler {
    pub mag_filter: Option<u32>,
    pub min_filter: Option<u32>,
    pub wrap_s: Option<u32>,
    pub wrap_t: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageData {
    pub name: Option<String>,
    pub mime_type: String,
    /// Raw encoded image bytes (empty if external `uri` was not loaded).
    pub data: Vec<u8>,
    /// Optional external URI (preserved for 3D Tiles external shared textures).
    pub uri: Option<String>,
}

impl ImageData {
    #[inline]
    pub fn is_ktx2(&self) -> bool {
        self.mime_type == "image/ktx2"
    }
}

/// 12-byte magic-byte MIME sniffing for embedded images.
/// Fixes mislabeled PNG/JPEG declared as `image/ktx2` (and vice versa).
pub fn sniff_image_mime(bytes: &[u8], declared: Option<&str>) -> String {
    const KTX2_MAGIC: [u8; 12] = [
        0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
    ];
    const PNG_MAGIC: [u8; 8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];

    if bytes.len() >= 12 && bytes[..12] == KTX2_MAGIC {
        return "image/ktx2".to_owned();
    }
    if bytes.len() >= 8 && bytes[..8] == PNG_MAGIC {
        return "image/png".to_owned();
    }
    if bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF {
        return "image/jpeg".to_owned();
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return "image/webp".to_owned();
    }
    if let Some(d) = declared {
        if !d.is_empty() {
            return d.to_owned();
        }
    }
    "application/octet-stream".to_owned()
}
