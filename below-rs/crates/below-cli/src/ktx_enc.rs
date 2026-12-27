//! Multi-threaded `belowktx` texture encoding pipeline for `below-cli`.
//!
//! - KTX2 pass-through (already-valid KTX 2.0 payloads are untouched unless they are too big).
//! - Magic-byte MIME sniffing automatically fixes mislabeled PNG/JPEG stored as `image/ktx2`.
//! - Encodes PNG/JPEG/WebP textures concurrently across all CPU cores via `std::thread::scope`.

use std::sync::atomic::{AtomicUsize, Ordering};

use belowktx::decode::Ktx2;

use crate::image_dec::{decode_image, detect_mime, fitted_size, resize, DecodedImage};

pub struct TextureEncodeInput<'a> {
    pub bytes: &'a [u8],
    pub mime_type: &'a str,
    pub is_srgb: bool,
}

pub struct TextureEncodeOutput {
    pub bytes: Vec<u8>,
    pub mime_type: String,
    pub was_encoded: bool,
    pub was_passthrough: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct KtxEncodeConfig {
    pub enabled: bool,
    pub quality: u32,
    /// Longest side allowed, in pixels.
    pub max_size: u32,
    pub threads: usize,
}

impl Default for KtxEncodeConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            quality: 64,
            max_size: u32::MAX,
            threads: 0,
        }
    }
}

/// Whether KTX2 encoding can start from this kind of image.
pub fn is_encodable(mime: &str) -> bool {
    matches!(mime, "image/png" | "image/jpeg" | "image/webp")
}

fn encode(img: DecodedImage, is_srgb: bool, cfg: KtxEncodeConfig) -> Result<TextureEncodeOutput, String> {
    let (width, height) = fitted_size(img.width, img.height, cfg.max_size);
    let img = resize(img, width, height, is_srgb);
    let opts = belowktx::EncodeOptions {
        is_srgb,
        quality: if is_srgb { cfg.quality } else { cfg.quality.max(128) },
        effort: if is_srgb { 0 } else { 1 },
        ..Default::default()
    };
    let (bytes, _stats) =
        belowktx::encode_pixels_to_ktx2(&img.pixels, img.width, img.height, img.channels, &opts)?;
    Ok(TextureEncodeOutput {
        bytes,
        mime_type: "image/ktx2".to_string(),
        was_encoded: true,
        was_passthrough: false,
    })
}

/// KTX2 textures stay as they are unless they are too big. Then their largest levels are dropped,
/// or if the file has no smaller ones, it is decoded and encoded again.
fn shrink_ktx2(inp: &TextureEncodeInput<'_>, cfg: KtxEncodeConfig) -> Result<Option<TextureEncodeOutput>, String> {
    let ktx = Ktx2::parse(inp.bytes)?;
    if ktx.width.max(ktx.height) <= cfg.max_size {
        return Ok(None);
    }
    if let Some(drop) = ktx.levels_above(cfg.max_size) {
        return Ok(Some(TextureEncodeOutput {
            bytes: ktx.without_top_levels(drop)?,
            mime_type: "image/ktx2".to_string(),
            was_encoded: false,
            was_passthrough: true,
        }));
    }
    let (channels, pixels) = ktx.decode_etc1s()?;
    let img = DecodedImage { width: ktx.width, height: ktx.height, channels, pixels };
    encode(img, inp.is_srgb, cfg).map(Some)
}

fn process_texture(inp: &TextureEncodeInput<'_>, cfg: KtxEncodeConfig) -> Result<TextureEncodeOutput, String> {
    let mime = detect_mime(inp.bytes).unwrap_or(inp.mime_type);
    if mime == "image/ktx2" && !inp.bytes.is_empty() {
        match shrink_ktx2(inp, cfg) {
            Ok(Some(smaller)) => return Ok(smaller),
            Ok(None) => {}
            Err(e) => eprintln!("Warning: a KTX2 texture was kept at its full size: {e}"),
        }
    } else if cfg.enabled && !inp.bytes.is_empty() {
        if !is_encodable(mime) {
            return Err(format!("A texture is in a format this can't read ({mime})"));
        }
        return encode(decode_image(inp.bytes)?, inp.is_srgb, cfg);
    }
    Ok(TextureEncodeOutput {
        bytes: inp.bytes.to_vec(),
        mime_type: mime.to_string(),
        was_encoded: false,
        was_passthrough: mime == "image/ktx2",
    })
}

/// Encode all textures in parallel across CPU cores using pure-Rust `belowktx`.
/// Already-valid KTX2 textures pass straight through unless they are above `max_size`.
pub fn encode_textures_parallel(
    inputs: &[TextureEncodeInput<'_>],
    cfg: KtxEncodeConfig,
) -> Result<Vec<TextureEncodeOutput>, String> {
    if inputs.is_empty() {
        return Ok(Vec::new());
    }

    let n_threads = if cfg.threads > 0 {
        cfg.threads
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    }
    .min(inputs.len().max(1));

    let process_one = |inp: &TextureEncodeInput<'_>| process_texture(inp, cfg);

    if n_threads <= 1 || inputs.len() == 1 {
        return inputs.iter().map(process_one).collect();
    }

    let next = AtomicUsize::new(0);
    let results: Vec<Vec<(usize, Result<TextureEncodeOutput, String>)>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            let next_ref = &next;
            handles.push(s.spawn(move || {
                let mut local = Vec::new();
                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= inputs.len() {
                        break;
                    }
                    local.push((idx, process_one(&inputs[idx])));
                }
                local
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut ordered: Vec<Option<TextureEncodeOutput>> = (0..inputs.len()).map(|_| None).collect();
    for batch in results {
        for (idx, res) in batch {
            ordered[idx] = Some(res?);
        }
    }
    Ok(ordered.into_iter().map(|o| o.unwrap()).collect())
}
