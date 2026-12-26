//! Multi-threaded `belowktx` texture encoding pipeline for `below-cli`.
//!
//! - Zero-copy KTX2 pass-through (already-valid KTX 2.0 payloads are untouched).
//! - Magic-byte MIME sniffing automatically fixes mislabeled PNG/JPEG stored as `image/ktx2`.
//! - Encodes PNG/JPEG textures concurrently across all CPU cores via `std::thread::scope`.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::image_dec::{decode_image, detect_mime, ensure_multiple_of_4};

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
    pub threads: usize,
}

impl Default for KtxEncodeConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            quality: 64,
            threads: 0,
        }
    }
}

/// Encode all textures in parallel across CPU cores using pure-Rust `belowktx`.
/// Already-valid KTX2 textures pass straight through with zero re-encoding.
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

    let process_one = |inp: &TextureEncodeInput<'_>| -> Result<TextureEncodeOutput, String> {
        if inp.bytes.is_empty() {
            return Ok(TextureEncodeOutput {
                bytes: Vec::new(),
                mime_type: inp.mime_type.to_string(),
                was_encoded: false,
                was_passthrough: false,
            });
        }
        let mime = detect_mime(inp.bytes).unwrap_or(inp.mime_type);
        if mime == "image/ktx2" {
            return Ok(TextureEncodeOutput {
                bytes: inp.bytes.to_vec(),
                mime_type: "image/ktx2".to_string(),
                was_encoded: false,
                was_passthrough: true,
            });
        }
        if !cfg.enabled || (mime != "image/png" && mime != "image/jpeg") {
            return Ok(TextureEncodeOutput {
                bytes: inp.bytes.to_vec(),
                mime_type: mime.to_string(),
                was_encoded: false,
                was_passthrough: false,
            });
        }

        let decoded = ensure_multiple_of_4(decode_image(inp.bytes)?);
        let opts = belowktx::EncodeOptions {
            is_srgb: inp.is_srgb,
            quality: if inp.is_srgb {
                cfg.quality
            } else {
                cfg.quality.max(128)
            },
            effort: if inp.is_srgb { 0 } else { 1 },
            ..Default::default()
        };
        let (ktx2, _stats) = belowktx::encode_pixels_to_ktx2(
            &decoded.pixels,
            decoded.width,
            decoded.height,
            decoded.channels,
            &opts,
        )?;
        Ok(TextureEncodeOutput {
            bytes: ktx2,
            mime_type: "image/ktx2".to_string(),
            was_encoded: true,
            was_passthrough: false,
        })
    };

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
