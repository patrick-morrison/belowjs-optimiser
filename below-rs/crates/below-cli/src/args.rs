//! CLI argument parser for `below` (`pack`, `tile`, `untile`, `info`).

use std::path::PathBuf;

use below_3tz::{TextureMode, TileCodec};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DracoPreset {
    Balanced,   // 16/12/14 edgebreaker
    Compact,    // 14/10/14 edgebreaker
    Exact,      // 20/20/20 edgebreaker
    Sequential, // 20/20/20 sequential (BelowVR single-GLB contract)
}

impl DracoPreset {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "balanced" => Ok(Self::Balanced),
            "compact" => Ok(Self::Compact),
            "exact" => Ok(Self::Exact),
            "sequential" | "seq" => Ok(Self::Sequential),
            _ => Err(format!(
                "Unknown preset \"{s}\". Expected: balanced, compact, exact, sequential"
            )),
        }
    }

    pub fn pos_bits(self) -> u8 {
        match self {
            Self::Balanced => 16,
            Self::Compact => 14,
            Self::Exact | Self::Sequential => 20,
        }
    }

    pub fn normal_bits(self) -> u8 {
        match self {
            Self::Balanced => 12,
            Self::Compact => 10,
            Self::Exact | Self::Sequential => 20,
        }
    }

    pub fn uv_bits(self) -> u8 {
        match self {
            Self::Balanced | Self::Compact => 14,
            Self::Exact | Self::Sequential => 20,
        }
    }

    pub fn color_bits(self) -> u8 {
        match self {
            Self::Balanced | Self::Compact => 8,
            Self::Exact | Self::Sequential => 20,
        }
    }

    pub fn is_edgebreaker(self) -> bool {
        !matches!(self, Self::Sequential)
    }
}

pub fn parse_codec(s: &str) -> Result<TileCodec, String> {
    match s.to_ascii_lowercase().as_str() {
        "none" | "raw" => Ok(TileCodec::None),
        "quantized" | "quant" => Ok(TileCodec::Quantized),
        "meshopt" => Ok(TileCodec::Meshopt),
        "draco" => Ok(TileCodec::Draco),
        _ => Err(format!(
            "Unknown codec \"{s}\". Expected: quantized, meshopt, draco, none"
        )),
    }
}

#[derive(Debug)]
pub enum Command {
    Info {
        input: PathBuf,
    },
    Pack {
        input: PathBuf,
        output: Option<PathBuf>,
        suffix: String,
        simplify: bool,
        target_polygons: usize,
        scale: f32,
        codec: TileCodec,
        preset: DracoPreset,
        encode_ktx2: bool,
        ktx2_quality: u32,
        max_texture: u32,
        threads: usize,
    },
    Tile {
        input: PathBuf,
        output: Option<PathBuf>,
        codec: TileCodec,
        preset: DracoPreset,
        max_leaf_tris: usize,
        branch_factor: usize,
        texture_mode: TextureMode,
        encode_ktx2: bool,
        ktx2_quality: u32,
        threads: usize,
    },
    Untile {
        input: PathBuf,
        output: Option<PathBuf>,
        max_depth: Option<usize>,
        max_error: Option<f64>,
        weld: bool,
        weld_tolerance: Option<f32>,
        target_polygons: Option<usize>,
        codec: TileCodec,
        preset: DracoPreset,
        threads: usize,
    },
    Help,
    Version,
}

pub fn print_usage() {
    eprintln!(
        r#"below v0.1.0 — 100% Pure-Rust Photogrammetry Optimiser & 3D Tiles 1.1 Tiler

USAGE:
  below <COMMAND> [OPTIONS]

COMMANDS:
  info   <in.glb>               Print polygon, vertex, primitive, material, texture, and extension stats
  pack   <in.glb> [options]     Optimise GLB (join, weld, QEM simplify, KTX2, quantized/meshopt/draco)
  tile   <in.glb> [options]     Build 3D Tiles 1.1 .3tz archive (Morton LBVH + parallel HLOD + KTX2)
  untile <in.3tz> [options]     Reconstruct single GLB from .3tz or tileset.json folder

TILE OPTIONS:
  -o, --output <path>           Output .3tz path (default: <name>.3tz)
  --codec <mode>                quantized | meshopt | draco | none (default: meshopt)
  --preset <name>               Draco preset: balanced | compact | exact | sequential (default: balanced)
  --leaf-tris <n>               Max triangles per leaf tile (default: 200000)
  --branch <n>                  BVH branch factor 2..8 (default: 4)
  --textures <mode>             external | embedded (default: external)
  --no-ktx2                     Keep non-KTX2 textures as-is without BelowKTX encoding
  --quality <1..255>            BelowKTX quality (default: 64)
  --max-texture <pixels>        Longest texture side allowed (default: 4096). PNG, JPEG and WebP
                                textures kept with --no-ktx2 keep their size too
  --workers <n>                 Worker threads (default: auto all cores)

UNTILE OPTIONS:
  -o, --output <path>           Output .glb path (default: <name>-merged.glb)
  --depth <n>                   Stop descending at tree depth n (default: leaves)
  --max-error <e>               Stop descending when geometricError <= e
  --weld                        Weld identical vertices across tile seams
  --weld-tolerance <eps>        O(N) quantized spatial-hash seam weld tolerance in meters
  --polygon <n>                 Simplify merged mesh to target polygon count
  --codec <mode>                none | quantized | meshopt | draco (default: none)
  --draco                       Shorthand for --codec draco
  --preset <name>               Draco preset: exact | balanced | compact | sequential (default: exact)
  --workers <n>                 Worker threads (default: auto all cores)

PACK OPTIONS:
  -o, --output <path>           Output .glb path (default: <name><suffix>.glb)
  --suffix <str>                Output filename suffix (default: -belowjs)
  --polygon <n>                 Target polygon count (default: 1200000)
  --no-simplify                 Skip simplification
  --scale <f>                   Uniform scene scale factor (default: 1.0)
  --codec <mode>                meshopt | quantized | draco | none (default: meshopt)
  --preset <name>               Draco preset (default: sequential)
  --no-ktx2                     Skip BelowKTX texture encoding
  --quality <1..255>            BelowKTX quality (default: 64)
  --workers <n>                 Worker threads (default: auto all cores)
"#
    );
}

pub fn parse_args(args: &[String]) -> Result<Command, String> {
    if args.len() < 2 {
        return Ok(Command::Help);
    }
    let cmd = args[1].as_str();
    match cmd {
        "-h" | "--help" | "help" => return Ok(Command::Help),
        "-V" | "--version" | "version" => return Ok(Command::Version),
        _ => {}
    }

    let rest = &args[2..];
    match cmd {
        "info" => {
            let input = rest
                .first()
                .ok_or("Usage: below info <input.glb>")?;
            Ok(Command::Info {
                input: PathBuf::from(input),
            })
        }
        "pack" => {
            let mut input: Option<PathBuf> = None;
            let mut output: Option<PathBuf> = None;
            let mut suffix = "-belowjs".to_string();
            let mut simplify = true;
            let mut target_polygons = 1_200_000usize;
            let mut scale = 1.0f32;
            let mut codec = TileCodec::Meshopt;
            let mut preset = DracoPreset::Sequential;
            let mut encode_ktx2 = true;
            let mut ktx2_quality = 64u32;
            let mut max_texture = 4096u32;
            let mut threads = 0usize;

            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "-o" | "--output" => {
                        i += 1;
                        output = Some(PathBuf::from(rest.get(i).ok_or("Missing value for --output")?));
                    }
                    "--suffix" => {
                        i += 1;
                        suffix = rest.get(i).ok_or("Missing value for --suffix")?.clone();
                    }
                    "--no-simplify" => simplify = false,
                    "--polygon" => {
                        i += 1;
                        target_polygons = rest
                            .get(i)
                            .ok_or("Missing value for --polygon")?
                            .parse()
                            .map_err(|_| "Invalid --polygon integer")?;
                    }
                    "--scale" => {
                        i += 1;
                        scale = rest
                            .get(i)
                            .ok_or("Missing value for --scale")?
                            .parse()
                            .map_err(|_| "Invalid --scale float")?;
                        if !scale.is_finite() || scale <= 0.0 {
                            return Err("--scale must be a positive finite number".into());
                        }
                    }
                    "--codec" => {
                        i += 1;
                        codec = parse_codec(rest.get(i).ok_or("Missing value for --codec")?)?;
                    }
                    "--preset" => {
                        i += 1;
                        preset = DracoPreset::parse(rest.get(i).ok_or("Missing value for --preset")?)?;
                    }
                    "--no-ktx2" => encode_ktx2 = false,
                    "--quality" => {
                        i += 1;
                        ktx2_quality = rest
                            .get(i)
                            .ok_or("Missing value for --quality")?
                            .parse()
                            .map_err(|_| "Invalid --quality integer")?;
                    }
                    "--max-texture" => {
                        i += 1;
                        max_texture = rest
                            .get(i)
                            .and_then(|v| v.parse().ok())
                            .filter(|&v| v >= 4)
                            .ok_or("--max-texture needs a size in pixels, such as 4096")?;
                    }
                    "--workers" | "-j" => {
                        i += 1;
                        threads = rest
                            .get(i)
                            .ok_or("Missing value for --workers")?
                            .parse()
                            .map_err(|_| "Invalid --workers integer")?;
                    }
                    "-h" | "--help" => return Ok(Command::Help),
                    s if s.starts_with('-') => return Err(format!("Unknown option for pack: {s}")),
                    s => {
                        if input.is_none() {
                            input = Some(PathBuf::from(s));
                        } else {
                            return Err(format!("Unexpected extra argument: {s}"));
                        }
                    }
                }
                i += 1;
            }
            let input = input.ok_or("Usage: below pack <input.glb> [options]")?;
            Ok(Command::Pack {
                input,
                output,
                suffix,
                simplify,
                target_polygons,
                scale,
                codec,
                preset,
                encode_ktx2,
                ktx2_quality,
                max_texture,
                threads,
            })
        }
        "tile" => {
            let mut input: Option<PathBuf> = None;
            let mut output: Option<PathBuf> = None;
            let mut codec = TileCodec::Meshopt;
            let mut preset = DracoPreset::Balanced;
            let mut max_leaf_tris = 200_000usize;
            let mut branch_factor = 4usize;
            let mut texture_mode = TextureMode::External;
            let mut encode_ktx2 = true;
            let mut ktx2_quality = 64u32;
            let mut threads = 0usize;

            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "-o" | "--output" => {
                        i += 1;
                        output = Some(PathBuf::from(rest.get(i).ok_or("Missing value for --output")?));
                    }
                    "--codec" => {
                        i += 1;
                        codec = parse_codec(rest.get(i).ok_or("Missing value for --codec")?)?;
                    }
                    "--preset" => {
                        i += 1;
                        preset = DracoPreset::parse(rest.get(i).ok_or("Missing value for --preset")?)?;
                    }
                    "--leaf-tris" => {
                        i += 1;
                        max_leaf_tris = rest
                            .get(i)
                            .ok_or("Missing value for --leaf-tris")?
                            .parse()
                            .map_err(|_| "Invalid --leaf-tris integer")?;
                    }
                    "--branch" => {
                        i += 1;
                        branch_factor = rest
                            .get(i)
                            .ok_or("Missing value for --branch")?
                            .parse()
                            .map_err(|_| "Invalid --branch integer")?;
                    }
                    "--textures" => {
                        i += 1;
                        let val = rest.get(i).ok_or("Missing value for --textures")?;
                        texture_mode = match val.to_ascii_lowercase().as_str() {
                            "external" => TextureMode::External,
                            "embedded" => TextureMode::Embedded,
                            _ => return Err(format!("Invalid --textures \"{val}\" (expected external or embedded)")),
                        };
                    }
                    "--no-ktx2" => encode_ktx2 = false,
                    "--quality" => {
                        i += 1;
                        ktx2_quality = rest
                            .get(i)
                            .ok_or("Missing value for --quality")?
                            .parse()
                            .map_err(|_| "Invalid --quality integer")?;
                    }
                    "--workers" | "-j" => {
                        i += 1;
                        threads = rest
                            .get(i)
                            .ok_or("Missing value for --workers")?
                            .parse()
                            .map_err(|_| "Invalid --workers integer")?;
                    }
                    "-h" | "--help" => return Ok(Command::Help),
                    s if s.starts_with('-') => return Err(format!("Unknown option for tile: {s}")),
                    s => {
                        if input.is_none() {
                            input = Some(PathBuf::from(s));
                        } else {
                            return Err(format!("Unexpected extra argument: {s}"));
                        }
                    }
                }
                i += 1;
            }
            let input = input.ok_or("Usage: below tile <input.glb> [options]")?;
            Ok(Command::Tile {
                input,
                output,
                codec,
                preset,
                max_leaf_tris,
                branch_factor,
                texture_mode,
                encode_ktx2,
                ktx2_quality,
                threads,
            })
        }
        "untile" => {
            let mut input: Option<PathBuf> = None;
            let mut output: Option<PathBuf> = None;
            let mut max_depth: Option<usize> = None;
            let mut max_error: Option<f64> = None;
            let mut weld = false;
            let mut weld_tolerance: Option<f32> = None;
            let mut target_polygons: Option<usize> = None;
            let mut codec = TileCodec::None;
            let mut preset = DracoPreset::Exact;
            let mut threads = 0usize;

            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "-o" | "--output" => {
                        i += 1;
                        output = Some(PathBuf::from(rest.get(i).ok_or("Missing value for --output")?));
                    }
                    "--depth" => {
                        i += 1;
                        max_depth = Some(
                            rest.get(i)
                                .ok_or("Missing value for --depth")?
                                .parse()
                                .map_err(|_| "Invalid --depth integer")?,
                        );
                    }
                    "--max-error" => {
                        i += 1;
                        max_error = Some(
                            rest.get(i)
                                .ok_or("Missing value for --max-error")?
                                .parse()
                                .map_err(|_| "Invalid --max-error float")?,
                        );
                    }
                    "--weld" => weld = true,
                    "--weld-tolerance" => {
                        i += 1;
                        let eps: f32 = rest
                            .get(i)
                            .ok_or("Missing value for --weld-tolerance")?
                            .parse()
                            .map_err(|_| "Invalid --weld-tolerance float")?;
                        weld_tolerance = Some(eps);
                    }
                    "--polygon" => {
                        i += 1;
                        target_polygons = Some(
                            rest.get(i)
                                .ok_or("Missing value for --polygon")?
                                .parse()
                                .map_err(|_| "Invalid --polygon integer")?,
                        );
                    }
                    "--draco" => codec = TileCodec::Draco,
                    "--codec" => {
                        i += 1;
                        codec = parse_codec(rest.get(i).ok_or("Missing value for --codec")?)?;
                    }
                    "--preset" => {
                        i += 1;
                        preset = DracoPreset::parse(rest.get(i).ok_or("Missing value for --preset")?)?;
                    }
                    "--workers" | "-j" => {
                        i += 1;
                        threads = rest
                            .get(i)
                            .ok_or("Missing value for --workers")?
                            .parse()
                            .map_err(|_| "Invalid --workers integer")?;
                    }
                    "-h" | "--help" => return Ok(Command::Help),
                    s if s.starts_with('-') => return Err(format!("Unknown option for untile: {s}")),
                    s => {
                        if input.is_none() {
                            input = Some(PathBuf::from(s));
                        } else {
                            return Err(format!("Unexpected extra argument: {s}"));
                        }
                    }
                }
                i += 1;
            }
            let input = input.ok_or("Usage: below untile <input.3tz> [options]")?;
            Ok(Command::Untile {
                input,
                output,
                max_depth,
                max_error,
                weld,
                weld_tolerance,
                target_polygons,
                codec,
                preset,
                threads,
            })
        }
        other => Err(format!("Unknown command \"{other}\". Run `below --help` for usage.")),
    }
}
