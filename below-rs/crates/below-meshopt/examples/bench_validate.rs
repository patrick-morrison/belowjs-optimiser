//! Benchmark & validation exporter for `below-glb` + `below-meshopt`.
//!
//! Usage:
//!   cargo run --release -p below-meshopt --example bench_validate -- [--export-dir /tmp/below_meshopt_val] [model_paths...]

use std::path::{Path, PathBuf};
use std::time::Instant;

use below_glb::{read_glb_file, write_glb};
use below_meshopt::{
    read_glb as read_glb_meshopt, write_glb_quantized, QuantizeOptions,
};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut export_dir: Option<PathBuf> = None;
    let mut paths: Vec<PathBuf> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        if args[i] == "--export-dir" && i + 1 < args.len() {
            export_dir = Some(PathBuf::from(&args[i + 1]));
            i += 2;
        } else {
            paths.push(PathBuf::from(&args[i]));
            i += 1;
        }
    }

    if paths.is_empty() {
        paths = vec![
            PathBuf::from("test/models/Awhina.glb"),
            PathBuf::from("test/models/carlingford.glb"),
            PathBuf::from("/Users/patrickmorrison/Downloads/Final Photogrammetry/01 Photogrammetry/CUR01_UE (Erie)/Models/CUR01_UE_20million.glb"),
        ];
    }

    if let Some(ref dir) = export_dir {
        std::fs::create_dir_all(dir).expect("create export dir");
    }

    for path in &paths {
        if !path.exists() {
            eprintln!("SKIP missing: {}", path.display());
            continue;
        }
        bench_model(path, export_dir.as_deref());
    }
}

fn bench_model(path: &Path, export_dir: Option<&Path>) {
    let fname = path.file_name().unwrap().to_string_lossy();
    let in_size = std::fs::metadata(path).unwrap().len();

    // 1. Read GLB
    let t0 = Instant::now();
    let mut scene = read_glb_file(path).expect("read_glb_file");
    let read_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let init_prims = scene.primitives.len();
    let init_verts = scene.total_vertices();
    let init_tris = scene.total_triangles();

    // 2. Join by material
    let t1 = Instant::now();
    scene.join_by_material();
    let join_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let joined_prims = scene.primitives.len();

    // 3. Weld exact
    let t2 = Instant::now();
    let welded = scene.weld_exact();
    let weld_ms = t2.elapsed().as_secs_f64() * 1000.0;
    let welded_verts = scene.total_vertices();

    // 4. Write uncompressed GLB (in-memory)
    let t_raw = Instant::now();
    let raw_glb = write_glb(&scene).expect("write_glb");
    let write_raw_ms = t_raw.elapsed().as_secs_f64() * 1000.0;

    // 5. QuantizeRaw (KHR_mesh_quantization only, 0ms GPU decode)
    let opts_qraw = QuantizeOptions::quantized_raw();
    let t3 = Instant::now();
    let qraw_glb = write_glb_quantized(&scene, &opts_qraw).expect("write_glb_quantized raw");
    let qraw_ms = t3.elapsed().as_secs_f64() * 1000.0;

    // 6. MeshoptCompressed (KHR_mesh_quantization + EXT_meshopt_compression v1 + OCTAHEDRAL + optimize)
    let opts_mopt = QuantizeOptions::meshopt();
    let t4 = Instant::now();
    let mopt_glb = write_glb_quantized(&scene, &opts_mopt).expect("write_glb_quantized meshopt");
    let mopt_ms = t4.elapsed().as_secs_f64() * 1000.0;

    // 7. MeshoptCompressed fast (no Tipsify reorder, pure encode speed)
    let mut opts_mopt_fast = QuantizeOptions::meshopt();
    opts_mopt_fast.optimize_mesh = false;
    let t4f = Instant::now();
    let mopt_fast_glb =
        write_glb_quantized(&scene, &opts_mopt_fast).expect("write_glb_quantized meshopt fast");
    let mopt_fast_ms = t4f.elapsed().as_secs_f64() * 1000.0;

    // 8. Pure-Rust Meshopt decode roundtrip check + max vertex error
    let t5 = Instant::now();
    let decoded = read_glb_meshopt(&mopt_glb).expect("pure-Rust read_glb meshopt");
    let decode_ms = t5.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(
        decoded.total_triangles(),
        scene.total_triangles(),
        "triangle count mismatch on {}",
        fname
    );

    // Also verify pure-Rust decode of qraw
    let dec_qraw = read_glb_meshopt(&qraw_glb).expect("pure-Rust read_glb qraw");
    assert_eq!(dec_qraw.total_triangles(), scene.total_triangles());
    let mut max_pos_err = 0.0f32;
    for (p_orig, p_dec) in scene.primitives.iter().zip(dec_qraw.primitives.iter()) {
        for (a, b) in p_orig.positions.iter().zip(p_dec.positions.iter()) {
            let err = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
            if err > max_pos_err {
                max_pos_err = err;
            }
        }
    }

    let img_bytes: usize = scene.images.iter().map(|im| im.data.len()).sum();

    println!(
        "=== {} ({:.2} MB, img={:.2} MB) ===",
        fname,
        in_size as f64 / 1048576.0,
        img_bytes as f64 / 1048576.0
    );
    println!(
        "  prims: {} -> {} | verts: {} -> {} (welded -{}) | tris: {}",
        init_prims, joined_prims, init_verts, welded_verts, welded, init_tris
    );
    println!(
        "  read={:.1}ms | join={:.1}ms | weld={:.1}ms | writeRaw={:.1}ms ({:.2} MB)",
        read_ms,
        join_ms,
        weld_ms,
        write_raw_ms,
        raw_glb.len() as f64 / 1048576.0
    );
    println!(
        "  QuantizedRaw:      {:.1}ms | {:.2} MB (geom {:.2} MB) | maxPosErr={:.6}",
        qraw_ms,
        qraw_glb.len() as f64 / 1048576.0,
        (qraw_glb.len().saturating_sub(img_bytes)) as f64 / 1048576.0,
        max_pos_err
    );
    println!(
        "  Meshopt (opt):     {:.1}ms | {:.2} MB (geom {:.2} MB) | rustDecode={:.1}ms",
        mopt_ms,
        mopt_glb.len() as f64 / 1048576.0,
        (mopt_glb.len().saturating_sub(img_bytes)) as f64 / 1048576.0,
        decode_ms
    );
    println!(
        "  Meshopt (no-opt):  {:.1}ms | {:.2} MB (geom {:.2} MB)",
        mopt_fast_ms,
        mopt_fast_glb.len() as f64 / 1048576.0,
        (mopt_fast_glb.len().saturating_sub(img_bytes)) as f64 / 1048576.0
    );

    if let Some(dir) = export_dir {
        let stem = path.file_stem().unwrap().to_string_lossy();
        let p_qraw = dir.join(format!("{}.qraw.glb", stem));
        let p_mopt = dir.join(format!("{}.meshopt.glb", stem));
        let p_mopt_v0 = dir.join(format!("{}.meshopt_v0.glb", stem));
        std::fs::write(&p_qraw, &qraw_glb).expect("write qraw");
        std::fs::write(&p_mopt, &mopt_glb).expect("write meshopt");

        // Also export a v0 (`0xa0`) meshopt GLB for smaller models (<100MB) so Node validates BOTH v0 & v1!
        if in_size < 100 * 1024 * 1024 {
            let mut opts_v0 = QuantizeOptions::meshopt();
            opts_v0.meshopt_version = 0;
            let glb_v0 = write_glb_quantized(&scene, &opts_v0).expect("write v0");
            std::fs::write(&p_mopt_v0, &glb_v0).expect("write v0 file");
        }
    }
}
