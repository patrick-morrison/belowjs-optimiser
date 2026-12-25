use belowktx::{encode_rgba_to_ktx2, EncodeOptions};
use std::env;
use std::fs;
use std::time::Instant;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 5 {
        eprintln!("Usage: belowktx <in.rgba> <width> <height> <out.ktx2> [quality=64] [srgb=1] [effort=1]");
        std::process::exit(1);
    }
    let rgba = fs::read(&args[1]).expect("read rgba");
    let width: u32 = args[2].parse().unwrap();
    let height: u32 = args[3].parse().unwrap();
    let out_path = &args[4];
    let quality: u32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(64);
    let is_srgb: bool = args.get(6).map(|s| s != "0").unwrap_or(true);
    let effort: u32 = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(1);

    let opts = EncodeOptions { is_srgb, quality, max_endpoints: 0, max_selectors: 0, effort };
    let t0 = Instant::now();
    let (ktx2, st) = encode_rgba_to_ktx2(&rgba, width, height, &opts).expect("encode");
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    fs::write(out_path, &ktx2).expect("write ktx2");

    println!(
        "BELOWKTX e={effort} q={quality} {width}x{height} levels={} ep={} sel={} alpha={} bytes={} total={:.1}ms [mip={:.1} fit={:.1} ep_cl={:.1} sel_cl={:.1} basislz={:.1}]",
        st.num_levels, st.num_endpoints, st.num_selectors, st.has_alpha,
        ktx2.len(), total_ms,
        st.mip_ms, st.fit_ms, st.ep_cluster_ms, st.sel_cluster_ms, st.basislz_ms
    );
}
