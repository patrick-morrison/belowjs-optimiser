//! Benchmark harness for `below-simplify` on extracted real photogrammetry `.bin` meshes.
//! Measures exact wall ms (1T and MT), output tris, achieved error, open edges, cross-page count,
//! and a spatial-grid sampled Hausdorff / RMS geometric deviation proxy.

use below_simplify::{
    compute_bounds_scale, cross_page_count, open_edge_count, simplify, SimplifyOptions,
};
use std::env;
use std::fs::File;
use std::io::{BufReader, Read};
use std::time::Instant;

struct MeshData {
    positions: Vec<[f32; 3]>,
    uvs: Option<Vec<[f32; 2]>>,
    page_ids: Option<Vec<u32>>,
    indices: Vec<u32>,
    num_pages: u32,
}

fn read_u32_le<R: Read>(r: &mut R) -> u32 {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).unwrap();
    u32::from_le_bytes(b)
}

fn load_bin(path: &str) -> MeshData {
    let f = File::open(path).unwrap_or_else(|e| panic!("failed to open {path}: {e}"));
    let mut r = BufReader::new(f);
    let v_count = read_u32_le(&mut r) as usize;
    let i_count = read_u32_le(&mut r) as usize;
    let flags = read_u32_le(&mut r);
    let num_pages = read_u32_le(&mut r);

    let mut pos_bytes = vec![0u8; v_count * 12];
    r.read_exact(&mut pos_bytes).unwrap();
    let mut positions = Vec::with_capacity(v_count);
    for c in pos_bytes.chunks_exact(12) {
        positions.push([
            f32::from_le_bytes(c[0..4].try_into().unwrap()),
            f32::from_le_bytes(c[4..8].try_into().unwrap()),
            f32::from_le_bytes(c[8..12].try_into().unwrap()),
        ]);
    }

    let uvs = if (flags & 1) != 0 {
        let mut uv_bytes = vec![0u8; v_count * 8];
        r.read_exact(&mut uv_bytes).unwrap();
        let mut out = Vec::with_capacity(v_count);
        for c in uv_bytes.chunks_exact(8) {
            out.push([
                f32::from_le_bytes(c[0..4].try_into().unwrap()),
                f32::from_le_bytes(c[4..8].try_into().unwrap()),
            ]);
        }
        Some(out)
    } else {
        None
    };

    let page_ids = if (flags & 2) != 0 {
        let mut pid_bytes = vec![0u8; v_count * 4];
        r.read_exact(&mut pid_bytes).unwrap();
        let mut out = Vec::with_capacity(v_count);
        for c in pid_bytes.chunks_exact(4) {
            out.push(u32::from_le_bytes(c.try_into().unwrap()));
        }
        Some(out)
    } else {
        None
    };

    let mut idx_bytes = vec![0u8; i_count * 4];
    r.read_exact(&mut idx_bytes).unwrap();
    let mut indices = Vec::with_capacity(i_count);
    for c in idx_bytes.chunks_exact(4) {
        indices.push(u32::from_le_bytes(c.try_into().unwrap()));
    }

    MeshData {
        positions,
        uvs,
        page_ids,
        indices,
        num_pages,
    }
}

/// Fast geometric quality proxy: for a uniform sample of simplified triangles, compute
/// perpendicular distance from original vertices inside that region or nearest surviving vertex
/// distance? Even better: measure point-to-simplified-mesh distance for a uniform stride of
/// original vertices against their nearest simplified triangle using a 64^3 spatial hash!
/// Returns `(rms_rel, p99_rel, max_rel)` relative to bounding box scale.
fn hausdorff_proxy(positions: &[[f32; 3]], orig_indices: &[u32], simp_indices: &[u32]) -> (f32, f32, f32) {
    let (min_p, scale) = compute_bounds_scale(positions);
    let inv_scale = 1.0 / scale;
    const G: usize = 64;
    let mut grid: Vec<Vec<u32>> = vec![Vec::new(); G * G * G];

    let cell_of = |p: [f32; 3]| -> (usize, usize, usize) {
        let cx = (((p[0] - min_p[0]) * inv_scale) * (G as f32 - 0.001)).clamp(0.0, (G - 1) as f32) as usize;
        let cy = (((p[1] - min_p[1]) * inv_scale) * (G as f32 - 0.001)).clamp(0.0, (G - 1) as f32) as usize;
        let cz = (((p[2] - min_p[2]) * inv_scale) * (G as f32 - 0.001)).clamp(0.0, (G - 1) as f32) as usize;
        (cx, cy, cz)
    };

    let num_simp = simp_indices.len() / 3;
    for t in 0..num_simp {
        let p0 = positions[simp_indices[t * 3] as usize];
        let p1 = positions[simp_indices[t * 3 + 1] as usize];
        let p2 = positions[simp_indices[t * 3 + 2] as usize];
        let c = [
            (p0[0] + p1[0] + p2[0]) / 3.0,
            (p0[1] + p1[1] + p2[1]) / 3.0,
            (p0[2] + p1[2] + p2[2]) / 3.0,
        ];
        let (cx, cy, cz) = cell_of(c);
        grid[(cx * G + cy) * G + cz].push(t as u32);
    }

    // Sample ~4000 original triangle centroids and compute exact point-to-triangle distance
    // against simplified triangles in the 3x3x3 neighborhood cells!
    let orig_tris = orig_indices.len() / 3;
    let stride = (orig_tris / 4000).max(1);
    let mut dists: Vec<f32> = Vec::with_capacity(4096);
    let mut sum_sq = 0.0f64;

    for t in (0..orig_tris).step_by(stride) {
        let p0 = positions[orig_indices[t * 3] as usize];
        let p1 = positions[orig_indices[t * 3 + 1] as usize];
        let p2 = positions[orig_indices[t * 3 + 2] as usize];
        let q = [
            (p0[0] + p1[0] + p2[0]) / 3.0,
            (p0[1] + p1[1] + p2[1]) / 3.0,
            (p0[2] + p1[2] + p2[2]) / 3.0,
        ];
        let (cx, cy, cz) = cell_of(q);
        let mut best_d2 = f32::INFINITY;
        for dx in -1isize..=1 {
            let nx = cx as isize + dx;
            if nx < 0 || nx >= G as isize { continue; }
            for dy in -1isize..=1 {
                let ny = cy as isize + dy;
                if ny < 0 || ny >= G as isize { continue; }
                for dz in -1isize..=1 {
                    let nz = cz as isize + dz;
                    if nz < 0 || nz >= G as isize { continue; }
                    let bucket = &grid[((nx as usize) * G + (ny as usize)) * G + (nz as usize)];
                    for &st in bucket {
                        let b = (st as usize) * 3;
                        let a = positions[simp_indices[b] as usize];
                        let b_p = positions[simp_indices[b + 1] as usize];
                        let c = positions[simp_indices[b + 2] as usize];
                        let d2 = point_tri_dist2(q, a, b_p, c);
                        if d2 < best_d2 {
                            best_d2 = d2;
                        }
                    }
                }
            }
        }
        if best_d2.is_finite() {
            let rel = best_d2.sqrt() * inv_scale;
            dists.push(rel);
            sum_sq += (rel as f64) * (rel as f64);
        }
    }

    if dists.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    dists.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let rms = (sum_sq / dists.len() as f64).sqrt() as f32;
    let p99 = dists[(dists.len() * 99) / 100];
    let max = *dists.last().unwrap();
    (rms, p99, max)
}

#[inline]
fn point_tri_dist2(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let sub = |u: [f32; 3], v: [f32; 3]| [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
    let dot = |u: [f32; 3], v: [f32; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return dot(ap, ap);
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return dot(bp, bp);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let q = [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]];
        let d = sub(p, q);
        return dot(d, d);
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return dot(cp, cp);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let q = [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]];
        let d = sub(p, q);
        return dot(d, d);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let bc = sub(c, b);
        let q = [b[0] + w * bc[0], b[1] + w * bc[1], b[2] + w * bc[2]];
        let d = sub(p, q);
        return dot(d, d);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let q = [
        a[0] + ab[0] * v + ac[0] * w,
        a[1] + ab[1] * v + ac[1] * w,
        a[2] + ab[2] * v + ac[2] * w,
    ];
    let d = sub(p, q);
    dot(d, d)
}

fn run_case(label: &str, mesh: &MeshData, target_tris: usize, max_error: f32) {
    let in_tris = mesh.indices.len() / 3;
    let open_before = open_edge_count(&mesh.positions, &mesh.indices);
    let use_uv = mesh.num_pages > 1;
    let uv_ref = if use_uv { mesh.uvs.as_deref() } else { None };
    let page_ref = mesh.page_ids.as_deref();

    for &(mode, threads) in &[("1T", 1usize), ("MT", 0usize)] {
        let opts = SimplifyOptions {
            threads,
            ..SimplifyOptions::default()
        };
        let t0 = Instant::now();
        let (out, err) = simplify(
            &mesh.positions,
            uv_ref,
            page_ref,
            &mesh.indices,
            target_tris,
            max_error,
            &opts,
        );
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let out_tris = out.len() / 3;
        let cp = page_ref.map_or(0, |p| cross_page_count(p, &out));
        let open_after = open_edge_count(&mesh.positions, &out);
        let (rms, p99, max_d) = hausdorff_proxy(&mesh.positions, &mesh.indices, &out);
        println!(
            "[{mode}] {label}: {in_tris} -> {out_tris} tris | {ms:.1} ms | err={err:.6} | rms={rms:.6} p99={p99:.6} max={max_d:.5} | open={open_before}->{open_after} | crossPage={cp}"
        );
    }
}

fn main() {
    let dir = env::args().nth(1).expect("usage: bench <meshes_dir>");
    let cases = [
        ("carlingford 8M->1.2M", "carlingford.bin", 1_200_000usize),
        ("junee 10.71M->1.2M", "junee.bin", 1_200_000usize),
        ("jarvenkari 6.85M->1.2M", "jarvenkari.bin", 1_200_000usize),
        ("cur01 20M->1.2M", "cur01.bin", 1_200_000usize),
        ("cur01 1.2M->500K", "cur01_1200k.bin", 500_000usize),
    ];
    for (label, file, target) in cases {
        let path = format!("{dir}/{file}");
        if std::path::Path::new(&path).exists() {
            let mesh = load_bin(&path);
            run_case(label, &mesh, target, 0.05);
        }
    }
}
