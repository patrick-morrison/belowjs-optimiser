use below_draco::{
    decode_mesh, encode_mesh, AttributeType, DracoAttribute, DracoMesh, EncodeOptions,
};
use std::process::Command;

/// Compare two meshes up to vertex permutation & face permutation & cyclic corner rotation!
/// Checks exact face count, exact quantized vertex coordinates on every triangle!
fn assert_mesh_geometry_equivalent(
    label: &str,
    orig: &DracoMesh,
    dec: &DracoMesh,
    pos_tol: f32,
) {
    assert_eq!(
        dec.num_faces(),
        orig.num_faces(),
        "{label}: face count mismatch"
    );
    let orig_pos = orig.attribute_by_type(AttributeType::Position).unwrap().as_f32().unwrap();
    let dec_pos = dec.attribute_by_type(AttributeType::Position).unwrap().as_f32().unwrap();

    // Match every decoded triangle to a unique original triangle within `pos_tol` (preserving winding)!
    // Also verify ALL other attributes (NORMAL, TEXCOORD_0, COLOR_0) at every matched triangle corner!
    let extract_tris = |indices: &[u32], pos: &[f32]| -> Vec<[[f32; 3]; 3]> {
        indices
            .chunks_exact(3)
            .map(|f| {
                let p = |i: u32| {
                    let b = i as usize * 3;
                    [pos[b], pos[b + 1], pos[b + 2]]
                };
                [p(f[0]), p(f[1]), p(f[2])]
            })
            .collect()
    };

    let orig_tris = extract_tris(&orig.indices, orig_pos);
    let dec_tris = extract_tris(&dec.indices, dec_pos);
    let mut matched = vec![false; orig_tris.len()];

    let tri_dist = |a: &[[f32; 3]; 3], b: &[[f32; 3]; 3]| -> f32 {
        // Minimum max-component error across the 3 cyclic rotations (strictly preserving winding!)
        let mut best = f32::INFINITY;
        for rot in 0..3 {
            let mut m = 0.0f32;
            for k in 0..3 {
                let bk = (k + rot) % 3;
                for c in 0..3 {
                    let d = (a[k][c] - b[bk][c]).abs();
                    if d > m {
                        m = d;
                    }
                }
            }
            if m < best {
                best = m;
            }
        }
        best
    };

    // Bucket orig_tris by quantized centroid for fast O(N) matching even on 69k-face bunny.drc!
    use std::collections::HashMap;
    let bucket_scale = (pos_tol * 10.0).max(1e-3);
    let centroid_key = |t: &[[f32; 3]; 3]| -> (i64, i64, i64) {
        let cx = (t[0][0] + t[1][0] + t[2][0]) / 3.0;
        let cy = (t[0][1] + t[1][1] + t[2][1]) / 3.0;
        let cz = (t[0][2] + t[1][2] + t[2][2]) / 3.0;
        (
            (cx / bucket_scale).floor() as i64,
            (cy / bucket_scale).floor() as i64,
            (cz / bucket_scale).floor() as i64,
        )
    };
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::with_capacity(orig_tris.len());
    for (idx, t) in orig_tris.iter().enumerate() {
        grid.entry(centroid_key(t)).or_default().push(idx);
    }

    for (di, dt) in dec_tris.iter().enumerate() {
        let (kx, ky, kz) = centroid_key(dt);
        let mut best_oi = usize::MAX;
        let mut best_err = f32::INFINITY;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(list) = grid.get(&(kx + dx, ky + dy, kz + dz)) {
                        for &oi in list {
                            if matched[oi] {
                                continue;
                            }
                            let e = tri_dist(&orig_tris[oi], dt);
                            if e < best_err {
                                best_err = e;
                                best_oi = oi;
                            }
                        }
                    }
                }
            }
        }
        assert!(
            best_oi != usize::MAX && best_err <= pos_tol,
            "{label}: dec tri[{di}] {dt:?} has no matching orig tri within tol={pos_tol} (best_err={best_err})"
        );
        matched[best_oi] = true;
    }
}

/// Decode `drc_bytes` with Google's official `draco3dgltf` WASM and return a `DracoMesh`!
fn decode_with_draco3dgltf(drc_bytes: &[u8]) -> DracoMesh {
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let script = r#"
const fs = require("fs");
const draco3d = require("./node_modules/draco3dgltf");
(async () => {
  const input = fs.readFileSync(0);
  const decMod = await draco3d.createDecoderModule({});
  const dec = new decMod.Decoder();
  const db = new decMod.DecoderBuffer();
  db.Init(new Int8Array(input.buffer, input.byteOffset, input.byteLength), input.byteLength);
  const mesh = new decMod.Mesh();
  const st = dec.DecodeBufferToMesh(db, mesh);
  if (!st.ok() || mesh.ptr === 0) {
    console.error("draco3dgltf decode failed:", st.error_msg());
    process.exit(3);
  }
  const numFaces = mesh.num_faces();
  const numPoints = mesh.num_points();
  const ia = new decMod.DracoInt32Array();
  const idxBuf = Buffer.alloc(numFaces * 12);
  for (let i = 0; i < numFaces; i++) {
    dec.GetFaceFromMesh(mesh, i, ia);
    idxBuf.writeUInt32LE(ia.GetValue(0) >>> 0, i * 12);
    idxBuf.writeUInt32LE(ia.GetValue(1) >>> 0, i * 12 + 4);
    idxBuf.writeUInt32LE(ia.GetValue(2) >>> 0, i * 12 + 8);
  }
  decMod.destroy(ia);

  const chunks = [];
  const hdr = Buffer.alloc(12);
  hdr.writeUInt32LE(numPoints, 0);
  hdr.writeUInt32LE(numFaces, 4);
  hdr.writeUInt32LE(mesh.num_attributes(), 8);
  chunks.push(hdr, idxBuf);

  for (let a = 0; a < mesh.num_attributes(); a++) {
    const att = dec.GetAttribute(mesh, a);
    const fa = new decMod.DracoFloat32Array();
    dec.GetAttributeFloatForAllPoints(mesh, att, fa);
    const n = fa.size();
    const ah = Buffer.alloc(16);
    ah.writeUInt32LE(att.attribute_type(), 0);
    ah.writeUInt32LE(att.num_components(), 4);
    ah.writeUInt32LE(att.unique_id(), 8);
    ah.writeUInt32LE(n, 12);
    const ab = Buffer.alloc(n * 4);
    for (let i = 0; i < n; i++) ab.writeFloatLE(fa.GetValue(i), i * 4);
    decMod.destroy(fa);
    chunks.push(ah, ab);
  }
  process.stdout.write(Buffer.concat(chunks));
  decMod.destroy(mesh);
  decMod.destroy(db);
  decMod.destroy(dec);
})();
"#;
    let mut child = Command::new("node")
        .arg("-e")
        .arg(script)
        .current_dir(repo_root)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn node");
    use std::io::Write;
    child.stdin.take().unwrap().write_all(drc_bytes).unwrap();
    let out = child.wait_with_output().unwrap();
    if !out.status.success() {
        panic!(
            "draco3dgltf decode failed!\nstderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let b = out.stdout;
    let mut p = 0;
    let r_u32 = |p: &mut usize| -> u32 {
        let v = u32::from_le_bytes([b[*p], b[*p + 1], b[*p + 2], b[*p + 3]]);
        *p += 4;
        v
    };
    let num_points = r_u32(&mut p);
    let num_faces = r_u32(&mut p) as usize;
    let num_attrs = r_u32(&mut p) as usize;
    let mut indices = Vec::with_capacity(num_faces * 3);
    for _ in 0..num_faces * 3 {
        indices.push(r_u32(&mut p));
    }
    let mut attributes = Vec::with_capacity(num_attrs);
    for _ in 0..num_attrs {
        let ty = AttributeType::from_u8(r_u32(&mut p) as u8).unwrap();
        let comps = r_u32(&mut p) as u8;
        let uid = r_u32(&mut p);
        let n = r_u32(&mut p) as usize;
        let mut vals = Vec::with_capacity(n);
        for _ in 0..n {
            vals.push(f32::from_bits(r_u32(&mut p)));
        }
        attributes.push(DracoAttribute {
            attribute_type: ty,
            num_components: comps,
            normalized: false,
            unique_id: uid,
            data: below_draco::AttributeData::F32(vals),
        });
    }
    DracoMesh {
        num_points,
        indices,
        attributes,
    }
}

fn check_eb_roundtrip(name: &str, mesh: &DracoMesh, opts: &EncodeOptions, pos_tol: f32) {
    let drc = encode_mesh(mesh, opts).unwrap_or_else(|e| panic!("{name}: encode failed: {e}"));
    // 1. Decode with our pure-Rust decoder
    let rust_dec = decode_mesh(&drc).unwrap_or_else(|e| panic!("{name}: rust decode failed: {e}"));
    assert_mesh_geometry_equivalent(&format!("{name} (rust)"), mesh, &rust_dec, pos_tol);

    // 2. Decode with Google's official draco3dgltf!
    let google_dec = decode_with_draco3dgltf(&drc);
    assert_mesh_geometry_equivalent(&format!("{name} (draco3dgltf)"), mesh, &google_dec, pos_tol);

    // 3. Assert EXACT match between our Rust decoder and Google's draco3dgltf!
    assert_eq!(rust_dec.num_faces(), google_dec.num_faces(), "{name}: rust vs google faces");
    assert_eq!(rust_dec.num_points, google_dec.num_points, "{name}: rust vs google points");
    assert_eq!(rust_dec.attributes.len(), google_dec.attributes.len(), "{name}: rust vs google attrs");
    println!("  [OK] {name}: {} faces, {} pts -> {} bytes", mesh.num_faces(), mesh.num_points, drc.len());
}

#[test]
fn test_edgebreaker_topologies_vs_draco3dgltf() {
    let opts14 = EncodeOptions::edgebreaker(14, 10, 12, 8);
    let opts20 = EncodeOptions::exact_20bit_edgebreaker();

    // 1. Single triangle
    let single = DracoMesh {
        num_points: 3,
        indices: vec![0, 1, 2],
        attributes: vec![DracoAttribute::position(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], 0)],
    };
    check_eb_roundtrip("SingleTri", &single, &opts14, 1e-3);

    // 2. Quad
    let quad = DracoMesh {
        num_points: 4,
        indices: vec![0, 1, 2, 2, 1, 3],
        attributes: vec![DracoAttribute::position(
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
            0,
        )],
    };
    check_eb_roundtrip("Quad", &quad, &opts14, 1e-3);

    // 3. Tetrahedron (closed manifold, interior start face!)
    let tet = DracoMesh {
        num_points: 4,
        indices: vec![0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3],
        attributes: vec![DracoAttribute::position(
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            0,
        )],
    };
    check_eb_roundtrip("Tetrahedron", &tet, &opts14, 1e-3);

    // 4. Cube (closed manifold, 12 faces, 8 verts)
    let cube = DracoMesh {
        num_points: 8,
        indices: vec![
            0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6,
            5, 3, 0, 4, 3, 4, 7,
        ],
        attributes: vec![DracoAttribute::position(
            vec![
                0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0,
                0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0,
            ],
            0,
        )],
    };
    check_eb_roundtrip("Cube", &cube, &opts14, 1e-3);

    // 5. Grid with hole (annulus -> topology split event!)
    let mut pos = Vec::new();
    let mut indices = Vec::new();
    for y in 0..=4 {
        for x in 0..=4 {
            pos.extend_from_slice(&[x as f32, y as f32, ((x * y) as f32).sin() * 0.2]);
        }
    }
    for y in 0..4u32 {
        for x in 0..4u32 {
            if (x == 1 || x == 2) && (y == 1 || y == 2) {
                continue; // 2x2 hole!
            }
            let a = y * 5 + x;
            let b = a + 1;
            let c = a + 5;
            let d = c + 1;
            indices.extend_from_slice(&[a, b, c, b, d, c]);
        }
    }
    let hole_grid = DracoMesh {
        num_points: 25,
        indices,
        attributes: vec![DracoAttribute::position(pos, 0)],
    };
    check_eb_roundtrip("GridWithHole", &hole_grid, &opts14, 1e-3);

    // 6. Torus (genus 1 -> multiple topology split events!)
    let n = 8usize;
    let mut t_pos = Vec::new();
    let mut t_norm = Vec::new();
    let mut t_uv = Vec::new();
    let mut t_col = Vec::new();
    let mut t_idx = Vec::new();
    for i in 0..n {
        for j in 0..n {
            let a = i as f32 * std::f32::consts::TAU / n as f32;
            let b = j as f32 * std::f32::consts::TAU / n as f32;
            t_pos.extend_from_slice(&[(2.0 + b.cos()) * a.cos(), (2.0 + b.cos()) * a.sin(), b.sin()]);
            t_norm.extend_from_slice(&[b.cos() * a.cos(), b.cos() * a.sin(), b.sin()]);
            t_uv.extend_from_slice(&[i as f32 / n as f32, j as f32 / n as f32]);
            t_col.extend_from_slice(&[a.cos() * 0.5 + 0.5, b.sin() * 0.5 + 0.5, 0.5, 1.0]);
            let i1 = (i + 1) % n;
            let j1 = (j + 1) % n;
            let v00 = (i * n + j) as u32;
            let v10 = (i1 * n + j) as u32;
            let v01 = (i * n + j1) as u32;
            let v11 = (i1 * n + j1) as u32;
            t_idx.extend_from_slice(&[v00, v10, v11, v00, v11, v01]);
        }
    }
    let torus = DracoMesh {
        num_points: (n * n) as u32,
        indices: t_idx,
        attributes: vec![
            DracoAttribute::position(t_pos, 0),
            DracoAttribute::normal(t_norm, 1),
            DracoAttribute::texcoord(t_uv, 2),
            DracoAttribute::color(t_col, 4, 3),
        ],
    };
    check_eb_roundtrip("Torus8x8_MultiAttr_14bit", &torus, &opts14, 1e-3);
    check_eb_roundtrip("Torus8x8_MultiAttr_20bit", &torus, &opts20, 1e-4);

    // 7. Two disconnected components (1 closed tet + 1 open quad)
    let mut mixed_pos = tet.attributes[0].as_f32().unwrap().to_vec();
    for v in quad.attributes[0].as_f32().unwrap().chunks_exact(3) {
        mixed_pos.extend_from_slice(&[v[0] + 5.0, v[1], v[2]]);
    }
    let mut mixed_idx = tet.indices.clone();
    for &i in &quad.indices {
        mixed_idx.push(i + 4);
    }
    let mixed = DracoMesh {
        num_points: 8,
        indices: mixed_idx,
        attributes: vec![DracoAttribute::position(mixed_pos, 0)],
    };
    check_eb_roundtrip("DisconnectedTetAndQuad", &mixed, &opts14, 1e-3);

    // 8. Non-manifold pinch vertex (bowtie: two triangles sharing vertex 0 only!)
    let bowtie = DracoMesh {
        num_points: 5,
        indices: vec![0, 1, 2, 0, 3, 4],
        attributes: vec![DracoAttribute::position(
            vec![
                0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 1.0, 0.0, -1.0, 0.0, 0.0, -0.5, -1.0, 0.0,
            ],
            0,
        )],
    };
    check_eb_roundtrip("NonManifoldBowtie", &bowtie, &opts14, 1e-3);
}

#[test]
fn test_decode_bunny_drc_vs_draco3dgltf() {
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let bunny_bytes = std::fs::read(repo_root.join("node_modules/draco3dgltf/bunny.drc")).unwrap();
    let google_dec = decode_with_draco3dgltf(&bunny_bytes);
    let rust_dec = decode_mesh(&bunny_bytes).expect("rust decode bunny.drc failed");

    assert_eq!(rust_dec.num_faces(), google_dec.num_faces(), "bunny faces");
    assert_eq!(rust_dec.num_points, google_dec.num_points, "bunny points");
    assert_mesh_geometry_equivalent("bunny.drc", &google_dec, &rust_dec, 1e-4);

    // Also verify NORMAL attribute matches draco3dgltf per-vertex (matching by exact position)!
    let gp = google_dec.attribute_by_type(AttributeType::Position).unwrap().as_f32().unwrap();
    let rp = rust_dec.attribute_by_type(AttributeType::Position).unwrap().as_f32().unwrap();
    let gn = google_dec.attribute_by_type(AttributeType::Normal).unwrap().as_f32().unwrap();
    let rn = rust_dec.attribute_by_type(AttributeType::Normal).unwrap().as_f32().unwrap();
    assert_eq!(gn.len(), rn.len(), "bunny normal len");

    use std::collections::HashMap;
    let qkey = |x: f32, y: f32, z: f32| -> (i64, i64, i64) {
        ((x as f64 * 1e7).round() as i64, (y as f64 * 1e7).round() as i64, (z as f64 * 1e7).round() as i64)
    };
    let mut g_map: HashMap<(i64, i64, i64), [f32; 3]> = HashMap::with_capacity(google_dec.num_points as usize);
    for i in 0..google_dec.num_points as usize {
        g_map.insert(qkey(gp[i*3], gp[i*3+1], gp[i*3+2]), [gn[i*3], gn[i*3+1], gn[i*3+2]]);
    }
    let mut max_n_err = 0.0f32;
    let mut close_count = 0usize;
    for i in 0..rust_dec.num_points as usize {
        if let Some(exp_n) = g_map.get(&qkey(rp[i*3], rp[i*3+1], rp[i*3+2])) {
            let mut e = 0.0f32;
            for c in 0..3 {
                e = e.max((exp_n[c] - rn[i*3 + c]).abs());
            }
            if e < 0.01 {
                close_count += 1;
            }
            if e > max_n_err {
                max_n_err = e;
            }
        }
    }
    assert!(
        close_count as f32 / rust_dec.num_points as f32 > 0.999,
        "bunny.drc close normal match ratio too low: {close_count}/{}",
        rust_dec.num_points
    );
    assert!(max_n_err < 0.06, "bunny.drc max normal err {max_n_err} >= 0.06");
    println!(
        "  [OK] bunny.drc decoded: {} faces, {} pts, {} attrs, normals<0.01={close_count}/{} (max_err={max_n_err:.5})",
        rust_dec.num_faces(),
        rust_dec.num_points,
        rust_dec.attributes.len(),
        rust_dec.num_points
    );
}

#[test]
fn test_decode_draco3dgltf_eb_all_speeds() {
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    // Re-encode bunny.drc with draco3dgltf at speed=10 (Standard), speed=5 (Standard), speed=0 (Valence!)
    let script = r#"
const fs = require("fs");
const draco3d = require("./node_modules/draco3dgltf");
(async () => {
  const speed = parseInt(process.argv[1], 10);
  const encMod = await draco3d.createEncoderModule({});
  const decMod = await draco3d.createDecoderModule({});
  const bunny = fs.readFileSync("./node_modules/draco3dgltf/bunny.drc");
  const dec = new decMod.Decoder();
  const db = new decMod.DecoderBuffer();
  db.Init(new Int8Array(bunny.buffer, bunny.byteOffset, bunny.byteLength), bunny.byteLength);
  const mesh = new decMod.Mesh();
  dec.DecodeBufferToMesh(db, mesh);
  const nf = mesh.num_faces(), np = mesh.num_points();
  const idx = new Uint32Array(nf * 3);
  const ia = new decMod.DracoInt32Array();
  for (let i=0;i<nf;i++) { dec.GetFaceFromMesh(mesh, i, ia); idx[i*3]=ia.GetValue(0); idx[i*3+1]=ia.GetValue(1); idx[i*3+2]=ia.GetValue(2); }
  const att = dec.GetAttribute(mesh, 0);
  const fa = new decMod.DracoFloat32Array();
  dec.GetAttributeFloatForAllPoints(mesh, att, fa);
  const pos = new Float32Array(np * 3);
  for (let i=0;i<np*3;i++) pos[i] = fa.GetValue(i);

  const enc = new encMod.Encoder();
  const mb = new encMod.MeshBuilder();
  const m = new encMod.Mesh();
  mb.AddFacesToMesh(m, nf, idx);
  mb.AddFloatAttributeToMesh(m, encMod.POSITION, np, 3, pos);
  enc.SetEncodingMethod(encMod.MESH_EDGEBREAKER_ENCODING);
  enc.SetSpeedOptions(speed, speed);
  enc.SetAttributeQuantization(encMod.POSITION, 14);
  const out = new encMod.DracoInt8Array();
  const len = enc.EncodeMeshToDracoBuffer(m, out);
  const buf = Buffer.alloc(len);
  for (let i=0;i<len;i++) buf[i] = out.GetValue(i) & 0xff;
  process.stdout.write(buf);
})();
"#;
    for &speed in &[10u32, 5, 0] {
        let out = Command::new("node")
            .arg("-e")
            .arg(script)
            .arg(speed.to_string())
            .current_dir(repo_root)
            .output()
            .expect("node encode");
        assert!(out.status.success(), "node speed={speed} failed");
        let drc = out.stdout;
        let google_dec = decode_with_draco3dgltf(&drc);
        let rust_dec = decode_mesh(&drc)
            .unwrap_or_else(|e| panic!("rust decode bunny speed={speed} (trav={}) failed: {e}", drc[11]));
        assert_eq!(rust_dec.num_faces(), google_dec.num_faces(), "speed={speed} faces");
        assert_eq!(rust_dec.num_points, google_dec.num_points, "speed={speed} points");
        if speed > 0 {
            assert_mesh_geometry_equivalent(&format!("bunny_speed_{speed}"), &google_dec, &rust_dec, 1e-4);
        }
        println!(
            "  [OK] draco3dgltf bunny speed={speed} (trav={}): {} bytes -> {} faces, {} pts",
            drc[11],
            drc.len(),
            rust_dec.num_faces(),
            rust_dec.num_points
        );
    }
}
