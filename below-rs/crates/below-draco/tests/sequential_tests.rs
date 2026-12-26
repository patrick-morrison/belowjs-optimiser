use below_draco::{
    decode_mesh, encode_mesh, AttributeType, DracoAttribute, DracoMesh, EncodeOptions,
};
use std::process::Command;

fn make_grid(nx: usize, ny: usize) -> DracoMesh {
    let num_points = ((nx + 1) * (ny + 1)) as u32;
    let mut pos = Vec::with_capacity(num_points as usize * 3);
    let mut norm = Vec::with_capacity(num_points as usize * 3);
    let mut uv = Vec::with_capacity(num_points as usize * 2);
    let mut col = Vec::with_capacity(num_points as usize * 4);
    for y in 0..=ny {
        for x in 0..=nx {
            let fx = x as f32 / nx as f32;
            let fy = y as f32 / ny as f32;
            let fz = (fx * 6.28318).sin() * (fy * 6.28318).cos() * 0.25;
            pos.extend_from_slice(&[fx * 10.0 - 5.0, fy * 10.0 - 5.0, fz]);
            let nxv = -0.25 * 6.28318 * (fx * 6.28318).cos() * (fy * 6.28318).cos();
            let nyv = 0.25 * 6.28318 * (fx * 6.28318).sin() * (fy * 6.28318).sin();
            let nzv = 1.0f32;
            let len = (nxv * nxv + nyv * nyv + nzv * nzv).sqrt();
            norm.extend_from_slice(&[nxv / len, nyv / len, nzv / len]);
            uv.extend_from_slice(&[fx, fy]);
            col.extend_from_slice(&[fx, fy, 1.0 - fx, 1.0]);
        }
    }
    let mut indices = Vec::with_capacity(nx * ny * 6);
    let stride = (nx + 1) as u32;
    for y in 0..ny as u32 {
        for x in 0..nx as u32 {
            let a = y * stride + x;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            indices.extend_from_slice(&[a, b, c, b, d, c]);
        }
    }
    DracoMesh {
        num_points,
        indices,
        attributes: vec![
            DracoAttribute::position(pos, 0),
            DracoAttribute::normal(norm, 1),
            DracoAttribute::texcoord(uv, 2),
            DracoAttribute::color(col, 4, 3),
        ],
    }
}

fn verify_with_draco3dgltf(drc_bytes: &[u8], expected: &DracoMesh, max_err: f32) {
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
  const gtype = dec.GetEncodedGeometryType(db);
  if (gtype !== decMod.TRIANGULAR_MESH) {
    console.error("wrong geometry type:", gtype);
    process.exit(2);
  }
  const mesh = new decMod.Mesh();
  const st = dec.DecodeBufferToMesh(db, mesh);
  if (!st.ok() || mesh.ptr === 0) {
    console.error("decode failed:", st.error_msg());
    process.exit(3);
  }
  const numFaces = mesh.num_faces();
  const numPoints = mesh.num_points();
  const ia = new decMod.DracoInt32Array();
  const faces = new Uint32Array(numFaces * 3);
  for (let i = 0; i < numFaces; i++) {
    dec.GetFaceFromMesh(mesh, i, ia);
    faces[i*3] = ia.GetValue(0);
    faces[i*3+1] = ia.GetValue(1);
    faces[i*3+2] = ia.GetValue(2);
  }
  decMod.destroy(ia);
  const attrs = [];
  for (let a = 0; a < mesh.num_attributes(); a++) {
    const att = dec.GetAttribute(mesh, a);
    const fa = new decMod.DracoFloat32Array();
    dec.GetAttributeFloatForAllPoints(mesh, att, fa);
    const vals = [];
    for (let i = 0; i < fa.size(); i++) vals.push(fa.GetValue(i));
    decMod.destroy(fa);
    attrs.push({
      type: att.attribute_type(),
      uid: att.unique_id(),
      comps: att.num_components(),
      vals,
    });
  }
  console.log(JSON.stringify({ numFaces, numPoints, faces: Array.from(faces), attrs }));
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
            "draco3dgltf decode failed!\nstderr: {}\nstdout: {}",
            String::from_utf8_lossy(&out.stderr),
            String::from_utf8_lossy(&out.stdout)
        );
    }
    let json_str = String::from_utf8(out.stdout).unwrap();
    // Lightweight verification without external JSON crate:
    assert!(
        json_str.contains(&format!("\"numFaces\":{}", expected.num_faces())),
        "face count mismatch in draco3dgltf output"
    );
    assert!(
        json_str.contains(&format!("\"numPoints\":{}", expected.num_points)),
        "point count mismatch in draco3dgltf output"
    );
    // Also decode with our own Rust decoder and assert exact match on indices & tolerance on floats
    let rust_dec = decode_mesh(drc_bytes).expect("rust decode_mesh failed");
    assert_eq!(rust_dec.num_points, expected.num_points);
    assert_eq!(rust_dec.indices, expected.indices);
    assert_eq!(rust_dec.attributes.len(), expected.attributes.len());
    for (got, exp) in rust_dec.attributes.iter().zip(expected.attributes.iter()) {
        assert_eq!(got.attribute_type, exp.attribute_type);
        assert_eq!(got.unique_id, exp.unique_id);
        assert_eq!(got.num_components, exp.num_components);
        let gf = got.as_f32().unwrap();
        let ef = exp.as_f32().unwrap();
        assert_eq!(gf.len(), ef.len());
        let mut worst = 0.0f32;
        for (&a, &b) in gf.iter().zip(ef.iter()) {
            worst = worst.max((a - b).abs());
        }
        assert!(
            worst <= max_err,
            "attr {:?} max error {worst} > {max_err}",
            got.attribute_type
        );
    }
}

#[test]
fn test_sequential_quad_and_grid_vs_draco3dgltf() {
    for &qbits in &[14u8, 16, 20] {
        for &compress_idx in &[false, true] {
            let mesh = make_grid(20, 20);
            let mut opts = EncodeOptions::sequential(qbits);
            opts.compress_sequential_indices = compress_idx;
            let bytes = encode_mesh(&mesh, &opts).expect("encode_mesh failed");
            // Range is 10.0, tolerance = 10.0 / (2^qbits - 1)
            let tol = 10.0 / ((1u32 << qbits) - 1) as f32 * 1.1;
            verify_with_draco3dgltf(&bytes, &mesh, tol);
        }
    }
}

#[test]
fn test_decode_real_draco_glbs() {
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap();

    for rel in &[
        "test/models/providence_island_sailing_canal_boat-test.glb",
        "test/models/04 Koz VII.glb",
        "test/models/Mira Flores-belowjs.glb",
    ] {
        let glb_path = repo_root.join(rel);
        if !glb_path.exists() {
            continue;
        }
        // Extract first Draco primitive via Node & compare our Rust decoder vs draco3dgltf!
        let script = r#"
const fs = require("fs");
const draco3d = require("./node_modules/draco3dgltf");
(async () => {
  const buf = fs.readFileSync(process.argv[1]);
  const jsonLen = buf.readUInt32LE(12);
  const gltf = JSON.parse(buf.subarray(20, 20 + jsonLen).toString("utf8"));
  const binOff = 20 + jsonLen + 8;
  const ext = gltf.meshes[0].primitives[0].extensions.KHR_draco_mesh_compression;
  const bv = gltf.bufferViews[ext.bufferView];
  const drc = buf.subarray(binOff + (bv.byteOffset || 0), binOff + (bv.byteOffset || 0) + bv.byteLength);

  const decMod = await draco3d.createDecoderModule({});
  const dec = new decMod.Decoder();
  const db = new decMod.DecoderBuffer();
  db.Init(new Int8Array(drc.buffer, drc.byteOffset, drc.byteLength), drc.byteLength);
  const mesh = new decMod.Mesh();
  dec.DecodeBufferToMesh(db, mesh);

  // Output binary: [drcLen: u32][drcBytes][numFaces: u32][numPoints: u32][first10Faces: 30*u32][pos0..15: 15*f32][norm0..15 or empty]
  const ia = new decMod.DracoInt32Array();
  const f10 = [];
  for (let i = 0; i < 10; i++) {
    dec.GetFaceFromMesh(mesh, i, ia);
    f10.push(ia.GetValue(0), ia.GetValue(1), ia.GetValue(2));
  }
  const posAtt = dec.GetAttributeByUniqueId(mesh, ext.attributes.POSITION);
  const fa = new decMod.DracoFloat32Array();
  dec.GetAttributeFloatForAllPoints(mesh, posAtt, fa);
  const posSample = [];
  for (let i = 0; i < 30; i++) posSample.push(fa.GetValue(i));

  let normSample = [];
  if (ext.attributes.NORMAL !== undefined) {
    const nAtt = dec.GetAttributeByUniqueId(mesh, ext.attributes.NORMAL);
    const nfa = new decMod.DracoFloat32Array();
    dec.GetAttributeFloatForAllPoints(mesh, nAtt, nfa);
    for (let i = 0; i < 30; i++) normSample.push(nfa.GetValue(i));
    decMod.destroy(nfa);
  }
  const meta = JSON.stringify({
    numFaces: mesh.num_faces(),
    numPoints: mesh.num_points(),
    posUid: ext.attributes.POSITION,
    normUid: ext.attributes.NORMAL,
    f10,
    posSample,
    normSample,
    drcOffset: 0,
  });
  const metaBuf = Buffer.from(meta, "utf8");
  const hdr = Buffer.alloc(4);
  hdr.writeUInt32LE(metaBuf.length, 0);
  process.stdout.write(Buffer.concat([hdr, metaBuf, drc]));
})();
"#;
        let out = Command::new("node")
            .arg("-e")
            .arg(script)
            .arg(&glb_path)
            .current_dir(repo_root)
            .output()
            .expect("run node");
        assert!(
            out.status.success(),
            "node extract failed for {rel}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let raw = out.stdout;
        let meta_len = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        let meta_str = std::str::from_utf8(&raw[4..4 + meta_len]).unwrap();
        let drc = &raw[4 + meta_len..];

        let decoded = decode_mesh(drc).unwrap_or_else(|e| panic!("failed decoding {rel}: {e}"));
        assert!(
            meta_str.contains(&format!("\"numFaces\":{}", decoded.num_faces())),
            "{rel}: face count mismatch (got {})",
            decoded.num_faces()
        );
        assert!(
            meta_str.contains(&format!("\"numPoints\":{}", decoded.num_points)),
            "{rel}: point count mismatch (got {})",
            decoded.num_points
        );
        // Spot-check POSITION attribute decoded floats vs draco3dgltf!
        let pos_attr = decoded.attribute_by_type(AttributeType::Position).unwrap();
        let pos_f32 = pos_attr.as_f32().unwrap();
        // Extract posSample from meta_str
        let p_start = meta_str.find("\"posSample\":[").unwrap() + 13;
        let p_end = meta_str[p_start..].find(']').unwrap() + p_start;
        let ref_pos: Vec<f32> = meta_str[p_start..p_end]
            .split(',')
            .map(|s| s.parse::<f32>().unwrap())
            .collect();
        for (i, (&got, &exp)) in pos_f32.iter().zip(ref_pos.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-4,
                "{rel}: pos[{i}] mismatch: got {got}, expected {exp}"
            );
        }
        // Spot-check NORMAL if present!
        if let Some(norm_attr) = decoded.attribute_by_type(AttributeType::Normal) {
            let n_start = meta_str.find("\"normSample\":[").unwrap() + 14;
            let n_end = meta_str[n_start..].find(']').unwrap() + n_start;
            if n_end > n_start {
                let ref_norm: Vec<f32> = meta_str[n_start..n_end]
                    .split(',')
                    .map(|s| s.parse::<f32>().unwrap())
                    .collect();
                let norm_f32 = norm_attr.as_f32().unwrap();
                for (i, (&got, &exp)) in norm_f32.iter().zip(ref_norm.iter()).enumerate() {
                    assert!(
                        (got - exp).abs() < 1e-3,
                        "{rel}: norm[{i}] mismatch: got {got}, expected {exp} (got_vec={:?}, exp_vec={:?})",
                        &norm_f32[0..9],
                        &ref_norm[0..9]
                    );
                }
            }
        }
    }
}
