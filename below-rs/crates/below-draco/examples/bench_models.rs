//! Benchmark & cross-validation of `below-draco` (Sequential & Edgebreaker)
//! on real shipwreck photogrammetry GLBs (`Awhina.glb`, `K XI`, `carlingford.glb`)
//! with verification against Google's official `draco3dgltf@1.5.7`!
//!
//! Run with:
//!   cargo run --release --manifest-path below-rs/crates/below-draco/Cargo.toml --example bench_models

use below_draco::{
    decode_mesh, encode_mesh, AttributeType, DracoAttribute, DracoMesh, EncodeOptions,
};
use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

// Minimal zero-dep JSON value parser just for GLB header extraction (accessors, bufferViews, meshes).
#[derive(Debug, Clone)]
enum Json {
    Null,
    Bool(()),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        if let Json::Obj(pairs) = self {
            pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v)
        } else {
            None
        }
    }
    fn as_u64(&self) -> Option<u64> {
        match self {
            Json::Num(n) => Some(*n as u64),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn parse(&mut self) -> Json {
        self.skip_ws();
        match self.s[self.i] {
            b'{' => {
                self.i += 1;
                let mut pairs = Vec::new();
                loop {
                    self.skip_ws();
                    if self.s[self.i] == b'}' {
                        self.i += 1;
                        return Json::Obj(pairs);
                    }
                    let k = self.parse_str();
                    self.skip_ws();
                    assert_eq!(self.s[self.i], b':');
                    self.i += 1;
                    let v = self.parse();
                    pairs.push((k, v));
                    self.skip_ws();
                    if self.s[self.i] == b',' {
                        self.i += 1;
                    }
                }
            }
            b'[' => {
                self.i += 1;
                let mut arr = Vec::new();
                loop {
                    self.skip_ws();
                    if self.s[self.i] == b']' {
                        self.i += 1;
                        return Json::Arr(arr);
                    }
                    arr.push(self.parse());
                    self.skip_ws();
                    if self.s[self.i] == b',' {
                        self.i += 1;
                    }
                }
            }
            b'"' => Json::Str(self.parse_str()),
            b't' => {
                self.i += 4;
                Json::Bool(())
            }
            b'f' => {
                self.i += 5;
                Json::Bool(())
            }
            b'n' => {
                self.i += 4;
                Json::Null
            }
            _ => {
                let start = self.i;
                while self.i < self.s.len()
                    && (self.s[self.i].is_ascii_digit()
                        || matches!(self.s[self.i], b'-' | b'+' | b'.' | b'e' | b'E'))
                {
                    self.i += 1;
                }
                let n: f64 = std::str::from_utf8(&self.s[start..self.i])
                    .unwrap()
                    .parse()
                    .unwrap();
                Json::Num(n)
            }
        }
    }
    fn parse_str(&mut self) -> String {
        assert_eq!(self.s[self.i], b'"');
        self.i += 1;
        let mut out = String::new();
        while self.s[self.i] != b'"' {
            if self.s[self.i] == b'\\' {
                self.i += 1;
                out.push(self.s[self.i] as char);
            } else {
                out.push(self.s[self.i] as char);
            }
            self.i += 1;
        }
        self.i += 1;
        out
    }
}

fn load_glb_primitives(path: &Path, max_tris: usize) -> Vec<DracoMesh> {
    let raw = fs::read(path).expect("read glb");
    let json_len = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
    let gltf = JsonParser {
        s: &raw[20..20 + json_len],
        i: 0,
    }
    .parse();
    let bin_start = 20 + json_len + 8;
    let bin = &raw[bin_start..];

    let accessors = gltf.get("accessors").unwrap().as_arr().unwrap();
    let buffer_views = gltf.get("bufferViews").unwrap().as_arr().unwrap();
    let meshes = gltf.get("meshes").unwrap().as_arr().unwrap();

    let read_accessor_bytes = |acc_idx: usize| -> (&[u8], usize, usize, u64, usize) {
        let acc = &accessors[acc_idx];
        let bv_idx = acc.get("bufferView").unwrap().as_u64().unwrap() as usize;
        let bv = &buffer_views[bv_idx];
        let bv_off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let acc_off = acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let stride = bv.get("byteStride").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let count = acc.get("count").unwrap().as_u64().unwrap() as usize;
        let comp_type = acc.get("componentType").unwrap().as_u64().unwrap();
        let comps = match acc.get("type").unwrap().as_str().unwrap() {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            _ => 1,
        };
        (&bin[bv_off + acc_off..], count, comps, comp_type, stride)
    };

    let read_f32_vec = |acc_idx: usize| -> (Vec<f32>, u8) {
        let (slice, count, comps, comp_type, stride) = read_accessor_bytes(acc_idx);
        assert_eq!(comp_type, 5126, "expected FLOAT32 accessor");
        let elem_stride = if stride == 0 { comps * 4 } else { stride };
        let mut out = Vec::with_capacity(count * comps);
        for i in 0..count {
            let base = i * elem_stride;
            for c in 0..comps {
                let o = base + c * 4;
                out.push(f32::from_le_bytes([
                    slice[o],
                    slice[o + 1],
                    slice[o + 2],
                    slice[o + 3],
                ]));
            }
        }
        (out, comps as u8)
    };

    let mut result = Vec::new();
    let mut total_tris = 0usize;

    'outer: for m in meshes {
        for p in m.get("primitives").unwrap().as_arr().unwrap() {
            let attrs_obj = p.get("attributes").unwrap();
            let pos_idx = attrs_obj.get("POSITION").unwrap().as_u64().unwrap() as usize;
            let (pos, _) = read_f32_vec(pos_idx);
            let num_points = (pos.len() / 3) as u32;

            let indices = if let Some(idx_acc) = p.get("indices").and_then(|v| v.as_u64()) {
                let (slice, count, _, comp_type, _) = read_accessor_bytes(idx_acc as usize);
                let mut v = Vec::with_capacity(count);
                match comp_type {
                    5121 => {
                        for &b in &slice[..count] {
                            v.push(u32::from(b));
                        }
                    }
                    5123 => {
                        for c in slice[..count * 2].chunks_exact(2) {
                            v.push(u32::from(u16::from_le_bytes([c[0], c[1]])));
                        }
                    }
                    5125 => {
                        for c in slice[..count * 4].chunks_exact(4) {
                            v.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                        }
                    }
                    _ => panic!("unsupported index componentType {comp_type}"),
                }
                v
            } else {
                (0..num_points).collect()
            };

            let mut attributes = vec![DracoAttribute::position(pos, 0)];
            if let Some(n_acc) = attrs_obj.get("NORMAL").and_then(|v| v.as_u64()) {
                let (norm, _) = read_f32_vec(n_acc as usize);
                attributes.push(DracoAttribute::normal(norm, 1));
            }
            if let Some(uv_acc) = attrs_obj.get("TEXCOORD_0").and_then(|v| v.as_u64()) {
                let (uv, _) = read_f32_vec(uv_acc as usize);
                attributes.push(DracoAttribute::texcoord(uv, 2));
            }
            if let Some(c_acc) = attrs_obj.get("COLOR_0").and_then(|v| v.as_u64()) {
                let (col, nc) = read_f32_vec(c_acc as usize);
                attributes.push(DracoAttribute::color(col, nc, 3));
            }

            let tris = indices.len() / 3;
            result.push(DracoMesh {
                num_points,
                indices,
                attributes,
            });
            total_tris += tris;
            if max_tris > 0 && total_tris >= max_tris {
                break 'outer;
            }
        }
    }
    result
}

/// Verify a single Draco buffer decodes cleanly with Google's official `draco3dgltf` WASM
/// and check exact face count + vertex count!
fn verify_one_with_google(repo_root: &Path, drc: &[u8], expected_faces: usize) -> (usize, usize) {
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
    console.error("FAIL:", st.error_msg());
    process.exit(3);
  }
  console.log(mesh.num_faces() + " " + mesh.num_points());
  decMod.destroy(mesh); decMod.destroy(db); decMod.destroy(dec);
})();
"#;
    let mut child = Command::new("node")
        .arg("-e")
        .arg(script)
        .current_dir(repo_root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn node");
    use std::io::Write;
    child.stdin.take().unwrap().write_all(drc).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "draco3dgltf failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let s = String::from_utf8(out.stdout).unwrap();
    let mut parts = s.split_whitespace();
    let nf: usize = parts.next().unwrap().parse().unwrap();
    let np: usize = parts.next().unwrap().parse().unwrap();
    assert_eq!(nf, expected_faces, "draco3dgltf face count mismatch!");
    (nf, np)
}

fn main() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap();

    let models: &[(&str, &str, usize)] = &[
        ("Awhina (1.0M tris)", "test/models/Awhina.glb", 0),
        ("K XI (1.0M tris)", "test/models/dutch_submarine_hnlms_kxi.glb", 0),
        ("carlingford (1.2M slice)", "test/models/carlingford.glb", 1_200_000),
    ];

    let presets: &[(&str, EncodeOptions)] = &[
        ("SEQ-20bit (comp-idx)", EncodeOptions::exact_20bit_sequential()),
        ("EB-14/10/12 (3TZ)", EncodeOptions::edgebreaker(14, 10, 12, 8)),
        ("EB-20bit (exact)", EncodeOptions::exact_20bit_edgebreaker()),
    ];

    for &(label, rel, max_tris) in models {
        let path = repo_root.join(rel);
        if !path.exists() {
            println!("Skipping missing {rel}");
            continue;
        }
        let prims = load_glb_primitives(&path, max_tris);
        let total_tris: usize = prims.iter().map(|p| p.num_faces()).sum();
        let total_verts: usize = prims.iter().map(|p| p.num_points as usize).sum();
        println!(
            "\n=== {label}: {} prims, {total_tris} tris, {total_verts} verts ===",
            prims.len()
        );

        for (pname, opts) in presets {
            let t0 = Instant::now();
            let mut encoded_bufs = Vec::with_capacity(prims.len());
            for p in &prims {
                encoded_bufs.push(encode_mesh(p, opts).expect("encode_mesh"));
            }
            let enc_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let total_bytes: usize = encoded_bufs.iter().map(|b| b.len()).sum();

            let t1 = Instant::now();
            let mut dec_tris = 0usize;
            for (p, buf) in prims.iter().zip(encoded_bufs.iter()) {
                let dm = decode_mesh(buf).expect("decode_mesh");
                assert_eq!(dm.num_faces(), p.num_faces(), "{label}/{pname} rust dec faces");
                assert_eq!(dm.attributes.len(), p.attributes.len());
                // Spot-check bounding box matches closely
                let op = p.attribute_by_type(AttributeType::Position).unwrap().as_f32().unwrap();
                let dp = dm.attribute_by_type(AttributeType::Position).unwrap().as_f32().unwrap();
                let omin = op.iter().copied().fold(f32::INFINITY, f32::min);
                let dmin = dp.iter().copied().fold(f32::INFINITY, f32::min);
                assert!((omin - dmin).abs() < 0.05, "{label}/{pname} bbox min mismatch: {omin} vs {dmin}");
                dec_tris += dm.num_faces();
            }
            let dec_ms = t1.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(dec_tris, total_tris);

            // Verify first primitive decodes cleanly in Google's real draco3dgltf@1.5.7 WASM!
            let (gnf, gnp) = verify_one_with_google(repo_root, &encoded_bufs[0], prims[0].num_faces());

            println!(
                "  {pname:<22} | enc: {enc_ms:7.1} ms | dec: {dec_ms:7.1} ms | size: {:8.2} MB ({:5.2} B/tri) | draco3dgltf[0]: OK ({gnf}f, {gnp}v)",
                total_bytes as f64 / (1024.0 * 1024.0),
                total_bytes as f64 / total_tris as f64,
            );
        }
    }
}
