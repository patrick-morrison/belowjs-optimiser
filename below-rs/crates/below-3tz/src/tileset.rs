//! 3D Tiles 1.1 `tileset.json` generator, zero-dependency parser, matrix math,
//! and tile selector (with exact `Z_UP_TO_Y_UP * world * Y_UP_TO_Z_UP` coordinate restoration).

use std::fmt::Write as FmtWrite;

use crate::archive::normalize_3tz_path;

/// Standard column-major 4x4 matrix rotating glTF Y-up to 3D Tiles Z-up:
/// `(x, y, z)_gltf -> (x, -z, y)_3dtiles` (matches `Cesium.Axis.Y_UP_TO_Z_UP`).
pub const Y_UP_TO_Z_UP_TRANSFORM: [f64; 16] = [
    1.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, -1.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
];

/// Inverse column-major 4x4 matrix rotating 3D Tiles Z-up back to glTF Y-up:
/// `(x, y, z)_3dtiles -> (x, z, -y)_gltf` (matches `Cesium.Axis.Z_UP_TO_Y_UP`).
pub const Z_UP_TO_Y_UP_TRANSFORM: [f64; 16] = [
    1.0, 0.0, 0.0, 0.0,
    0.0, 0.0, -1.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
];

pub const IDENTITY_MAT4: [f64; 16] = [
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
];

/// Multiply two column-major 4x4 matrices.
#[inline]
pub fn mul_mat4(a: &[f64; 16], b: &[f64; 16]) -> [f64; 16] {
    let mut out = [0.0f64; 16];
    for col in 0..4 {
        let c = col * 4;
        let b0 = b[c];
        let b1 = b[c + 1];
        let b2 = b[c + 2];
        let b3 = b[c + 3];
        out[c] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
        out[c + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
        out[c + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
        out[c + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
    }
    out
}

#[inline]
pub fn is_identity_mat4(m: &[f64; 16]) -> bool {
    for i in 0..16 {
        if (m[i] - IDENTITY_MAT4[i]).abs() > 1e-7 {
            return false;
        }
    }
    true
}

/// Compute row-major normal matrix `transpose(inverse(upper 3x3))` and determinant of a column-major 4x4 matrix.
pub fn compute_normal_matrix3(m: &[f64; 16]) -> (f64, [f64; 9]) {
    let a00 = m[0]; let a01 = m[4]; let a02 = m[8];
    let a10 = m[1]; let a11 = m[5]; let a12 = m[9];
    let a20 = m[2]; let a21 = m[6]; let a22 = m[10];

    let c00 = a11 * a22 - a12 * a21;
    let c01 = -(a10 * a22 - a12 * a20);
    let c02 = a10 * a21 - a11 * a20;
    let c10 = -(a01 * a22 - a02 * a21);
    let c11 = a00 * a22 - a02 * a20;
    let c12 = -(a00 * a21 - a01 * a20);
    let c20 = a01 * a12 - a02 * a11;
    let c21 = -(a00 * a12 - a02 * a10);
    let c22 = a00 * a11 - a01 * a10;

    let det = a00 * c00 + a01 * c01 + a02 * c02;
    if det.abs() < 1e-20 {
        return (1.0, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    }
    let inv = 1.0 / det;
    (
        det,
        [
            c00 * inv, c01 * inv, c02 * inv,
            c10 * inv, c11 * inv, c12 * inv,
            c20 * inv, c21 * inv, c22 * inv,
        ],
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refine {
    Replace,
    Add,
}

impl Refine {
    pub fn as_str(&self) -> &'static str {
        match self {
            Refine::Replace => "REPLACE",
            Refine::Add => "ADD",
        }
    }
}

/// 3D Tiles 1.1 node in `tileset.json`.
#[derive(Clone, Debug)]
pub struct TileNode {
    pub bounding_box: Option<[f64; 12]>,
    pub geometric_error: f64,
    pub refine: Option<Refine>,
    pub transform: Option<[f64; 16]>,
    pub content_uri: Option<String>,
    pub children: Vec<TileNode>,
}

/// 3D Tiles 1.1 root document.
#[derive(Clone, Debug)]
pub struct Tileset {
    pub version: String,
    pub generator: String,
    /// JSON text for `asset.extras`: the source model's author, licence and so on. Written, but
    /// not filled in by `from_json_bytes`.
    pub asset_extras: Option<String>,
    pub geometric_error: f64,
    pub root: TileNode,
}

fn push_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_json_f64(out: &mut String, v: f64) {
    if !v.is_finite() {
        out.push('0');
    } else if v == 0.0 {
        out.push('0');
    } else {
        let _ = write!(out, "{v}");
    }
}

fn serialize_tile_node(node: &TileNode, out: &mut String) {
    out.push('{');
    let mut first = true;
    let mut comma = |o: &mut String| {
        if !first {
            o.push(',');
        }
        first = false;
    };

    if let Some(bx) = node.bounding_box {
        comma(out);
        out.push_str("\"boundingVolume\":{\"box\":[");
        for (i, &v) in bx.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_json_f64(out, v);
        }
        out.push_str("]}");
    }

    comma(out);
    out.push_str("\"geometricError\":");
    push_json_f64(out, node.geometric_error);

    if let Some(ref refine) = node.refine {
        comma(out);
        out.push_str("\"refine\":\"");
        out.push_str(refine.as_str());
        out.push('"');
    }

    if let Some(t) = node.transform {
        comma(out);
        out.push_str("\"transform\":[");
        for (i, &v) in t.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_json_f64(out, v);
        }
        out.push(']');
    }

    if let Some(ref uri) = node.content_uri {
        comma(out);
        out.push_str("\"content\":{\"uri\":");
        push_json_string(out, uri);
        out.push('}');
    }

    if !node.children.is_empty() {
        comma(out);
        out.push_str("\"children\":[");
        for (i, ch) in node.children.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            serialize_tile_node(ch, out);
        }
        out.push(']');
    }

    out.push('}');
}

impl Tileset {
    /// Serialize to compact valid 3D Tiles 1.1 JSON bytes.
    pub fn to_json_bytes(&self) -> Vec<u8> {
        let mut out = String::with_capacity(4096);
        out.push_str("{\"asset\":{\"version\":");
        push_json_string(&mut out, &self.version);
        out.push_str(",\"generator\":");
        push_json_string(&mut out, &self.generator);
        if let Some(ref extras) = self.asset_extras {
            out.push_str(",\"extras\":");
            out.push_str(extras);
        }
        out.push_str("},\"geometricError\":");
        push_json_f64(&mut out, self.geometric_error);
        out.push_str(",\"root\":");
        serialize_tile_node(&self.root, &mut out);
        out.push('}');
        out.into_bytes()
    }

    /// Parse a 3D Tiles 1.1 `tileset.json` from UTF-8 bytes (zero external deps).
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        let text = std::str::from_utf8(bytes).map_err(|e| format!("Invalid UTF-8 in tileset.json: {e}"))?;
        let mut parser = JsonParser::new(text);
        let root_val = parser.parse_value()?;
        let obj = root_val.as_object().ok_or("tileset.json root must be a JSON object")?;

        let version = obj
            .get("asset")
            .and_then(|v| v.as_object())
            .and_then(|a| a.get("version"))
            .and_then(|v| v.as_str())
            .unwrap_or("1.1")
            .to_string();

        if version != "1.1" {
            return Err(format!("Expected 3D Tiles 1.1 tileset (got asset.version=\"{version}\")"));
        }

        let generator = obj
            .get("asset")
            .and_then(|v| v.as_object())
            .and_then(|a| a.get("generator"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let geometric_error = obj
            .get("geometricError")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);

        let root_obj = obj
            .get("root")
            .ok_or("tileset.json missing \"root\" node")?;
        let root = parse_tile_node(root_obj)?;

        Ok(Self {
            version,
            generator,
            asset_extras: None,
            geometric_error,
            root,
        })
    }
}

fn parse_tile_node(val: &JsonValue) -> Result<TileNode, String> {
    let obj = val.as_object().ok_or("Tile node must be a JSON object")?;

    let bounding_box = obj
        .get("boundingVolume")
        .and_then(|v| v.as_object())
        .and_then(|bv| bv.get("box"))
        .and_then(|v| v.as_array())
        .and_then(|arr| {
            if arr.len() == 12 {
                let mut bx = [0.0f64; 12];
                for (i, item) in arr.iter().enumerate() {
                    bx[i] = item.as_f64()?;
                }
                Some(bx)
            } else {
                None
            }
        });

    let geometric_error = obj
        .get("geometricError")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);

    let refine = obj.get("refine").and_then(|v| v.as_str()).map(|s| {
        if s.eq_ignore_ascii_case("ADD") {
            Refine::Add
        } else {
            Refine::Replace
        }
    });

    let transform = obj.get("transform").and_then(|v| v.as_array()).and_then(|arr| {
        if arr.len() == 16 {
            let mut m = [0.0f64; 16];
            for (i, item) in arr.iter().enumerate() {
                m[i] = item.as_f64()?;
            }
            Some(m)
        } else {
            None
        }
    });

    let content_uri = obj
        .get("content")
        .and_then(|v| v.as_object())
        .and_then(|c| c.get("uri"))
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .or_else(|| {
            obj.get("contents")
                .and_then(|v| v.as_array())
                .and_then(|arr| arr.first())
                .and_then(|v| v.as_object())
                .and_then(|c| c.get("uri"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
        });

    let mut children = Vec::new();
    if let Some(arr) = obj.get("children").and_then(|v| v.as_array()) {
        children.reserve(arr.len());
        for ch in arr {
            children.push(parse_tile_node(ch)?);
        }
    }

    Ok(TileNode {
        bounding_box,
        geometric_error,
        refine,
        transform,
        content_uri,
        children,
    })
}

/// Options for selecting tiles from a 3D Tiles 1.1 hierarchy during `untile`.
#[derive(Clone, Copy, Debug)]
pub struct SelectOptions {
    pub max_depth: Option<usize>,
    pub max_error: Option<f64>,
}

impl Default for SelectOptions {
    fn default() -> Self {
        Self {
            max_depth: None,
            max_error: None,
        }
    }
}

/// A selected tile ready for parallel decoding in `untile`.
#[derive(Clone, Debug)]
pub struct SelectedTile {
    pub uri: String,
    pub tile_to_root_yup: [f64; 16],
    pub is_identity_transform: bool,
    pub depth: usize,
    pub geometric_error: f64,
}

/// Traverse a 3D Tiles 1.1 tileset tree and select all `.glb`/`.gltf` content tiles matching
/// `max_depth` / `max_error` and `refine` (`REPLACE` | `ADD`).
pub fn select_tiles(tileset: &Tileset, opts: SelectOptions) -> Result<Vec<SelectedTile>, String> {
    let mut selected = Vec::new();

    fn visit(
        node: &TileNode,
        parent_mat: &[f64; 16],
        parent_refine: Refine,
        depth: usize,
        opts: SelectOptions,
        out: &mut Vec<SelectedTile>,
    ) -> Result<(), String> {
        let refine = node.refine.unwrap_or(parent_refine);
        let world_mat = match node.transform {
            Some(ref t) => mul_mat4(parent_mat, t),
            None => *parent_mat,
        };
        let has_children = !node.children.is_empty();
        let hit_depth = opts.max_depth.map(|md| depth >= md).unwrap_or(false);
        let hit_err = opts
            .max_error
            .map(|me| node.geometric_error <= me)
            .unwrap_or(false);
        let stop_here = !has_children || hit_depth || hit_err;

        let mut add_content = || -> Result<(), String> {
            let Some(ref uri) = node.content_uri else {
                return Ok(());
            };
            let lower = uri.to_ascii_lowercase();
            if !lower.ends_with(".glb") && !lower.ends_with(".gltf") {
                return Err(format!(
                    "Only 3D Tiles 1.1 .glb/.gltf content is supported by untile (got \"{uri}\")"
                ));
            }
            let is_id = is_identity_mat4(&world_mat);
            let tile_to_root_yup = if is_id {
                IDENTITY_MAT4
            } else {
                mul_mat4(
                    &Z_UP_TO_Y_UP_TRANSFORM,
                    &mul_mat4(&world_mat, &Y_UP_TO_Z_UP_TRANSFORM),
                )
            };
            out.push(SelectedTile {
                uri: normalize_3tz_path(uri),
                tile_to_root_yup,
                is_identity_transform: is_id,
                depth,
                geometric_error: node.geometric_error,
            });
            Ok(())
        };

        match refine {
            Refine::Add => {
                add_content()?;
                if !stop_here {
                    for ch in &node.children {
                        visit(ch, &world_mat, refine, depth + 1, opts, out)?;
                    }
                }
            }
            Refine::Replace => {
                if stop_here {
                    if node.content_uri.is_some() {
                        add_content()?;
                    } else if has_children {
                        for ch in &node.children {
                            visit(ch, &world_mat, refine, depth + 1, opts, out)?;
                        }
                    }
                } else {
                    for ch in &node.children {
                        visit(ch, &world_mat, refine, depth + 1, opts, out)?;
                    }
                }
            }
        }
        Ok(())
    }

    visit(&tileset.root, &IDENTITY_MAT4, Refine::Replace, 0, opts, &mut selected)?;
    Ok(selected)
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency JSON parser (for tileset.json)
// ---------------------------------------------------------------------------

use std::collections::HashMap;

enum JsonValue {
    Null,
    Bool,
    Num(f64),
    Str(String),
    Arr(Vec<JsonValue>),
    Obj(HashMap<String, JsonValue>),
}

impl JsonValue {
    fn as_object(&self) -> Option<&HashMap<String, JsonValue>> {
        match self {
            JsonValue::Obj(m) => Some(m),
            _ => None,
        }
    }
    fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Arr(a) => Some(a),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::Str(s) => Some(s),
            _ => None,
        }
    }
    fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Num(n) => Some(*n),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        let b = self.peek().ok_or("Unexpected EOF in JSON")?;
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => Ok(JsonValue::Str(self.parse_string()?)),
            b't' => {
                self.expect_bytes(b"true")?;
                Ok(JsonValue::Bool)
            }
            b'f' => {
                self.expect_bytes(b"false")?;
                Ok(JsonValue::Bool)
            }
            b'n' => {
                self.expect_bytes(b"null")?;
                Ok(JsonValue::Null)
            }
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(format!("Unexpected JSON byte '{}' at {}", b as char, self.pos)),
        }
    }

    fn expect_bytes(&mut self, expected: &[u8]) -> Result<(), String> {
        if self.bytes[self.pos..].starts_with(expected) {
            self.pos += expected.len();
            Ok(())
        } else {
            Err(format!("Invalid JSON literal at {}", self.pos))
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err("Expected '\"'".into());
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    return Err("Unterminated escape in JSON string".into());
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        if self.pos + 4 > self.bytes.len() {
                            return Err("Truncated \\u escape".into());
                        }
                        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                            .map_err(|_| "Invalid UTF-8 in \\u escape")?;
                        let code = u32::from_str_radix(hex, 16)
                            .map_err(|_| "Invalid hex in \\u escape")?;
                        self.pos += 4;
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    _ => return Err("Unknown JSON escape".into()),
                }
            } else {
                // Fast copy UTF-8 run until quote or backslash.
                let start = self.pos - 1;
                while self.pos < self.bytes.len() {
                    let c = self.bytes[self.pos];
                    if c == b'"' || c == b'\\' {
                        break;
                    }
                    self.pos += 1;
                }
                let chunk = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| "Invalid UTF-8 in JSON string")?;
                out.push_str(chunk);
            }
        }
        Err("Unterminated JSON string".into())
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            match b {
                b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-' => self.pos += 1,
                _ => break,
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| "Bad number")?;
        let n: f64 = s.parse().map_err(|_| format!("Invalid JSON number: {s}"))?;
        Ok(JsonValue::Num(n))
    }

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // '['
        let mut arr = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Arr(arr));
        }
        loop {
            arr.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Arr(arr));
                }
                _ => return Err(format!("Expected ',' or ']' at {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // '{'
        let mut map = HashMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Obj(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("Expected ':' at {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Obj(map));
                }
                _ => return Err(format!("Expected ',' or '}}' at {}", self.pos)),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tileset_roundtrip_and_select() {
        let ts = Tileset {
            version: "1.1".into(),
            generator: "below-rs/below-3tz".into(),
            asset_extras: None,
            geometric_error: 4.0,
            root: TileNode {
                bounding_box: Some([0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0]),
                geometric_error: 2.0,
                refine: Some(Refine::Replace),
                transform: None,
                content_uri: Some("r.glb".into()),
                children: vec![
                    TileNode {
                        bounding_box: Some([-5.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0]),
                        geometric_error: 0.0,
                        refine: None,
                        transform: None,
                        content_uri: Some("r_0.glb".into()),
                        children: vec![],
                    },
                    TileNode {
                        bounding_box: Some([5.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0]),
                        geometric_error: 0.0,
                        refine: None,
                        transform: None,
                        content_uri: Some("r_1.glb".into()),
                        children: vec![],
                    },
                ],
            },
        };

        let bytes = ts.to_json_bytes();
        let parsed = Tileset::from_json_bytes(&bytes).unwrap();
        assert_eq!(parsed.version, "1.1");
        assert_eq!(parsed.root.children.len(), 2);

        // Depth 0 selects root only.
        let sel0 = select_tiles(&parsed, SelectOptions { max_depth: Some(0), max_error: None }).unwrap();
        assert_eq!(sel0.len(), 1);
        assert_eq!(sel0[0].uri, "r.glb");
        assert!(sel0[0].is_identity_transform);

        // Full depth selects both leaves.
        let sel_all = select_tiles(&parsed, SelectOptions::default()).unwrap();
        assert_eq!(sel_all.len(), 2);
        assert_eq!(sel_all[0].uri, "r_0.glb");
        assert_eq!(sel_all[1].uri, "r_1.glb");
    }
}
