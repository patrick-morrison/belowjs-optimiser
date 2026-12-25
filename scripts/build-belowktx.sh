#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUSTFLAGS="-C target-feature=+simd128" cargo build \
  --release --lib --target wasm32-unknown-unknown \
  --manifest-path "$ROOT/belowktx/Cargo.toml"
cp "$ROOT/belowktx/target/wasm32-unknown-unknown/release/belowktx.wasm" "$ROOT/browser/belowktx.wasm"
ls -lh "$ROOT/browser/belowktx.wasm"
shasum -a 256 "$ROOT/browser/belowktx.wasm"
