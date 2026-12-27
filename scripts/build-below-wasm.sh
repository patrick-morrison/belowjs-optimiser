#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WASM_OUT="$ROOT/browser/below.wasm"
BUILD_JSON="$ROOT/browser/below-build.json"
VERSION="0.1.0"
RUSTFLAGS_VAL="-C target-feature=+simd128"

# Leave this computer's folder names out of the file.
RUSTFLAGS="$RUSTFLAGS_VAL --remap-path-prefix=$ROOT=/below --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo" cargo build \
  --profile wasm-release \
  --target wasm32-unknown-unknown \
  --manifest-path "$ROOT/below-rs/Cargo.toml" \
  -p below-wasm

cp "$ROOT/below-rs/target/wasm32-unknown-unknown/wasm-release/below_wasm.wasm" "$WASM_OUT"

BYTES="$(wc -c < "$WASM_OUT" | tr -d ' ')"
SHA256="$(shasum -a 256 "$WASM_OUT" | awk '{print $1}')"
COMPILER="$(rustc --version)"

cat > "$BUILD_JSON" <<EOF
{
  "name": "below-wasm",
  "version": "$VERSION",
  "compiler": "$COMPILER",
  "target": "wasm32-unknown-unknown",
  "rustflags": "$RUSTFLAGS_VAL",
  "bytes": $BYTES,
  "sha256": {
    "below.wasm": "$SHA256"
  }
}
EOF

ls -lh "$WASM_OUT"
cat "$BUILD_JSON"
