#!/usr/bin/env bash
# Builds the `below` command for 64-bit Intel/AMD Linux, from macOS or Linux.
# The result is one static file that needs nothing installed on the machine it runs on.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TARGET="x86_64-unknown-linux-musl"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/below-rs/target}"

rustup target add "$TARGET"
# Leave this computer's folder names out of the binary.
export RUSTFLAGS="${RUSTFLAGS:-} --remap-path-prefix=$ROOT=/below --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo -C strip=symbols"
# rust-lld comes with Rust, so no Linux compiler is needed.
CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER=rust-lld \
  cargo build --release --locked --target "$TARGET" \
  --manifest-path "$ROOT/below-rs/Cargo.toml" -p below-cli

OUT="$CARGO_TARGET_DIR/$TARGET/release/below"
ls -lh "$OUT"
shasum -a 256 "$OUT"
