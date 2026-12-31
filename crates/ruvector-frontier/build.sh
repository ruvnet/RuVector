#!/bin/sh
set -eu
cd "$(dirname "$0")"
export CARGO_TARGET_DIR="$PWD/target"
cargo build --locked --release --target wasm32-unknown-unknown --features wasm
wasm-bindgen --target nodejs --out-dir target/js target/wasm32-unknown-unknown/release/ruvector_frontier.wasm
echo '{"type":"commonjs"}' > target/js/package.json
if [ "${NATIVE:-0}" = 1 ]; then
  cargo build --locked --release --features node
  cp target/release/libruvector_frontier.so target/js/frontier.node
fi
