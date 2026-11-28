#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="${ROOT_DIR}/target/wasm-dist"

echo "==> Building sandbox + kalpa-arcade (wasm32-unknown-unknown + kratu-jit)..."
cargo build -p sandbox --bins --target wasm32-unknown-unknown --features kratu-jit --release

RELEASE_DIR="${ROOT_DIR}/target/wasm32-unknown-unknown/release"
mkdir -p "${DIST_DIR}"

if ! command -v wasm-bindgen >/dev/null 2>&1; then
  echo "error: wasm-bindgen-cli not found on PATH (install via: cargo install wasm-bindgen-cli --version 0.2.130)" >&2
  exit 1
fi

echo "==> Running wasm-bindgen..."
wasm-bindgen --target web --no-typescript --out-dir "${DIST_DIR}" --out-name sandbox "${RELEASE_DIR}/sandbox.wasm"
wasm-bindgen --target web --no-typescript --out-dir "${DIST_DIR}" --out-name kalpa-arcade "${RELEASE_DIR}/kalpa-arcade.wasm"

cp "${ROOT_DIR}/examples/sandbox/web/index.html" "${DIST_DIR}/index.html"
rm -rf "${DIST_DIR}/assets"
cp -R "${ROOT_DIR}/examples/sandbox/assets" "${DIST_DIR}/assets"

PORT="${PORT:-8080}"
echo "==> Serving Sandbox: http://127.0.0.1:${PORT}/"
echo "==> Serving Arcade:  http://127.0.0.1:${PORT}/?app=arcade"
python3 -m http.server "${PORT}" --directory "${DIST_DIR}"
