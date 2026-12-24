#!/bin/bash
# Puts into a built Stoop.app what has to go with it: the disclaimer, the
# licence, and the licences of everything that is built in.
#
#   scripts/legal.sh path/to/Stoop.app path/to/target/release
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
legal="$1/Contents/Resources/Legal"
built="$2"
command -v cargo-about >/dev/null || cargo install --locked --features cli cargo-about

rm -rf "$legal"
mkdir -p "$legal"
cp "$root/DISCLAIMER.md" "$legal/Disclaimer.txt"
cp "$root/LICENSE" "$legal/License.txt"
all="$legal/Third-Party Licenses.txt"
(cd "$root" && cargo about generate --fail --locked --target aarch64-apple-darwin -o "$all" macos/licenses/about.hbs -c macos/licenses/about.toml)

# What is not a crate: MLX with what it is built from, and ONNX Runtime.
add() {
  printf '\n%s\n%s\n%s\n\n' "$(printf '=%.0s' {1..78})" "$1" "$(printf '=%.0s' {1..78})" >>"$all"
  cat "$2" >>"$all"
}
deps="$(find "$built/build" -type d -path '*/mlx-sys*/out/build/_deps' -prune -exec test -f {}/mlx-src/LICENSE \; -print | sort | tail -1)"
[[ -n "$deps" ]] || { echo "the sources of MLX were not found in $built" >&2; exit 1; }
add "MLX" "$deps/mlx-src/LICENSE"
add "metal-cpp" "$deps/metal_cpp-src/LICENSE.txt"
add "JSON for Modern C++" "$deps/json-src/LICENSE.MIT"
add "fmt" "$deps/fmt-src/LICENSE"
add "gguf-tools" "$deps/gguflib-src/LICENSE"
add "ONNX Runtime" "$root/macos/licenses/onnxruntime.txt"
