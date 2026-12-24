#!/bin/bash
# Builds Stoop.app and puts it in a disk image to give to others:
# target/release-dmg/Stoop-<version>-arm64.dmg, with its checksum beside it.
#
# STOOP_SIGNING_IDENTITY  a "Developer ID Application" identity in the
#                         keychain. Without it the app is signed ad hoc, and
#                         macOS makes whoever downloads it confirm the first
#                         start in System Settings.
# STOOP_NOTARY_PROFILE    a notarytool keychain profile; with both, the image
#                         is notarized and opens like any other app.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
identity="${STOOP_SIGNING_IDENTITY:--}"
cd "$root"

version="$(cargo metadata --no-deps --format-version 1 | python3 -c 'import json,sys; print(next(p["version"] for p in json.load(sys.stdin)["packages"] if p["name"] == "stoop"))')"
command -v cargo-packager >/dev/null || cargo install --locked cargo-packager

# For Apple silicon, whichever Mac it is built on.
export CARGO_BUILD_TARGET=aarch64-apple-darwin MACOSX_DEPLOYMENT_TARGET=14.0
export CMAKE_TOOLCHAIN_FILE="$root/macos/arm64.cmake"
cargo packager -p stoop --formats app --release --target "$CARGO_BUILD_TARGET"

app="$root/target/packager/Stoop.app"
lipo -archs "$app/Contents/MacOS/stoop" | grep -x "arm64 *" || { echo "not built for Apple silicon" >&2; exit 1; }
# MLX looks for its GPU kernels beside the program. Only programs may be there,
# so it finds a link.
cp "$root/target/$CARGO_BUILD_TARGET/release/mlx.metallib" "$app/Contents/Resources/"
ln -sf ../Resources/mlx.metallib "$app/Contents/MacOS/mlx.metallib"
"$root/scripts/legal.sh" "$app" "$root/target/$CARGO_BUILD_TARGET/release"
stamp=--timestamp
[[ "$identity" == - ]] && stamp=--timestamp=none
codesign --force --options runtime "$stamp" --entitlements "$root/macos/entitlements.plist" --sign "$identity" "$app"
codesign --verify --strict "$app"

out="$root/target/release-dmg"
name="Stoop-$version-arm64.dmg"
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
rm -rf "$out"
mkdir -p "$out"
ditto "$app" "$stage/Stoop.app"
ln -s /Applications "$stage/Applications"
cp "$root/DISCLAIMER.md" "$stage/Read before use.txt"
hdiutil create -quiet -volname Stoop -srcfolder "$stage" -fs HFS+ -format UDZO "$out/$name"

if [[ "$identity" != - ]]; then
  codesign --force --timestamp --sign "$identity" "$out/$name"
  if [[ -n "${STOOP_NOTARY_PROFILE:-}" ]]; then
    xcrun notarytool submit "$out/$name" --keychain-profile "$STOOP_NOTARY_PROFILE" --wait
    xcrun stapler staple "$out/$name"
  fi
fi

(cd "$out" && shasum -a 256 "$name" >"$name.sha256")
echo "$out/$name"
