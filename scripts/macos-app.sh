#!/bin/bash
# Builds, signs and installs Stoop.app, so macOS asks for and remembers
# permissions (microphone, screen, accessibility, input monitoring) for
# Stoop itself rather than for the terminal it is started from.
#
# Signing: set STOOP_SIGNING_IDENTITY to one of your own. Without it, a
# certificate private to this Mac ("Stoop Local Signing") is made once in the
# login keychain. macOS keeps the permissions for as long as it is the same.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
identity="${STOOP_SIGNING_IDENTITY:-Stoop Local Signing}"
dest="${STOOP_APP_DIR:-$HOME/Applications}"
bin_link="${STOOP_BIN_LINK:-$HOME/.local/bin/stoop}"

have_identity() {
  security find-identity -p codesigning | grep -q "\"$identity\""
}

if ! have_identity; then
  if [[ -n "${STOOP_SIGNING_IDENTITY:-}" ]]; then
    echo "Signing identity \"$identity\" is not in your keychain." >&2
    exit 1
  fi
  echo "Creating a code-signing certificate private to this Mac: \"$identity\""
  echo "macOS will ask once whether codesign may use its key. Choose Always Allow, and later builds will not ask."
  tmp="$(mktemp -d)"
  trap 'rm -rf "$tmp"' EXIT
  cat >"$tmp/cfg" <<EOF
[req]
distinguished_name=dn
prompt=no
x509_extensions=ext
[dn]
CN=$identity
[ext]
basicConstraints=critical,CA:false
keyUsage=critical,digitalSignature
extendedKeyUsage=critical,codeSigning
EOF
  openssl req -x509 -newkey rsa:3072 -nodes -keyout "$tmp/key.pem" -out "$tmp/cert.pem" \
    -days 3650 -config "$tmp/cfg" 2>/dev/null
  pass="$(openssl rand -hex 16)"
  openssl pkcs12 -export -legacy -inkey "$tmp/key.pem" -in "$tmp/cert.pem" -out "$tmp/id.p12" \
    -passout "pass:$pass" 2>/dev/null ||
    openssl pkcs12 -export -inkey "$tmp/key.pem" -in "$tmp/cert.pem" -out "$tmp/id.p12" -passout "pass:$pass"
  security import "$tmp/id.p12" -k "$HOME/Library/Keychains/login.keychain-db" -P "$pass" -T /usr/bin/codesign >/dev/null
  have_identity || { echo "Could not create the signing identity." >&2; exit 1; }
fi

cd "$root"
command -v cargo-packager >/dev/null || cargo install --locked cargo-packager
cargo packager -q -p stoop --formats app --release

app="$root/target/packager/Stoop.app"
# MLX looks for its GPU kernels beside the program. Only programs may be there,
# so it finds a link.
cp "$root/target/release/mlx.metallib" "$app/Contents/Resources/"
ln -sf ../Resources/mlx.metallib "$app/Contents/MacOS/mlx.metallib"
"$root/scripts/legal.sh" "$app" "$root/target/release"
codesign --force --options runtime --timestamp=none \
  --entitlements "$root/macos/entitlements.plist" \
  --sign "$identity" "$app"
codesign --verify --strict "$app"

mkdir -p "$dest"
rm -rf "$dest/Stoop.app"
ditto "$app" "$dest/Stoop.app"
mkdir -p "$(dirname "$bin_link")"
ln -sf "$dest/Stoop.app/Contents/MacOS/stoop" "$bin_link"

echo "Installed $dest/Stoop.app ($(codesign -dr - "$dest/Stoop.app" 2>&1 | sed -n 's/^designated => //p'))"
echo "Command: $bin_link   Next: stoop permissions"
