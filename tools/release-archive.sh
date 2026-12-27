#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
root="$(pwd -P)"

features=""
name=""
out=""
build=1
sign=auto
extra=()
while [ $# -gt 0 ]; do
    case "$1" in
        --features) features="$2"; shift 2 ;;
        --name) name="$2"; shift 2 ;;
        --out) out="$2"; shift 2 ;;
        --no-build) build=0; shift ;;
        --unsigned) sign=no; shift ;;
        -h|--help) sed -n '5,28p' "$0"; exit 0 ;;
        *) extra+=("$1"); shift ;;
    esac
done

for f in LICENSE NOTICE THIRD_PARTY_NOTICES; do
    [ -s "$f" ] || { echo "release-archive: $f missing: every binary archive must carry it" >&2; exit 1; }
done

os="$(uname -s | tr '[:upper:]' '[:lower:]')"; [ "$os" = darwin ] && os=macos
arch="$(uname -m)"; [ "$arch" = aarch64 ] && arch=arm64
if [ -z "$features" ] && [ "$os" = macos ]; then features="metal-native"; fi
sha="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
name="${name:-konyok-$os-$arch-$sha}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$root/target-dist}"
out="${out:-$CARGO_TARGET_DIR}"

if [ "$build" = 1 ]; then
    [ "$os" = macos ] && export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-15.0}"
    cargo_home="${CARGO_HOME:-$HOME/.cargo}"
    rustup_home="${RUSTUP_HOME:-$HOME/.rustup}"
    export RUSTFLAGS="${RUSTFLAGS:-} --remap-path-prefix=$HOME=~ --remap-path-prefix=$cargo_home=/cargo --remap-path-prefix=$rustup_home=/rustup --remap-path-prefix=$root=/build/konyok"
    export CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_PROFILE_RELEASE_STRIP=symbols
    cargo build --release --locked -p konyok ${features:+--features "$features"}
fi
bin="$CARGO_TARGET_DIR/release/konyok"
[ -x "$bin" ] || { echo "release-archive: $bin not built" >&2; exit 1; }

docs=(LICENSE NOTICE THIRD_PARTY_NOTICES examples/serve.toml tools/bench-vs-llamacpp.sh)
for f in "${docs[@]}" packaging/QUICKSTART.md; do
    [ -s "$f" ] || { echo "release-archive: $f missing" >&2; exit 1; }
done

stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
mkdir "$stage/$name"
cp "$bin" "${docs[@]}" "$stage/$name/"
for f in ${extra[@]+"${extra[@]}"}; do cp "$f" "$stage/$name/"; done
mkdir -p "$out"
out="$(cd "$out" && pwd -P)"
artifacts=()

if [ "$os" = macos ] && [ "$sign" = auto ]; then
    if tools/macos-sign.sh --check; then sign=yes; else
        echo "release-archive: WARNING: no Developer ID identities in the keychain: unsigned build" \
             "(users must remove the quarantine attribute; see QUICKSTART.md)" >&2
        sign=no
    fi
fi
if [ "$sign" = yes ]; then
    sed '/^<!-- unsigned -->$/,/^<!-- \/unsigned -->$/d' packaging/QUICKSTART.md > "$stage/$name/QUICKSTART.md"
else
    grep -vxE '<!-- /?unsigned -->' packaging/QUICKSTART.md > "$stage/$name/QUICKSTART.md"
fi
if [ "$sign" = yes ]; then
    rm -f "$out/$name.pkg"
    pkgdocs=()
    for f in "${docs[@]}" QUICKSTART.md; do pkgdocs+=("$stage/$name/$(basename "$f")"); done
    tools/macos-sign.sh --bin "$stage/$name/konyok" --name "$name" --out "$out" \
        ${KONYOK_SMOKE_MODEL:+--model "$KONYOK_SMOKE_MODEL"} "${pkgdocs[@]}"
    artifacts+=("$name.pkg")
fi

COPYFILE_DISABLE=1 tar -C "$stage" -czf "$out/$name.tar.gz" "$name"
for f in LICENSE NOTICE THIRD_PARTY_NOTICES konyok; do
    tar -tzf "$out/$name.tar.gz" | grep -qx "$name/$f" || { echo "release-archive: $f not in the archive" >&2; exit 1; }
done
artifacts+=("$name.tar.gz")

(
    cd "$out"
    if command -v sha256sum >/dev/null; then sha256sum "${artifacts[@]}"; else shasum -a 256 "${artifacts[@]}"; fi
) > "$out/SHA256SUMS"
rm -f "$out/SHA256SUMS.minisig"
if [ -n "${KONYOK_MINISIGN_KEY:-}" ]; then
    command -v minisign >/dev/null || { echo "release-archive: minisign not installed" >&2; exit 1; }
    [ -f "$KONYOK_MINISIGN_KEY" ] || { echo "release-archive: $KONYOK_MINISIGN_KEY: no such key file" >&2; exit 1; }
    minisign -S -s "$KONYOK_MINISIGN_KEY" -m "$out/SHA256SUMS" -x "$out/SHA256SUMS.minisig" \
        -t "konyok $name SHA256SUMS"
else
    echo "release-archive: WARNING: KONYOK_MINISIGN_KEY not set: SHA256SUMS is not signed" >&2
fi
for a in "${artifacts[@]}" SHA256SUMS; do echo "release-archive: $out/$a"; done
[ -e "$out/SHA256SUMS.minisig" ] && echo "release-archive: $out/SHA256SUMS.minisig"
[ "$sign" = yes ] && echo "release-archive: signed + notarized" || echo "release-archive: UNSIGNED preview build"
