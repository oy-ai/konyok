#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
ent="$here/packaging/macos/entitlements.plist"
dist_in="$here/packaging/macos/distribution.xml"
pkgid="${KONYOK_PKG_ID:-dev.oy-ai.konyok}"
profile="${KONYOK_NOTARY_PROFILE:-konyok-notary}"
read -r -a wrap <<<"${KONYOK_BENCH_WRAP:-nice -n 10}"

say() { echo "macos-sign: $*" >&2; }
die() { say "$*"; exit 1; }

find_identity() {
    local all n
    all="$(security find-identity -v -p "$1" 2>/dev/null | sed -n "s/^ *[0-9]*) \([0-9A-F]\{40\}\) \"\($2: .*\)\"\$/\1	\2/p" | sort -u -k1,1)"
    n="$(printf '%s' "$all" | grep -c . || true)"
    [ "$n" -gt 1 ] && say "several \"$2\" identities; using the first (set the env to choose):"$'\n'"$all"
    printf '%s' "$all" | head -n 1
}
app_hash=""; app_name=""; inst_name=""
detect() {
    if [ -n "${KONYOK_SIGN_ID:-}" ]; then
        app_hash="$KONYOK_SIGN_ID"; app_name="$KONYOK_SIGN_ID"
    else
        local l; l="$(find_identity codesigning 'Developer ID Application')"
        app_hash="${l%%	*}"; app_name="${l#*	}"
    fi
    if [ -n "${KONYOK_INSTALLER_ID:-}" ]; then
        inst_name="$KONYOK_INSTALLER_ID"
    else
        local l; l="$(find_identity basic 'Developer ID Installer')"
        inst_name="${l#*	}"
    fi
}

bin=""; name=""; out=""; version=""; model=""; dry=0; check=0; docs=()
while [ $# -gt 0 ]; do
    case "$1" in
        --check) check=1; shift ;;
        --bin) bin="$2"; shift 2 ;;
        --name) name="$2"; shift 2 ;;
        --out) out="$2"; shift 2 ;;
        --version) version="$2"; shift 2 ;;
        --model) model="$2"; shift 2 ;;
        --dry-run) dry=1; shift ;;
        -h|--help) sed -n '5,37p' "$0"; exit 0 ;;
        -*) die "unknown option $1" ;;
        *) docs+=("$1"); shift ;;
    esac
done
[ "$(uname -s)" = Darwin ] || die "macOS only"

if [ "$check" = 1 ]; then
    detect
    [ -n "$app_name" ] && say "application identity: $app_name" || say "no \"Developer ID Application\" identity"
    [ -n "$inst_name" ] && say "installer identity:   $inst_name" || say "no \"Developer ID Installer\" identity"
    [ -n "$app_name" ] && [ -n "$inst_name" ]
    exit
fi

[ -n "$bin" ] && [ -x "$bin" ] || die "--bin PATH (an executable) is required"
[ -n "$name" ] || die "--name NAME is required"
out="${out:-$(dirname "$bin")}"
mkdir -p "$out"; out="$(cd "$out" && pwd -P)"
for f in LICENSE NOTICE THIRD_PARTY_NOTICES; do
    found=0
    for d in ${docs[@]+"${docs[@]}"}; do [ "$(basename "$d")" = "$f" ] && [ -s "$d" ] && found=1; done
    [ "$found" = 1 ] || die "$f missing from the docs: every binary distribution must carry it"
done
[ -s "$ent" ] && [ -s "$dist_in" ] || die "packaging/macos/{entitlements.plist,distribution.xml} missing"
version="${version:-$("$bin" --version | head -n 1 | awk '{print $2}')}"
[[ "$version" =~ ^[0-9]+(\.[0-9]+)*([-+.][0-9A-Za-z.]+)?$ ]] || die "cannot tell the version (--version V)"

if [ "$dry" = 1 ]; then
    [ -n "$model" ] || die "--dry-run needs --model GGUF (a real Metal workload must run under the hardened runtime)"
else
    detect
    [ -n "$app_name" ] || die "no \"Developer ID Application\" identity (set KONYOK_SIGN_ID, or --dry-run)"
    [ -n "$inst_name" ] || die "no \"Developer ID Installer\" identity (set KONYOK_INSTALLER_ID, or --dry-run)"
fi
[ -z "$model" ] || [ -f "$model" ] || die "model $model not found"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

if [ "$dry" = 1 ]; then
    say "ad-hoc signing $bin (hardened runtime, dry run)"
    codesign --force --sign - --options runtime --timestamp=none --identifier "$pkgid" --entitlements "$ent" "$bin"
else
    say "signing $bin with $app_name"
    codesign --force --sign "$app_hash" --options runtime --timestamp --identifier "$pkgid" --entitlements "$ent" "$bin"
fi
codesign --verify --strict -vv "$bin"
flags="$(codesign -dv "$bin" 2>&1 | sed -n 's/^CodeDirectory .*flags=\([^ ]*\).*/\1/p')"
[[ "$flags" == *runtime* ]] || die "signature lacks the hardened runtime (flags=$flags)"
say "signature ok: flags=$flags"

if [ -n "$model" ]; then
    say "Metal workload: ${wrap[*]} $bin bench -p 128 -n 16 ($model)"
    "${wrap[@]}" "$bin" bench --model "$model" -p 128 -n 16 > "$work/bench.out" 2>&1 \
        || { tail -n 30 "$work/bench.out" >&2; die "the signed binary failed the Metal workload"; }
    tail -n 6 "$work/bench.out" >&2
    say "Metal workload ok under the hardened runtime"
fi

root="$work/root"
mkdir -p "$root/usr/local/bin" "$root/usr/local/share/konyok" "$work/comp" "$work/res"
cp "$bin" "$root/usr/local/bin/konyok"
chmod 755 "$root/usr/local/bin/konyok"
for d in "${docs[@]}"; do
    cp "$d" "$root/usr/local/share/konyok/"
    if [ -x "$d" ]; then m=755; else m=644; fi
    chmod "$m" "$root/usr/local/share/konyok/$(basename "$d")"
done
for d in "${docs[@]}"; do [ "$(basename "$d")" = LICENSE ] && cp "$d" "$work/res/LICENSE.txt"; done
comp="konyok-component.pkg"
pkgbuild --quiet --root "$root" --identifier "$pkgid" --version "$version" --install-location / "$work/comp/$comp"
sed -e "s/@VERSION@/$version/g" -e "s/@PKGID@/$pkgid/g" -e "s/@COMPONENT@/$comp/g" "$dist_in" > "$work/distribution.xml"
if [ "$dry" = 1 ]; then
    pkg="$out/$name-unsigned.pkg"
    productbuild --quiet --distribution "$work/distribution.xml" --package-path "$work/comp" --resources "$work/res" "$pkg"
else
    pkg="$out/$name.pkg"
    productbuild --quiet --distribution "$work/distribution.xml" --package-path "$work/comp" --resources "$work/res" \
        --sign "$inst_name" --timestamp "$pkg"
    pkgutil --check-signature "$pkg" | sed 's/^/  /' >&2
fi
pkgutil --payload-files "$pkg" | grep -qx "./usr/local/bin/konyok" || die "$pkg lacks /usr/local/bin/konyok"
say "package: $pkg"

if [ "$dry" = 1 ]; then
    say "dry run done: hardened-runtime binary runs Metal; package builds. Notarization skipped (no certificates)."
    exit 0
fi

notarize() {
    local f="$1" what="$2" res id status
    say "notarizing $what: $f (profile $profile)"
    res="$(xcrun notarytool submit "$f" --keychain-profile "$profile" --wait --output-format json)" || true
    id="$(printf '%s' "$res" | plutil -extract id raw -o - - 2>/dev/null || true)"
    status="$(printf '%s' "$res" | plutil -extract status raw -o - - 2>/dev/null || true)"
    if [ "$status" != Accepted ]; then
        say "notarization of $what: ${status:-no result} ${res:+($res)}"
        if [ -n "$id" ]; then
            xcrun notarytool log "$id" --keychain-profile "$profile" "$out/$name-notary-$what.json" \
                && say "log: $out/$name-notary-$what.json"
        fi
        die "notarization of $what failed"
    fi
    say "notarized $what (submission $id)"
}
zip="$work/$name-binary.zip"
ditto -c -k --keepParent "$bin" "$zip"
notarize "$zip" binary
notarize "$pkg" pkg

xcrun stapler staple "$pkg"
xcrun stapler validate "$pkg"
spctl --assess --type install -vv "$pkg"
spctl --assess --type install -vv "$bin"
say "done: $bin (signed, notarized), $pkg (signed, notarized, stapled)"
