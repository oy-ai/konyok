#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

# Checks that every source file of our own carries the license header line:
#   // SPDX-License-Identifier: Apache-2.0
# Authorship lives in NOTICE/LICENSE only: source files carry no copyright line and name no person.
# ('#' instead of '//' for shell and Python), within the first lines of the file (after a shebang
# or a Python encoding line).
# Files with ported third-party portions may extend the expression ("Apache-2.0 AND MIT") and add a
# "Portions Copyright ..." line for the upstream authors; see NOTICE.
#
# Not checked: vendored third-party code (vendor/), generated files (an "@generated" or "GENERATED"
# marker in their first lines), and third-party single files listed in SKIP below.
#
#   tools/spdx-check.sh [dir]          # exit 1 and list the files without the header
#   tools/spdx-check.sh --fix [dir]    # add the header where it is missing
set -euo pipefail
fix=0
if [ "${1:-}" = "--fix" ]; then fix=1; shift; fi
root="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$root"

SPDX='SPDX-License-Identifier: Apache-2.0'
# third-party single files outside vendor/ (keep their own notices; see NOTICE)
SKIP='(^|/)stb_image(_impl)?\.(h|c)$'

list() {
    # git's file list only when $root is itself a checkout's top (not a plain dir inside another repo)
    if [ "$(git rev-parse --show-toplevel 2>/dev/null)" = "$(pwd -P)" ]; then
        git ls-files -co --exclude-standard
    else
        find . -path ./.git -prune -o -path ./target -prune -o -type f -print | sed 's#^\./##'
    fi
}

missing=0
checked=0
while IFS= read -r f; do
    case "$f" in
        vendor/*|*/target/*|target/*) continue ;;
        *.rs|*.metal|*.m|*.c|*.cc|*.cpp|*.h|*.hpp|*.cu|*.mjs|*.js|*.ts|*.wgsl|*.comp|*.glsl) c='//' ;;
        *.sh|*.py) c='#' ;;
        *) continue ;;
    esac
    [ -f "$f" ] || continue
    [[ "$f" =~ $SKIP ]] && continue
    row=0
    generated=0
    header=0
    while [ "$row" -lt 6 ] && { IFS= read -r line || [ -n "$line" ]; }; do
        row=$((row + 1))
        if [ "$row" -le 5 ] && [[ "$line" == *@generated* || "$line" == *GENERATED* ]]; then generated=1; fi
        if [[ "$line" == *"$c $SPDX"* ]]; then header=1; fi
    done <"$f"
    if [ "$generated" = 1 ]; then continue; fi
    checked=$((checked + 1))
    if [ "$header" = 1 ]; then continue; fi
    if [ "$fix" = 1 ]; then
        SPDX_C="$c" SPDX_S="$SPDX" perl -0pi -e '
            my ($c, $s) = @ENV{qw(SPDX_C SPDX_S)};
            my $hdr = "$c $s\n";
            my $pre = "";
            if (s/\A(#![^\[][^\n]*\n)//) { $pre .= $1; }                 # shebang (not #![attr])
            if (s/\A(#[^\n]*coding[:=][^\n]*\n)//) { $pre .= $1; }      # python encoding line
            $_ = $pre . $hdr . (/\A\s*\z/ ? "" : "\n") . $_;
        ' "$f" 2>/dev/null || { echo "spdx: cannot fix $f" >&2; missing=$((missing + 1)); continue; }
        echo "spdx: added header: $f"
    else
        echo "spdx: missing header: $f"
        missing=$((missing + 1))
    fi
done < <(list)
if [ "$missing" -gt 0 ]; then
    echo "spdx: $missing of $checked source files without the license header (tools/spdx-check.sh --fix adds it)"
    exit 1
fi
echo "spdx: $checked source files carry the Apache-2.0 header"
