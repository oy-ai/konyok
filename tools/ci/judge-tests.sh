#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export LC_ALL=C
usage="usage: judge-tests.sh <log of cargo test --no-fail-fast> <its exit code>
       judge-tests.sh --self-test"
list="$(cd "$(dirname "$0")" && pwd)/known-failures.txt"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

self_test() {
    local known green=$'\033[1m\033[92m' off=$'\033[0m' bad=0
    unset NO_METAL_DEVICE GITHUB_STEP_SUMMARY GITHUB_ACTIONS
    known="$(sed -E '/^(#|[[:space:]]*$)/d' "$list" | head -n 1)"
    sample() {
        printf '%s     Running%s tests/%s.rs (target/debug/deps/%s-0123456789abcdef)\n' "$2" "$3" "$1" "$1"
        printf 'test %s ... FAILED\ntest fine ... ok\ntest result: FAILED. 1 passed; 1 failed\n' "$4"
    }
    expect() {
        local code=0
        "$0" "$work/sample" 101 > "$work/said" 2>&1 || code=$?
        if [ "$code" != "$2" ] || ! grep -qF -- "$3" "$work/said"; then
            echo "self-test, $1: exit code $code, expected $2 and the text: $3"
            sed 's/^/  | /' "$work/said"
            bad=1
        fi
    }
    sample "${known%%::*}" "" "" "${known#*::}" > "$work/sample"
    expect "a known failure" 0 "no new failures"
    sample "${known%%::*}" "$green" "$off" "${known#*::}" > "$work/sample"
    expect "a known failure in a coloured log" 0 "no new failures"
    sample some_binary "$green" "$off" some_test > "$work/sample"
    expect "a new failure in a coloured log" 1 "some_binary::some_test"
    sample some_binary "" "" some_test | sed 1d > "$work/sample"
    expect "tests without the name of their binary" 1 "no name of a test binary"
    if [ "$bad" != 0 ]; then exit 1; fi
    echo "judge-tests.sh: self-test passed"
}
if [ "${1:-}" = --self-test ]; then self_test; exit; fi

rc="${2:?$usage}"
sed -E $'s/\033\\[[0-9;]*[A-Za-z]//g; s/\r$//' "${1:?$usage}" > "$work/log"
log="$work/log"
nameless="$(awk '
    /^ *Running .*\(.*\)$/ || /^ *Doc-tests / { named = 1 }
    /^test result: / { named = 0; next }
    /^test .* \.\.\. / && !named { n++ }
    END { print n + 0 }
' "$log")"
if [ "$nameless" != 0 ]; then
    echo "$nameless tests in the log have no name of a test binary before them: the log cannot be judged"
    exit 1
fi

sed -E '/^(#|[[:space:]]*$)/d' "$list" | sort -u > "$work/known"
awk '
    function close_binary() { if (binary != "" && !ended) print binary "::<crashed>" }
    /^ *Running .*\(.*\)$/ {
        close_binary(); binary = $NF; gsub(/[()]/, "", binary); sub(/.*[\/\\]/, "", binary); sub(/-[0-9a-f]+(\.exe)?$/, "", binary); ended = 0
    }
    /^ *Doc-tests / { close_binary(); binary = "doc-tests/" $2; ended = 0 }
    /^test .* \.\.\. FAILED$/ { name = $0; sub(/^test /, "", name); sub(/( - should panic)? \.\.\. FAILED$/, "", name); print binary "::" name }
    /^test result: / { ended = 1 }
    END { close_binary() }
' "$log" | sort -u > "$work/failed"

: > "$work/not-run"
if [ -n "${NO_METAL_DEVICE:-}" ]; then
    awk '
        function no_device(line) {
            return line ~ /no Metal device|no Metal \(MSL\) device|no MSL device|no GPU device|no such device \(0 enumerated\)/ ||
                line ~ /^a CubeCL device$|no cube device opens in this build|no wgpu runtime in this build|: no device runs the / ||
                line ~ /conformance test needs metal:0$|^Unable to .*AdapterUnavailable/
        }
        /^ *Running .*\(.*\)$/ {
            binary = $NF; gsub(/[()]/, "", binary); sub(/.*[\/\\]/, "", binary); sub(/-[0-9a-f]+(\.exe)?$/, "", binary); name = ""
        }
        /^ *Doc-tests / { binary = "doc-tests/" $2; name = "" }
        /^---- .* stdout ----$/ { name = $2; panicked = 0; next }
        /^(failures|successes):$|^test result: / { name = "" }
        name == "" { next }
        panicked == 1 { panicked = 2; if (no_device($0)) print binary "::" name; next }
        panicked == 0 && /^thread .* panicked at / { panicked = 1; next }
        panicked == 0 && /skipped/ && no_device($0) { print binary "::" name }
    ' "$log" | sort -u > "$work/no-device"
    comm -23 "$work/no-device" "$work/known" > "$work/not-run"
    comm -23 "$work/failed" "$work/not-run" > "$work/rest"
    mv "$work/rest" "$work/failed"
fi

comm -12 "$work/known" "$work/failed" > "$work/still"
comm -13 "$work/known" "$work/failed" > "$work/new"
comm -23 "$work/known" "$work/failed" > "$work/gone"
show() { if [ -s "$2" ]; then echo "$1 ($(grep -c . "$2")):"; sed 's/^/  /' "$2"; fi; }
show "known failures, listed in tools/ci/known-failures.txt" "$work/still"
show "on the list, but not failing or not built here" "$work/gone"
show "NOT RUN, no usable Metal device: ${NO_METAL_DEVICE:-}" "$work/not-run"
show "NEW failures" "$work/new"

new="$(grep -c . "$work/new" || true)"
left="$(grep -c . "$work/not-run" || true)"
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    {
        echo "## $new new failures, $left tests NOT RUN${NO_METAL_DEVICE:+ (no usable Metal device: $NO_METAL_DEVICE)}"
        for f in new not-run still; do
            if [ -s "$work/$f" ]; then printf '\n### %s\n\n' "$f"; sed 's/^/- `/; s/$/`/' "$work/$f"; fi
        done
    } >> "$GITHUB_STEP_SUMMARY"
fi
if [ "$left" != 0 ] && [ -n "${GITHUB_ACTIONS:-}" ]; then
    echo "::warning title=$left tests NOT RUN::no usable Metal device: $NO_METAL_DEVICE"
fi

if [ "$new" != 0 ]; then exit 1; fi
if [ "$rc" != 0 ] && [ ! -s "$work/still" ] && [ ! -s "$work/not-run" ]; then
    echo "cargo test ended with code $rc and names no failed test: the tests did not build or did not run"
    exit 1
fi
echo "no new failures"
