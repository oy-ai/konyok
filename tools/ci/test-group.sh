#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei Iashchak and oy-ai contributors
set -euo pipefail
big=konyok-exec
groups=(exec-a-l exec-m-z rest)
usage="usage: test-group.sh exec-a-l exec-m-z rest   runs the tests of one group, all of them even after a failure
       test-group.sh --check             fails unless every crate and every test file is in exactly one group"

calls() {
    case "$1" in
        exec-a-l) if [ -d "crates/$big/tests/it" ]; then echo "-p $big --lib --examples --test it"
                  else printf '%s\n' "-p $big --lib --examples --test [a-l]*"; fi ;;
        exec-m-z) if [ -d "crates/$big/tests/it" ]; then echo "-p $big --doc"
                  else echo "-p $big --test [m-z]*"; fi ;;
        rest) echo "--workspace --exclude $big" ;;
        *) echo "$usage" >&2; return 2 ;;
    esac
}

if [ "${1:-}" = --check ]; then
    cargo metadata --no-deps --locked --format-version 1 | jq -e -r --arg big "$big" '
        [.packages[] | select(.name == $big)] as $found
        | if ($found | length) != 1 then "the workspace has no crate \($big)\n" | halt_error(1) else . end
        | [$found[0].targets[] | {name, kind: .kind[0]}
           | select((.kind | IN("lib", "example", "custom-build", "bench") | not)
                    and ((.kind == "test" and (.name | test("^[a-z]"))) | not))] as $left
        | if $left != [] then "in no group: \($left | map("\(.kind) \(.name)") | join(", "))\n" | halt_error(1) else . end
        | "test groups: \(.packages | length) crates; \([$found[0].targets[] | select(.kind[0] == "test")] | length) test targets of \($big), the other crates in one group"'
    exit
fi
list="$(calls "${1:-}")"
run=(cargo test)
show=()
if [ -n "${NO_METAL_DEVICE:-}" ]; then
    run=(sandbox-exec -f "$(cd "$(dirname "$0")" && pwd)/no-gpu.sb" cargo test)
    show=(-- --show-output)
fi
rc=0
while read -r line; do
    read -r -a args <<<"$line"
    "${run[@]}" "${args[@]}" --locked --no-fail-fast ${show[@]+"${show[@]}"} </dev/null || rc=$?
done <<<"$list"
exit "$rc"
