#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# 6K01 ( §3.2): the environment reads of the tree.
#
#   tools/gates/env-names.sh           print every site as TSV: crate, file, line, name
#   tools/gates/env-names.sh --write   also write tools/gates/knobs/names.tsv (the M6 start list)
#   tools/gates/env-names.sh --check   exit 1 when a site is outside crates/konyok-config/ or a build.rs (E1)
#
# A site is a call of `env::var`, `env::var_os` or `env::vars` / `vars_os` (any path ending in
# them, a call split over lines included) in a `*.rs` file under crates/ or plugins/. The name is the
# string literal argument, else `<dynamic>`; a match after `//` on its line (a comment) is not a site (a non-literal argument, or `vars` / `vars_os`).
# Crate = the directory under crates/ or plugins/. Rows are sorted by file and line.

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
MODE="${1:-}"
case "$MODE" in "" | --write | --check) ;; *) echo "usage: $0 [--write|--check]" >&2; exit 64 ;; esac

sites() {
    find crates plugins -name '*.rs' -not -path '*/target/*' -print0 | sort -z | xargs -0 perl -0777 -ne '
        my $f = $ARGV;
        my ($c) = $f =~ m{^(?:crates|plugins)/([^/]+)/};
        my $s = $_;
        while ($s =~ /\benv::(var_os|vars_os|vars|var)\s*\(\s*("((?:[^"\\]|\\.)*)")?/g) {
            my ($fn, $lit, $name) = ($1, $2, $3);
            my $pos = $-[0];
            my $line = 1 + (substr($s, 0, $pos) =~ tr/\n//);
            my $bol = rindex($s, "\n", $pos) + 1;
            next if substr($s, $bol, $pos - $bol) =~ m{//};   # a comment or doc mentions it
            $name = "<dynamic>" if !defined $lit || $fn =~ /^vars/;
            print "$c\t$f\t$line\t$name\n";
        }
    '
}

out="$(sites)"
tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT
printf 'crate\tfile\tline\tname\n%s\n' "$out" > "$tmp"
if [ "$MODE" = --write ]; then
    mkdir -p tools/gates/knobs
    cp "$tmp" tools/gates/knobs/names.tsv
fi
if [ "$MODE" = --check ]; then
    bad="$(printf '%s\n' "$out" | awk -F'\t' 'NF == 4 && $2 !~ /^crates\/konyok-config\// && $2 !~ /(^|\/)build\.rs$/')"
    if [ -n "$bad" ]; then
        printf '%s\n' "$bad"
        echo "env-names: $(printf '%s\n' "$bad" | wc -l) site(s) outside crates/konyok-config/ and build.rs" >&2
        exit 1
    fi
    echo "env-names: ok"
    exit 0
fi
cat "$tmp"
