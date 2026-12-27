#!/bin/bash
# SPDX-License-Identifier: Apache-2.0

set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
LB="${1:?path to llama-bench (from llama.cpp build/bin)}"; shift
[ $# -ge 1 ] || { echo "give at least one .gguf"; exit 1; }
K="$HERE/konyok"
[ -x "$K" ] || K="$(command -v konyok)" || { echo "konyok binary not found next to this script or on PATH"; exit 1; }
CHIP="$(sysctl -n machdep.cpu.brand_string 2>/dev/null | tr ' ' '-')"
OUTDIR="$HERE"; [ -w "$OUTDIR" ] || OUTDIR="$PWD"
OUT="$OUTDIR/results-${CHIP}.txt"
{
  echo "chip: $(sysctl -n machdep.cpu.brand_string)  ram: $(( $(sysctl -n hw.memsize) / 1073741824 )) GB  macOS: $(sw_vers -productVersion)"
  echo "konyok: $("$K" --version | head -2 | tr '\n' ' ')"
  echo "llama.cpp: $("$LB" --version 2>&1 | head -1)"
  printf '%-40s %-8s %10s %10s %7s\n' model test konyok llama.cpp ratio
  for M in "$@"; do
    name="$(basename "$M" .gguf)"
    for T in "512 0" "8192 0" "0 128"; do
      set -- $T; P=$1; N=$2
      test=$([ "$P" != 0 ] && echo "pp$P" || echo "tg$N")
      k=$("$K" bench --model "$M" -p "$P" -n "$N" -r 3 2>/dev/null | grep -Eo '"avg_ts": *[0-9.]+' | grep -Eo '[0-9.]+$' | tail -1)
      [ -z "$k" ] && k=$("$K" bench --model "$M" -p "$P" -n "$N" -r 3 2>&1 | grep -Eo '[0-9]+\.[0-9]+ *(t/s|tok/s)' | grep -Eo '^[0-9.]+' | tail -1)
      l=$("$LB" -m "$M" -p "$P" -n "$N" -r 3 -fa 1 -ngl 99 -o json 2>/dev/null | grep -Eo '"avg_ts": *[0-9.]+' | grep -Eo '[0-9.]+$' | tail -1)
      [ -n "${k:-}" ] && k=$(printf '%.1f' "$k"); [ -n "${l:-}" ] && l=$(printf '%.1f' "$l")
      r=$( [ -n "${k:-}" ] && [ -n "${l:-}" ] && echo "scale=2; $k/$l" | bc || echo "-")
      printf '%-40s %-8s %10s %10s %7s\n' "$name" "$test" "${k:-FAIL}" "${l:-FAIL}" "$r"
    done
  done
} | tee "$OUT"
echo; echo "saved: $OUT"
