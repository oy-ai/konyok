#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei Iashchak and oy-ai contributors
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
xcrun swiftc -o "$work/probe" "$here/metal-probe.swift"
found="$("$work/probe")"
case "$found" in
    "usable: "*) echo "Metal device, $found" >&2; exit ;;
    "unusable: "*) ;;
    *) echo "the Metal probe printed: $found" >&2; exit 1 ;;
esac
hidden="$(sandbox-exec -f "$here/no-gpu.sb" "$work/probe")"
if [ "$hidden" != "unusable: no device" ]; then
    echo "the tests would still see a Metal device: $hidden" >&2
    exit 1
fi
echo "no usable Metal device, ${found#unusable: }" >&2
echo "NO_METAL_DEVICE=${found#unusable: }"
