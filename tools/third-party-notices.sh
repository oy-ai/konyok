#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

# Regenerates THIRD_PARTY_NOTICES with cargo-about (about.toml: accepted licenses; about.hbs:
# the text layout), then runs cargo-deny's license and advisory checks (deny.toml).
#   tools/third-party-notices.sh            # regenerate + check
#   tools/third-party-notices.sh --check    # fail if THIRD_PARTY_NOTICES is stale
# Needs: cargo install --locked cargo-deny && cargo install --locked cargo-about --features cli
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT
cargo about generate --offline --fail about.hbs -o "$tmp"
if [ "${1:-}" = "--check" ]; then
    cmp -s "$tmp" THIRD_PARTY_NOTICES || { echo "THIRD_PARTY_NOTICES is stale: run tools/third-party-notices.sh"; exit 1; }
else
    mv "$tmp" THIRD_PARTY_NOTICES
fi
cargo deny --offline check licenses bans sources
echo "third-party notices: ok"
