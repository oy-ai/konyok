// SPDX-License-Identifier: Apache-2.0

//! `fixtures/headers/<row>.json`: the header (metadata, tensor index, tokenizer digests; no weight bytes) of every
//! checkpoint of the gate matrix `tools/gates/models.toml`. Header reads only.
//!
//! * every fixture parses with `header::from_json` and lists tensors;
//! * every checkpoint that is not an env placeholder (`${KONYOK_...}`) has a fixture under its first row's id (later
//!   rows of the same checkpoint are launcher variants: gdn-chunk, moe-hostmap, the cpu rows).
//!
//! The quantised types come from format plugins this crate does not link, so the fixtures are written by
//! `konyok header --model <gguf> > fixtures/headers/<row>.json` (the plugins are linked there) and re-checked
//! by diffing that output against the fixture.
#![allow(clippy::expect_used)]

use konyok_loader::{WeightSource, header};
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// (row id, gguf with `${HOME}` expanded) of every `[row.<id>]` of models.toml (flat, single-line values).
fn rows() -> Vec<(String, String)> {
    let text =
        std::fs::read_to_string(root().join("tools/gates/models.toml")).expect("models.toml");
    let home = konyok_config::foreign("HOME").unwrap_or_default();
    let (mut out, mut cur) = (Vec::new(), None::<String>);
    for l in text.lines() {
        if let Some(id) = l.strip_prefix("[row.").and_then(|r| r.strip_suffix(']')) {
            cur = Some(id.to_string());
        } else if let (Some(id), Some(v)) = (&cur, l.strip_prefix("gguf = ")) {
            out.push((id.clone(), v.trim_matches('"').replace("${HOME}", &home)));
        }
    }
    out
}

#[test]
fn fixtures_match_the_matrix() {
    let dir = root().join("fixtures/headers");
    let rows = rows();
    assert!(rows.len() >= 10, "models.toml rows: {}", rows.len());
    let mut seen = std::collections::HashSet::new();
    for (id, gguf) in rows {
        if gguf.starts_with("${") {
            continue;
        }
        if !seen.insert(gguf.clone()) {
            continue;
        }
        let fx = dir.join(format!("{id}.json"));
        let text = std::fs::read_to_string(&fx)
            .unwrap_or_else(|e| panic!("{id}: fixture {}: {e}", fx.display()));
        let h = header::from_json(&text).unwrap_or_else(|e| panic!("{id}: {e}"));
        let split = h.metadata().0.contains_key("split.count");
        assert!(split || !h.tensor_names().is_empty(), "{id}: no tensors");
    }
}
