// SPDX-License-Identifier: Apache-2.0

//! The model files (`models/*.mdf.yaml`) against llama.cpp: the reference executor on a tiny
//! checkpoint of a model file gives the last row's logits that llama.cpp's own graph gives on the
//! same bytes.
//! `GraphModel` and the reference executor read the same file and so agree on any mistake in it;
//! the expected values here come from llama.cpp (`tests/data/llama-oracle/README.md`).

use crate::common;

use common::{resolved, tiny_with, typed};
use konyok_testkit::golden;
use std::path::PathBuf;

/// The largest difference allowed on a logit. llama.cpp keeps K and V in f16 and the reference
/// executor does not round everywhere it does: up to 7e-3 was seen, a wrong gate gives 3.
const BAR: f32 = 2e-2;

/// Compares the model file `arch` on its tiny checkpoint, with the dims in `over` replaced.
fn equals_llama(arch: &str, over: &[(&str, u64)]) {
    let path = tiny_with(arch, false, "-oracle", over);
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/llama-oracle")
        .join(arch);
    let dump = golden::Dump::open(&dir)
        .unwrap_or_else(|e| panic!("no llama.cpp dump of {}: {e}", path.display()));
    let (src, r) = resolved(arch, &path);
    let graph = typed(&r);
    let mut worst = 0f32;
    for case in &dump.index.cases {
        let (header, want) = dump.logits_tail(&case.id).unwrap();
        let got =
            konyok_exec::reference::eval_graph(&graph, &r, src.as_ref(), &header.tokens).unwrap();
        assert_eq!(got.len(), want.len(), "{arch} {}: rows", case.id);
        let delta = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let size = want.iter().fold(0f32, |m, v| v.abs().max(m));
        eprintln!("{arch} {}: max |dlogit| {delta:e} of {size:e}", case.id);
        worst = if delta.is_nan() {
            f32::INFINITY
        } else {
            worst.max(delta)
        };
    }
    assert!(
        worst <= BAR,
        "{arch}: max |dlogit| {worst:e} against llama.cpp"
    );
}

#[test]
fn gemma4() {
    equals_llama("gemma4", &[]);
}

#[test]
fn qwen3() {
    equals_llama("qwen3", &[]);
}

#[test]
fn qwen35() {
    equals_llama("qwen35", &[]);
}

#[test]
fn qwen35moe() {
    equals_llama("qwen35moe", &[]);
}

/// llama.cpp takes only n-gram rows that together are as wide as the embedding.
#[test]
fn qwen4exp() {
    let rows = ("qwen4exp.embedding_length_per_layer_input", 64);
    equals_llama("qwen4exp", &[rows]);
}
