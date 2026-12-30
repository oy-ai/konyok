// SPDX-License-Identifier: Apache-2.0

//! The dory2 file loads like any other model: the architecture registry recognises it from the
//! file header, the graph model equals the reference interpreter at 1, 2 and 4 loops, the tokens
//! run one by one equal the prompt at once, batched requests do not mix and a loop count outside
//! the allowed range is refused.

use crate::common;
use common::*;
use konyok_graph::{LoadOptions, ModelArch};
use serde_json::json;
use std::sync::Arc;

const VOCAB: usize = 277;

/// The graph model of the tiny checkpoint at `loops` loops equals the reference interpreter on
/// the last row of a 9-token prompt (1e-3).
fn agrees(loops: usize) {
    let path = tiny("dory2", false);
    let source: Arc<dyn konyok_loader::source::WeightSource> =
        Arc::from(konyok_loader::open_weights(&path).unwrap());
    let patch = konyok_mdf::patch::parse_set(
        &format!("hparams.n_loops={{value: {loops}}}"),
        &konyok_mdf::Limits::DEFAULT,
    )
    .unwrap();
    let arch = konyok_exec::arch::GraphArch { id: "dory2" };
    let resolved = arch.resolve_mdf_with(source.as_ref(), &[patch]).unwrap();
    let mut graph = konyok_ir::build::types(&resolved).unwrap();
    konyok_ir::build::weights(&mut graph, &resolved).unwrap();
    konyok_ir::build::states(&mut graph).unwrap();
    let options = LoadOptions {
        n_ctx: 256,
        extra: json!({"mdf": {"set": {"hparams.n_loops": {"value": loops}}}}),
        ..LoadOptions::default()
    };
    let model = load_graph("dory2", &path, &options);
    let lm = model.as_causal_lm().unwrap();
    let ids = prompt(9, VOCAB);
    let want = forward(lm, &[(&ids, false)], &mut [&mut new_cache(lm)]).remove(0);
    let got = konyok_exec::reference::eval_graph(&graph, &resolved, source.as_ref(), &ids).unwrap();
    assert_eq!(got.len(), want.len(), "{loops} loops: one row of logits");
    let worst = got
        .iter()
        .zip(&want)
        .map(|(reference, model)| (reference - model).abs())
        .fold(0f32, f32::max);
    assert!(worst <= 1e-3, "{loops} loops: |Δ| {worst}");
}

/// The reference agreement at 1, 2 and 4 loops.
#[test]
fn equals_the_reference() {
    for loops in [1usize, 2, 4] {
        agrees(loops);
    }
}

/// The 9 tokens of a prompt at once equal the same tokens run one by one (5, then 4), 1e-3.
#[test]
fn token_by_token_equals_the_prompt() {
    let path = tiny("dory2", false);
    let model = load_graph(
        "dory2",
        &path,
        &LoadOptions {
            n_ctx: 256,
            ..LoadOptions::default()
        },
    );
    let lm = model.as_causal_lm().unwrap();
    let ids = prompt(9, VOCAB);
    let mut whole = new_cache(lm);
    let rows = forward(lm, &[(&ids, true)], &mut [&mut whole]).remove(0);
    assert_eq!(rows.len(), 9 * VOCAB, "nine rows of logits");
    let mut cache = new_cache(lm);
    let mut singles: Vec<Vec<f32>> = Vec::new();
    for chunk in [&ids[..5], &ids[5..]] {
        for token in chunk {
            let row = forward(lm, &[(&[*token], false)], &mut [&mut cache]).remove(0);
            singles.push(row);
        }
    }
    for (index, (single, whole_row)) in singles.iter().zip(rows.chunks_exact(VOCAB)).enumerate() {
        let worst = whole_row
            .iter()
            .zip(single)
            .map(|(whole, single)| (whole - *single).abs())
            .fold(0f32, f32::max);
        assert!(worst <= 1e-3, "token {index}: |Δ| {worst}");
    }
}

/// Three requests of different lengths in one forward equal each alone, 1e-3.
#[test]
fn requests_do_not_mix() {
    let path = tiny("dory2", false);
    let model = load_graph(
        "dory2",
        &path,
        &LoadOptions {
            n_ctx: 256,
            ..LoadOptions::default()
        },
    );
    let lm = model.as_causal_lm().unwrap();
    let requests = [prompt(9, VOCAB), prompt(5, VOCAB), prompt(4, VOCAB)];
    let mut caches = [new_cache(lm), new_cache(lm), new_cache(lm)];
    let mut slots: Vec<_> = caches.iter_mut().collect();
    let batched = forward(
        lm,
        &[
            (&requests[0], false),
            (&requests[1], false),
            (&requests[2], false),
        ],
        &mut slots,
    );
    for (index, request) in requests.iter().enumerate() {
        let mut alone = new_cache(lm);
        let solo = forward(lm, &[(request, false)], &mut [&mut alone]).remove(0);
        let worst = batched[index]
            .iter()
            .zip(&solo)
            .map(|(batch, single)| (batch - *single).abs())
            .fold(0f32, f32::max);
        assert!(worst <= 1e-3, "request {index}: |Δ| {worst}");
    }
}

/// The registry recognises the file from its header; a loop count outside the range is refused
/// with the range in the error.
#[test]
fn the_file_is_recognized() {
    link();
    std::hint::black_box(konyok_models::__konyok_plugin_anchor());
    let path = tiny("dory2", false);
    let source: Arc<dyn konyok_loader::source::WeightSource> =
        Arc::from(konyok_loader::open_weights(&path).unwrap());
    let arch = konyok_graph::detect_arch(source.metadata()).unwrap();
    assert_eq!(arch.id(), "dory2");
    let reject = |value: u64| -> String {
        let options = LoadOptions {
            n_ctx: 256,
            extra: json!({"mdf": {"set": {"hparams.n_loops": {"value": value}}}}),
            ..LoadOptions::default()
        };
        let (device, caps) = dev();
        let request = konyok_graph::LoadRequest {
            path: &path,
            source: source.clone(),
            resolved: konyok_graph::resolve_builtin_mdf("dory2", source.as_ref()).unwrap(),
            transforms: konyok_loader::transform::plan_all(source.as_ref()).unwrap(),
            device,
            caps,
            options: &options,
        };
        konyok_exec::arch::GraphArch { id: "dory2" }
            .load(request)
            .unwrap_err()
            .to_string()
    };
    for value in [0u64, 17] {
        let error = reject(value);
        assert!(
            error.contains("n_loops >= 1 && n_loops <= max_loops"),
            "n_loops {value} names the range: {error}"
        );
    }
}
