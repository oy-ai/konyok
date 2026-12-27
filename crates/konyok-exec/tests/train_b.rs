// SPDX-License-Identifier: Apache-2.0

//! konyok-m2b EB4: `konyok_exec::train::open` gives a `Trainable` graph model: LoRA trains through
//! dory's loops (the loss falls; adapters sit on file-layer sites, none on the head), bad batches
//! are errors.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_graph::LoadOptions;
use konyok_ops::NumericsProfile;
use konyok_train::{FineTuneRegistry, TrainBatch, TrainConfig, Trainable};
use serde_json::json;

fn corpus() -> Vec<TrainBatch> {
    let seq = |a: u32, b: u32| -> Vec<u32> { (0..12).map(|j| (a * j + b) % 90 + 3).collect() };
    vec![
        TrainBatch::new(json!({"tokens": [seq(5, 1), seq(9, 30)]})),
        TrainBatch::new(json!({"tokens": [seq(13, 7)]})),
    ]
}

#[test]
fn lora_trains_through_the_loops() {
    let path = tiny("dory", false);
    let (device, caps) = dev();
    let o = LoadOptions {
        n_ctx: 256,
        numerics: NumericsProfile::F32,
        kv_dtype: konyok_core::DType::F32,
        ..LoadOptions::default()
    };
    let m = konyok_exec::train::open("dory", &path, device, caps, &o).unwrap();
    let cfg = TrainConfig {
        name: "dory-tiny".into(),
        steps: 12,
        learning_rate: 3e-2,
        batch_size: 2,
        seed: 1,
        targets: vec!["layers.*".into()],
        method: json!({"rank": 8, "alpha": 32.0}),
        ..TrainConfig::default()
    };
    let mut losses = Vec::new();
    let adapter = FineTuneRegistry::require("lora")
        .unwrap()
        .train(&m, &corpus(), &cfg, &mut |r| losses.push(r.loss))
        .unwrap();
    assert_eq!(losses.len(), 12);
    assert!(losses.iter().all(|l| l.is_finite()));
    let (first, last) = (losses[0], *losses.last().unwrap());
    assert!(last < first * 0.9, "loss {first} -> {last}: {losses:?}");
    let sites = adapter.sites();
    assert!(
        sites.iter().any(|s| s.starts_with("layers.3.")),
        "{sites:?}"
    );
    assert!(sites.iter().all(|s| !s.starts_with("output")), "{sites:?}");
    let hook = adapter.hook();
    for bad in [
        json!({}),
        json!({"tokens": [[1]]}),
        json!({"tokens": [[1, 999_999]]}),
    ] {
        assert!(m.loss(&TrainBatch::new(bad), &hook).is_err());
    }
}

#[test]
fn open_refuses_another_architecture() {
    let (device, caps) = dev();
    let path = tiny("qwen3", false);
    assert!(
        konyok_exec::train::open("dory", &path, device, caps, &LoadOptions::default()).is_err()
    );
}
