// SPDX-License-Identifier: Apache-2.0

//! Resumable-run acceptance on the tiny model: pauses, a crash repair, refused data, early calls.
#![allow(clippy::unwrap_used)]

use konyok_core::ErrorKind;
use konyok_train::lora::LoraTrainer;
use konyok_train::run::{RunData, RunReport, TrainRun};
use konyok_train::tiny::{TinyConfig, TinyDims, TinyLm, TinyWeights};
use konyok_train::{Adapter, TrainBatch, TrainConfig};
use std::path::PathBuf;

const STEPS: usize = 6;
const PAIRS: [(usize, usize); 6] = [(0, 1), (2, 0), (1, 2), (0, 1), (2, 0), (1, 2)];

fn model() -> TinyLm {
    let weights = TinyWeights::Q2_0 { hadamard_block: 64 };
    let cfg = TinyConfig::trainable(TinyDims::default(), weights, 11);
    let device = konyok_backend::open(&"flex".parse().unwrap()).unwrap();
    TinyLm::new(&cfg, &device).unwrap()
}

fn train_cfg() -> TrainConfig {
    TrainConfig {
        name: "tiny-run".into(),
        steps: STEPS,
        learning_rate: 1e-2,
        batch_size: 2,
        seed: 5,
        method: serde_json::json!({"rank": 4, "alpha": 8.0}),
        ..TrainConfig::default()
    }
}

fn tmpdir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("konyok-train-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_data() -> RunData {
    let row = |step: u32, offset: u32| -> Vec<u32> {
        (0..24).map(|index| (step * index + offset) % 96).collect()
    };
    let holdout = TrainBatch::new(serde_json::json!({"tokens": [row(5, 50), row(7, 9)]}));
    RunData {
        train: vec![
            TrainBatch::new(serde_json::json!({"tokens": [row(5, 3), row(7, 40)]})),
            TrainBatch::new(serde_json::json!({"tokens": [row(11, 17), row(3, 70)]})),
            TrainBatch::new(serde_json::json!({"tokens": [row(13, 1), row(9, 22)]})),
        ],
        holdout: vec![holdout],
        holdout_every: 2,
    }
}

fn run_to_end(mut run: TrainRun<'_>) -> RunReport {
    while run.step().unwrap().is_some() {}
    run.finish().unwrap()
}

#[test]
fn matches_the_plain_trainer() {
    let model = model();
    let cfg = train_cfg();
    let dir = tmpdir("plain");
    let report = run_to_end(TrainRun::open(&model, &cfg, run_data(), &dir).unwrap());
    let data = run_data();
    let mut plain = LoraTrainer::new(&model, &cfg).unwrap();
    let mut plain_losses = Vec::with_capacity(STEPS);
    for (first, second) in PAIRS {
        let group = [&data.train[first], &data.train[second]];
        plain_losses.push(plain.step(&group).unwrap().loss as f32);
    }
    assert_eq!(report.train_loss, plain_losses);
    assert_eq!(report.adapter_sha256, plain.adapter().unwrap().sha256());
    let RunReport { holdout_loss, .. } = &report;
    let steps: Vec<usize> = holdout_loss.iter().map(|entry| entry.steps).collect();
    assert_eq!(steps, vec![2, 4, 6]);
    assert_eq!(report.tokens, 576);
    let text = std::fs::read_to_string(dir.join("report.json")).unwrap();
    let mut read_back: RunReport = serde_json::from_str(&text).unwrap();
    read_back.seconds = report.seconds;
    assert_eq!(read_back, report);
}

#[test]
fn pauses_change_nothing() {
    let model = model();
    let cfg = train_cfg();
    let base =
        run_to_end(TrainRun::open(&model, &cfg, run_data(), &tmpdir("pauses-base")).unwrap());
    let splits: [&[usize]; 4] = [&[1, 1, 1, 1, 1], &[0, 2, 3], &[5], &[3, 0, 1]];
    for (index, gap) in splits.into_iter().enumerate() {
        let dir = tmpdir(&format!("pauses-{index}"));
        for &count in gap {
            let mut run = TrainRun::open(&model, &cfg, run_data(), &dir).unwrap();
            for _ in 0..count {
                run.step().unwrap();
            }
            run.pause().unwrap();
        }
        let report = run_to_end(TrainRun::open(&model, &cfg, run_data(), &dir).unwrap());
        assert_eq!(report.train_loss, base.train_loss);
        assert_eq!(report.holdout_loss, base.holdout_loss);
        assert_eq!(report.tokens, base.tokens);
        assert_eq!(report.adapter_sha256, base.adapter_sha256);
    }
}

#[test]
fn a_crash_between_the_writes_is_repaired() {
    let model = model();
    let cfg = train_cfg();
    let base = run_to_end(TrainRun::open(&model, &cfg, run_data(), &tmpdir("crash-base")).unwrap());
    let dir = tmpdir("crash");
    let mut run = TrainRun::open(&model, &cfg, run_data(), &dir).unwrap();
    for _ in 0..2 {
        run.step().unwrap();
    }
    run.pause().unwrap();
    std::fs::rename(dir.join("checkpoint"), dir.join("checkpoint-saved")).unwrap();
    for _ in 0..2 {
        run.step().unwrap();
    }
    run.pause().unwrap();
    std::fs::remove_dir_all(dir.join("checkpoint")).unwrap();
    std::fs::rename(dir.join("checkpoint-saved"), dir.join("checkpoint")).unwrap();
    let report = run_to_end(TrainRun::open(&model, &cfg, run_data(), &dir).unwrap());
    assert_eq!(report.train_loss, base.train_loss);
    assert_eq!(report.holdout_loss, base.holdout_loss);
    assert_eq!(report.tokens, base.tokens);
    assert_eq!(report.adapter_sha256, base.adapter_sha256);
}

#[test]
fn other_data_is_refused() {
    let model = model();
    let cfg = train_cfg();
    let dir = tmpdir("refused");
    let mut run = TrainRun::open(&model, &cfg, run_data(), &dir).unwrap();
    run.step().unwrap();
    run.pause().unwrap();
    let mut data = run_data();
    data.train[0].payload["tokens"][0][0] = serde_json::json!(4);
    let error = TrainRun::open(&model, &cfg, data, &dir).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
}

#[test]
fn early_calls() {
    let model = model();
    let cfg = train_cfg();
    let dir = tmpdir("early");
    let mut run = TrainRun::open(&model, &cfg, run_data(), &dir).unwrap();
    run.pause().unwrap();
    assert!(!dir.join("checkpoint").exists());
    assert!(!dir.join("progress.json").exists());
    let mut run = TrainRun::open(&model, &cfg, run_data(), &dir).unwrap();
    for _ in 0..3 {
        run.step().unwrap();
    }
    let error = run.finish().unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert!(!dir.join("report.json").exists());
    let mut empty = run_data();
    empty.train.clear();
    let error = TrainRun::open(&model, &cfg, empty, &tmpdir("early-empty")).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
}
