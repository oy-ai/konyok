// SPDX-License-Identifier: Apache-2.0

//! Resume acceptance on the tiny q2_0 model: a job that pauses with a checkpoint and resumes
//! continues bit-identically, and a corrupt or mismatched checkpoint is refused.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout
)]

use konyok_core::ErrorKind;
use konyok_train::lora::LoraTrainer;
use konyok_train::tiny::{TinyConfig, TinyDims, TinyLm, TinyWeights};
use konyok_train::{TrainBatch, TrainConfig};
use std::path::PathBuf;

const STEPS: usize = 8;

fn model() -> TinyLm {
    let weights = TinyWeights::Q2_0 { hadamard_block: 64 };
    let cfg = TinyConfig::trainable(TinyDims::default(), weights, 11);
    let device = konyok_backend::open(&"flex".parse().unwrap()).unwrap();
    TinyLm::new(&cfg, &device).unwrap()
}

fn train_cfg() -> TrainConfig {
    TrainConfig {
        name: "tiny-resume".into(),
        learning_rate: 1e-2,
        batch_size: 1,
        seed: 5,
        method: serde_json::json!({"rank": 4, "alpha": 8.0}),
        ..TrainConfig::default()
    }
}

fn tmpdir(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("konyok-train-resume-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Train `count` steps on the cyclic corpus; returns the losses, the trainer and the corpus.
fn run<'m>(
    model: &'m TinyLm,
    cfg: &TrainConfig,
    count: usize,
) -> (Vec<f64>, LoraTrainer<'m>, Vec<TrainBatch>) {
    let row = |step: u32, offset: u32| -> Vec<u32> {
        (0..24).map(|index| (step * index + offset) % 96).collect()
    };
    let batches = vec![
        TrainBatch::new(serde_json::json!({"tokens": [row(5, 3), row(7, 40)]})),
        TrainBatch::new(serde_json::json!({"tokens": [row(11, 17), row(3, 70)]})),
    ];
    let mut trainer = LoraTrainer::new(model, cfg).unwrap();
    let mut losses = Vec::with_capacity(count);
    for step in 0..count {
        let group = vec![&batches[step % batches.len()]];
        losses.push(trainer.step(&group).unwrap().loss);
    }
    (losses, trainer, batches)
}

#[test]
fn resume_is_bit_identical() {
    let model = model();
    let cfg = train_cfg();
    let (base_losses, base, batches) = run(&model, &cfg, STEPS);
    let base_adapter = base.adapter().unwrap();
    for split in [1, STEPS / 2, STEPS - 1] {
        let dir = tmpdir(&format!("split-{split}"));
        let (prefix_losses, paused, _) = run(&model, &cfg, split);
        paused.checkpoint().unwrap().save(&dir).unwrap();
        let mut resumed = LoraTrainer::new(&model, &cfg).unwrap();
        resumed.resume(&dir).unwrap();
        assert_eq!(resumed.steps_done(), split);
        assert_eq!(resumed.cursor().batch, split);
        assert_eq!(resumed.cursor().accumulated, 0);
        let mut suffix_losses = Vec::with_capacity(STEPS - split);
        for step in split..STEPS {
            let group = vec![&batches[step % batches.len()]];
            suffix_losses.push(resumed.step(&group).unwrap().loss);
        }
        let resumed_adapter = resumed.adapter().unwrap();
        assert_eq!(prefix_losses.as_slice(), &base_losses[..split]);
        assert_eq!(suffix_losses.as_slice(), &base_losses[split..]);
        assert_eq!(resumed_adapter.image(), base_adapter.image());
    }
}

#[test]
fn resume_refuses_a_corrupt_checkpoint() {
    let model = model();
    let dir = tmpdir("corrupt");
    let (_, paused, _) = run(&model, &train_cfg(), 2);
    paused.checkpoint().unwrap().save(&dir).unwrap();
    std::fs::write(dir.join("checkpoint.json"), b"{ truncated").unwrap();
    let mut trainer = LoraTrainer::new(&model, &train_cfg()).unwrap();
    let error = trainer.resume(&dir).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    paused.checkpoint().unwrap().save(&dir).unwrap();
    std::fs::write(dir.join("adapter_model.safetensors"), b"truncated").unwrap();
    let error = trainer.resume(&dir).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Format);
}

#[test]
fn resume_refuses_a_mismatched_spec() {
    let model = model();
    let dir = tmpdir("mismatch");
    let (_, paused, _) = run(&model, &train_cfg(), 2);
    paused.checkpoint().unwrap().save(&dir).unwrap();
    let mut other = train_cfg();
    other.learning_rate = 2e-2;
    let mut trainer = LoraTrainer::new(&model, &other).unwrap();
    let error = trainer.resume(&dir).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert_eq!(trainer.steps_done(), 0);
}
