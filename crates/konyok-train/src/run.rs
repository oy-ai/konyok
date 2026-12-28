// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Resumable training runs: [`TrainRun`] owns the batches, the output directory and the loss curve.

use crate::lora::{LoraTrainer, sha256_hex, write_atomic};
use crate::{Adapter, StepReport, TrainBatch, TrainConfig, Trainable};
use burn::tensor::Tensor;
use konyok_core::{Error, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Instant;

const CHECKPOINT_DIR: &str = "checkpoint";
const PROGRESS_FILE: &str = "progress.json";

/// The corpus of a run: train batches, holdout batches and the holdout period.
#[derive(Debug, Clone, PartialEq)]
pub struct RunData {
    pub train: Vec<TrainBatch>,
    pub holdout: Vec<TrainBatch>,
    pub holdout_every: usize,
}

/// One holdout measurement: the step number it was taken after and the mean loss.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HoldoutLoss {
    pub steps: usize,
    pub loss: f32,
}

/// The result of a finished run; `report.json` in the run directory means "complete".
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunReport {
    pub steps: usize,
    pub train_loss: Vec<f32>,
    pub holdout_loss: Vec<HoldoutLoss>,
    pub tokens: u64,
    pub seconds: f64,
    pub adapter_sha256: String,
}

/// A training run that can stop after any step and go on later with the same result.
pub struct TrainRun<'model> {
    model: &'model dyn Trainable,
    cfg: TrainConfig,
    data: RunData,
    directory: PathBuf,
    trainer: LoraTrainer<'model>,
    data_sha256: String,
    train_loss: Vec<f32>,
    holdout_loss: Vec<HoldoutLoss>,
    seconds: f64,
    tokens: u64,
}

impl std::fmt::Debug for TrainRun<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrainRun").finish_non_exhaustive()
    }
}

impl<'model> TrainRun<'model> {
    /// Open a run in `directory` (created if missing), fresh or resumed from its checkpoint.
    pub fn open(
        model: &'model dyn Trainable,
        cfg: &TrainConfig,
        data: RunData,
        directory: &Path,
    ) -> Result<TrainRun<'model>> {
        std::fs::create_dir_all(directory)
            .map_err(|error| Error::io(directory.display().to_string(), error))?;
        if data.train.is_empty() || cfg.steps == 0 {
            return Err(Error::InvalidInput("empty corpus or zero steps".into()));
        }
        let data_sha256 = data_sha256(&data)?;
        let mut run = TrainRun {
            model,
            cfg: cfg.clone(),
            directory: directory.to_path_buf(),
            trainer: LoraTrainer::new(model, cfg)?,
            data_sha256,
            data,
            train_loss: Vec::new(),
            holdout_loss: Vec::new(),
            seconds: 0.0,
            tokens: 0,
        };
        if run.directory.join(CHECKPOINT_DIR).exists() {
            run.trainer.resume(&run.directory.join(CHECKPOINT_DIR))?;
            let progress = read_progress(&run.directory.join(PROGRESS_FILE))?;
            if progress.data_sha256 != run.data_sha256 {
                return Err(Error::InvalidInput("data hash mismatch".into()));
            }
            let done = run.trainer.steps_done();
            if progress.train_loss.len() < done {
                return Err(Error::InvalidInput("too few saved losses".into()));
            }
            run.train_loss = progress.train_loss;
            run.train_loss.truncate(done);
            run.holdout_loss = progress.holdout_loss;
            run.holdout_loss.retain(|entry| entry.steps <= done);
            run.seconds = progress.seconds;
            for index in 0..run.trainer.cursor().batch {
                run.tokens += count_tokens(&run.data.train[index % run.data.train.len()]);
            }
        }
        Ok(run)
    }
    /// One optimizer step over `cfg.batch_size` cycled batches; `Ok(None)` once done.
    pub fn step(&mut self) -> Result<Option<StepReport>> {
        if self.trainer.steps_done() >= self.cfg.steps {
            return Ok(None);
        }
        let started = Instant::now();
        let cursor = self.trainer.cursor();
        let batches: Vec<&TrainBatch> = (0..self.cfg.batch_size)
            .map(|index| &self.data.train[(cursor.batch + index) % self.data.train.len()])
            .collect();
        let report = self.trainer.step(&batches)?;
        self.seconds += started.elapsed().as_secs_f64();
        self.train_loss.push(report.loss as f32);
        self.tokens += batches.iter().copied().map(count_tokens).sum::<u64>();
        let count = report.step + 1;
        if !self.data.holdout.is_empty()
            && ((self.data.holdout_every > 0 && count % self.data.holdout_every == 0)
                || count == self.cfg.steps)
        {
            let hook = self.trainer.adapter()?.hook();
            let mut sum = 0.0f32;
            for batch in &self.data.holdout {
                sum += download(self.model.loss(batch, &hook)?)?;
            }
            let loss = sum / self.data.holdout.len() as f32;
            self.holdout_loss.push(HoldoutLoss { steps: count, loss });
        }
        Ok(Some(report))
    }
    /// Write `progress.json`, then the checkpoint; before the first step, writes nothing.
    pub fn pause(&mut self) -> Result<()> {
        if self.trainer.steps_done() == 0 {
            return Ok(());
        }
        let progress = Progress {
            train_loss: self.train_loss.clone(),
            holdout_loss: self.holdout_loss.clone(),
            seconds: self.seconds,
            data_sha256: self.data_sha256.clone(),
        };
        let bytes = serde_json::to_vec_pretty(&progress)
            .map_err(|error| Error::Internal(format!("progress.json: {error}")))?;
        write_atomic(&self.directory.join(PROGRESS_FILE), &bytes)?;
        self.trainer
            .checkpoint()?
            .save(&self.directory.join(CHECKPOINT_DIR))?;
        Ok(())
    }
    /// Save the adapter into `directory/adapter`, then write `report.json` last.
    pub fn finish(self) -> Result<RunReport> {
        if self.trainer.steps_done() < self.cfg.steps {
            return Err(Error::InvalidInput("finish before the last step".into()));
        }
        let adapter = self.trainer.adapter()?;
        adapter.save(&self.directory.join("adapter"))?;
        let report = RunReport {
            steps: self.cfg.steps,
            train_loss: self.train_loss,
            holdout_loss: self.holdout_loss,
            tokens: self.tokens,
            seconds: self.seconds,
            adapter_sha256: adapter.sha256().to_string(),
        };
        let bytes = serde_json::to_vec_pretty(&report)
            .map_err(|error| Error::Internal(format!("report.json: {error}")))?;
        write_atomic(&self.directory.join("report.json"), &bytes)?;
        Ok(report)
    }
}

fn download(tensor: Tensor<1>) -> Result<f32> {
    tensor
        .without_autodiff()
        .into_data()
        .try_into_vec_as::<f32>()
        .map_err(|error| Error::Backend(format!("loss download: {error:?}")))?
        .first()
        .copied()
        .ok_or_else(|| Error::Backend("empty loss tensor".into()))
}

fn data_sha256(data: &RunData) -> Result<String> {
    let mut digest = Vec::new();
    for batch in data.train.iter().chain(data.holdout.iter()) {
        let bytes = serde_json::to_vec(&batch.payload)
            .map_err(|error| Error::Internal(format!("payload: {error}")))?;
        digest.extend_from_slice(&bytes);
    }
    digest.extend_from_slice(&data.holdout_every.to_le_bytes());
    Ok(sha256_hex(&digest))
}

fn count_tokens(batch: &TrainBatch) -> u64 {
    let Some(serde_json::Value::Array(rows)) = batch.payload.get("tokens") else {
        return 0;
    };
    rows.iter()
        .filter_map(|row| row.as_array())
        .map(|ids| ids.len() as u64)
        .sum()
}

fn read_progress(path: &Path) -> Result<Progress> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| Error::InvalidInput(format!("{}: {error}", path.display())))?;
    serde_json::from_str(&text)
        .map_err(|error| Error::InvalidInput(format!("{}: {error}", path.display())))
}

#[derive(Serialize, Deserialize)]
struct Progress {
    train_loss: Vec<f32>,
    holdout_loss: Vec<HoldoutLoss>,
    seconds: f64,
    data_sha256: String,
}
