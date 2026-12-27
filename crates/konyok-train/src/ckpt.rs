// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Training checkpoints: the full state of a paused job, so it resumes with no drift.
//!
//! A checkpoint directory holds the adapter in PEFT layout (`adapter_model.safetensors` +
//! `adapter_config.json`) and `checkpoint.json`: the settings hash, step count, random-source
//! state, data cursor and, per site, the AdamW first and second moment of every trainable
//! tensor. [`TrainCheckpoint::save`] stages everything in a temp directory and swaps it in
//! with renames, so a reader never sees a half-written checkpoint.

use crate::lora::{LoraAdapter, sha256_hex, write_atomic};
use crate::{Adapter, TrainConfig};
use burn::optim::{AdamWState, AdaptiveMomentumState};
use burn::tensor::{Device, Tensor, TensorData};
use konyok_core::{Error, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const META_FILE: &str = "checkpoint.json";

/// Where the data cursor stands: batches consumed and the position inside the current
/// gradient-accumulation group. The caller takes the next batch as `batch % corpus length`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataCursor {
    pub batch: usize,
    pub accumulated: usize,
}

/// The AdamW moments of one trainable tensor, on the host.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorMoments {
    pub time: usize,
    pub shape: Vec<usize>,
    pub first: Vec<f32>,
    pub second: Vec<f32>,
}

/// The AdamW state of one site: both moments of `lora_a` (`first_tensor`) and `lora_b`
/// (`second_tensor`); both tensors of a site step together, so they share `time`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SiteMoments {
    pub site: String,
    pub first_tensor: TensorMoments,
    pub second_tensor: TensorMoments,
}

/// Everything a paused training job carries: the adapter in PEFT layout, the AdamW moments
/// of every trainable tensor, the step count, the random-source state, the data cursor and
/// the sha256 of the training settings the job ran with. The adapter is kept out of the
/// metadata file (it has its own PEFT files); [`TrainCheckpoint::load`] fills it in.
#[derive(Debug, Serialize, Deserialize)]
pub struct TrainCheckpoint {
    #[serde(skip)]
    pub adapter: Option<LoraAdapter>,
    pub moments: Vec<SiteMoments>,
    pub steps: usize,
    pub random_state: u64,
    pub cursor: DataCursor,
    pub spec_hash: String,
}

impl TrainCheckpoint {
    /// sha256 (lower-case hex) of the serialized training settings.
    pub fn spec_hash(settings: &TrainConfig) -> Result<String> {
        let bytes = serde_json::to_vec(settings)
            .map_err(|error| Error::Internal(format!("settings: {error}")))?;
        Ok(sha256_hex(&bytes))
    }

    /// Save into `dir`: everything is staged in a temp directory next to `dir` and swapped
    /// in with renames, so a reader of `dir` sees either the old or the new checkpoint.
    pub fn save(&self, dir: &Path) -> Result<()> {
        let Some(adapter) = self.adapter.as_ref() else {
            return Err(Error::Internal("checkpoint carries no adapter".into()));
        };
        let staging = sibling(dir, ".tmp");
        remove_stale(&staging)?;
        adapter.save(&staging)?;
        let mut text = serde_json::to_vec_pretty(self)
            .map_err(|error| Error::Internal(format!("checkpoint metadata: {error}")))?;
        text.push(b'\n');
        write_atomic(&staging.join(META_FILE), &text)?;
        let retired = sibling(dir, ".old");
        remove_stale(&retired)?;
        let existed = dir.exists();
        if existed {
            std::fs::rename(dir, &retired)
                .map_err(|error| Error::io(dir.display().to_string(), error))?;
        }
        if let Err(error) = std::fs::rename(&staging, dir) {
            let _ = existed.then(|| std::fs::rename(&retired, dir));
            return Err(Error::io(dir.display().to_string(), error));
        }
        remove_stale(&retired)?;
        Ok(())
    }

    /// Read a checkpoint directory written by [`TrainCheckpoint::save`]: the metadata and
    /// the adapter (via [`LoraAdapter::load`], which validates its own identity). Malformed
    /// input is [`Error::InvalidInput`]; the settings hash is checked by the caller.
    pub fn load(dir: &Path, device: &Device) -> Result<TrainCheckpoint> {
        let meta_path = dir.join(META_FILE);
        let text = std::fs::read_to_string(&meta_path)
            .map_err(|error| Error::InvalidInput(format!("{}: {error}", meta_path.display())))?;
        let mut checkpoint: TrainCheckpoint = serde_json::from_str(&text)
            .map_err(|error| Error::InvalidInput(format!("{}: {error}", meta_path.display())))?;
        let adapter = LoraAdapter::load(dir, device)?;
        checkpoint.adapter = Some(adapter);
        Ok(checkpoint)
    }
}

impl TensorMoments {
    /// Download the moments of `state` for a tensor of shape `shape`.
    pub fn from_state(state: &AdamWState<2>, shape: [usize; 2]) -> Result<TensorMoments> {
        Ok(TensorMoments {
            time: state.momentum.time,
            shape: shape.to_vec(),
            first: host_values(&state.momentum.moment_1)?,
            second: host_values(&state.momentum.moment_2)?,
        })
    }

    /// Upload the moments to `device` as an optimizer state.
    pub fn to_state(&self, device: &Device) -> Result<AdamWState<2>> {
        let shape: [usize; 2] = self
            .shape
            .as_slice()
            .try_into()
            .map_err(|_| Error::InvalidInput(format!("moment shape {:?}", self.shape)))?;
        let first = Tensor::<2>::from_data(TensorData::new(self.first.clone(), shape), device);
        let second = Tensor::<2>::from_data(TensorData::new(self.second.clone(), shape), device);
        Ok(AdamWState::new(AdaptiveMomentumState::new(
            self.time, first, second,
        )))
    }
}

/// Download a rank-2 tensor to host f32 values.
fn host_values(tensor: &Tensor<2>) -> Result<Vec<f32>> {
    tensor
        .clone()
        .without_autodiff()
        .into_data()
        .try_into_vec_as::<f32>()
        .map_err(|error| Error::Backend(format!("tensor download: {error:?}")))
}

fn sibling(target: &Path, suffix: &str) -> PathBuf {
    let mut name = target.as_os_str().to_os_string();
    name.push(format!("{suffix}-{}", std::process::id()));
    PathBuf::from(name)
}

fn remove_stale(path: &Path) -> Result<()> {
    if path.exists() {
        std::fs::remove_dir_all(path)
            .map_err(|error| Error::io(path.display().to_string(), error))?;
    }
    Ok(())
}
