// SPDX-License-Identifier: Apache-2.0
#![allow(missing_docs)]

//! `konyok-train` — layer L6: fine-tuning inside the engine, built on burn's autodiff.
//!
//! * [`FineTuneMethod`] plugins (`lora` first; later ReFT/steering vectors, head-only, DoRA): a method
//!   attaches trainable parameters to a model's linear *sites* (logical names from the arch spec,
//!   enumerated through konyok-graph's [`LinearSites`]) and produces an [`Adapter`].
//! * Training runs on burn's autodiff (`Device::autodiff()`), optimiser `AdamW` from `burn::optim`,
//!   on any backend (CPU now; CUDA/Metal later). The base weights stay frozen (and quantised): they
//!   are constants of the graph; only adapter tensors require grad. Every step runs inside
//!   [`konyok_core::guard::catch`].
//! * A model participates through [`Trainable`] (its plugin implements it): its linear sites, its
//!   device, and a scalar loss for a batch with an [`AdapterHook`] applied. Nothing here assumes
//!   encoder-only: the [`tiny`] module's bonsai-shaped decoder (gated attention + GDN-shaped mixer,
//!   Q2_0 weights with Prism-style Hadamard folding) is trained by the tests.
//! * Gradients must reach adapters *through* the frozen sites downstream of them: those sites must
//!   run a kernel whose output carries the graph to its input
//!   ([`QMatmulKernel::input_differentiable`](konyok_quant::QMatmulKernel::input_differentiable)).
//!   [`kernel::QMatmulAutodiff`] (`qmatmul_autodiff`, dequantise + device matmul, selected only by
//!   force) is the generic one; a fused quantised backward lands behind
//!   `QMatmulKernel::matmul_input_grad` later (bonsai LoRA). The trainer checks this before the
//!   first step.
//! * [`lora`]: LoRA adapters: `ΔW = (α/r)·B·A` per site; safetensors save/load with PEFT names
//!   (`base_model.model.<site>.lora_A.weight`), sha256 identity, and [`AdapterHook`] for per-request
//!   serving through [`AdapterSegment`](konyok_graph::AdapterSegment)s.

pub mod ckpt;
pub mod kernel;
pub mod lora;
pub mod objective;
pub mod run;
pub mod target;
pub mod tiny;

use burn::tensor::{Device, Tensor};
use konyok_core::{Error, Plugin, Result, declare_registry};
use konyok_graph::{AdapterHook, LinearSites};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;

/// One linear site of a model (re-exported from konyok-graph).
pub use konyok_graph::LinearSite;

/// A training batch, model-specific payload (Laya: encoded questions + target option; LM: token ids
/// + loss mask; the [`tiny`] model: `{"tokens": [[ids...], ...]}`).
#[derive(Debug, Clone, PartialEq)]
pub struct TrainBatch {
    /// The batch payload; its shape is model-specific.
    pub payload: serde_json::Value,
}

impl TrainBatch {
    /// A batch from `payload` (the model defines its shape).
    pub fn new(payload: serde_json::Value) -> TrainBatch {
        TrainBatch { payload }
    }
}

/// A model that can be fine-tuned. Implemented by model plugins.
///
/// Contract:
/// * [`LinearSites::visit_linears`] visits the sites in *forward order* (the order the forward pass
///   runs them). The trainer requires every site from the first adapted one onwards to run an
///   [`input_differentiable`](konyok_quant::QMatmulKernel::input_differentiable) kernel, so gradients
///   reach every adapter; sites before the first adapted one may run any kernel (Laya's encoder
///   under a head-only adapter).
/// * The model lives on a plain (non-autodiff) device; adapter parameters live on
///   `device().autodiff()`. Activations become autodiff tensors at the first adapter delta; base
///   weights are graph constants.
/// * `loss` validates its payload and returns `Err` on bad input (never panics on input).
pub trait Trainable: LinearSites + Send + Sync {
    /// The device the model's weights live on.
    fn device(&self) -> Device;

    /// Scalar loss (`[1]`) for `batch` with `hook` applied to every row, so `loss.backward()`
    /// reaches the adapter's parameters.
    fn loss(&self, batch: &TrainBatch, hook: &Arc<dyn AdapterHook>) -> Result<Tensor<1>>;
}

/// Trained parameters attached to sites.
pub trait Adapter: Send + Sync + std::fmt::Debug {
    /// Method id (`lora`).
    fn method(&self) -> &'static str;

    /// The adapter's name (from [`TrainConfig::name`], kept in the saved file).
    fn name(&self) -> &str;

    /// sha256 of the saved adapter tensors file, lower-case hex.
    fn sha256(&self) -> &str;

    /// Stable identity: `<name>@sha256:<sha256>` (what [`AdapterHook::id`] reports).
    fn id(&self) -> &str;

    /// The sites this adapter touches, sorted.
    fn sites(&self) -> Vec<String>;

    /// Save to a directory (created if missing): PEFT layout, `adapter_model.safetensors` +
    /// `adapter_config.json`. Saving the same adapter twice writes identical bytes.
    fn save(&self, dir: &Path) -> Result<()>;

    /// The serving view (non-autodiff tensors on the adapter's device).
    fn hook(&self) -> Arc<dyn AdapterHook>;
}

/// Hyper-parameters common to every method.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainConfig {
    /// Adapter name (part of its identity).
    pub name: String,
    /// Optimizer steps to run.
    pub steps: usize,
    /// AdamW learning rate.
    pub learning_rate: f64,
    /// AdamW weight decay.
    pub weight_decay: f64,
    /// Batches per optimiser step: the step's loss is the mean of this many consecutive
    /// [`TrainBatch`]es (cycled).
    pub batch_size: usize,
    /// Clip the global gradient L2 norm to this value (`None` = no clipping).
    pub max_grad_norm: Option<f64>,
    /// Seed for the method's randomness.
    pub seed: u64,
    /// Site name patterns ([`target`] syntax: `*` wildcard, `!` excludes) to adapt.
    pub targets: Vec<String>,
    /// Method-specific (`{ "rank": 8, "alpha": 16 }` for LoRA).
    pub method: serde_json::Value,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig {
            name: "adapter".into(),
            steps: 100,
            learning_rate: 1e-4,
            weight_decay: 0.0,
            batch_size: 1,
            max_grad_norm: None,
            seed: 0,
            targets: vec!["*".into()],
            method: serde_json::Value::Null,
        }
    }
}

impl TrainConfig {
    /// Refuse optimizer settings the trainers cannot run with: the learning rate must be finite
    /// and positive, the weight decay finite and non-negative. Returns
    /// [`Error::InvalidInput`] naming the offending value when either check fails.
    pub(crate) fn validate_optimizer(&self) -> Result<()> {
        if !(self.learning_rate.is_finite() && self.learning_rate > 0.0) {
            return Err(Error::InvalidInput(format!(
                "learning rate {}",
                self.learning_rate
            )));
        }
        if !(self.weight_decay.is_finite() && self.weight_decay >= 0.0) {
            return Err(Error::InvalidInput(format!(
                "weight decay {}",
                self.weight_decay
            )));
        }
        Ok(())
    }
}

/// Per-step report.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StepReport {
    /// The step number this report describes.
    pub step: usize,
    /// Loss before this step's update.
    pub loss: f64,
    /// Global gradient L2 norm (before clipping).
    pub grad_norm: f64,
}

/// A fine-tuning method plugin.
pub trait FineTuneMethod: Plugin {
    /// Train on `batches` (cycled) for `cfg.steps`; reports each step.
    fn train(
        &self,
        model: &dyn Trainable,
        batches: &[TrainBatch],
        cfg: &TrainConfig,
        on_step: &mut dyn FnMut(&StepReport),
    ) -> Result<Box<dyn Adapter>>;

    /// Load a saved adapter of this method (a directory written by [`Adapter::save`], or its
    /// tensors file) onto `device`.
    fn load(&self, path: &Path, device: &Device) -> Result<Box<dyn Adapter>>;
}

declare_registry!(
    /// Every compiled-in fine-tuning method.
    pub FineTuneRegistry => dyn FineTuneMethod
);
