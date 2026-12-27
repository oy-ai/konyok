// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Objective plugins (the training API's objective layer): [`ObjectiveRegistry`], the
//! [`Objective`] trait and the first objective, [`DistillTopk`] (`distill_topk`).
//!
//! `distill_topk` distils a teacher into a student through the cached teacher top-k:
//! `KL(teacher‖student)` over the top-k plus a tail bucket at temperature `T`, mixed with the
//! cross-entropy of the teacher's hardest token at weight `ce_weight`. A batch carries the
//! student sequences in `tokens` plus `teacher` rows in the export format
//! `{"prompt": "...", "teacher_topk": [["<tok_id>", "<logit>"], ...]}` (ids and logits accept
//! JSON numbers or strings); row `i` scores against sequence `i` at its last token. A run trains
//! through [`TrainParams`]: the plan's target sites carry trainable tensors — a LoRA pair
//! ([`TrainMode::Lora`]) or a full delta matrix ([`TrainMode::Full`]) — applied to the frozen
//! student as an [`AdapterHook`], so gradients reach them through the model's
//! input-differentiable kernels.

use crate::lora::LoraParams;
use crate::target::select_sites;
use crate::{StepReport, TrainBatch, TrainConfig, Trainable};
use burn::optim::{AdamW, AdamWConfig, AdamWState, Optimizer};
use burn::tensor::activation;
use burn::tensor::{Int, Tensor, TensorData};
use konyok_core::{Error, Plugin, Result, declare_registry, guard, register};
use konyok_graph::AdapterHook;
use serde_json::Value;
use std::path::Path;
use std::sync::Arc;

declare_registry!(
    /// Every compiled-in objective.
    pub ObjectiveRegistry => dyn Objective
);

/// Which parameters train, which modules the objective adds and its moving-average target.
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectivePlan {
    /// Site name patterns that train (`target` syntax: `*` wildcard, `!` excludes).
    pub targets: Vec<String>,
    /// Modules the objective attaches next to the adapter; empty for plain distillation.
    pub modules: Vec<ModuleSpec>,
    /// The stop-grad target encoder tracked by exponential moving average, when declared.
    pub moving_average: Option<MovingAverageSpec>,
}

/// One extra module an objective attaches (a predictor head, a projector, an MTP head).
#[derive(Debug, Clone, PartialEq)]
pub struct ModuleSpec {
    /// Module name (unique in the run).
    pub name: String,
    /// Module kind (`predictor`, `projector`, `mtp_head`, ...).
    pub kind: String,
    /// Kind-specific settings.
    pub settings: Value,
}

/// The moving-average target of an objective.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MovingAverageSpec {
    /// Decay per step: `target = decay * target + (1 - decay) * weights`.
    pub decay: f64,
}

/// A training objective: an experiment names one by its registry id plus a config.
pub trait Objective: Plugin {
    /// Registry name, as named in the experiment body.
    fn name(&self) -> &str;

    /// Which parameters train and which modules the objective adds; validates its config.
    fn plan(&self, cfg: &Value) -> Result<ObjectivePlan>;

    /// One step: forward, scalar loss, optimiser update, [`StepReport`].
    fn step(&self, batch: &TrainBatch, params: &mut TrainParams) -> Result<StepReport>;

    /// Save the objective's own weights next to the adapter file.
    fn save(&self, dir: &Path) -> Result<()>;
}

/// A trainable model whose forward reports per-token logits (the student of a distillation).
pub trait StudentModel: Trainable {
    /// Logits `[total_tokens, vocabulary]` for `batch` with `hook` applied.
    fn logits(&self, batch: &TrainBatch, hook: &Arc<dyn AdapterHook>) -> Result<Tensor<2>>;
}

/// How the trainable tensors of a run are shaped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainMode {
    /// Low-rank deltas `ΔW = (α/r)·B·A` per site (`TrainConfig::method` carries rank and alpha).
    Lora,
    /// Full delta matrices `ΔW = W` per site: every element of the delta trains.
    Full,
}

/// Log-sum-exp, the numerically safe max-shifted form.
fn log_sum_exp(values: &[f64]) -> f64 {
    let peak = values
        .iter()
        .fold(f64::NEG_INFINITY, |peak, value| peak.max(*value));
    if peak == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    peak + (values.iter().map(|value| (value - peak).exp()).sum::<f64>()).ln()
}

/// `KL(teacher‖student)` over one row's cached top-k at temperature `temperature`: the teacher
/// renormalised over its cached top-k (its tail bucket holds no cached mass), the student over
/// the top-k plus a tail bucket (`student_rest`: the student's log-sum-exp over the tokens
/// outside the top-k at `temperature`, `f64::NEG_INFINITY` when the top-k covers the
/// vocabulary). NaN on invalid input.
pub fn topk_kl(
    teacher_logits: &[f64],
    student_logits: &[f64],
    student_rest: f64,
    temperature: f64,
) -> f64 {
    if !(temperature.is_finite() && temperature > 0.0)
        || teacher_logits.is_empty()
        || teacher_logits.len() != student_logits.len()
    {
        return f64::NAN;
    }
    let teacher: Vec<f64> = teacher_logits
        .iter()
        .map(|logit| logit / temperature)
        .collect();
    let student: Vec<f64> = student_logits
        .iter()
        .map(|logit| logit / temperature)
        .collect();
    let teacher_norm = log_sum_exp(&teacher);
    let mut rest = student.clone();
    rest.push(student_rest);
    let student_norm = log_sum_exp(&rest);
    let mut total = 0.0;
    for (teacher_logit, student_logit) in teacher.iter().zip(&student) {
        let teacher_prob = (teacher_logit - teacher_norm).exp();
        total += teacher_prob * ((teacher_logit - teacher_norm) - (student_logit - student_norm));
    }
    total
}

/// The teacher's hardest token: the top-1 of the row's cached top-k.
fn hardest_token(topk: &[(u32, f64)]) -> u32 {
    topk.iter()
        .max_by(|first, second| first.1.total_cmp(&second.1))
        .map(|pair| pair.0)
        .unwrap_or(0)
}

/// One row's mixed distillation loss: `(1 - ce_weight) * KL + ce_weight * CE`, the `KL` over the
/// cached top-k plus tail bucket ([`topk_kl`]) and the cross-entropy of the student against the
/// teacher's hardest token at temperature 1. NaN on invalid input.
pub fn row_loss(
    teacher: &[(u32, f64)],
    student_logits: &[f64],
    temperature: f64,
    ce_weight: f64,
) -> f64 {
    if teacher.is_empty()
        || !(temperature.is_finite() && temperature > 0.0)
        || !(ce_weight.is_finite() && (0.0..=1.0).contains(&ce_weight))
        || teacher
            .iter()
            .any(|(identifier, _)| *identifier as usize >= student_logits.len())
    {
        return f64::NAN;
    }
    let teacher_logits: Vec<f64> = teacher.iter().map(|(_, logit)| *logit).collect();
    let student_topk: Vec<f64> = teacher
        .iter()
        .map(|(identifier, _)| student_logits[*identifier as usize])
        .collect();
    let mut outside: Vec<f64> = Vec::with_capacity(student_logits.len());
    for (index, logit) in student_logits.iter().enumerate() {
        if !teacher
            .iter()
            .any(|(identifier, _)| *identifier as usize == index)
        {
            outside.push(*logit / temperature);
        }
    }
    let student_rest = if outside.is_empty() {
        f64::NEG_INFINITY
    } else {
        log_sum_exp(&outside)
    };
    let kl = topk_kl(&teacher_logits, &student_topk, student_rest, temperature);
    let ce = -(student_logits[hardest_token(teacher) as usize] - log_sum_exp(student_logits));
    (1.0 - ce_weight) * kl + ce_weight * ce
}

/// The gradient of [`row_loss`] w.r.t. `student_logits`, element by element:
/// `(1 - ce_weight) * (softmax(student/T)[index] - topk_indicator * teacher_prob / T)`
/// `+ ce_weight * (softmax(student)[index] - hardest_indicator)`. A vector of NaNs on invalid
/// input (as [`row_loss`]).
pub fn row_loss_grad(
    teacher: &[(u32, f64)],
    student_logits: &[f64],
    temperature: f64,
    ce_weight: f64,
) -> Vec<f64> {
    if row_loss(teacher, student_logits, temperature, ce_weight).is_nan() {
        return vec![f64::NAN; student_logits.len()];
    }
    let scaled: Vec<f64> = student_logits
        .iter()
        .map(|logit| logit / temperature)
        .collect();
    let scaled_norm = log_sum_exp(&scaled);
    let scaled_prob: Vec<f64> = scaled
        .iter()
        .map(|logit| (logit - scaled_norm).exp())
        .collect();
    let plain_norm = log_sum_exp(student_logits);
    let plain_prob: Vec<f64> = student_logits
        .iter()
        .map(|logit| (logit - plain_norm).exp())
        .collect();
    let teacher_logits: Vec<f64> = teacher
        .iter()
        .map(|(_, logit)| *logit / temperature)
        .collect();
    let teacher_norm = log_sum_exp(&teacher_logits);
    let teacher_prob: Vec<f64> = teacher_logits
        .iter()
        .map(|logit| (logit - teacher_norm).exp())
        .collect();
    let hardest = hardest_token(teacher);
    let mut out = Vec::with_capacity(student_logits.len());
    for index in 0..student_logits.len() {
        let mut total = (1.0 - ce_weight) * scaled_prob[index] / temperature;
        if let Some(position) = teacher
            .iter()
            .position(|(identifier, _)| *identifier as usize == index)
        {
            total -= (1.0 - ce_weight) * teacher_prob[position] / temperature;
        }
        if index == hardest as usize {
            total += ce_weight * (plain_prob[index] - 1.0);
        } else {
            total += ce_weight * plain_prob[index];
        }
        out.push(total);
    }
    out
}

/// One cached teacher row of the distillation export format.
#[derive(Debug, Clone, PartialEq)]
pub struct TeacherRow {
    /// The prompt the row was exported for.
    pub prompt: String,
    /// The cached top-k `(token id, logit)` pairs, in export order.
    pub topk: Vec<(u32, f64)>,
}

/// Parse the batch payload's `teacher` array (export format: ids and logits accept JSON numbers
/// or strings).
fn teacher_rows(payload: &Value) -> Result<Vec<TeacherRow>> {
    let rows = payload
        .get("teacher")
        .and_then(Value::as_array)
        .ok_or_else(|| Error::InvalidInput("distill batch: expected a \"teacher\" array".into()))?;
    let mut out = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        let prompt = row.get("prompt").and_then(Value::as_str).ok_or_else(|| {
            Error::InvalidInput(format!("teacher row {index}: expected a \"prompt\" string"))
        })?;
        let entries = row
            .get("teacher_topk")
            .and_then(Value::as_array)
            .filter(|entries| !entries.is_empty())
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "teacher row {index}: expected a non-empty \"teacher_topk\""
                ))
            })?;
        let mut topk = Vec::with_capacity(entries.len());
        for (position, entry) in entries.iter().enumerate() {
            let pair = entry
                .as_array()
                .filter(|pair| pair.len() == 2)
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "teacher row {index} entry {position}: expected [id, logit]"
                    ))
                })?;
            let identifier = match &pair[0] {
                Value::Number(number) => {
                    number.as_u64().and_then(|value| u32::try_from(value).ok())
                }
                Value::String(text) => text.parse().ok(),
                _ => None,
            }
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "teacher row {index} entry {position}: the token id is not a number"
                ))
            })?;
            let logit = match &pair[1] {
                Value::Number(number) => number.as_f64(),
                Value::String(text) => text.parse().ok(),
                _ => None,
            }
            .filter(|value| value.is_finite())
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "teacher row {index} entry {position}: the logit is not a finite number"
                ))
            })?;
            topk.push((identifier, logit));
        }
        out.push(TeacherRow {
            prompt: prompt.to_string(),
            topk,
        });
    }
    Ok(out)
}

/// The `distill_topk` settings of the experiment body.
#[derive(Debug, Clone, Copy, PartialEq)]
struct DistillSettings {
    temperature: f64,
    ce_weight: f64,
    topk: usize,
}

impl DistillSettings {
    /// Validate: `temperature` (default 1.0) finite and positive, `ce_weight` (default 0.0) in
    /// `[0, 1]`, `topk` (default 0 = every cached entry) at least 1 when present.
    fn from_value(value: &Value) -> Result<DistillSettings> {
        let object = value
            .as_object()
            .ok_or_else(|| Error::InvalidInput("objective config must be a JSON object".into()))?;
        let temperature = match object.get("temperature") {
            None => 1.0,
            Some(number) => number
                .as_f64()
                .filter(|value| value.is_finite() && *value > 0.0)
                .ok_or_else(|| {
                    Error::InvalidInput("temperature must be a finite positive number".into())
                })?,
        };
        let ce_weight = match object.get("ce_weight") {
            None => 0.0,
            Some(number) => number
                .as_f64()
                .filter(|value| value.is_finite() && (0.0..=1.0).contains(value))
                .ok_or_else(|| {
                    Error::InvalidInput("ce_weight must be a number in [0, 1]".into())
                })?,
        };
        let topk = match object.get("topk") {
            None => 0,
            Some(number) => number
                .as_u64()
                .filter(|value| *value >= 1)
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| Error::InvalidInput("topk must be a positive integer".into()))?,
        };
        Ok(DistillSettings {
            temperature,
            ce_weight,
            topk,
        })
    }
}

/// One adapted site of a run: the trainable tensors of its delta — a LoRA pair (`a: [r, in]`,
/// `b: [out, r]`) or a full matrix (`w: [out, in]`) — and the `AdamW` moments of every tensor.
#[derive(Clone)]
struct RunSite {
    site: String,
    lora: bool,
    scale: f32,
    tensors: Vec<Tensor<2>>,
    states: Vec<Option<AdamWState<2>>>,
}

impl RunSite {
    /// The delta this site adds to the activation `x`: `scale·(x·Aᵀ)·Bᵀ` (LoRA) or `x·Wᵀ`.
    fn delta(&self, x: &Tensor<2>) -> Result<Tensor<2>> {
        let input_width = self.tensors[0].dims()[1];
        let [_, columns] = x.dims();
        if columns != input_width {
            return Err(Error::InvalidInput(format!(
                "site {}: the activation has {columns} columns, the delta expects {input_width}",
                self.site
            )));
        }
        if self.lora {
            let hidden = x.clone().matmul(self.tensors[0].clone().transpose());
            Ok(hidden
                .matmul(self.tensors[1].clone().transpose())
                .mul_scalar(self.scale))
        } else {
            Ok(x.clone().matmul(self.tensors[0].clone().transpose()))
        }
    }
}

/// The run's trainable deltas as a serving hook: the delta of every adapted site, keyed by site.
struct DeltaHook {
    id: String,
    sites: Vec<RunSite>,
}

impl AdapterHook for DeltaHook {
    fn id(&self) -> &str {
        &self.id
    }

    fn delta(&self, site: &str, x: &Tensor<2>) -> Result<Option<Tensor<2>>> {
        match self.sites.iter().find(|entry| entry.site == site) {
            Some(entry) => Ok(Some(entry.delta(x)?)),
            None => Ok(None),
        }
    }
}

/// The mutable state of one training run: the student model, the adapted sites with their
/// trainable tensors and AdamW moments, the optimiser hyper-parameters, the step counter and the
/// objective config the run was created with. [`Objective::step`] scores a batch through the
/// current tensors; [`TrainParams::apply`] runs the backward and the update.
pub struct TrainParams {
    student: Box<dyn StudentModel>,
    sites: Vec<RunSite>,
    optimizer: AdamW,
    step: usize,
    learning_rate: f64,
    max_grad_norm: Option<f64>,
    objective_settings: Value,
}

impl std::fmt::Debug for TrainParams {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TrainParams")
            .field("sites", &self.sites.len())
            .field("step", &self.step)
            .finish()
    }
}

impl TrainParams {
    /// Build the run state: select the plan's target sites on the student's linear sites and
    /// create the trainable tensors there — `A` deterministic from the seed, `B = 0` for
    /// [`TrainMode::Lora`], `W = 0` for [`TrainMode::Full`] — so the untrained run is the base
    /// model exactly.
    pub fn new(
        student: Box<dyn StudentModel>,
        plan: &ObjectivePlan,
        cfg: &TrainConfig,
        mode: TrainMode,
        objective_settings: Value,
    ) -> Result<TrainParams> {
        cfg.validate_optimizer()?;
        let all = student.linear_sites();
        let chosen = select_sites(&all, &plan.targets)?;
        let device = student.device().autodiff();
        let (lora, scale, rank) = match mode {
            TrainMode::Lora => {
                let params = LoraParams::from_method(&cfg.method)?;
                (true, params.scale(), params.rank)
            }
            TrainMode::Full => (false, 1.0, 0),
        };
        let mut sites = Vec::with_capacity(chosen.len());
        for info in &chosen {
            let mut tensors = Vec::new();
            let mut states = Vec::new();
            if lora {
                let bound = 1.0 / (info.in_features as f32).sqrt();
                let mut first = Vec::with_capacity(rank * info.in_features);
                for row in 0..rank {
                    for column in 0..info.in_features {
                        let pattern =
                            ((row * 31 + column * 17 + cfg.seed as usize) % 5) as f32 - 2.0;
                        first.push(pattern * bound * 0.5);
                    }
                }
                tensors.push(
                    Tensor::<2>::from_data(
                        TensorData::new(first, [rank, info.in_features]),
                        &device,
                    )
                    .require_grad(),
                );
                tensors.push(Tensor::<2>::zeros([info.out_features, rank], &device).require_grad());
                states.push(None);
                states.push(None);
            } else {
                tensors.push(
                    Tensor::<2>::zeros([info.out_features, info.in_features], &device)
                        .require_grad(),
                );
                states.push(None);
            }
            sites.push(RunSite {
                site: info.site.clone(),
                lora,
                scale,
                tensors,
                states,
            });
        }
        let optimizer = AdamWConfig::new()
            .with_weight_decay(cfg.weight_decay as f32)
            .build();
        Ok(TrainParams {
            student,
            sites,
            optimizer,
            step: 0,
            learning_rate: cfg.learning_rate,
            max_grad_norm: cfg.max_grad_norm,
            objective_settings,
        })
    }

    /// The student model.
    pub fn student(&self) -> &dyn StudentModel {
        &*self.student
    }

    /// The objective config the run was created with.
    pub fn settings(&self) -> &Value {
        &self.objective_settings
    }

    /// Steps taken so far.
    pub fn steps_done(&self) -> usize {
        self.step
    }

    /// A hook over the current trainable tensors.
    pub fn hook(&self) -> Arc<dyn AdapterHook> {
        Arc::new(DeltaHook {
            id: format!("objective@step:{}", self.step),
            sites: self.sites.clone(),
        })
    }

    /// Backward through `loss`, then one `AdamW` update on every trainable tensor (global-norm
    /// clipping first when `max_grad_norm` is set). Returns the pre-clip gradient L2 norm and
    /// advances the step counter.
    pub fn apply(&mut self, loss: Tensor<1>) -> Result<f64> {
        guard::catch("objective update", || {
            if !loss.is_tracked() {
                return Err(Error::Internal(
                    "the loss does not depend on the trainable tensors: the model never applied the hook".into(),
                ));
            }
            let gradients_map = loss.backward();
            let mut gradients = Vec::with_capacity(self.sites.len());
            let mut squares = 0.0f64;
            for site in &self.sites {
                for tensor in &site.tensors {
                    let gradient = tensor.grad(&gradients_map).ok_or_else(|| {
                        Error::Internal(format!("site {} received no gradient", site.site))
                    })?;
                    let value = gradient
                        .clone()
                        .square()
                        .sum()
                        .into_data()
                        .try_into_vec_as::<f32>()
                        .map_err(|error| Error::Backend(format!("grad norm: {error:?}")))?;
                    squares += value.first().copied().unwrap_or(0.0) as f64;
                    gradients.push(gradient);
                }
            }
            let grad_norm = squares.sqrt();
            if !grad_norm.is_finite() {
                return Err(Error::Internal(format!(
                    "non-finite gradient norm at step {}",
                    self.step
                )));
            }
            let clip = match self.max_grad_norm {
                Some(limit) if grad_norm > limit => Some(limit / grad_norm),
                _ => None,
            };
            let mut pending = gradients.into_iter();
            for site in &mut self.sites {
                for (tensor, state) in site.tensors.iter_mut().zip(site.states.iter_mut()) {
                    let gradient = pending
                        .next()
                        .ok_or_else(|| Error::Internal("gradient count mismatch".into()))?;
                    let gradient = match clip {
                        Some(factor) => gradient.mul_scalar(factor),
                        None => gradient,
                    };
                    let (value, next) = self.optimizer.step(
                        self.learning_rate,
                        tensor.clone().without_autodiff(),
                        gradient,
                        state.take(),
                    );
                    *tensor = value.autodiff().require_grad();
                    *state = next;
                }
            }
            self.step += 1;
            Ok(grad_norm)
        })
    }
}

/// Distillation over the cached teacher top-k: `KL(teacher‖student)` over the top-k plus a tail
/// bucket at temperature `T`, mixed with the cross-entropy of the teacher's hardest token at
/// weight `ce_weight`. Registered as `distill_topk`.
#[derive(Debug, Clone, Copy)]
pub struct DistillTopk;

impl Plugin for DistillTopk {
    fn id(&self) -> &'static str {
        "distill_topk"
    }

    fn description(&self) -> &'static str {
        "distillation: KL over the cached teacher top-k plus a tail bucket, mixed with the cross-entropy of the teacher's hardest token"
    }
}

impl Objective for DistillTopk {
    fn name(&self) -> &str {
        "distill_topk"
    }

    fn plan(&self, cfg: &Value) -> Result<ObjectivePlan> {
        let object = cfg
            .as_object()
            .ok_or_else(|| Error::InvalidInput("objective config must be a JSON object".into()))?;
        DistillSettings::from_value(cfg)?;
        let targets = match object.get("targets") {
            None => vec!["*".to_string()],
            Some(Value::Array(patterns)) => {
                if patterns.is_empty() {
                    return Err(Error::InvalidInput("targets must not be empty".into()));
                }
                patterns
                    .iter()
                    .map(|pattern| {
                        pattern
                            .as_str()
                            .map(str::to_string)
                            .ok_or_else(|| Error::InvalidInput("targets must be strings".into()))
                    })
                    .collect::<Result<Vec<String>>>()?
            }
            _ => {
                return Err(Error::InvalidInput(
                    "targets must be an array of strings".into(),
                ));
            }
        };
        let moving_average = match object.get("moving_average") {
            None => None,
            Some(Value::Object(settings)) => Some(MovingAverageSpec {
                decay: settings
                    .get("decay")
                    .and_then(Value::as_f64)
                    .filter(|decay| decay.is_finite() && *decay > 0.0 && *decay < 1.0)
                    .ok_or_else(|| {
                        Error::InvalidInput("moving_average.decay must be in (0, 1)".into())
                    })?,
            }),
            Some(_) => {
                return Err(Error::InvalidInput(
                    "moving_average must be an object".into(),
                ));
            }
        };
        Ok(ObjectivePlan {
            targets,
            modules: Vec::new(),
            moving_average,
        })
    }

    fn step(&self, batch: &TrainBatch, params: &mut TrainParams) -> Result<StepReport> {
        guard::catch("objective step", || {
            let settings = DistillSettings::from_value(params.settings())?;
            let rows = teacher_rows(&batch.payload)?;
            if rows.is_empty() {
                return Err(Error::InvalidInput("distill batch: no teacher rows".into()));
            }
            let sequences = batch
                .payload
                .get("tokens")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    Error::InvalidInput("distill batch: expected a \"tokens\" array".into())
                })?;
            if sequences.is_empty() || sequences.len() != rows.len() {
                return Err(Error::InvalidInput(format!(
                    "distill batch: {} teacher rows for {} sequences",
                    rows.len(),
                    sequences.len()
                )));
            }
            let width = rows[0].topk.len();
            if rows.iter().any(|row| row.topk.len() != width) {
                return Err(Error::InvalidInput(
                    "teacher rows have differing top-k widths".into(),
                ));
            }
            let kept = if settings.topk == 0 {
                width
            } else {
                settings.topk
            };
            if kept > width {
                return Err(Error::InvalidInput(format!(
                    "teacher rows cache {width} entries, the config asks for {kept}"
                )));
            }
            let mut lengths = Vec::with_capacity(sequences.len());
            for sequence in sequences {
                let length = sequence
                    .as_array()
                    .map(Vec::len)
                    .filter(|length| *length > 0)
                    .ok_or_else(|| {
                        Error::InvalidInput(
                            "distill batch: every sequence is a non-empty array".into(),
                        )
                    })?;
                lengths.push(length);
            }
            let hook = params.hook();
            let logits = params.student().logits(batch, &hook)?;
            let [total, vocabulary] = logits.dims();
            let mut offsets = Vec::with_capacity(lengths.len());
            let mut carried = 0i32;
            for length in &lengths {
                offsets.push(carried + *length as i32 - 1);
                carried += *length as i32;
            }
            if carried as usize != total {
                return Err(Error::InvalidInput(format!(
                    "distill batch: {carried} tokens for {total} logits rows"
                )));
            }
            let device = logits.device();
            let count = offsets.len();
            let last = Tensor::<1, Int>::from_data(TensorData::new(offsets, [count]), &device);
            let row_logits = logits.select(0, last);
            let scaled = row_logits.clone().div_scalar(settings.temperature);
            let student_log_softmax = activation::log_softmax(scaled, 1);
            let mut identifiers = Vec::with_capacity(rows.len() * kept);
            for row in &rows {
                for (identifier, _) in row.topk.iter().take(kept) {
                    if *identifier as usize >= vocabulary {
                        return Err(Error::InvalidInput(format!(
                            "teacher row caches token {identifier}, the vocabulary has {vocabulary}"
                        )));
                    }
                    identifiers.push(*identifier as i32);
                }
            }
            let identifier_tensor = Tensor::<2, Int>::from_data(
                TensorData::new(identifiers, [rows.len(), kept]),
                &device,
            );
            let topk_log_softmax = student_log_softmax.gather(1, identifier_tensor);
            let mut probabilities = Vec::with_capacity(rows.len() * kept);
            let mut teacher_logs = Vec::with_capacity(rows.len() * kept);
            for row in &rows {
                let teacher: Vec<f64> = row
                    .topk
                    .iter()
                    .take(kept)
                    .map(|(_, logit)| *logit / settings.temperature)
                    .collect();
                let norm = log_sum_exp(&teacher);
                for logit in &teacher {
                    let log_probability = logit - norm;
                    probabilities.push(log_probability.exp() as f32);
                    teacher_logs.push(log_probability as f32);
                }
            }
            let probability_tensor =
                Tensor::<2>::from_data(TensorData::new(probabilities, [rows.len(), kept]), &device);
            let teacher_tensor =
                Tensor::<2>::from_data(TensorData::new(teacher_logs, [rows.len(), kept]), &device);
            let mean = rows.len() as f64;
            let kl = teacher_tensor
                .sub(topk_log_softmax)
                .mul(probability_tensor)
                .sum()
                .div_scalar(mean);
            let mut hardest = Vec::with_capacity(rows.len());
            for row in &rows {
                hardest.push(hardest_token(&row.topk) as i32);
            }
            let hardest_tensor =
                Tensor::<2, Int>::from_data(TensorData::new(hardest, [rows.len(), 1]), &device);
            let full_log_softmax = activation::log_softmax(row_logits, 1);
            let ce = full_log_softmax
                .gather(1, hardest_tensor)
                .mul_scalar(-1.0)
                .sum()
                .div_scalar(mean);
            let loss = kl.mul_scalar(1.0 - settings.ce_weight) + ce.mul_scalar(settings.ce_weight);
            let step = params.steps_done();
            let value = loss
                .clone()
                .without_autodiff()
                .into_data()
                .try_into_vec_as::<f32>()
                .map_err(|error| Error::Backend(format!("loss download: {error:?}")))?
                .first()
                .copied()
                .ok_or_else(|| Error::Internal("empty loss tensor".into()))?
                as f64;
            if !value.is_finite() {
                return Err(Error::Internal(format!(
                    "non-finite loss {value} at step {step}"
                )));
            }
            let grad_norm = params.apply(loss)?;
            Ok(StepReport {
                step,
                loss: value,
                grad_norm,
            })
        })
    }

    fn save(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir)
            .map_err(|error| Error::Internal(format!("objective save: {error}")))?;
        let manifest = serde_json::json!({"objective": self.name(), "modules": []});
        let text = serde_json::to_string_pretty(&manifest)
            .map_err(|error| Error::Internal(format!("objective manifest: {error}")))?;
        std::fs::write(dir.join("objective.json"), text)
            .map_err(|error| Error::Internal(format!("objective manifest: {error}")))
    }
}

register!(ObjectiveRegistry, DistillTopk);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiny::{TinyConfig, TinyDims, TinyLm, TinySeq, TinyWeights};
    use burn::tensor::Device;

    impl StudentModel for TinyLm {
        fn logits(&self, batch: &TrainBatch, hook: &Arc<dyn AdapterHook>) -> Result<Tensor<2>> {
            let sequences: Vec<TinySeq> = self
                .batch_tokens(batch)?
                .into_iter()
                .map(|tokens| TinySeq {
                    tokens,
                    adapter: Some(Arc::clone(hook)),
                })
                .collect();
            self.logits(&sequences)
        }
    }

    fn device() -> Device {
        konyok_backend::open(&"flex".parse().unwrap()).unwrap()
    }

    fn student() -> TinyLm {
        TinyLm::new(
            &TinyConfig::trainable(TinyDims::default(), TinyWeights::F32, 11),
            &device(),
        )
        .unwrap()
    }

    fn run_settings() -> TrainConfig {
        TrainConfig {
            learning_rate: 5e-2,
            seed: 5,
            method: serde_json::json!({"rank": 8, "alpha": 16.0}),
            ..TrainConfig::default()
        }
    }

    /// A distillation batch: two 12-token sequences and two teacher rows in the export format
    /// (string ids and logits), both favouring token 10.
    fn distill_batch() -> TrainBatch {
        let sequence =
            |offset: u32| -> Vec<u32> { (0..12).map(|step| (step * 5 + offset) % 96).collect() };
        let row = |prompt: &str| -> serde_json::Value {
            let entries: Vec<serde_json::Value> = (0..8u32)
                .map(|position| {
                    serde_json::json!([
                        ((10 + position) % 96).to_string(),
                        format!("{}", 6.0 - f64::from(position)),
                    ])
                })
                .collect();
            serde_json::json!({"prompt": prompt, "teacher_topk": entries})
        };
        TrainBatch::new(serde_json::json!({
            "tokens": [sequence(3), sequence(40)],
            "teacher": [row("first"), row("second")],
        }))
    }

    #[test]
    fn kl_is_zero_when_student_matches_teacher() {
        let teacher = [0.5, -1.0, 2.0, 0.25, -0.5, 1.5, 0.0, -2.0];
        assert!(topk_kl(&teacher, &teacher, f64::NEG_INFINITY, 2.0).abs() < 1e-12);
        assert!(topk_kl(&teacher, &teacher, f64::NEG_INFINITY, 4.0).abs() < 1e-12);
        assert!(topk_kl(&teacher, &[-1.0; 8], f64::NEG_INFINITY, 1.0) > 0.1);
        assert!(topk_kl(&teacher, &teacher, 0.5, 2.0) > 0.0);
    }

    #[test]
    fn gradient_matches_finite_differences() {
        let teacher: Vec<(u32, f64)> = vec![(2, 1.5), (5, 0.5), (0, -0.5), (7, 0.25)];
        let student_logits = [0.3, -1.2, 0.8, 0.1, -0.4, 0.6, 1.1, 0.2];
        let analytic = row_loss_grad(&teacher, &student_logits, 2.0, 0.3);
        let base = row_loss(&teacher, &student_logits, 2.0, 0.3);
        assert!(base.is_finite() && base > 0.0);
        assert_eq!(analytic.len(), student_logits.len());
        for (index, gradient) in analytic.iter().enumerate() {
            let mut higher = student_logits;
            higher[index] += 1e-3;
            let mut lower = student_logits;
            lower[index] -= 1e-3;
            let numeric = (row_loss(&teacher, &higher, 2.0, 0.3)
                - row_loss(&teacher, &lower, 2.0, 0.3))
                / 2e-3;
            assert!(
                (numeric - gradient).abs() < 1e-6 * (1.0 + gradient.abs()),
                "entry {index}: {numeric} vs {gradient}"
            );
        }
    }

    #[test]
    fn loss_decreases_over_steps() {
        let objective = ObjectiveRegistry::require("distill_topk").unwrap();
        let settings = serde_json::json!({"topk": 8, "targets": ["output"]});
        let plan = objective.plan(&settings).unwrap();
        let mut params = TrainParams::new(
            Box::new(student()),
            &plan,
            &run_settings(),
            TrainMode::Lora,
            settings,
        )
        .unwrap();
        let batch = distill_batch();
        let mut reports: Vec<StepReport> = Vec::new();
        for _ in 0..20 {
            reports.push(objective.step(&batch, &mut params).unwrap());
        }
        assert!(reports.iter().all(|report| report.grad_norm.is_finite()));
        let first = reports[..5].iter().map(|report| report.loss).sum::<f64>() / 5.0;
        let last = reports[15..].iter().map(|report| report.loss).sum::<f64>() / 5.0;
        assert!(last < first, "first {first}, last {last}");
    }

    #[test]
    fn full_parameter_target_trains() {
        let objective = DistillTopk;
        let settings = serde_json::json!({"targets": ["output"]});
        let plan = objective.plan(&settings).unwrap();
        let cfg = TrainConfig {
            learning_rate: 5e-2,
            seed: 5,
            ..TrainConfig::default()
        };
        let mut params =
            TrainParams::new(Box::new(student()), &plan, &cfg, TrainMode::Full, settings).unwrap();
        let batch = distill_batch();
        let mut reports: Vec<StepReport> = Vec::new();
        for _ in 0..10 {
            reports.push(objective.step(&batch, &mut params).unwrap());
        }
        let first = reports[..3].iter().map(|report| report.loss).sum::<f64>() / 3.0;
        let last = reports[7..].iter().map(|report| report.loss).sum::<f64>() / 3.0;
        assert!(last < first, "first {first}, last {last}");
    }

    #[test]
    fn settings_validation() {
        let objective = DistillTopk;
        ObjectiveRegistry::validate().unwrap();
        let good = objective
            .plan(&serde_json::json!({
                "temperature": 2.0,
                "ce_weight": 0.5,
                "topk": 4,
                "targets": ["output"],
                "moving_average": {"decay": 0.999},
            }))
            .unwrap();
        assert_eq!(good.targets, ["output"]);
        assert!(good.modules.is_empty());
        assert_eq!(good.moving_average.unwrap().decay, 0.999);
        let defaults = objective.plan(&serde_json::json!({})).unwrap();
        assert_eq!(defaults.targets, ["*"]);
        assert!(defaults.moving_average.is_none());
        assert!(objective.plan(&serde_json::json!(42)).is_err());
        assert!(
            objective
                .plan(&serde_json::json!({"temperature": 0.0}))
                .is_err()
        );
        assert!(
            objective
                .plan(&serde_json::json!({"temperature": "hot"}))
                .is_err()
        );
        assert!(
            objective
                .plan(&serde_json::json!({"ce_weight": 1.5}))
                .is_err()
        );
        assert!(objective.plan(&serde_json::json!({"topk": 0})).is_err());
        assert!(
            objective
                .plan(&serde_json::json!({"moving_average": {"decay": 1.0}}))
                .is_err()
        );
        assert!(
            objective
                .plan(&serde_json::json!({"targets": [7]}))
                .is_err()
        );
        assert!(objective.plan(&serde_json::json!({"targets": []})).is_err());
    }

    #[test]
    fn validate_optimizer_refuses_bad_rates() {
        let zero_rate = TrainConfig {
            learning_rate: 0.0,
            ..TrainConfig::default()
        };
        let Err(Error::InvalidInput(text)) = zero_rate.validate_optimizer() else {
            panic!("a zero learning rate must be refused");
        };
        assert!(text.contains("learning rate 0"), "{text}");
        let negative_decay = TrainConfig {
            weight_decay: -1.0,
            ..TrainConfig::default()
        };
        let Err(Error::InvalidInput(text)) = negative_decay.validate_optimizer() else {
            panic!("a negative weight decay must be refused");
        };
        assert!(text.contains("weight decay -1"), "{text}");
    }
}
