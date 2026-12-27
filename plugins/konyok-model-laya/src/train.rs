// SPDX-License-Identifier: Apache-2.0

//! Fine-tuning hook: [`TrainView`] makes one checkpoint [`Trainable`] for `konyok-train`.
//!
//! Sites, in forward order: the encoder's (`layers.{i}.{wqkv,wo,wi,wo_mlp}`), then the head's
//! (`head.layers.{l}.{in_proj,out_proj,linear1,linear2}`, `scorer.fc1`, `scorer.fc2`,
//! `act_head.fc1`, `act_head.fc2`). Every site runs `qmatmul_dense` (burn matmul, input
//! differentiable), so any target set trains; M1 trains head-only adapters (`targets =
//! ["head.*", "scorer.*", "act_head.*"]`), which never put the encoder in the autodiff graph.
//!
//! Batch payload: `{"examples": [{"state": <state>, "question": <question definition>,
//! "target": <label>, "act"?: <0 | 1>}, ...]}` with `target` the option index (int) or the label:
//! a `choice` criterion key, a `score` level index, a `noul` boolean; `act` the act-head class
//! (0 = act on the answer, whose softmax probability is the reply's `act_probability`; 1 =
//! escalate). Loss: the mean over examples of the cross-entropy of the option logits (before
//! temperature) against `target`, plus the mean act-head cross-entropy over the examples that give
//! `act` (without any, the act head gets no gradient and adapting `act_head.*` is an error).

use crate::checkpoint::LayaCheckpoint;
use crate::question::{self, Crit, QType, Row};
use burn::tensor::{Device, Int, Tensor, TensorData, activation};
use konyok_core::{Error, Result};
use konyok_graph::{AdapterHook, Linear, LinearSites};
use konyok_train::{TrainBatch, Trainable};
use serde_json::Value;
use std::sync::Arc;

/// One checkpoint seen as a trainable model.
#[derive(Debug)]
pub struct TrainView<'a> {
    pub ckpt: &'a LayaCheckpoint,
    pub device: Device,
}

impl<'a> TrainView<'a> {
    pub fn new(ckpt: &'a LayaCheckpoint) -> TrainView<'a> {
        TrainView {
            device: ckpt.device.clone(),
            ckpt,
        }
    }

    /// Encode one example: its row, type, target option index and act class.
    pub fn encode(&self, ex: &Value) -> Result<(Row, usize, usize, Option<usize>)> {
        let bad = |m: String| Error::InvalidInput(format!("laya train example: {m}"));
        let q = ex
            .get("question")
            .ok_or_else(|| bad("no 'question'".into()))?;
        question::check_question("train", q).map_err(|e| bad(e.0))?;
        let qi = question::to_internal(q).map_err(|e| bad(e.0))?;
        let state = ex.get("state");
        let text = question::serialize_state(state).replace(self.ckpt.tok.mask_text.as_str(), " ");
        let st = self.ckpt.tok.inner.encode(&text, false)?;
        let row = question::build_sequence(
            &self.ckpt.tok,
            &st,
            &qi,
            self.ckpt.max_len,
            self.ckpt.head_max_len,
            matches!(state, Some(Value::Array(_))),
        )?
        .map_err(|e| bad(e.0))?;
        let k = row.markers.len();
        let n_opts = question::render_options(&qi).map_err(|e| bad(e.0))?.len();
        if k != n_opts {
            return Err(bad("options exceed head_max_len".into()));
        }
        let target = ex.get("target").ok_or_else(|| bad("no 'target'".into()))?;
        let idx = match (target, &qi.crit, qi.t) {
            (Value::Number(n), _, _) => n
                .as_u64()
                .and_then(|i| usize::try_from(i).ok())
                .ok_or_else(|| bad(format!("target {n} is not an index")))?,
            (Value::String(s), Crit::Choice(items), _) => items
                .iter()
                .position(|(key, _)| key.json_key == *s)
                .ok_or_else(|| bad(format!("target {s:?} is not a criterion")))?,
            (Value::Bool(b), _, QType::Noul) => usize::from(*b),
            (other, _, _) => return Err(bad(format!("target {other} does not fit the question"))),
        };
        if idx >= k {
            return Err(bad(format!("target {idx} out of {k} options")));
        }
        let act = match ex.get("act") {
            None | Some(Value::Null) => None,
            Some(Value::Number(n)) if n.as_u64().is_some_and(|a| a < 2) => {
                n.as_u64().map(|a| a as usize)
            }
            Some(other) => return Err(bad(format!("act {other} is not 0 or 1"))),
        };
        Ok((row, qi.t.index(), idx, act))
    }
}

impl LinearSites for TrainView<'_> {
    fn visit_linears(&self, f: &mut dyn FnMut(&Linear)) {
        self.ckpt.visit_linears(f);
    }
}

impl Trainable for TrainView<'_> {
    fn device(&self) -> Device {
        self.device.clone()
    }

    fn loss(&self, batch: &TrainBatch, hook: &Arc<dyn AdapterHook>) -> Result<Tensor<1>> {
        let exs = batch
            .payload
            .get("examples")
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty())
            .ok_or_else(|| Error::InvalidInput("laya train batch: no 'examples' list".into()))?;
        let mut rows = Vec::with_capacity(exs.len());
        let mut targets = Vec::with_capacity(exs.len());
        let mut acts = Vec::new();
        for (i, ex) in exs.iter().enumerate() {
            let (row, qt, target, act) = self.encode(ex)?;
            targets.push((row.markers.len(), target));
            if let Some(a) = act {
                acts.push((i, a));
            }
            rows.push((row, qt));
        }
        let (logits, act_logits) = self.ckpt.forward_rows(&rows, Some(hook))?;
        let dev = logits.device();
        let mut losses = Vec::with_capacity(rows.len());
        let mut at = 0;
        for &(k, t) in &targets {
            let l = logits.clone().narrow(0, at, k).reshape([1, k]);
            let lp = activation::log_softmax(l, 1);
            let idx = Tensor::<1, Int>::from_data(TensorData::new(vec![t as i32], [1]), &dev);
            losses.push(lp.reshape([k]).select(0, idx).neg());
            at += k;
        }
        let mut loss = Tensor::cat(losses, 0).mean();
        if !acts.is_empty() {
            let mut act_losses = Vec::with_capacity(acts.len());
            for &(i, a) in &acts {
                let l = act_logits.clone().slice([i..i + 1, 0..2]);
                let lp = activation::log_softmax(l, 1).reshape([2]);
                let idx = Tensor::<1, Int>::from_data(TensorData::new(vec![a as i32], [1]), &dev);
                act_losses.push(lp.select(0, idx).neg());
            }
            loss = loss + Tensor::cat(act_losses, 0).mean();
        }
        Ok(loss)
    }
}
