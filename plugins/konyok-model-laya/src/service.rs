// SPDX-License-Identifier: Apache-2.0

//! The loaded Laya model: both checkpoints and the `/v1/systemone` request logic (ports of
//! `laya.serve.systemone`'s body handling, `laya.router.Router.predict` and
//! `laya.agent.Agent.predict_batch` for one state).
//!
//! Errors: a malformed request is `Error::InvalidInput(detail)` where `detail` is the text the
//! reference puts into its 422 body (`str(e)` of the `ValueError`/`TypeError`/`AttributeError` it
//! raises); the HTTP layer ([`crate::systemone`]) maps it.

use crate::answer;
use crate::checkpoint::LayaCheckpoint;
use crate::py;
use crate::question::{self, Internal, Row};
use crate::router::{self, Checkpoint, RouteDecision};
use konyok_core::{Error, MemoryUsage, Result, guard};
use konyok_graph::{AdapterHook, LinearSites, Model, ModelInfo, ServiceCtx, ServiceModel};
use serde_json::{Map, Value, json};
use std::sync::Arc;

/// The `model` field of every reply.
pub const MODEL_NAME: &str = "laya-rl-agent";

/// One question row as computed (for golden comparisons and tests).
#[derive(Debug, Clone, PartialEq)]
pub struct RowRecord {
    pub qid: String,
    pub qtype: question::QType,
    pub ids: Vec<u32>,
    pub markers: Vec<usize>,
    pub temperature: f64,
    pub logits: Vec<f32>,
    pub act_logits: [f32; 2],
    pub unrounded: answer::Unrounded,
}

/// A successful call with its intermediate values.
#[derive(Debug, Clone, PartialEq)]
pub struct Detailed {
    pub reply: Value,
    pub routing: RouteDecision,
    pub rows: Vec<RowRecord>,
}

/// The loaded model.
#[derive(Debug)]
pub struct LayaModel {
    pub english: LayaCheckpoint,
    pub multilingual: Option<LayaCheckpoint>,
    pub info: ModelInfo,
    /// The device selector string (for the health route).
    pub device: String,
}

fn invalid(detail: impl Into<String>) -> Error {
    Error::InvalidInput(detail.into())
}

impl LayaModel {
    /// The checkpoint a decision routes to.
    pub fn checkpoint(&self, c: Checkpoint) -> Result<&LayaCheckpoint> {
        match c {
            Checkpoint::English => Ok(&self.english),
            Checkpoint::Multilingual => self.multilingual.as_ref().ok_or_else(|| {
                invalid("the multilingual checkpoint is not present in this snapshot")
            }),
            Checkpoint::TypedDecisions => Err(invalid(
                "the typed-decisions checkpoint is not served by this engine",
            )),
        }
    }

    /// Loaded checkpoint names (`/health`'s `loaded`).
    pub fn loaded(&self) -> Vec<&'static str> {
        let mut v = vec!["english"];
        if self.multilingual.is_some() {
            v.push("multilingual");
        }
        v
    }

    /// Per-checkpoint weight sha256.
    pub fn checkpoint_sha256(&self) -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("english".into(), json!(self.english.weights_sha256));
        if let Some(ml) = &self.multilingual {
            m.insert("multilingual".into(), json!(ml.weights_sha256));
        }
        m
    }

    /// The full request handling with intermediates (a body that is not an object with
    /// `questions` is an `InvalidInput` here; the HTTP layer answers 400 before calling). As in
    /// `Router.route`, an explicit model wins before any workflow is matched.
    pub fn systemone_detailed(
        &self,
        body: &Value,
        adapter: Option<&Arc<dyn AdapterHook>>,
    ) -> Result<Detailed> {
        let Some(obj) = body.as_object().filter(|o| o.contains_key("questions")) else {
            return Err(invalid(
                "request body must be an object with a 'questions' field",
            ));
        };
        let state = obj.get("state");
        let questions = obj.get("questions");
        let model = router::resolve_model(obj.get("model"));
        let workflow = match model {
            Some(_) => None,
            None => router::match_workflow(questions).map_err(|e| invalid(e.0))?,
        };
        let decision = router::route(state, model, workflow);
        let ckpt = self.checkpoint(decision.checkpoint)?;
        let (mut reply, rows) = predict(ckpt, state, questions, adapter)?;
        if let Value::Object(m) = &mut reply {
            m.insert("routing".into(), decision.to_json());
        }
        Ok(Detailed {
            reply,
            routing: decision,
            rows,
        })
    }

    /// Memory held: both checkpoints' decoded matrices and vectors plus the F16 embedding tables.
    pub fn memory_usage(&self) -> MemoryUsage {
        let w = self.english.held_bytes + self.multilingual.as_ref().map_or(0, |m| m.held_bytes);
        MemoryUsage {
            weights: konyok_core::Bytes(w),
            ..MemoryUsage::default()
        }
    }
}

/// `Agent.predict_batch([state], questions)[0]` on one checkpoint. A chronological conversation list
/// is truncated from the left, so it keeps its newest turns.
pub fn predict(
    ckpt: &LayaCheckpoint,
    state: Option<&Value>,
    questions: Option<&Value>,
    adapter: Option<&Arc<dyn AdapterHook>>,
) -> Result<(Value, Vec<RowRecord>)> {
    let Some(Value::Object(qs)) = questions else {
        let t = questions.map_or("NoneType", py::type_name);
        return Err(invalid(format!("'{t}' object has no attribute 'keys'")));
    };
    if qs.is_empty() {
        return Ok((
            json!({"model": MODEL_NAME, "answers": {},
                   "usage": {"input_tokens": 0, "output_tokens": 0}}),
            Vec::new(),
        ));
    }
    for (qid, qdef) in qs {
        question::check_question(qid, qdef).map_err(|e| invalid(e.0))?;
    }
    let internal: Vec<(&String, Internal)> = qs
        .iter()
        .map(|(qid, qdef)| question::to_internal(qdef).map(|q| (qid, q)))
        .collect::<std::result::Result<_, _>>()
        .map_err(|e| invalid(e.0))?;
    let truncate_left = matches!(state, Some(Value::Array(_)));
    let st_text = question::serialize_state(state).replace(ckpt.tok.mask_text.as_str(), " ");
    let state_ids = ckpt.tok.inner.encode(&st_text, false)?;
    let mut rows: Vec<(Row, usize)> = Vec::with_capacity(internal.len());
    for (qid, q) in &internal {
        let row = question::build_sequence(
            &ckpt.tok,
            &state_ids,
            q,
            ckpt.max_len,
            ckpt.head_max_len,
            truncate_left,
        )?
        .map_err(|e| invalid(e.0))?;
        let n_opts = question::render_options(q).map_err(|e| invalid(e.0))?.len();
        if row.markers.len() != n_opts {
            return Err(invalid(format!(
                "question {} options exceed head_max_len={}",
                py::repr_str(qid),
                ckpt.head_max_len
            )));
        }
        rows.push((row, q.t.index()));
    }
    let out = ckpt.run_rows(&rows, adapter)?;
    let mut answers = Map::new();
    let mut records = Vec::with_capacity(rows.len());
    let mut n_tokens = 0usize;
    for (i, ((qid, q), (row, _))) in internal.iter().zip(&rows).enumerate() {
        let k = row.markers.len();
        let t = ckpt.calibration.for_question(q.t, k);
        let u = answer::unrounded(q.t, &out.logits[i], out.act_p0[i], t);
        answers.insert((*qid).clone(), answer::answer_json(q, &u));
        n_tokens += row.ids.len();
        records.push(RowRecord {
            qid: (*qid).clone(),
            qtype: q.t,
            ids: row.ids.clone(),
            markers: row.markers.clone(),
            temperature: t,
            logits: out.logits[i].clone(),
            act_logits: out.act_logits[i],
            unrounded: u,
        });
    }
    Ok((
        json!({"model": MODEL_NAME, "answers": answers,
               "usage": {"input_tokens": n_tokens, "output_tokens": 0}}),
        records,
    ))
}

impl ServiceModel for LayaModel {
    fn service(&self) -> &'static str {
        "systemone"
    }

    fn call(&self, request: &Value, ctx: &ServiceCtx) -> Result<Value> {
        guard::catch("laya /v1/systemone", || {
            self.systemone_detailed(request, ctx.adapter.as_ref())
                .map(|d| d.reply)
        })
    }
}

impl Model for LayaModel {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn memory(&self) -> MemoryUsage {
        self.memory_usage()
    }

    fn as_service(&self) -> Option<&dyn ServiceModel> {
        Some(self)
    }

    fn as_linear_sites(&self) -> Option<&dyn LinearSites> {
        Some(self)
    }
}

/// The english (default) checkpoint's sites; training one checkpoint goes through
/// [`crate::train::TrainView`].
impl LinearSites for LayaModel {
    fn visit_linears(&self, f: &mut dyn FnMut(&konyok_graph::Linear)) {
        self.english.visit_linears(f);
    }
}
