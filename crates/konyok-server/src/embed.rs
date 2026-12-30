// SPDX-License-Identifier: Apache-2.0

//! `POST /v1/embeddings`, native for a model the engine runs (last-token pooling, see
//! [`konyok_cache::embed`]) and forwarded for a supervised upstream.
//!
//! Request shape as llama-server takes it: `input` is a string, an array of strings, an array of
//! token ids, or an array of token-id arrays; `encoding_format` `float` (default) or `base64`
//! (little-endian f32); `embd_normalize` (llama-server extension: `-1` none, `0` max-abs int16,
//! `2` L2 = default, `p` p-norm). Text is tokenized with the model's special tokens
//! (`add_special`: Qwen3-Embedding appends `<|endoftext|>`, `tokenizer.ggml.add_eos_token`).
//! The reply is llama-server's OpenAI-compatible body (`object: list`, `data[].embedding`,
//! `usage.prompt_tokens`).
//!
//! Compute runs on the blocking pool inside `guard::catch`, one embedding request at a time per
//! process (the inputs of one request are batched into multi-sequence forwards); the model lease
//! is held until the reply is built.

use crate::{ApiError, AppState};
use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use konyok_core::{Error, Result, guard};
use konyok_graph::ScheduleRegistry;
use konyok_tokenizer::TokenId;
use serde_json::{Value, json};
use std::sync::{Mutex, mpsc};

/// One native embedding computation at a time. Requests that arrive while one computes queue
/// their inputs in [`PENDING`]; the next holder of the lock embeds every queued request of its
/// model in one [`konyok_cache::embed::embed_last`] call (multi-sequence forwards), so concurrent
/// clients share forwards as llama-server's parallel slots do.
static EMBED_LOCK: Mutex<()> = Mutex::new(());

/// A queued request: its token lists and where its (un-normalised) rows go.
struct Job {
    model: String,
    toks: Vec<Vec<TokenId>>,
    tx: mpsc::Sender<Result<Vec<Vec<f32>>>>,
}

static PENDING: Mutex<Vec<Job>> = Mutex::new(Vec::new());

/// Lock `m` even when poisoned: a panicking forward (caught by `guard::catch`) must not wedge every
/// later request.
fn lock_any<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Queue `toks` and wait for them, computing them (with whatever else is queued for `model`)
/// when this caller gets the lock first. A holder sends every job's rows before it releases the lock,
/// so a job taken by another holder is answered once the lock is ours. When the shared forward fails
/// or panics, every job is computed again on its own, so only the one at fault gets the error.
fn combined(
    model: &str,
    lm: &dyn konyok_graph::CausalLm,
    schedule: &dyn konyok_graph::LayerSchedule,
    toks: Vec<Vec<TokenId>>,
    batch_tokens: usize,
) -> Result<Vec<Vec<f32>>> {
    let (tx, rx) = mpsc::channel();
    lock_any(&PENDING).push(Job {
        model: model.to_string(),
        toks,
        tx,
    });
    let _g = lock_any(&EMBED_LOCK);
    if let Ok(r) = rx.try_recv() {
        return r;
    }
    let jobs: Vec<Job> = {
        let mut q = lock_any(&PENDING);
        let (mine, rest): (Vec<Job>, Vec<Job>) = q.drain(..).partition(|j| j.model == model);
        *q = rest;
        mine
    };
    let all: Vec<Vec<TokenId>> = jobs.iter().flat_map(|j| j.toks.iter().cloned()).collect();
    if jobs.len() > 1 {
        tracing::debug!(
            requests = jobs.len(),
            inputs = all.len(),
            "embeddings combined"
        );
    }
    let forward = |inputs: &[Vec<TokenId>]| {
        guard::catch("embedding forward", || {
            konyok_cache::embed::embed_last(lm, schedule, inputs, batch_tokens)
        })
    };
    match forward(&all) {
        Ok(rows) => {
            let mut it = rows.into_iter();
            for j in &jobs {
                let mine: Vec<Vec<f32>> = it.by_ref().take(j.toks.len()).collect();
                let _ = j.tx.send(Ok(mine));
            }
        }
        Err(error) => {
            if let [only] = jobs.as_slice() {
                let _ = only.tx.send(Err(error));
            } else {
                tracing::warn!(%error, requests = jobs.len(), "combined embeddings failed; one by one");
                for j in &jobs {
                    let _ = j.tx.send(forward(&j.toks));
                }
            }
        }
    }
    rx.try_recv()
        .map_err(|_| Error::Internal("embedding job lost".into()))?
}

/// `POST /v1/embeddings`.
pub async fn embeddings(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(name) = crate::upstream::upstream_name(&state, &body) {
        return crate::upstream::forward(&state, &name, "/v1/embeddings", &body).await;
    }
    match native(&state, &body).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => ApiError(e).into_response(),
    }
}

/// Inputs of one request, as the OpenAI API limits them.
const MAX_INPUTS: usize = 2048;

/// One `input` element before tokenization.
#[derive(Debug, Clone, PartialEq)]
enum Input {
    Text(String),
    Tokens(Vec<TokenId>),
}

fn token_ids(a: &[Value]) -> Option<Vec<TokenId>> {
    a.iter()
        .map(|t| t.as_u64().and_then(|u| TokenId::try_from(u).ok()))
        .collect()
}

/// `input` → its elements (llama-server's `tokenize_input_prompts` shapes).
fn parse_input(v: &Value) -> Result<Vec<Input>> {
    let several = |a: &[Value]| a.len() > MAX_INPUTS && !a.iter().all(Value::is_number);
    let bad = || {
        Error::InvalidInput(
            "input: want a string, an array of strings, an array of token ids or an array of \
             token-id arrays"
                .into(),
        )
    };
    match v {
        Value::String(s) => Ok(vec![Input::Text(s.clone())]),
        Value::Array(a) if several(a) => Err(Error::InvalidInput(format!(
            "{} inputs in one request (at most {MAX_INPUTS})",
            a.len()
        ))),
        Value::Array(a) if a.is_empty() => Err(Error::InvalidInput("input is empty".into())),
        Value::Array(a) if a.iter().all(Value::is_number) => {
            Ok(vec![Input::Tokens(token_ids(a).ok_or_else(bad)?)])
        }
        Value::Array(a) => a
            .iter()
            .map(|e| match e {
                Value::String(s) => Ok(Input::Text(s.clone())),
                Value::Array(t) => token_ids(t).map(Input::Tokens).ok_or_else(bad),
                _ => Err(bad()),
            })
            .collect(),
        _ => Err(bad()),
    }
}

async fn native(state: &AppState, body: &[u8]) -> Result<Value> {
    let req: Value = serde_json::from_slice(body)
        .map_err(|e| Error::InvalidInput(format!("request body is not JSON: {e}")))?;
    if !req.is_object() {
        return Err(Error::InvalidInput(
            "request body must be a JSON object".into(),
        ));
    }
    let name = crate::openai::model_name(state, &req)?;
    let inputs = parse_input(
        req.get("input")
            .or_else(|| req.get("content"))
            .ok_or_else(|| Error::InvalidInput("input is required".into()))?,
    )?;
    let base64 = match req.get("encoding_format").and_then(Value::as_str) {
        None | Some("float") => false,
        Some("base64") => true,
        Some(f) => {
            return Err(Error::InvalidInput(format!(
                "encoding_format {f:?}: want float or base64"
            )));
        }
    };
    let mode = match req.get("embd_normalize") {
        None | Some(Value::Null) => 2,
        Some(v) => v
            .as_i64()
            .and_then(|n| i32::try_from(n).ok())
            .ok_or_else(|| Error::InvalidInput("embd_normalize: want an integer".into()))?,
    };
    let t_req = std::time::Instant::now();
    let lease = state.registry.acquire(&name).await?;
    let n_ctx = state.engine.ctx(&lease)?.n_ctx;
    let batch_tokens = state.engine.options.embed_batch_tokens;
    let rows = tokio::task::spawn_blocking(move || {
        guard::catch("embeddings", || {
            let lm = lease.model().as_causal_lm().ok_or_else(|| {
                Error::Unsupported(format!("model {} is not a causal LM", lease.id()))
            })?;
            let tok = lm.tokenizer();
            let toks = inputs
                .into_iter()
                .enumerate()
                .map(|(i, x)| {
                    let t = match x {
                        Input::Text(s) => tok.encode(&s, true)?,
                        Input::Tokens(t) => t,
                    };
                    let vocabulary = tok.vocab_size();
                    if let Some(id) = t.iter().find(|&&id| id as usize >= vocabulary) {
                        return Err(Error::InvalidInput(format!(
                            "input {i}: token id {id} is not in the vocabulary ({vocabulary} tokens)"
                        )));
                    }
                    if t.is_empty() {
                        return Err(Error::InvalidInput(format!("input {i} has no tokens")));
                    }
                    if t.len() > n_ctx {
                        return Err(Error::InvalidInput(format!(
                            "input {i} is {} tokens, longer than the context ({n_ctx})",
                            t.len()
                        )));
                    }
                    Ok(t)
                })
                .collect::<Result<Vec<_>>>()?;
            let n_tokens: usize = toks.iter().map(Vec::len).sum();
            let t_tok = t_req.elapsed();
            let schedule = ScheduleRegistry::require("sequential")?;
            let mut out = combined(lease.id(), lm, schedule, toks, batch_tokens)?;
            for v in &mut out {
                konyok_cache::embed::normalize(v, mode);
            }
            tracing::debug!(
                inputs = out.len(),
                n_tokens,
                tokenize_ms = t_tok.as_secs_f64() * 1e3,
                total_ms = t_req.elapsed().as_secs_f64() * 1e3,
                "embeddings computed"
            );
            Ok((out, n_tokens))
        })
    })
    .await
    .map_err(|e| Error::Internal(format!("embedding task: {e}")))?;
    let (rows, n_tokens) = rows?;
    let data: Vec<Value> = rows
        .into_iter()
        .enumerate()
        .map(|(i, v)| {
            let embedding = if base64 {
                let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                json!(base64::engine::general_purpose::STANDARD.encode(bytes))
            } else {
                json!(v)
            };
            json!({"embedding": embedding, "index": i, "object": "embedding"})
        })
        .collect();
    Ok(json!({
        "model": name,
        "object": "list",
        "usage": {"prompt_tokens": n_tokens, "total_tokens": n_tokens},
        "data": data,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_shapes() {
        assert_eq!(
            parse_input(&json!("a")).unwrap(),
            vec![Input::Text("a".into())]
        );
        assert_eq!(
            parse_input(&json!(["a", "b"])).unwrap(),
            vec![Input::Text("a".into()), Input::Text("b".into())]
        );
        assert_eq!(
            parse_input(&json!([1, 2])).unwrap(),
            vec![Input::Tokens(vec![1, 2])]
        );
        assert_eq!(
            parse_input(&json!([[1], "x"])).unwrap(),
            vec![Input::Tokens(vec![1]), Input::Text("x".into())]
        );
        assert!(parse_input(&json!([])).is_err());
        assert!(parse_input(&json!([1, "x", {}])).is_err());
        assert!(parse_input(&json!({"a": 1})).is_err());
    }
}
