// SPDX-License-Identifier: Apache-2.0

//! OpenAI-compatible routes. Shapes follow the OpenAI API as llama-server and the harness use it
//! (`hh.upstream.llamaswap@1` subset): `model`, `messages`, `stream` (+ `stream_options.
//! include_usage`), `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `top_k`,
//! `min_p`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`, `seed`, `stop`, `tools`,
//! `tool_choice`, `parallel_tool_calls`, `response_format` (`text`, `json_object`, `json_schema`;
//! hh extensions `regex`, `lark`), `chat_template_kwargs` (`enable_thinking`, `reasoning_effort`),
//! `logprobs` / `top_logprobs`, `cache_prompt`, `samplers`, `fast` (hh extension, on by default:
//! rounded products where many such requests decode at once, for `logprobs` as well,
//! the quality budgets), and
//! `adapter` (hh extension: a configured LoRA adapter per request). Responses carry `usage` and llama-server-style `timings`;
//! thinking goes to `reasoning_content` (llama-server's default `reasoning_format`).
//!
//! The handler acquires the model lease (load on demand; 503 when the memory budget or a busy
//! swap refuses), prepares the request on the blocking pool inside `guard::catch`, hands the job
//! to the model's worker and turns the worker's events into a JSON body or an SSE stream. A
//! client that goes away cancels its request.

use crate::engine::{Engine, Event, TokenEvent};
use crate::generate::{Delta, Endpoint, Meta, Prepared, TextPipeline, merge_defaults, prepare};
use crate::{ApiError, AppState};
use axum::body::Bytes;
use axum::extract::State;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use konyok_cache::{FinishReason, SeqStats};
use konyok_core::{Error, Result, guard};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc::UnboundedReceiver;

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/embeddings", post(crate::embed::embeddings))
        .route("/v1/audio/speech", post(speech))
}

/// One `/v1/models` entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelCard {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
    /// The effective context length the model's scheduler resolves to (llama.cpp's `n_ctx`).
    pub context_length: usize,
    /// hh extension: the model entry this name belongs to and how (`id` | `alias` | `variant`).
    pub hh: Value,
    /// llama-swap's `meta.llamaswap` on a model id's entry: `{aliases: [its aliases and variants],
    /// type: "model"}` (`hh.upstream.llamaswap@1`: the harness maps every alias to the model).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<Value>,
}

/// `GET /v1/models`: every id, alias and variant; the id's entry lists the others in
/// `meta.llamaswap.aliases`.
pub async fn models(State(state): State<AppState>) -> Json<Value> {
    let mut data = Vec::new();
    let degraded = state.engine.degraded();
    for m in &state.registry.config.models {
        let others: Vec<&String> = m.aliases.iter().chain(m.variants.keys()).collect();
        let names = std::iter::once((&m.id, "id"))
            .chain(m.aliases.iter().map(|a| (a, "alias")))
            .chain(m.variants.keys().map(|v| (v, "variant")));
        let context_length = state
            .engine
            .options
            .scheduler_for(&m.id, m.options.n_ctx)
            .n_ctx;
        for (name, kind) in names {
            data.push(ModelCard {
                id: name.clone(),
                object: "model".into(),
                created: 0,
                owned_by: konyok_core::ident::NAME.into(),
                context_length,
                hh: match degraded.get(&m.id) {
                    Some(why) => json!({"model": m.id, "kind": kind, "device": m.runs_on(),
                                        "degraded": why}),
                    None => json!({"model": m.id, "kind": kind, "device": m.runs_on()}),
                },
                meta: (kind == "id")
                    .then(|| json!({"llamaswap": {"aliases": others, "type": "model"}})),
            });
        }
    }
    Json(json!({ "object": "list", "data": data }))
}

fn parse_body(body: &Bytes) -> Result<Value> {
    let v: Value = serde_json::from_slice(body)
        .map_err(|e| Error::InvalidInput(format!("request body is not JSON: {e}")))?;
    if !v.is_object() {
        return Err(Error::InvalidInput(
            "request body must be a JSON object".into(),
        ));
    }
    Ok(v)
}

pub(crate) fn model_name(state: &AppState, req: &Value) -> Result<String> {
    match req.get("model") {
        Some(Value::String(s)) if !s.is_empty() => Ok(s.clone()),
        None | Some(Value::Null) | Some(Value::String(_)) => {
            match state.registry.config.models.as_slice() {
                [one] => Ok(one.id.clone()),
                _ => Err(Error::InvalidInput("model is required".into())),
            }
        }
        Some(_) => Err(Error::InvalidInput("model must be a string".into())),
    }
}

/// Requests whose images are decoded at a time (a decoded image can be hundreds of megabytes).
static IMAGE_REQUESTS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(4);

/// Acquire, merge variant defaults, prepare, submit.
async fn start(
    state: &AppState,
    mut req: Value,
    endpoint: Endpoint,
) -> Result<(Prepared, bool, bool)> {
    let name = model_name(state, &req)?;
    let lease = state.registry.acquire(&name).await?;
    if let Some(v) = lease.variant_params() {
        merge_defaults(&mut req, v);
    }
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = req
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let images = if endpoint == Endpoint::Chat {
        crate::media::load_images(&req).await?
    } else {
        Vec::new()
    };
    let engine = state.engine.clone();
    let _decoding = match images.is_empty() {
        true => None,
        false => IMAGE_REQUESTS.acquire().await.ok(),
    };
    let prepared = tokio::task::spawn_blocking(move || {
        guard::catch("request preparation", || {
            prepare(&engine, lease, &req, &name, endpoint, images)
        })
    })
    .await
    .map_err(|e| Error::Internal(format!("preparation task: {e}")))??;
    Ok((prepared, stream, include_usage))
}

/// Cancels the request on its worker unless it finished (client gone, handler dropped).
struct CancelGuard {
    engine: Arc<Engine>,
    model: String,
    request: u64,
    armed: bool,
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if self.armed {
            self.engine.cancel(&self.model, self.request);
        }
    }
}

/// Accumulates one request's output.
struct Collector {
    meta: Meta,
    endpoint: Endpoint,
    pipe: TextPipeline,
    generated: usize,
    first: Option<Instant>,
    logprobs: Vec<Value>,
    finished: Option<(FinishReason, SeqStats)>,
    ended: Option<Instant>,
}

fn lossy(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

impl Collector {
    fn new(meta: Meta, endpoint: Endpoint) -> Self {
        let trigger = meta
            .tools
            .as_ref()
            .filter(|t| t.parse)
            .map(|t| t.parser.trigger());
        let pipe = TextPipeline::new(
            meta.stops.clone(),
            meta.starts_in_think,
            trigger,
            endpoint == Endpoint::Completions,
        )
        .with_think_tags(meta.think);
        Collector {
            meta,
            endpoint,
            pipe,
            generated: 0,
            first: None,
            logprobs: Vec::new(),
            finished: None,
            ended: None,
        }
    }

    fn logprob_entry(&self, t: &TokenEvent) -> Option<Value> {
        let lp = t.logprob?;
        let top: Vec<Value> = t
            .top
            .iter()
            .map(|(l, b)| json!({"token": lossy(b), "logprob": l.logprob, "bytes": b, "id": l.id}))
            .collect();
        Some(json!({
            "id": t.id,
            "token": lossy(&t.piece),
            "logprob": lp,
            "bytes": t.piece,
            "top_logprobs": top,
        }))
    }

    /// One token: its deltas and its logprob entry.
    fn token(&mut self, t: &TokenEvent) -> (Vec<Delta>, Option<Value>) {
        self.generated += 1;
        self.first.get_or_insert(t.at);
        let lp = if self.meta.logprobs && !self.pipe.stopped() {
            self.logprob_entry(t)
        } else {
            None
        };
        if let Some(l) = &lp {
            self.logprobs.push(l.clone());
        }
        (self.pipe.push(&t.text), lp)
    }

    fn finish(&mut self, reason: FinishReason, stats: SeqStats) -> Vec<Delta> {
        self.finished = Some((reason, stats));
        self.ended = Some(Instant::now());
        self.pipe.finish()
    }

    /// `length` also for an answer with tool calls: the last one may be cut.
    fn finish_reason(&self, has_tool_calls: bool) -> &'static str {
        match self.finished.as_ref().map(|f| f.0) {
            Some(FinishReason::Length) if !self.pipe.stopped() => "length",
            _ if has_tool_calls => "tool_calls",
            _ => "stop",
        }
    }

    /// Adds why an answer ended early to its last choice, as `stop_reason`.
    fn add_stop_reason(&self, answer: &mut Value, calls: usize) {
        if self.meta.max_calls > 0 && calls >= self.meta.max_calls {
            answer["choices"][0]["stop_reason"] = json!("max_calls");
        }
    }

    fn usage(&self) -> Value {
        let cached = self.finished.as_ref().map_or(0, |f| f.1.cached_tokens);
        json!({
            "prompt_tokens": self.meta.prompt_tokens,
            "completion_tokens": self.generated,
            "total_tokens": self.meta.prompt_tokens + self.generated,
            "prompt_tokens_details": {"cached_tokens": cached},
        })
    }

    /// llama-server's `timings` block, with the draft counts when the request speculated.
    fn timings(&self) -> Value {
        let cached = self.finished.as_ref().map_or(0, |f| f.1.cached_tokens);
        let first = self.first.unwrap_or_else(Instant::now);
        let end = self.ended.unwrap_or_else(Instant::now);
        let prompt_ms = first.duration_since(self.meta.submitted).as_secs_f64() * 1e3;
        let predicted_ms = end.duration_since(first).as_secs_f64() * 1e3;
        let prompt_n = self.meta.prompt_tokens.saturating_sub(cached);
        let predicted_n = self.generated.saturating_sub(1);
        let per = |n: usize, ms: f64| if ms > 0.0 { n as f64 / ms * 1e3 } else { 0.0 };
        let mut t = json!({
            "cache_n": cached,
            "prompt_n": prompt_n,
            "prompt_ms": prompt_ms,
            "prompt_per_token_ms": if prompt_n > 0 { prompt_ms / prompt_n as f64 } else { 0.0 },
            "prompt_per_second": per(prompt_n, prompt_ms),
            "predicted_n": predicted_n,
            "predicted_ms": predicted_ms,
            "predicted_per_token_ms": if predicted_n > 0 { predicted_ms / predicted_n as f64 } else { 0.0 },
            "predicted_per_second": per(predicted_n, predicted_ms),
            "seed": self.meta.seed,
        });
        if let Some(w) = self.meta.sched_wait {
            t["sched_wait_ms"] = json!(w.as_secs_f64() * 1e3);
        }
        if let Some(l) = self.meta.load {
            t["load_ms"] = json!(l.as_secs_f64() * 1e3);
        }
        if let Some(st) = self
            .finished
            .as_ref()
            .map(|f| &f.1)
            .filter(|st| st.spec_drafted > 0)
        {
            t["draft_n"] = json!(st.spec_drafted);
            t["draft_n_accepted"] = json!(st.spec_accepted);
        }
        t
    }

    fn id(&self) -> String {
        let p = match self.endpoint {
            Endpoint::Chat => "chatcmpl",
            Endpoint::Completions => "cmpl",
        };
        format!("{p}-{:016x}", self.meta.request_id)
    }

    fn tool_calls_json(&self, calls: &[crate::toolcall::ToolCall]) -> Vec<Value> {
        calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                json!({
                    "index": i,
                    "id": format!("call_{:016x}{i:02}", self.meta.request_id),
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                })
            })
            .collect()
    }

    /// The non-streaming body.
    fn body(&self) -> Result<Value> {
        let id = self.id();
        Ok(match self.endpoint {
            Endpoint::Chat => {
                let parsed = self.pipe.parsed(self.meta.tools.as_ref())?;
                let has_calls = !parsed.tool_calls.is_empty();
                let mut msg = json!({"role": "assistant", "content": parsed.content.clone().unwrap_or_default()});
                if has_calls {
                    msg["content"] = parsed.content.map_or(Value::Null, Value::String);
                    msg["tool_calls"] = Value::Array(self.tool_calls_json(&parsed.tool_calls));
                }
                if !self.pipe.reasoning.is_empty() {
                    msg["reasoning_content"] = Value::String(self.pipe.reasoning.clone());
                }
                let mut body = json!({
                    "id": id,
                    "object": "chat.completion",
                    "created": self.meta.created,
                    "model": self.meta.model,
                    "system_fingerprint": crate::FINGERPRINT,
                    "choices": [{
                        "index": 0,
                        "message": msg,
                        "logprobs": if self.meta.logprobs { json!({"content": self.logprobs}) } else { Value::Null },
                        "finish_reason": self.finish_reason(has_calls),
                    }],
                    "usage": self.usage(),
                    "timings": self.timings(),
                });
                self.add_stop_reason(&mut body, parsed.tool_calls.len());
                body
            }
            Endpoint::Completions => json!({
                "id": id,
                "object": "text_completion",
                "created": self.meta.created,
                "model": self.meta.model,
                "system_fingerprint": crate::FINGERPRINT,
                "choices": [{
                    "index": 0,
                    "text": self.pipe.content,
                    "logprobs": if self.meta.logprobs { self.completion_logprobs(&self.logprobs) } else { Value::Null },
                    "finish_reason": self.finish_reason(false),
                }],
                "usage": self.usage(),
                "timings": self.timings(),
            }),
        })
    }

    /// Legacy completions logprobs (`tokens`, `token_logprobs`, `top_logprobs`, `text_offset`).
    fn completion_logprobs(&self, entries: &[Value]) -> Value {
        let mut offset = 0usize;
        let mut tokens = Vec::new();
        let mut lps = Vec::new();
        let mut tops = Vec::new();
        let mut offs = Vec::new();
        for e in entries {
            let t = e["token"].as_str().unwrap_or_default().to_string();
            offs.push(offset);
            offset += t.len();
            tokens.push(Value::String(t));
            lps.push(e["logprob"].clone());
            let mut m = serde_json::Map::new();
            for x in e["top_logprobs"].as_array().into_iter().flatten() {
                m.insert(
                    x["token"].as_str().unwrap_or_default().to_string(),
                    x["logprob"].clone(),
                );
            }
            tops.push(Value::Object(m));
        }
        json!({"tokens": tokens, "token_logprobs": lps, "top_logprobs": tops, "text_offset": offs})
    }

    fn chunk(&self, delta: Value, logprobs: Value, finish: Value) -> Value {
        match self.endpoint {
            Endpoint::Chat => json!({
                "id": self.id(),
                "object": "chat.completion.chunk",
                "created": self.meta.created,
                "model": self.meta.model,
                "system_fingerprint": crate::FINGERPRINT,
                "choices": [{"index": 0, "delta": delta, "logprobs": logprobs, "finish_reason": finish}],
            }),
            Endpoint::Completions => json!({
                "id": self.id(),
                "object": "text_completion",
                "created": self.meta.created,
                "model": self.meta.model,
                "system_fingerprint": crate::FINGERPRINT,
                "choices": [{
                    "index": 0,
                    "text": delta.get("content").and_then(Value::as_str).unwrap_or_default(),
                    "logprobs": logprobs,
                    "finish_reason": finish,
                }],
            }),
        }
    }

    fn delta_chunks(&self, deltas: Vec<Delta>, lp: Option<Value>) -> Vec<Value> {
        let mut out = Vec::new();
        let mut lp = lp;
        for d in deltas {
            let delta = match d {
                Delta::Content(s) => json!({"content": s}),
                Delta::Reasoning(s) => json!({"reasoning_content": s}),
            };
            let l = match (lp.take(), self.endpoint) {
                (Some(l), Endpoint::Chat) => json!({"content": [l]}),
                (Some(l), Endpoint::Completions) => self.completion_logprobs(&[l]),
                (None, _) => Value::Null,
            };
            out.push(self.chunk(delta, l, Value::Null));
        }
        if let Some(l) = lp {
            let l = match self.endpoint {
                Endpoint::Chat => json!({"content": [l]}),
                Endpoint::Completions => self.completion_logprobs(&[l]),
            };
            out.push(self.chunk(json!({}), l, Value::Null));
        }
        out
    }
}

/// Wait for the request to end, accumulating its output.
async fn collect(mut rx: UnboundedReceiver<Event>, c: &mut Collector) -> Result<()> {
    while let Some(ev) = rx.recv().await {
        match ev {
            Event::Token(t) => {
                c.token(&t);
            }
            Event::Finished { reason, stats } => {
                c.finish(reason, stats);
                return Ok(());
            }
            Event::Failed(e) => return Err(e),
        }
    }
    Err(Error::Internal("the worker dropped the request".into()))
}

/// Prompt of [`warm_up`]: ~500 tokens, so the prefill runs a full 512-token chunk's kernels.
const WARM_TEXT: &str = "The quick brown fox jumps over the lazy dog near the river bank. ";

/// One short completion on a freshly loaded native model (a ~500-token prompt through the
/// prefill kernels, then an answer that repeats it, which runs the kernels of draft rows too), so
/// the first client request does not pay the kernel compilation and tuning: on Vulkan the first request took 4.8 s against llama.cpp's 0.6 s (hhe14).
/// Once per loaded instance of `name`; `exec.warmup = false` turns it off. Errors are logged only.
pub async fn warm_up(state: &AppState, name: &str) {
    static DONE: std::sync::Mutex<Vec<(String, usize)>> = std::sync::Mutex::new(Vec::new());
    if !konyok_config::section::<konyok_config::fixed::Exec>().warmup {
        return;
    }
    let Ok(lease) = state.registry.acquire(name).await else {
        return;
    };
    if lease.model().as_upstream().is_some() || lease.model().as_causal_lm().is_none() {
        return;
    }
    let id = lease.id().to_string();
    let key = lease
        .model_arc()
        .map_or(0, |m| Arc::as_ptr(&m).cast::<()>() as usize);
    drop(lease);
    match DONE.lock() {
        Ok(mut d) => {
            if d.iter().any(|(n, k)| *n == id && *k == key) {
                return;
            }
            d.retain(|(n, _)| *n != id);
            d.push((id.clone(), key));
        }
        Err(_) => return,
    }
    let t0 = Instant::now();
    let body = json!({"model": name, "prompt": WARM_TEXT.repeat(40), "max_tokens": 24, "temperature": 0.0});
    let r = async {
        let (Prepared { job, meta, events }, _, _) =
            start(state, body, Endpoint::Completions).await?;
        state.engine.submit(job)?;
        let mut c = Collector::new(meta, Endpoint::Completions);
        collect(events, &mut c).await
    }
    .await;
    match r {
        Ok(()) => tracing::info!(model = %id, ms = t0.elapsed().as_millis() as u64, "warm-up done"),
        Err(e) => tracing::warn!(model = %id, %e, "warm-up failed"),
    }
}

/// Relay the request to an upstream, else run it here. A chat request with media goes to the model's
/// `media_upstream` option first, then to the server-wide `[server.media_fallback]`.
async fn generate(state: AppState, body: Bytes, endpoint: Endpoint) -> Response {
    if let Some(name) = crate::upstream::upstream_name(&state, &body) {
        let path = match endpoint {
            Endpoint::Chat => "/v1/chat/completions",
            Endpoint::Completions => "/v1/completions",
        };
        return crate::upstream::forward(&state, &name, path, &body).await;
    }
    if endpoint == Endpoint::Chat
        && let Some((to, forwarded)) = crate::upstream::media_route(&state, &body)
            .or_else(|| crate::upstream::media_fallback(&state, &body))
    {
        return crate::upstream::forward(&state, &to, "/v1/chat/completions", &forwarded).await;
    }
    let req = match parse_body(&body) {
        Ok(r) => r,
        Err(e) => return ApiError(e).into_response(),
    };
    let (prepared, stream, include_usage) = match start(&state, req, endpoint).await {
        Ok(x) => x,
        Err(e) => return ApiError(e).into_response(),
    };
    let Prepared {
        job,
        meta,
        mut events,
    } = prepared;
    let guard = CancelGuard {
        engine: state.engine.clone(),
        model: job.lease.id().to_string(),
        request: job.id,
        armed: true,
    };
    if let Err(e) = state.engine.submit(job) {
        return ApiError(e).into_response();
    }
    let mut c = Collector::new(meta, endpoint);
    if !stream {
        let mut guard = guard;
        let r = collect(events, &mut c).await;
        guard.armed = false;
        return match r.and_then(|()| c.body()) {
            Ok(b) => Json(b).into_response(),
            Err(e) => ApiError(e).into_response(),
        };
    }
    let first = match tokio::time::timeout(EARLY_FAILURE, events.recv()).await {
        Ok(Some(Event::Failed(error))) => return ApiError(error).into_response(),
        Ok(None) => {
            let error = Error::Internal("the worker dropped the request".into());
            return ApiError(error).into_response();
        }
        Ok(first) => first,
        Err(_) => None,
    };
    let (tx, rx) = tokio::sync::mpsc::channel::<std::result::Result<SseEvent, Infallible>>(64);
    tokio::spawn(stream_task(first, events, c, tx, guard, include_usage));
    Sse::new(tokio_stream::wrappers::ReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// How long a streamed request waits for its first event before the `200` and the SSE headers go
/// out, so a request that fails at once (a dead worker, a lost device) is an HTTP error.
const EARLY_FAILURE: std::time::Duration = std::time::Duration::from_millis(250);

/// Send the request's events (`first`, then `events`) as SSE chunks. A failure is sent as an
/// `error` object and ends the stream without `[DONE]`. The client may go away while nothing is
/// sent (a long prefill, tokens whose text is held back), so the response channel is watched too
/// and `guard` cancels the sequence at once. A tool trigger that parsed to no call is sent as
/// content.
async fn stream_task(
    mut first: Option<Event>,
    mut events: UnboundedReceiver<Event>,
    mut c: Collector,
    tx: tokio::sync::mpsc::Sender<std::result::Result<SseEvent, Infallible>>,
    mut guard: CancelGuard,
    include_usage: bool,
) {
    let send = |v: Value| SseEvent::default().data(v.to_string());
    if c.endpoint == Endpoint::Chat {
        let first = c.chunk(
            json!({"role": "assistant", "content": Value::Null}),
            Value::Null,
            Value::Null,
        );
        if tx.send(Ok(send(first))).await.is_err() {
            return;
        }
    }
    loop {
        let event = match first.take() {
            Some(event) => Some(event),
            None => tokio::select! {
                event = events.recv() => event,
                () = tx.closed() => return,
            },
        };
        let Some(event) = event else {
            let _ = tx
                .send(Ok(send(json!({"error": {"type": "internal", "message": "the worker dropped the request"}}))))
                .await;
            return;
        };
        match event {
            Event::Token(t) => {
                let (deltas, lp) = c.token(&t);
                for chunk in c.delta_chunks(deltas, lp) {
                    if tx.send(Ok(send(chunk))).await.is_err() {
                        return;
                    }
                }
            }
            Event::Finished { reason, stats } => {
                guard.armed = false;
                let deltas = c.finish(reason, stats);
                for chunk in c.delta_chunks(deltas, None) {
                    let _ = tx.send(Ok(send(chunk))).await;
                }
                let parsed = c.pipe.parsed(c.meta.tools.as_ref()).unwrap_or_default();
                let has_calls = !parsed.tool_calls.is_empty();
                if has_calls {
                    let mut content_after = Value::Null;
                    if let Some(extra) = parsed.content.as_deref()
                        && extra.len() > c.pipe.content.len()
                    {
                        content_after = Value::String(extra[c.pipe.content.len()..].to_string());
                    }
                    let mut delta = json!({"tool_calls": c.tool_calls_json(&parsed.tool_calls)});
                    if !content_after.is_null() {
                        delta["content"] = content_after;
                    }
                    let _ = tx
                        .send(Ok(send(c.chunk(delta, Value::Null, Value::Null))))
                        .await;
                } else if !c.pipe.tool_text.is_empty() {
                    let delta = json!({"content": c.pipe.tool_text});
                    let _ = tx
                        .send(Ok(send(c.chunk(delta, Value::Null, Value::Null))))
                        .await;
                }
                let mut last = c.chunk(json!({}), Value::Null, json!(c.finish_reason(has_calls)));
                c.add_stop_reason(&mut last, parsed.tool_calls.len());
                last["timings"] = c.timings();
                if include_usage {
                    last["usage"] = c.usage();
                }
                let _ = tx.send(Ok(send(last))).await;
                if include_usage {
                    let mut u = c.chunk(json!({}), Value::Null, Value::Null);
                    u["choices"] = json!([]);
                    u["usage"] = c.usage();
                    let _ = tx.send(Ok(send(u))).await;
                }
                let _ = tx.send(Ok(SseEvent::default().data("[DONE]"))).await;
                return;
            }
            Event::Failed(e) => {
                guard.armed = false;
                let body = crate::error_body(&e);
                let _ = tx.send(Ok(send(body))).await;
                return;
            }
        }
    }
}

/// `POST /v1/chat/completions`.
pub async fn chat_completions(State(state): State<AppState>, body: Bytes) -> Response {
    generate(state, body, Endpoint::Chat).await
}

/// `POST /v1/audio/speech` (supervised upstreams only).
pub async fn speech(State(state): State<AppState>, body: Bytes) -> Response {
    crate::upstream::only_upstream(&state, "/v1/audio/speech", &body).await
}

/// `POST /v1/completions`.
pub async fn completions(State(state): State<AppState>, body: Bytes) -> Response {
    generate(state, body, Endpoint::Completions).await
}
