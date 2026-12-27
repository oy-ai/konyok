// SPDX-License-Identifier: Apache-2.0

//! llama-swap compatibility: the residency routes of llama-swap (pinned to v257 f00d375), so
//! existing llama-swap clients drive konyok unchanged.
//!
//! * `GET /running` → `{"running": [{model, state, cmd, proxy, ttl, name, description}]}`: the
//!   registry's `loading` / `ready` / `unloading` models as `starting` / `ready` / `stopping`,
//!   sorted by id; `unloaded` and `failed` are absent, and so are `peer` entries and entries that
//!   stand in for a peer (see `/api/events`; llama-swap never
//!   lists its peers there; the harness's `ensure(set)` unloads whatever `/running` shows outside
//!   the set, which must not evict DeepSeek from Llama.app under its client). `cmd` is this process's command line (one
//!   process serves every model, so `/proc/<pid>/cmdline` finds the engine) for a client that may use the admin
//!   routes ([`crate::access`]) and the name of the engine for the others, `proxy` is `""`,
//!   `ttl` the entry's TTL in seconds.
//! * `GET /upstream/{model}/health`: load the model (or alias / variant) if needed and answer
//!   `{"status": "ok"}` once it is ready; `GET /upstream/{model}/v1/models`: the same load, then
//!   `/v1/models`. Any other `/upstream/{model}/...` path of a supervised upstream entry is relayed
//!   to it like llama-swap's passthrough (slots save / restore, props, tokenize, apply-template,
//!   lora-adapters); for a native model it is a 404 that loads nothing. A `peer` entry is never
//!   loaded from here: its `/health`, `/v1/models` and other paths go straight to the peer (the
//!   monitoring polls `/upstream/llamaapp/<id>/health`). Names may contain `/`: the longest
//!   prefix of the path that names a model wins.
//! * `POST /api/models/unload/{model}` → `OK` (text/plain); `GET /unload` → `OK` and
//!   `POST /api/models/unload` → `{"msg": "ok"}`: unload one / every model and return after it is
//!   unloaded (`/unload` leaves `peer` entries alone, like llama-swap). A request in flight is never cut (llama-swap kills the process): the unload is
//!   retried until the model's leases end, for at most `[server] unload_drain_s`, then 409.
//!
//! * `GET /api/metrics/activity?page=&limit=` → `{data, page, limit, total, total_pages}`:
//!   [`crate::activity`]'s ring, newest first; every row `has_capture: false`.
//! * `GET /api/events` (SSE): llama-swap's `modelStatus` envelope `{"type": "modelStatus", "data":
//!   "<JSON array>"}` on connect and on every change (polled every 500 ms): one row per local
//!   model `{id, state: starting|ready|stopping|stopped, peerID: "", aliases, readySince}`, and
//!   one row per name of a `peer` entry (`llamaapp/unsloth/...` included) with `state: ""` and
//!   `peerID` (the part before the first `/` of its `/`-holding name). An entry that is not a
//!   peer but carries a peer's `/`-holding name (DeepSeek native under `llamaapp/unsloth/...`)
//!   stands in for that peer: every name of it is such a peer row, with its real state and
//!   `readySince`, and it is absent from `/running` (the inference@1 facade lists a snapshot's ids
//!   and keeps peer rows out of its own resident set). llama-swap's other
//!   envelopes (inflight, activity, logs, uiConfig) are not sent.
//!
//! Errors use llama-swap's envelope `{"src", "error": {message, type, param, code}}` with its
//! status → type / code table (an unknown name: 404 `model not found`; a name that fits two
//! variants: 400).

use crate::upstream;
use crate::{AppState, openai};
use axum::extract::{Path, Query, RawQuery, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get, post};
use axum::{Json, Router};
use konyok_core::{Error, ErrorKind, Result};
use konyok_runtime::ModelState;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::convert::Infallible;
use std::time::{Duration, Instant};

/// How often a draining unload retries.
const DRAIN_POLL: Duration = Duration::from_millis(50);

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/running", get(running))
        .route("/api/metrics/activity", get(activity))
        .route("/api/events", get(events))
}

/// The routes that load and unload models and reach the supervised children.
pub fn admin_routes() -> Router<AppState> {
    Router::new()
        .route("/unload", get(unload_all_get))
        .route("/api/models/unload", post(unload_all_post))
        .route("/api/models/unload/{model}", post(unload_one))
        .route("/upstream/{model}/health", get(upstream_health))
        .route("/upstream/{model}/v1/models", get(upstream_models))
        .route("/upstream/{model}/{*rest}", any(upstream_other))
}

/// llama-swap's error envelope (`swaputil.NewErrorEnvelope`), `src = "konyok"`.
pub fn envelope(status: StatusCode, message: impl Into<String>) -> Response {
    let (kind, code) = match status.as_u16() {
        400 => ("invalid_request_error", "bad_request"),
        401 => ("authentication_error", "unauthorized"),
        403 => ("authentication_error", "forbidden"),
        404 => ("invalid_request_error", "not_found"),
        409 => ("invalid_request_error", "conflict"),
        429 => ("rate_limit_error", "rate_limit_exceeded"),
        502 => ("server_error", "bad_gateway"),
        503 => ("server_error", "service_unavailable"),
        504 => ("server_error", "gateway_timeout"),
        s if (400..500).contains(&s) => ("invalid_request_error", "invalid_request"),
        _ => ("server_error", "internal_error"),
    };
    let body = json!({
        "src": "konyok",
        "error": {"message": message.into(), "type": kind, "param": null, "code": code}
    });
    let mut r = (status, Json(body)).into_response();
    if status == StatusCode::SERVICE_UNAVAILABLE {
        r.headers_mut()
            .insert(header::RETRY_AFTER, HeaderValue::from_static("5"));
    }
    r
}

fn error_response(e: &Error) -> Response {
    let status =
        StatusCode::from_u16(e.kind().http_status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    if status.is_server_error() && status != StatusCode::INTERNAL_SERVER_ERROR {
        tracing::warn!(kind = %e.kind(), "{e}");
    }
    envelope(status, crate::public_message(e))
}

fn not_found() -> Response {
    envelope(StatusCode::NOT_FOUND, "model not found")
}

fn ok_text() -> Response {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
        "OK",
    )
        .into_response()
}

/// This process's command line, as `/proc/self/cmdline` joined with spaces.
fn command_line() -> String {
    std::env::args_os()
        .map(|a| a.to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join(" ")
}

/// The configured model id `name` (an id, alias or variant) belongs to.
fn model_id(state: &AppState, name: &str) -> Result<String> {
    state.registry.resolve(name).map(|(m, _)| m.id.clone())
}

/// The llama-swap response for an unresolvable name: 404 `model not found` when nothing matches,
/// the mapped envelope otherwise (an ambiguous name is a 400).
fn name_error(e: &Error) -> Response {
    if e.kind() == ErrorKind::NotFound {
        not_found()
    } else {
        error_response(e)
    }
}

/// `GET /running`.
pub async fn running(
    State(state): State<AppState>,
    extensions: axum::http::Extensions,
) -> Response {
    let reg = state.registry.clone();
    let snapshot = match tokio::task::spawn_blocking(move || reg.status()).await {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => return error_response(&e),
        Err(e) => return error_response(&Error::Internal(format!("status task: {e}"))),
    };
    let cmd = if crate::access::is_admin(&extensions) {
        command_line()
    } else {
        konyok_core::ident::NAME.to_string()
    };
    let mut list: Vec<(String, Value)> = snapshot
        .models
        .into_iter()
        .filter(|m| !is_peer(&state, &m.id) && !stands_in_for_peer(&state, &m.id))
        .filter_map(|m| {
            let st = match m.state {
                ModelState::Loading => "starting",
                ModelState::Ready => "ready",
                ModelState::Unloading => "stopping",
                ModelState::Unloaded | ModelState::Failed => return None,
            };
            let entry = json!({
                "model": m.id, "state": st, "cmd": cmd, "proxy": "", "ttl": m.ttl_s,
                "name": "", "description": ""
            });
            Some((m.id, entry))
        })
        .collect();
    list.sort_by(|a, b| a.0.cmp(&b.0));
    Json(json!({"running": list.into_iter().map(|(_, e)| e).collect::<Vec<_>>()})).into_response()
}

/// Lease `name` (load on demand) and release it at once.
async fn load(state: &AppState, name: &str) -> Result<()> {
    state.registry.acquire(name).await.map(drop)
}

/// The `/upstream/...` tail split into a configured name and the path after it. Names may hold
/// `/` (llama-swap's peer names: `llamaapp/unsloth/DeepSeek-V4.1-Flash-1017-GGUF:IQ3_XXS`), so
/// the longest prefix that resolves wins. `Err` = the shortest candidate's resolve error.
fn split_name<'a>(
    state: &AppState,
    tail: &'a str,
) -> std::result::Result<(&'a str, &'a str), Error> {
    let cuts: Vec<usize> = tail.match_indices('/').map(|(i, _)| i).collect();
    let mut first_err = None;
    for &i in cuts.iter().rev() {
        let (name, rest) = (&tail[..i], &tail[i + 1..]);
        match model_id(state, name) {
            Ok(_) => return Ok((name, rest)),
            Err(e) => {
                first_err = Some(e);
            }
        }
    }
    Err(first_err.unwrap_or_else(|| Error::NotFound("model not found".into())))
}

/// The llama-swap peer a non-`peer` entry stands in for: the part before the first `/` of its
/// first `/`-holding alias or variant (DeepSeek served natively under Llama.app's peer name
/// `llamaapp/unsloth/...`). Such an entry looks to llama-swap clients like the peer it replaces:
/// every name of it is a peer row in `/api/events` and it is absent from `/running`.
fn peer_stand_in(m: &konyok_runtime::ModelEntry) -> Option<String> {
    if matches!(m.upstream, Some(konyok_runtime::UpstreamSpec::Peer(_))) {
        return None;
    }
    m.aliases
        .iter()
        .chain(m.variants.keys())
        .find_map(|n| n.split_once('/').map(|(p, _)| p.to_string()))
}

/// Whether the configured entry `id` stands in for a llama-swap peer ([`peer_stand_in`]).
fn stands_in_for_peer(state: &AppState, id: &str) -> bool {
    state
        .registry
        .config
        .models
        .iter()
        .any(|m| m.id == id && peer_stand_in(m).is_some())
}

/// Whether `name` is a supervised `peer` entry (its own server loads it; never loaded from here).
fn is_peer(state: &AppState, name: &str) -> bool {
    state
        .registry
        .resolve(name)
        .is_ok_and(|(m, _)| matches!(m.upstream, Some(konyok_runtime::UpstreamSpec::Peer(_))))
}

/// `GET /upstream/{model}/health`: a `peer` entry's own `/health` relayed (loads nothing, as in
/// llama-swap), otherwise load and answer `{"status": "ok"}`.
pub async fn upstream_health(State(state): State<AppState>, Path(model): Path<String>) -> Response {
    health_of(&state, &model).await
}

async fn health_of(state: &AppState, model: &str) -> Response {
    if let Err(e) = model_id(state, model) {
        return name_error(&e);
    }
    if is_peer(state, model)
        && let Some(r) = upstream::passthrough(
            state,
            model,
            &Method::GET,
            "/health".into(),
            None,
            Vec::new(),
        )
        .await
    {
        return r;
    }
    match load(state, model).await {
        Ok(()) => {
            openai::warm_up(state, model).await;
            Json(json!({"status": "ok"})).into_response()
        }
        Err(e) => error_response(&e),
    }
}

/// `GET /upstream/{model}/v1/models`: load, then this server's `/v1/models`.
pub async fn upstream_models(State(state): State<AppState>, Path(model): Path<String>) -> Response {
    models_of(&state, &model).await
}

async fn models_of(state: &AppState, model: &str) -> Response {
    if let Err(e) = model_id(state, model) {
        return name_error(&e);
    }
    if is_peer(state, model)
        && let Some(r) = upstream::passthrough(
            state,
            model,
            &Method::GET,
            "/v1/models".into(),
            None,
            Vec::new(),
        )
        .await
    {
        return r;
    }
    match load(state, model).await {
        Ok(()) => openai::models(State(state.clone())).await.into_response(),
        Err(e) => error_response(&e),
    }
}

/// Any other `/upstream/{model}/{rest}` (or a `/`-holding name, `/upstream/llamaapp/<id>/health`):
/// relayed to a supervised upstream entry (llama-swap's passthrough: `/slots`, `/props`,
/// `/tokenize`, ...); for a native model a 404 that loads nothing.
pub async fn upstream_other(
    State(state): State<AppState>,
    Path((model, rest)): Path<(String, String)>,
    method: Method,
    RawQuery(query): RawQuery,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    let tail = format!("{model}/{rest}");
    let (name, rest) = match split_name(&state, &tail) {
        Ok(v) => v,
        Err(e) => return name_error(&e),
    };
    if method == Method::GET && query.is_none() {
        match rest {
            "health" => return health_of(&state, name).await,
            "v1/models" => return models_of(&state, name).await,
            _ => {}
        }
    }
    let mut path = format!("/{rest}");
    if let Some(q) = query {
        path.push('?');
        path.push_str(&q);
    }
    let ctype = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    if let Some(r) = upstream::passthrough(&state, name, &method, path, ctype, body.to_vec()).await
    {
        return r;
    }
    envelope(
        StatusCode::NOT_FOUND,
        format!(
            "konyok does not serve /upstream/{name}/{rest} for a native model (passthrough is for supervised upstreams)"
        ),
    )
}

/// Unload `id`, retrying while it is busy (leased, loading or unloading) for at most `drain`.
async fn drain_unload(state: &AppState, id: &str, drain: Duration) -> Result<()> {
    let deadline = Instant::now() + drain;
    loop {
        let reg = state.registry.clone();
        let name = id.to_string();
        let res = tokio::task::spawn_blocking(move || reg.unload(&name))
            .await
            .map_err(|e| Error::Internal(format!("unload task: {e}")))?;
        match res {
            Ok(_) => return Ok(()),
            Err(e) if e.kind() == ErrorKind::Busy && Instant::now() < deadline => {
                tokio::time::sleep(DRAIN_POLL).await;
            }
            Err(e) => return Err(e),
        }
    }
}

fn drain_of(state: &AppState) -> Duration {
    Duration::try_from_secs_f64(state.engine.options.unload_drain_s).unwrap_or(Duration::ZERO)
}

fn busy_response(ids: &[String], drain: Duration) -> Response {
    envelope(
        StatusCode::CONFLICT,
        format!(
            "still serving requests after {:.1} s: {}",
            drain.as_secs_f64(),
            ids.join(", ")
        ),
    )
}

/// `POST /api/models/unload/{model}`.
pub async fn unload_one(State(state): State<AppState>, Path(model): Path<String>) -> Response {
    let id = match model_id(&state, &model) {
        Ok(id) => id,
        Err(e) => return name_error(&e),
    };
    let drain = drain_of(&state);
    match drain_unload(&state, &id, drain).await {
        Ok(()) => ok_text(),
        Err(e) if e.kind() == ErrorKind::Busy => busy_response(&[id], drain),
        Err(e) => error_response(&e),
    }
}

/// Unload every model; the ids still busy after the drain.
async fn unload_all(state: &AppState) -> Result<Vec<String>> {
    let drain = drain_of(state);
    let mut busy = Vec::new();
    let ids: Vec<String> = state
        .registry
        .config
        .models
        .iter()
        .filter(|m| !matches!(m.upstream, Some(konyok_runtime::UpstreamSpec::Peer(_))))
        .map(|m| m.id.clone())
        .collect();
    for id in ids {
        match drain_unload(state, &id, drain).await {
            Ok(()) => {}
            Err(e) if e.kind() == ErrorKind::Busy => busy.push(id),
            Err(e) => return Err(e),
        }
    }
    Ok(busy)
}

/// `GET /unload`.
pub async fn unload_all_get(State(state): State<AppState>) -> Response {
    match unload_all(&state).await {
        Ok(busy) if busy.is_empty() => ok_text(),
        Ok(busy) => busy_response(&busy, drain_of(&state)),
        Err(e) => error_response(&e),
    }
}

/// `POST /api/models/unload`.
pub async fn unload_all_post(State(state): State<AppState>) -> Response {
    match unload_all(&state).await {
        Ok(busy) if busy.is_empty() => Json(json!({"msg": "ok"})).into_response(),
        Ok(busy) => busy_response(&busy, drain_of(&state)),
        Err(e) => error_response(&e),
    }
}

/// `GET /api/metrics/activity`.
pub async fn activity(
    State(state): State<AppState>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let num = |k: &str, d: usize| {
        q.get(k)
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(d)
    };
    Json(state.engine.activity.page(num("page", 1), num("limit", 50))).into_response()
}

/// How often `/api/events` re-reads the registry.
const EVENTS_POLL: Duration = Duration::from_millis(500);

/// The `modelStatus` rows (llama-swap v271 `/api/events`): local models sorted by id, then every
/// name of each `peer` entry.
pub fn model_status(state: &AppState, snapshot: &konyok_runtime::RegistryStatus) -> Vec<Value> {
    let mut local = Vec::new();
    let mut peers = Vec::new();
    for m in &state.registry.config.models {
        let st = snapshot.models.iter().find(|s| s.id == m.id);
        if matches!(m.upstream, Some(konyok_runtime::UpstreamSpec::Peer(_))) {
            let names: Vec<&String> = std::iter::once(&m.id)
                .chain(m.aliases.iter())
                .chain(m.variants.keys())
                .collect();
            let peer_id = names
                .iter()
                .find_map(|n| n.split_once('/').map(|(p, _)| p.to_string()))
                .unwrap_or_else(|| m.id.clone());
            for n in names {
                peers.push(json!({
                    "id": n, "name": "", "description": "", "state": "", "unlisted": false,
                    "peerID": peer_id,
                }));
            }
            continue;
        }
        let state_s = match st.map(|s| s.state) {
            Some(ModelState::Loading) => "starting",
            Some(ModelState::Ready) => "ready",
            Some(ModelState::Unloading) => "stopping",
            _ => "stopped",
        };
        let ready_since = state.engine.activity.ready_since(&m.id, state_s == "ready");
        if let Some(peer_id) = peer_stand_in(m) {
            for n in std::iter::once(&m.id)
                .chain(m.aliases.iter())
                .chain(m.variants.keys())
            {
                let mut row = json!({
                    "id": n, "name": "", "description": "", "state": state_s, "unlisted": false,
                    "peerID": peer_id,
                });
                if let Some(rs) = &ready_since {
                    row["readySince"] = json!(rs);
                }
                peers.push(row);
            }
            continue;
        }
        let mut row = json!({
            "id": m.id, "name": "", "description": "", "state": state_s, "unlisted": false,
            "peerID": "",
        });
        let aliases: Vec<&String> = m.aliases.iter().chain(m.variants.keys()).collect();
        if !aliases.is_empty() {
            row["aliases"] = json!(aliases);
        }
        if let Some(rs) = ready_since {
            row["readySince"] = json!(rs);
        }
        local.push((m.id.clone(), row));
    }
    local.sort_by(|a, b| a.0.cmp(&b.0));
    local.into_iter().map(|(_, r)| r).chain(peers).collect()
}

/// One `modelStatus` envelope, as the `data:` of an SSE event.
async fn status_envelope(state: &AppState) -> Option<String> {
    let reg = state.registry.clone();
    let snapshot = tokio::task::spawn_blocking(move || reg.status())
        .await
        .ok()?
        .ok()?;
    let rows = serde_json::to_string(&model_status(state, &snapshot)).ok()?;
    Some(json!({"type": "modelStatus", "data": rows}).to_string())
}

/// `GET /api/events`.
pub async fn events(State(state): State<AppState>) -> Response {
    let (tx, rx) = tokio::sync::mpsc::channel::<std::result::Result<SseEvent, Infallible>>(8);
    tokio::spawn(async move {
        let mut last = String::new();
        loop {
            if let Some(env) = status_envelope(&state).await
                && env != last
            {
                let ev = SseEvent::default().event("message").data(env.clone());
                if tx.send(Ok(ev)).await.is_err() {
                    return;
                }
                last = env;
            }
            tokio::select! {
                () = tx.closed() => return,
                () = tokio::time::sleep(EVENTS_POLL) => {}
            }
        }
    });
    let mut r = Sse::new(tokio_stream::wrappers::ReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response();
    r.headers_mut()
        .insert("x-accel-buffering", HeaderValue::from_static("no"));
    r
}
