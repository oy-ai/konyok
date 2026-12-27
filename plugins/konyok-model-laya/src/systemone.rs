// SPDX-License-Identifier: Apache-2.0

//! The `/v1/systemone` wire (de-facto contract `hh.upstream.jev@1`, served today by
//! `laya/serve.py`), as an [`ApiPlugin`]:
//!
//! * `POST /v1/systemone` — in the reference's order: the bearer check (401 `{"detail": "invalid or
//!   missing bearer token"}`), the JSON body (malformed: 500 `Internal Server Error`, as FastAPI's
//!   unhandled `JSONDecodeError`), the shape check (400 `{"detail": "request body must be an object
//!   with a 'questions' field"}`), then the model call; any error the call raises is 422
//!   `{"detail": str(e)}` (busy / out of memory: 503).
//! * `GET /v1/systemone/health` — laya-serve's `/health` fields (`status`, `loaded`, `device`) plus
//!   `model` and `weights_sha256` (sha256 over both checkpoints' weight files). The engine-wide `/health` belongs to
//!   konyok-server; it reports the combined sha256 from the model's `ModelInfo`.
//!
//! Which registry entry serves it: the one whose `options.extra.service` is `"systemone"`, else the
//! first whose path is a Laya snapshot (has `rl_agent_config.json`). The bearer: that entry's
//! `options.extra.api_key_file` (a file holding the token, read at request time and compared in
//! constant time), else none (open, as laya-serve without `LAYA_API_KEY`; a listener's
//! `bearer_file` answers the same 401 body before the route runs). The call goes through
//! `AppState::call_service` (lease for the whole call, blocking pool, `guard::catch`); a request's
//! optional `"adapter": "<name>"` selects one of the server's `[server.adapters]` (per-request LoRA).

use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use konyok_core::{Error, ErrorKind, Plugin, register};
use konyok_runtime::ModelEntry;
use konyok_server::AppState;
use konyok_server::api::{ApiPlugin, ApiRegistry};
use serde_json::{Value, json};
use subtle::ConstantTimeEq;

/// Mounts `POST /v1/systemone` and `GET /v1/systemone/health`.
#[derive(Debug)]
pub struct SystemOneApi;

impl Plugin for SystemOneApi {
    fn id(&self) -> &'static str {
        "systemone"
    }
    fn description(&self) -> &'static str {
        "Laya S1 decisions: POST /v1/systemone (hh.upstream.jev@1), GET /v1/systemone/health"
    }
}

impl ApiPlugin for SystemOneApi {
    fn routes(&self, state: AppState) -> Router {
        Router::new()
            .route("/v1/systemone", post(systemone))
            .route("/v1/systemone/health", get(health))
            .with_state(state)
    }
}

register!(ApiRegistry, SystemOneApi);

/// The 401 / 400 details of laya-serve.
pub const DETAIL_401: &str = "invalid or missing bearer token";
pub const DETAIL_400: &str = "request body must be an object with a 'questions' field";

/// One reply of the wire: a JSON body, or FastAPI's plain-text 500.
#[derive(Debug, Clone, PartialEq)]
pub enum Reply {
    Json(StatusCode, Value),
    Text(StatusCode, &'static str),
}

impl Reply {
    fn detail(status: StatusCode, d: &str) -> Reply {
        Reply::Json(status, json!({ "detail": d }))
    }

    /// FastAPI's answer to an unhandled exception (a body that is not JSON).
    pub fn internal_server_error() -> Reply {
        Reply::Text(StatusCode::INTERNAL_SERVER_ERROR, "Internal Server Error")
    }

    pub fn status(&self) -> StatusCode {
        match self {
            Reply::Json(s, _) | Reply::Text(s, _) => *s,
        }
    }

    /// The body as the recorder stores it: parsed JSON, or the text as a JSON string.
    pub fn body(&self) -> Value {
        match self {
            Reply::Json(_, v) => v.clone(),
            Reply::Text(_, t) => Value::String((*t).to_string()),
        }
    }
}

impl IntoResponse for Reply {
    /// A 503 (memory budget / busy: never sent by laya-serve) tells the client when to retry, as
    /// every other engine route does.
    fn into_response(self) -> Response {
        match self {
            Reply::Json(s, v) if s == StatusCode::SERVICE_UNAVAILABLE => {
                (s, [(header::RETRY_AFTER, "5")], axum::Json(v)).into_response()
            }
            Reply::Json(s, v) => (s, axum::Json(v)).into_response(),
            Reply::Text(s, t) => {
                (s, [(header::CONTENT_TYPE, "text/plain; charset=utf-8")], t).into_response()
            }
        }
    }
}

/// The registry entry that serves `/v1/systemone`.
pub fn systemone_entry(state: &AppState) -> Option<&ModelEntry> {
    let models = &state.registry.config.models;
    models
        .iter()
        .find(|m| m.options.extra.get("service").and_then(Value::as_str) == Some("systemone"))
        .or_else(|| {
            models.iter().find(|m| {
                let dir = if m.path.is_dir() {
                    m.path.clone()
                } else {
                    m.path.parent().map(|p| p.to_path_buf()).unwrap_or_default()
                };
                dir.join("rl_agent_config.json").is_file()
            })
        })
}

/// The bearer of an entry (`options.extra.api_key_file`, trimmed), `None` when none is configured.
pub fn api_key(entry: &ModelEntry) -> Result<Option<String>, Error> {
    let Some(path) = entry
        .options
        .extra
        .get("api_key_file")
        .and_then(Value::as_str)
    else {
        return Ok(None);
    };
    let key = std::fs::read_to_string(path).map_err(|e| Error::io("api key file", e))?;
    Ok(Some(key.trim().to_string()))
}

/// laya-serve before the model runs: `_check_auth` (`Authorization` must equal `"Bearer " + key`
/// when a key is set; constant-time), `await request.json()` (not JSON: 500), the 400 shape check.
/// `Ok(request)` when the model should be called.
pub fn pre_check(
    api_key: Option<&str>,
    authorization: Option<&[u8]>,
    body: &[u8],
) -> Result<Value, Reply> {
    if let Some(key) = api_key {
        let want = format!("Bearer {key}");
        let got = authorization.unwrap_or_default();
        if !bool::from(got.ct_eq(want.as_bytes())) {
            return Err(Reply::detail(StatusCode::UNAUTHORIZED, DETAIL_401));
        }
    }
    let Ok(request) = serde_json::from_slice::<Value>(body) else {
        return Err(Reply::internal_server_error());
    };
    if !request
        .as_object()
        .is_some_and(|o| o.contains_key("questions"))
    {
        return Err(Reply::detail(StatusCode::BAD_REQUEST, DETAIL_400));
    }
    Ok(request)
}

/// The reply to a model call: 200 with the result, else laya-serve's 422 `{"detail": str(e)}` for
/// every exception (an engine that cannot take the call right now: 503 in the same shape).
pub fn reply_of(result: Result<Value, Error>) -> Reply {
    match result {
        Ok(v) => Reply::Json(StatusCode::OK, v),
        Err(e) => match e.kind() {
            ErrorKind::Busy | ErrorKind::OutOfMemory => {
                Reply::detail(StatusCode::SERVICE_UNAVAILABLE, &e.to_string())
            }
            _ => {
                let d = match e {
                    Error::InvalidInput(d) => d,
                    other => other.to_string(),
                };
                Reply::detail(StatusCode::UNPROCESSABLE_ENTITY, &d)
            }
        },
    }
}

/// `POST /v1/systemone`. laya-serve has no `adapter` field (and ignores unknown fields): here a string
/// names one of the server's `[server.adapters]` and anything else is ignored, so replies without it
/// are the reference's.
async fn systemone(State(state): State<AppState>, headers: HeaderMap, body: Bytes) -> Reply {
    let Some(entry) = systemone_entry(&state).cloned() else {
        return Reply::detail(StatusCode::NOT_FOUND, "no systemone model is configured");
    };
    let key = match api_key(&entry) {
        Ok(k) => k,
        Err(e) => {
            tracing::error!(error = %e, "systemone: reading the api key");
            return Reply::internal_server_error();
        }
    };
    let auth = headers.get(header::AUTHORIZATION).map(|v| v.as_bytes());
    let request = match pre_check(key.as_deref(), auth, &body) {
        Ok(r) => r,
        Err(reply) => return reply,
    };
    let adapter = request
        .get("adapter")
        .and_then(Value::as_str)
        .map(str::to_string);
    reply_of(state.call_service(&entry.id, request, adapter).await)
}

/// The health route. A ready model holds every checkpoint of its snapshot (both are loaded together).
async fn health(State(state): State<AppState>) -> Reply {
    let Some(entry) = systemone_entry(&state).cloned() else {
        return Reply::detail(StatusCode::NOT_FOUND, "no systemone model is configured");
    };
    let st = match state.registry.status() {
        Ok(s) => s,
        Err(e) => return reply_of(Err(e)),
    };
    let Some(ms) = st.models.iter().find(|m| m.id == entry.id) else {
        return Reply::detail(StatusCode::NOT_FOUND, "systemone model not in the registry");
    };
    let mut loaded: Vec<&str> = Vec::new();
    if matches!(ms.state, konyok_runtime::ModelState::Ready) {
        loaded.push("english");
        let dir = if entry.path.is_dir() {
            entry.path.clone()
        } else {
            entry
                .path
                .parent()
                .map(|p| p.to_path_buf())
                .unwrap_or_default()
        };
        if dir
            .join(crate::MULTILINGUAL_DIR)
            .join("rl_agent_config.json")
            .is_file()
        {
            loaded.push("multilingual");
        }
    }
    Reply::Json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "loaded": loaded,
            "device": entry.device,
            "model": entry.id,
            "weights_sha256": ms.info.as_ref().and_then(|i| i.weights_sha256.clone()),
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_budget_refusal_is_a_503_with_retry_after() {
        let r = reply_of(Err(Error::OutOfMemory("budget".into()))).into_response();
        assert_eq!(r.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(r.headers().get(header::RETRY_AFTER).unwrap(), "5");
        let ok = reply_of(Ok(serde_json::json!({}))).into_response();
        assert!(ok.headers().get(header::RETRY_AFTER).is_none());
    }
}
