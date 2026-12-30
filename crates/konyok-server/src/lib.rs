// SPDX-License-Identifier: Apache-2.0
#![allow(missing_docs)]
#![allow(rustdoc::broken_intra_doc_links)]
#![allow(rustdoc::private_intra_doc_links)]

//! `konyok-server` — layer L7: the HTTP surface.
//!
//! * [`openai`]: `/v1/chat/completions` (SSE streaming, the GGUF chat template, `tools` /
//!   `tool_choice`, `response_format`, `chat_template_kwargs`, logprobs, per-request `adapter`,
//!   `usage` + `timings`), `/v1/completions`, `/v1/models` (ids, aliases, variants).
//! * [`generate`]: request preparation (sampling params, template, constraint) and the output
//!   pipeline (stop strings, reasoning / content / tool-call split).
//! * [`engine`]: per-model worker threads owning the continuous-batching scheduler; compute never
//!   runs on the tokio runtime; panic containment; service calls for API plugins.
//! * [`status`]: `/health` (weights sha256 per loaded model), `/status` (pools, per-model memory,
//!   slots, prompt-cache stats), admin load / unload.
//! * [`upstream`]: requests for supervised upstream models (llama.cpp / audio.cpp children, a
//!   router peer) are forwarded under a lease (`/v1/chat/completions`, `/v1/completions`,
//!   `/v1/embeddings`, `/v1/audio/speech`).
//! * [`llamaswap`]: llama-swap's residency routes (`/running`, `/upstream/<m>/health`,
//!   `/api/models/unload/<m>`, `/unload`; `hh.upstream.llamaswap@1`), so the harness's llama-swap
//!   clients drive konyok unchanged.
//! * [`activity`]: llama-swap's `/api/metrics/activity` ring (metadata of every inference
//!   request; `has_capture` is true only for requests captured under [`capture`] consent);
//!   [`llamaswap`] also serves `/api/events` (`modelStatus`). The inference@1 facade reads both
//!   before it trusts this upstream.
//! * [`capture`]: opt-in request capture for sleep-time tuning (`[capture]` config: consent per
//!   API key or zone, redaction before the write, JSONL shards, retention purge).
//! * [`api`]: [`ApiPlugin`](api::ApiPlugin)s mount extra routes (Laya's `/v1/systemone`).
//! * [`toolcall`]: [`ToolCallParser`](toolcall::ToolCallParser) plugins (`qwen3_coder_xml`,
//!   `json_calls`).
//! * [`tls`]: listeners — plain, TLS, mTLS — and the bearer check.
//! * [`access`]: who may use a listener and its admin routes.
//! * [`limits`]: connections, request bodies and requests at a time.
//! * [`config`]: the `serve --config` file.
//!
//! Error mapping: `konyok_core::ErrorKind::http_status`, body `{"error": {"type": kind, "message":
//! ...}}` (OpenAI shape), `Retry-After` on 503 — except where an API plugin's contract defines its
//! own error body.

pub mod access;
pub mod activity;
pub mod api;
pub mod capture;
pub mod config;
pub mod ctx_auto;
pub mod embed;
pub mod engine;
pub mod generate;
pub mod limits;
pub mod llamaswap;
pub mod media;
pub mod messages;
mod observed;
pub mod openai;
pub mod repeats;
pub mod status;
pub mod tls;
pub mod toolcall;
pub mod upstream;

use axum::Router;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderMap, Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use config::ServerOptions;
use engine::Engine;
use konyok_core::{ErrorKind, Result};
use konyok_runtime::ModelRegistry;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// `system_fingerprint` of every response.
pub const FINGERPRINT: &str = concat!("konyok-", env!("CARGO_PKG_VERSION"));

/// Shared server state.
#[derive(Debug, Clone)]
pub struct AppState {
    /// The models the server may load.
    pub registry: Arc<ModelRegistry>,
    /// The per-model workers and the scheduler they own.
    pub engine: Arc<Engine>,
    /// Opt-in request capture (`[capture]` config); inert while `enabled = false`.
    pub capture: Arc<capture::Capture>,
    /// The external GPU lease held through `POST /admin/gpu/lease` ([`status`]), if any.
    pub gpu_lease: Arc<tokio::sync::Mutex<Option<status::ActiveGpuLease>>>,
    /// The counters of `[server.limits]`.
    pub gates: Arc<limits::Gates>,
}

impl AppState {
    /// State over `registry` with default server options.
    pub fn new(registry: Arc<ModelRegistry>) -> Result<AppState> {
        Self::with_options(registry, ServerOptions::default())
    }

    /// State over `registry` with the server options of the `serve --config` file.
    pub fn with_options(registry: Arc<ModelRegistry>, options: ServerOptions) -> Result<AppState> {
        let capture = capture::Capture::open(&options.capture)?;
        let gates = Arc::new(limits::Gates::new(&options.limits));
        let engine = Engine::new(registry.clone(), options)?;
        Ok(AppState {
            registry,
            engine,
            capture: Arc::new(capture),
            gpu_lease: Arc::default(),
            gates,
        })
    }

    /// Run `request` through the service model `model` (Laya's `/v1/systemone`): leases the
    /// model (load on demand), calls `ServiceModel::call` on the blocking pool inside
    /// `guard::catch` (a panic is an `Internal` error, the server stays up). `adapter` names a
    /// configured adapter.
    pub async fn call_service(
        &self,
        model: &str,
        request: serde_json::Value,
        adapter: Option<String>,
    ) -> Result<serde_json::Value> {
        self.engine.call_service(model, request, adapter).await
    }
}

/// What a client may read about `error`. The text of an error inside the server (HTTP 500) can
/// name files, tensors and kernels, so it goes to the log, and the client gets its number there. The
/// stop of an answer that repeats itself keeps its text.
pub fn public_message(error: &konyok_core::Error) -> String {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let kind = error.kind();
    let stopped =
        matches!(error, konyok_core::Error::Internal(text) if text.starts_with(repeats::STOPPED));
    if stopped || kind.http_status() != 500 {
        return error.to_string();
    }
    let number = NEXT.fetch_add(1, Ordering::Relaxed);
    let text = error.to_string();
    tracing::warn!(number, %kind, "{text}");
    let what = if text.contains("panic") {
        "a panic inside the server".to_string()
    } else {
        inside(kind)
    };
    format!("{what}; the server log has the details (error {number})")
}

/// What a client may read of an error of `kind` with the text `text` that it did not cause itself.
pub(crate) fn past_error(kind: Option<ErrorKind>, text: String) -> String {
    match kind {
        Some(kind) if kind.http_status() != 500 => text,
        kind => inside(kind.unwrap_or(ErrorKind::Internal)),
    }
}

fn inside(kind: ErrorKind) -> String {
    format!("{kind} error inside the server")
}

/// The OpenAI-shaped error body ([`public_message`]).
pub fn error_body(e: &konyok_core::Error) -> serde_json::Value {
    let kind = e.kind();
    serde_json::json!({
        "error": {
            "type": kind.to_string(),
            "message": public_message(e),
            "code": kind.http_status(),
        }
    })
}

/// `konyok_core::Error` as an HTTP response.
#[derive(Debug)]
pub struct ApiError(pub konyok_core::Error);

impl From<konyok_core::Error> for ApiError {
    fn from(e: konyok_core::Error) -> Self {
        ApiError(e)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let kind = self.0.kind();
        let status =
            StatusCode::from_u16(kind.http_status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        if status.is_server_error() && status != StatusCode::INTERNAL_SERVER_ERROR {
            tracing::warn!(kind = %kind, "{}", self.0);
        }
        let mut r = (status, axum::Json(error_body(&self.0))).into_response();
        if matches!(kind, ErrorKind::OutOfMemory | ErrorKind::Busy)
            && let Ok(v) = "5".parse()
        {
            r.headers_mut().insert(axum::http::header::RETRY_AFTER, v);
        }
        r
    }
}

/// The full router: built-in routes plus every registered API plugin's routes.
pub fn router(state: AppState) -> Router {
    let limit = usize::try_from(state.engine.options.max_body_mib.saturating_mul(1 << 20))
        .unwrap_or(usize::MAX);
    let mut r = Router::new()
        .merge(status::routes())
        .merge(
            openai::routes()
                .route_layer(axum::middleware::from_fn_with_state(
                    state.clone(),
                    limits::admission,
                ))
                .route_layer(axum::middleware::from_fn_with_state(
                    state.clone(),
                    activity::record,
                ))
                .route_layer(axum::middleware::from_fn(pressure_gate)),
        )
        .merge(llamaswap::routes())
        .merge(
            status::admin_routes()
                .merge(llamaswap::admin_routes())
                .route_layer(axum::middleware::from_fn(access::admin_only)),
        )
        .with_state(state.clone());
    for p in api::ApiRegistry::all() {
        r = r.merge(p.routes(state.clone()));
    }
    r.layer(axum::middleware::from_fn(priority_class))
        .layer(DefaultBodyLimit::max(limit))
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            limits::body_guard,
        ))
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            origin_guard,
        ))
        .layer(axum::middleware::from_fn(server_header))
}

/// Sets `Server: konyok/<version>` ([`konyok_core::ident::server_header`]) on every response that
/// does not carry one already (a proxied upstream's own header stays).
pub async fn server_header(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let mut r = next.run(req).await;
    if !r.headers().contains_key(axum::http::header::SERVER)
        && let Ok(v) = axum::http::HeaderValue::from_str(&konyok_core::ident::server_header())
    {
        r.headers_mut().insert(axum::http::header::SERVER, v);
    }
    r
}

/// Inference requests get 503 + `Retry-After` while the OS reports critical memory pressure
/// (docs/memory-guard.md); reads (`GET /v1/models`) still pass.
async fn pressure_gate(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    if req.method() == axum::http::Method::POST
        && let Err(e) = engine::Engine::pressure_gate()
    {
        return ApiError(e).into_response();
    }
    next.run(req).await
}

/// The request header that names a request's priority class for the model scheduler
/// (`interactive` | `agent` | `background`; absent or unknown = interactive).
pub const PRIORITY_HEADER: &str = "x-konyok-priority";

/// The earlier name of [`PRIORITY_HEADER`]; it counts when the new one names no class.
const OLD_PRIORITY_HEADER: &str = "x-hh-priority";

/// The class a request asks for; interactive when neither header names one.
fn request_class(headers: &axum::http::HeaderMap) -> konyok_runtime::sched::Class {
    let named = |name: &str| {
        let value = headers.get(name)?.to_str().ok()?;
        konyok_runtime::sched::Class::parse(value)
    };
    named(PRIORITY_HEADER)
        .or_else(|| named(OLD_PRIORITY_HEADER))
        .unwrap_or(konyok_runtime::sched::Class::Interactive)
}

/// Runs the handler with the request's class in [`konyok_runtime::sched::REQUEST_CLASS`], so every
/// lease it takes queues in that class.
async fn priority_class(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let class = request_class(req.headers());
    konyok_runtime::sched::REQUEST_CLASS
        .scope(class, next.run(req))
        .await
}

/// The address the listener that accepted a request is bound to: [`tls::serve`] puts it in the
/// extensions of every request it serves. A request without it (in-process dispatch) has no
/// listener, and [`origin_guard`] skips its Host check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ListenerAddress(pub std::net::SocketAddr);

/// The address of the client a request came from: [`tls::serve`] puts it in the extensions of
/// every request it serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerAddress(pub std::net::SocketAddr);

/// The local-origin guard: a web page the user happens to open must not drive this server.
///
/// * On a loopback listener ([`ListenerAddress`]) the `Host` (or the HTTP/2 authority) must be
///   an IP literal, `localhost`, `*.localhost`, or match `[server] allowed_hosts` (`name`,
///   `.suffix`, `*` = any); otherwise 403. This stops DNS rebinding, where a page's own name
///   resolves to 127.0.0.1.
/// * A write (any method but `GET` / `HEAD` / `OPTIONS`, and `GET /unload`) whose `Origin` is not
///   local, not the request's own host and not in `[server] allowed_origins` (`*` = any) gets 403.
///   Without `Origin`, a browser's `Sec-Fetch-Site: cross-site` (an `<img>` or a link) counts as
///   foreign unless `allowed_origins` holds `*`. Requests with neither header (curl, SDKs) pass. A
///   request with an `Authorization` header skips this check: a page cannot add the header to a
///   cross-origin request without a CORS preflight, which this server never grants, and where a
///   bearer is configured the request only reaches the guard after [`tls::with_bearer`] accepted it.
/// * A `POST` whose `Content-Type` is `text/plain` or `multipart/form-data` (the types a
///   cross-site form sends without a preflight) gets 415, except under `/upstream/`, which relays
///   bodies as they are.
async fn origin_guard(State(state): State<AppState>, request: Request, next: Next) -> Response {
    let options = &state.engine.options;
    let headers = request.headers();
    let host = headers
        .get(header::HOST)
        .and_then(|value| value.to_str().ok())
        .or_else(|| {
            request
                .uri()
                .authority()
                .map(|authority| authority.as_str())
        });
    let local_listener = request
        .extensions()
        .get::<ListenerAddress>()
        .is_some_and(|listener| listener.0.ip().is_loopback());
    if local_listener
        && let Some(host) = host
        && !host_allowed(&host_only(host), &options.allowed_hosts)
    {
        return refuse(
            StatusCode::FORBIDDEN,
            "forbidden",
            "the Host header names a host this server does not answer for; add it to [server] \
             allowed_hosts",
        );
    }
    let path = request.uri().path();
    let method = request.method();
    let writes =
        !matches!(*method, Method::GET | Method::HEAD | Method::OPTIONS) || path == "/unload";
    if writes
        && !headers.contains_key(header::AUTHORIZATION)
        && cross_origin(headers, host, &options.allowed_origins)
    {
        return refuse(
            StatusCode::FORBIDDEN,
            "forbidden",
            "cross-origin request refused; add the page's origin to [server] allowed_origins",
        );
    }
    if *method == Method::POST && !path.starts_with("/upstream/") && form_content(headers) {
        return refuse(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "unsupported_media_type",
            "request bodies must be JSON (Content-Type: application/json)",
        );
    }
    next.run(request).await
}

/// A refusal in the OpenAI error shape.
fn refuse(status: StatusCode, kind: &str, message: &str) -> Response {
    (
        status,
        axum::Json(serde_json::json!({
            "error": {"type": kind, "message": message, "code": status.as_u16()}
        })),
    )
        .into_response()
}

/// The host part of a `Host` header or an origin's authority: lowercased, without port, brackets
/// and trailing dot.
fn host_only(authority: &str) -> String {
    let authority = authority.trim().to_ascii_lowercase();
    if let Some(rest) = authority.strip_prefix('[') {
        return rest.split(']').next().unwrap_or_default().to_string();
    }
    let host = match authority.rsplit_once(':') {
        Some((head, port))
            if port.bytes().all(|digit| digit.is_ascii_digit()) && !head.contains(':') =>
        {
            head
        }
        _ => authority.as_str(),
    };
    host.trim_end_matches('.').to_string()
}

/// Whether `host` (from [`host_only`]) names this machine: `localhost`, `*.localhost`, a
/// loopback IP.
fn is_local_host(host: &str) -> bool {
    host == "localhost"
        || host.ends_with(".localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// Whether a request on a loopback listener may name `host` (from [`host_only`]): an IP literal
/// (no page can rebind one), a local name, or an entry of `allowed` (`name`, `.suffix`, `*`).
fn host_allowed(host: &str, allowed: &[String]) -> bool {
    host.parse::<std::net::IpAddr>().is_ok()
        || is_local_host(host)
        || allowed.iter().any(|entry| {
            let entry = entry.trim().to_ascii_lowercase();
            entry == "*"
                || entry == host
                || (entry.starts_with('.') && host.ends_with(entry.as_str()))
        })
}

/// Whether the `Origin` value `origin` may write to this server, for a request whose `Host` is
/// `host_header`: listed in `allowed` (`*` = any), local, or the request's own host.
fn origin_allowed(origin: &str, host_header: Option<&str>, allowed: &[String]) -> bool {
    let origin = origin.trim().trim_end_matches('/').to_ascii_lowercase();
    if allowed.iter().any(|entry| {
        let entry = entry.trim().trim_end_matches('/');
        entry == "*" || entry.eq_ignore_ascii_case(&origin)
    }) {
        return true;
    }
    let Some((_, authority)) = origin.split_once("://") else {
        return false;
    };
    is_local_host(&host_only(authority))
        || host_header.is_some_and(|head| head.trim().eq_ignore_ascii_case(authority))
}

/// Whether a request comes from a page of another site: a foreign `Origin`, or, without one, a
/// browser's `Sec-Fetch-Site: cross-site`.
fn cross_origin(headers: &HeaderMap, host: Option<&str>, allowed: &[String]) -> bool {
    match headers.get(header::ORIGIN) {
        Some(origin) => origin
            .to_str()
            .map_or(true, |origin| !origin_allowed(origin, host, allowed)),
        None => {
            headers
                .get("sec-fetch-site")
                .is_some_and(|site| site.as_bytes().eq_ignore_ascii_case(b"cross-site"))
                && !allowed.iter().any(|entry| entry.trim() == "*")
        }
    }
}

/// Whether the `Content-Type` is one a cross-site form sends without a preflight.
fn form_content(headers: &HeaderMap) -> bool {
    let Some(content_type) = headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
    else {
        return false;
    };
    let essence = content_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    matches!(essence.as_str(), "text/plain" | "multipart/form-data")
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use konyok_runtime::{MemoryManager, RegistryConfig};
    use std::net::SocketAddr;
    use tower::ServiceExt;

    const LOCAL_LISTENER: &str = "127.0.0.1:8080";

    async fn ok() -> &'static str {
        "ok"
    }

    fn state(options: ServerOptions) -> AppState {
        let registry = ModelRegistry::new(RegistryConfig::default(), MemoryManager::new()).unwrap();
        AppState::with_options(Arc::new(registry), options).unwrap()
    }

    fn guarded(options: ServerOptions) -> Router {
        Router::new()
            .fallback(ok)
            .layer(axum::middleware::from_fn_with_state(
                state(options),
                origin_guard,
            ))
    }

    async fn status_in(
        router: Router,
        listener: Option<&str>,
        method: &str,
        uri: &str,
        headers: &[(&str, &str)],
    ) -> StatusCode {
        let mut builder = Request::builder().method(method).uri(uri);
        for (name, value) in headers {
            builder = builder.header(*name, *value);
        }
        let mut request = builder.body(Body::empty()).unwrap();
        if let Some(listener) = listener {
            let address: SocketAddr = listener.parse().unwrap();
            request.extensions_mut().insert(ListenerAddress(address));
        }
        router.oneshot(request).await.unwrap().status()
    }

    async fn status_of(
        options: ServerOptions,
        method: &str,
        uri: &str,
        headers: &[(&str, &str)],
    ) -> StatusCode {
        status_in(guarded(options), Some(LOCAL_LISTENER), method, uri, headers).await
    }

    fn allowing(hosts: &[&str], origins: &[&str]) -> ServerOptions {
        ServerOptions {
            allowed_hosts: hosts.iter().map(|host| host.to_string()).collect(),
            allowed_origins: origins.iter().map(|origin| origin.to_string()).collect(),
            ..ServerOptions::default()
        }
    }

    #[tokio::test]
    async fn origin_guard_hosts() {
        let local = [
            "localhost:8080",
            "127.0.0.1",
            "[::1]:8080",
            "app.localhost",
            "192.0.2.4",
            "LOCALHOST.",
        ];
        for host in local {
            let status = status_of(
                ServerOptions::default(),
                "GET",
                "/running",
                &[("host", host)],
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{host}");
        }
        for host in [
            "evil.example",
            "evil.example:8080",
            "localhost.evil.example",
        ] {
            let status = status_of(
                ServerOptions::default(),
                "GET",
                "/running",
                &[("host", host)],
            )
            .await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{host}");
            let status = status_of(
                ServerOptions::default(),
                "POST",
                "/v1/chat/completions",
                &[("host", host)],
            )
            .await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{host}");
        }
        let status = status_of(
            ServerOptions::default(),
            "GET",
            "http://evil.example/running",
            &[],
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        let options = allowing(&["gpu.lan", ".example.net"], &[]);
        for host in ["gpu.lan:8080", "gpu.example.net"] {
            let status = status_of(options.clone(), "GET", "/running", &[("host", host)]).await;
            assert_eq!(status, StatusCode::OK, "{host}");
        }
        let status = status_of(options, "GET", "/running", &[("host", "evil.example")]).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        let status = status_of(
            allowing(&["*"], &[]),
            "GET",
            "/running",
            &[("host", "evil.example")],
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        for listener in [Some("0.0.0.0:8080"), Some("192.0.2.4:8080"), None] {
            let router = guarded(ServerOptions::default());
            let status = status_in(
                router,
                listener,
                "GET",
                "/running",
                &[("host", "evil.example")],
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{listener:?}");
        }
    }

    #[tokio::test]
    async fn origin_guard_origins() {
        let write = "/v1/chat/completions";
        for origin in [
            "http://localhost:3000",
            "http://127.0.0.1:8001",
            "http://[::1]:5173",
            "tauri://localhost",
        ] {
            let status = status_of(
                ServerOptions::default(),
                "POST",
                write,
                &[("origin", origin)],
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{origin}");
        }
        let same = [
            ("host", "box.localhost:8080"),
            ("origin", "http://box.localhost:8080"),
        ];
        assert_eq!(
            status_of(ServerOptions::default(), "POST", write, &same).await,
            StatusCode::OK
        );
        let foreign = [("origin", "http://evil.example")];
        for (method, uri) in [
            ("POST", write),
            ("GET", "/unload"),
            ("DELETE", "/upstream/m/slots"),
        ] {
            let status = status_of(ServerOptions::default(), method, uri, &foreign).await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{method} {uri}");
        }
        assert_eq!(
            status_of(ServerOptions::default(), "GET", "/running", &foreign).await,
            StatusCode::OK
        );
        let null = [("origin", "null")];
        assert_eq!(
            status_of(ServerOptions::default(), "POST", write, &null).await,
            StatusCode::FORBIDDEN
        );
        let listed = allowing(&[], &["http://webui.lan:3000/"]);
        let page = [("origin", "http://WEBUI.lan:3000")];
        assert_eq!(
            status_of(listed, "POST", write, &page).await,
            StatusCode::OK
        );
        assert_eq!(
            status_of(ServerOptions::default(), "POST", write, &page).await,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            status_of(allowing(&[], &["*"]), "POST", write, &foreign).await,
            StatusCode::OK
        );
        assert_eq!(
            status_of(ServerOptions::default(), "POST", write, &[]).await,
            StatusCode::OK
        );
        assert_eq!(
            status_of(ServerOptions::default(), "GET", "/unload", &[]).await,
            StatusCode::OK
        );
    }

    #[tokio::test]
    async fn origin_guard_fetch_site() {
        let cross = [("sec-fetch-site", "cross-site")];
        assert_eq!(
            status_of(ServerOptions::default(), "GET", "/unload", &cross).await,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            status_of(ServerOptions::default(), "GET", "/running", &cross).await,
            StatusCode::OK
        );
        let same = [("sec-fetch-site", "same-origin")];
        assert_eq!(
            status_of(ServerOptions::default(), "GET", "/unload", &same).await,
            StatusCode::OK
        );
        assert_eq!(
            status_of(allowing(&[], &["*"]), "GET", "/unload", &cross).await,
            StatusCode::OK
        );
    }

    #[tokio::test]
    async fn origin_guard_bearer() {
        let write = "/v1/chat/completions";
        let keyed = || {
            crate::tls::with_bearer(
                guarded(ServerOptions::default()),
                crate::tls::Bearer::from_token("tok"),
                Vec::new(),
            )
        };
        let foreign = ("origin", "http://evil.example");
        let token = ("authorization", "Bearer tok");
        let status = status_in(
            keyed(),
            Some(LOCAL_LISTENER),
            "POST",
            write,
            &[foreign, token],
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let status = status_in(keyed(), Some(LOCAL_LISTENER), "POST", write, &[foreign]).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let status = status_of(ServerOptions::default(), "POST", write, &[foreign, token]).await;
        assert_eq!(status, StatusCode::OK);
        let rebound = [("host", "evil.example"), token];
        assert_eq!(
            status_of(ServerOptions::default(), "POST", write, &rebound).await,
            StatusCode::FORBIDDEN
        );
    }

    #[tokio::test]
    async fn origin_guard_media() {
        let write = "/v1/chat/completions";
        for content_type in [
            "text/plain",
            "Text/Plain; charset=utf-8",
            "multipart/form-data; boundary=x",
        ] {
            let status = status_of(
                ServerOptions::default(),
                "POST",
                write,
                &[("content-type", content_type)],
            )
            .await;
            assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE, "{content_type}");
        }
        let json = [("content-type", "application/json")];
        assert_eq!(
            status_of(ServerOptions::default(), "POST", write, &json).await,
            StatusCode::OK
        );
        let plain = [("content-type", "text/plain")];
        assert_eq!(
            status_of(
                ServerOptions::default(),
                "POST",
                "/upstream/m/props",
                &plain
            )
            .await,
            StatusCode::OK
        );
        assert_eq!(
            status_of(ServerOptions::default(), "GET", "/running", &plain).await,
            StatusCode::OK
        );
    }

    #[tokio::test]
    async fn origin_guard_listener() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let bound = crate::tls::bind(&crate::tls::ListenerConfig {
            bind: "127.0.0.1:0".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let address = bound.addr;
        let (stop, shutdown) = tokio::sync::watch::channel(false);
        let server = tokio::spawn(crate::tls::serve(
            bound,
            router(state(ServerOptions::default())),
            shutdown,
            std::time::Duration::from_secs(1),
        ));
        for (host, line) in [
            ("evil.example", "HTTP/1.1 403"),
            ("127.0.0.1", "HTTP/1.1 200"),
        ] {
            let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
            let request =
                format!("GET /running HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n");
            stream.write_all(request.as_bytes()).await.unwrap();
            let mut response = String::new();
            stream.read_to_string(&mut response).await.unwrap();
            assert!(response.starts_with(line), "{host}: {response}");
        }
        stop.send(true).unwrap();
        server.await.unwrap().unwrap();
    }
}

#[cfg(test)]
mod priority_header_tests {
    use super::{PRIORITY_HEADER, request_class};
    use axum::http::{HeaderMap, HeaderName, HeaderValue};
    use konyok_runtime::sched::Class;

    fn asked(pairs: &[(&'static str, &'static str)]) -> Class {
        let pairs = pairs.iter().map(|&(name, value)| {
            let name = HeaderName::from_static(name);
            (name, HeaderValue::from_static(value))
        });
        request_class(&pairs.collect::<HeaderMap>())
    }

    #[test]
    fn both_names_of_the_priority_header_are_read() {
        const OLD: &str = "x-hh-priority";
        assert_eq!(PRIORITY_HEADER, "x-konyok-priority");
        assert_eq!(asked(&[(PRIORITY_HEADER, "background")]), Class::Background);
        assert_eq!(asked(&[(OLD, "agent")]), Class::Agent);
        let both = [(OLD, "agent"), (PRIORITY_HEADER, "background")];
        assert_eq!(asked(&both), Class::Background);
        let unknown = [(OLD, "agent"), (PRIORITY_HEADER, "urgent")];
        assert_eq!(asked(&unknown), Class::Agent);
        assert_eq!(asked(&[(OLD, "urgent")]), Class::Interactive);
        assert_eq!(asked(&[]), Class::Interactive);
    }
}
