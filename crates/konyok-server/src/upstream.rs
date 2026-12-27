// SPDX-License-Identifier: Apache-2.0

//! Requests for supervised upstream models (konyok-runtime `supervise`: llama.cpp / audio.cpp child
//! processes, a router peer) are forwarded, not generated here. The handler takes a lease (load
//! on demand, exclusivity, memory policy: the same registry path as a native model), merges the
//! variant's default params (`backbone:fast` → `chat_template_kwargs`), sets the upstream's own
//! model name when it has one, and relays the reply as it arrives: status and content type as soon
//! as the upstream's head is in, then every body piece (an SSE stream event by event, so a client
//! with an idle timeout sees tokens while a long generation runs). The lease is held until the
//! upstream's reply has ended, so an unload drains it like a native request.
//!
//! [`passthrough`] relays llama-swap's `/upstream/<model>/<path>` (slot save / restore, `/props`,
//! `/tokenize`) to an upstream entry the same way.
//!
//! Cancellation: the request runs on the blocking pool; an [`AbortOnDrop`] is held by the handler's
//! future until the head arrives and by the response body after that. When either is dropped (an
//! HTTP client gone, a mesh `cancel` or deadline, both of which drop the router future or the
//! body) the upstream connection is shut down, so llama.cpp sees its client go away and stops
//! generating; the blocking task then returns and the lease ends. Nothing of the request or reply
//! is logged.

use crate::{ApiError, AppState};
use axum::body::{Body, Bytes};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use konyok_core::Error;
use konyok_runtime::UpstreamSpec;
use konyok_runtime::supervise::{AbortOnDrop, HttpAbort, StreamHead};
use serde_json::Value;
use std::time::Duration;

/// Longest the upstream may stay silent: the connect, before its reply head (a cold load and
/// prompt processing: a 162k-token prompt on DeepSeek), and between two body pieces.
const FORWARD_TIMEOUT: Duration = Duration::from_secs(1800);

/// The model `body` names, when it resolves to an upstream entry.
pub fn upstream_name(state: &AppState, body: &[u8]) -> Option<String> {
    let v: Value = serde_json::from_slice(body).ok()?;
    let name = v.get("model")?.as_str()?;
    let (entry, _) = state.registry.resolve(name).ok()?;
    entry.upstream.is_some().then(|| name.to_string())
}

/// Whether a chat request carries non-text content parts (images, audio, files).
pub fn has_media(v: &Value) -> bool {
    v.get("messages")
        .and_then(Value::as_array)
        .is_some_and(|ms| {
            ms.iter().any(|m| {
                m.get("content")
                    .and_then(Value::as_array)
                    .is_some_and(|parts| {
                        parts.iter().any(|p| {
                            p.get("type")
                                .and_then(Value::as_str)
                                .is_some_and(|t| t != "text")
                        })
                    })
            })
        })
}

/// A request with media parts for a natively served model whose entry names a
/// `media_upstream` (`[model.options.extra] media_upstream = "<upstream entry id>"`): the
/// upstream's name and the body to forward (the named variant's defaults merged in).
pub fn media_route(state: &AppState, body: &[u8]) -> Option<(String, Vec<u8>)> {
    let mut v: Value = serde_json::from_slice(body).ok()?;
    let name = v.get("model")?.as_str()?.to_string();
    let (entry, variant) = state.registry.resolve(&name).ok()?;
    if entry.upstream.is_some() {
        return None;
    }
    let peer = entry
        .options
        .extra
        .get("media_upstream")?
        .as_str()?
        .to_string();
    if !has_media(&v) {
        return None;
    }
    if native_vision(entry) && crate::media::only_images(&v) {
        return None;
    }
    if let Some(d) = variant {
        merge_missing(&mut v, d);
    }
    if let Some(o) = v.as_object_mut() {
        o.insert("model".into(), Value::String(peer.clone()));
    }
    Some((peer, v.to_string().into_bytes()))
}

/// Whether `entry` serves images itself (`media_route`, `media_fallback`): a model with a
/// vision attachment — an MDF model's `vision` attachment, else `mmproj` as a field or in
/// `extra` ([`konyok_runtime::registry::entry_has_vision`], cached per entry).
pub fn native_vision(entry: &konyok_runtime::registry::ModelEntry) -> bool {
    konyok_runtime::registry::entry_has_vision(entry).unwrap_or(false)
}

/// The `[server.media_fallback]` upstream for a chat request with media parts that names a
/// native model with a fallback, unless the model takes images itself and the request carries only
/// images: (fallback id, the request with the original variant's defaults
/// merged and `model` set to the fallback). `None` = serve natively.
pub fn media_fallback(state: &AppState, body: &[u8]) -> Option<(String, Vec<u8>)> {
    if state.engine.options.media_fallback.is_empty() {
        return None;
    }
    let mut v: Value = serde_json::from_slice(body).ok()?;
    if !has_media(&v) {
        return None;
    }
    let name = v.get("model")?.as_str()?.to_string();
    let (entry, variant) = state.registry.resolve(&name).ok()?;
    let to = state.engine.options.media_fallback.get(&entry.id)?.clone();
    if native_vision(entry) && crate::media::only_images(&v) {
        return None;
    }
    if let Some(d) = variant {
        merge_missing(&mut v, d);
    }
    v.as_object_mut()?
        .insert("model".into(), Value::String(to.clone()));
    Some((to, v.to_string().into_bytes()))
}

/// Insert `defaults` into `body` where `body` has no value (objects merged key by key).
fn merge_missing(body: &mut Value, defaults: &Value) {
    let (Some(b), Some(d)) = (body.as_object_mut(), defaults.as_object()) else {
        return;
    };
    for (k, dv) in d {
        match b.get_mut(k) {
            None => {
                b.insert(k.clone(), dv.clone());
            }
            Some(bv) if bv.is_object() && dv.is_object() => merge_missing(bv, dv),
            Some(_) => {}
        }
    }
}

/// Forward `body` (a JSON request naming the upstream model `name`) to `path` on its upstream.
pub async fn forward(state: &AppState, name: &str, path: &str, body: &[u8]) -> Response {
    let mut v: Value = match serde_json::from_slice(body) {
        Ok(v @ Value::Object(_)) => v,
        _ => {
            return ApiError(Error::InvalidInput(
                "request body: want a JSON object".into(),
            ))
            .into_response();
        }
    };
    let lease = match state.registry.acquire(name).await {
        Ok(l) => l,
        Err(e) => return ApiError(e).into_response(),
    };
    let Some(up) = lease.model().as_upstream() else {
        return ApiError(Error::Internal(format!(
            "model {name:?} is not an upstream"
        )))
        .into_response();
    };
    if let Some(d) = lease.variant_params() {
        merge_missing(&mut v, d);
    }
    if let (Some(m), Some(o)) = (up.upstream_model(), v.as_object_mut()) {
        o.insert("model".into(), Value::String(m.to_string()));
    }
    let base = up.base_url().to_string();
    let bytes = v.to_string().into_bytes();
    relay(
        lease,
        base,
        "POST",
        path.to_string(),
        Some((bytes, "application/json".into())),
    )
    .await
}

/// Relay one request to the leased upstream at `base` and stream its reply back: the status and
/// content type as soon as the upstream's head arrives, then every body piece as it comes (an SSE
/// stream event by event). The lease lives in the blocking task until the upstream reply ends
/// (or is cut), so an unload drains it. Dropping the handler's future before the head, or the
/// response body after it (the client went away), shuts the upstream connection down.
async fn relay<L: Send + 'static>(
    lease: L,
    base: String,
    method: &'static str,
    path: String,
    body: Option<(Vec<u8>, String)>,
) -> Response {
    let abort = HttpAbort::new();
    let guard = AbortOnDrop::new(abort.clone());
    let (head_tx, head_rx) = tokio::sync::oneshot::channel::<Result<StreamHead, Error>>();
    let (data_tx, data_rx) =
        tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(RELAY_DEPTH);
    let task = tokio::task::spawn_blocking(move || {
        let _lease = lease;
        let mut head_tx = Some(head_tx);
        let r = konyok_runtime::supervise::http_stream(
            &base,
            method,
            &path,
            body.as_ref().map(|(b, ct)| (b.as_slice(), ct.as_str())),
            FORWARD_TIMEOUT,
            Some(&abort),
            &mut |h| {
                head_tx
                    .take()
                    .is_some_and(|t| t.send(Ok(h.clone())).is_ok())
            },
            &mut |d| data_tx.blocking_send(Ok(Bytes::copy_from_slice(d))).is_ok(),
        );
        if let Err(e) = r {
            match head_tx.take() {
                Some(t) => {
                    let _ = t.send(Err(e));
                }
                None => {
                    if !matches!(e, Error::Timeout(ref m) if m.ends_with("cancelled")) {
                        tracing::warn!("upstream reply cut short: {e}");
                    }
                    let _ = data_tx.blocking_send(Err(std::io::Error::other(e.to_string())));
                }
            }
        }
    });
    let head = match head_rx.await {
        Ok(Ok(h)) => h,
        Ok(Err(e)) => return ApiError(e).into_response(),
        Err(_) => {
            let e = match task.await {
                Err(e) => format!("forward task: {e}"),
                Ok(()) => "forward task ended without a reply".into(),
            };
            return ApiError(Error::Internal(e)).into_response();
        }
    };
    let status = StatusCode::from_u16(head.code).unwrap_or(StatusCode::BAD_GATEWAY);
    let ctype = if head.content_type.is_empty() {
        "application/octet-stream".to_string()
    } else {
        head.content_type
    };
    let stream = Relayed {
        rx: tokio_stream::wrappers::ReceiverStream::new(data_rx),
        _abort: guard,
    };
    let mut r = (
        status,
        [(header::CONTENT_TYPE, ctype.clone())],
        Body::from_stream(stream),
    )
        .into_response();
    if ctype.starts_with("text/event-stream") {
        r.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        r.headers_mut()
            .insert("x-accel-buffering", HeaderValue::from_static("no"));
    }
    r
}

/// Body pieces queued between the blocking reader and the HTTP response (backpressure: a slow
/// client stalls the upstream read, never memory).
const RELAY_DEPTH: usize = 32;

/// The streamed body: the upstream pieces, plus the guard that closes the upstream connection when
/// the body is dropped (the client went away mid-stream).
struct Relayed {
    rx: tokio_stream::wrappers::ReceiverStream<Result<Bytes, std::io::Error>>,
    _abort: AbortOnDrop,
}

impl futures_util::Stream for Relayed {
    type Item = Result<Bytes, std::io::Error>;
    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        std::pin::Pin::new(&mut self.rx).poll_next(cx)
    }
}

/// `/upstream/{model}/{rest}` for a supervised upstream (llama-swap's passthrough: llama-server's
/// `/slots`, `/slots/<id>?action=save|restore`, `/props`, `/tokenize`, `/apply-template`,
/// `/lora-adapters`, ...): for a `process` entry lease `name` (load on demand, as llama-swap does);
/// a `peer` entry is relayed to the peer as is, without a load (`/upstream/<peer>/health` probes
/// the peer's router and must not load a model). Then relay `method`,
/// `path_and_query` and the body as they are. `None` when `name` is not an upstream entry.
pub async fn passthrough(
    state: &AppState,
    name: &str,
    method: &axum::http::Method,
    path_and_query: String,
    ctype: Option<String>,
    body: Vec<u8>,
) -> Option<Response> {
    let (entry, _) = state.registry.resolve(name).ok()?;
    let spec = entry.upstream.as_ref()?;
    let method: &'static str = match method.as_str() {
        "GET" => "GET",
        "POST" => "POST",
        "PUT" => "PUT",
        "DELETE" => "DELETE",
        "PATCH" => "PATCH",
        "HEAD" => "HEAD",
        "OPTIONS" => "OPTIONS",
        m => {
            return Some(
                ApiError(Error::InvalidInput(format!("method {m} not relayed"))).into_response(),
            );
        }
    };
    let body = if body.is_empty() && method == "GET" {
        None
    } else {
        Some((body, ctype.unwrap_or_else(|| "application/json".into())))
    };
    if let UpstreamSpec::Peer(p) = spec {
        let base = match konyok_runtime::supervise::parse_base(&p.url) {
            Ok((b, _)) => b,
            Err(e) => return Some(ApiError(e).into_response()),
        };
        return Some(relay((), base, method, path_and_query, body).await);
    }
    let lease = match state.registry.acquire(name).await {
        Ok(l) => l,
        Err(e) => return Some(ApiError(e).into_response()),
    };
    let Some(up) = lease.model().as_upstream() else {
        return Some(
            ApiError(Error::Internal(format!(
                "model {name:?} is not an upstream"
            )))
            .into_response(),
        );
    };
    let base = up.base_url().to_string();
    Some(relay(lease, base, method, path_and_query, body).await)
}

/// A route only upstream models serve (`/v1/embeddings`, `/v1/audio/speech`).
pub async fn only_upstream(state: &AppState, path: &str, body: &[u8]) -> Response {
    match upstream_name(state, body) {
        Some(name) => forward(state, &name, path, body).await,
        None => ApiError(Error::NotFound(format!(
            "{path}: the model must be a supervised upstream (no native {path} in konyok)"
        )))
        .into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn media_parts_are_detected() {
        let text =
            json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]});
        let plain = json!({"messages": [{"role": "user", "content": "hi"}]});
        let img = json!({"messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": [{"type": "text", "text": "what is it"},
                                         {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}]});
        assert!(!has_media(&text));
        assert!(!has_media(&plain));
        assert!(has_media(&img));
        assert!(!has_media(&json!({"prompt": "x"})));
    }

    #[test]
    fn variant_defaults_fill_only_what_is_missing() {
        let mut b =
            json!({"model": "backbone:fast", "chat_template_kwargs": {"x": 1}, "temperature": 0.1});
        merge_missing(
            &mut b,
            &json!({"chat_template_kwargs": {"enable_thinking": false, "x": 2}, "temperature": 0.7}),
        );
        assert_eq!(
            b,
            json!({"model": "backbone:fast", "chat_template_kwargs": {"x": 1, "enable_thinking": false}, "temperature": 0.1})
        );
    }
}
