// SPDX-License-Identifier: Apache-2.0

//! The default limits let the largest honest requests through and answer larger ones with 413.
//! No model is configured, so a request that is read whole gets 404.
#![allow(clippy::unwrap_used)]

use axum::body::Body;
use axum::http::{Request, StatusCode};
use base64::Engine;
use konyok_runtime::{MemoryManager, ModelRegistry, RegistryConfig};
use konyok_server::config::ServerOptions;
use konyok_server::{AppState, router};
use serde_json::json;
use std::sync::Arc;
use tower::ServiceExt;

/// Tokens of the largest context in use.
const CONTEXT: usize = 1 << 20;

fn app() -> axum::Router {
    let registry = ModelRegistry::new(RegistryConfig::default(), MemoryManager::new()).unwrap();
    router(AppState::with_options(Arc::new(registry), ServerOptions::default()).unwrap())
}

async fn post(app: &axum::Router, path: &str, body: String) -> StatusCode {
    let request = Request::post(path)
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();
    app.clone().oneshot(request).await.unwrap().status()
}

#[tokio::test]
async fn a_full_context_and_images_pass_the_default_limits() {
    let app = app();
    let text = "eight by".repeat(CONTEXT);
    let chat = json!({"model": "none", "messages": [{"role": "user", "content": text}]});
    let got = post(&app, "/v1/chat/completions", chat.to_string()).await;
    assert_eq!(got, StatusCode::NOT_FOUND, "text");
    let ids: Vec<u32> = (0..CONTEXT as u32).map(|id| id % 250_000).collect();
    let tokens = json!({"model": "none", "prompt": ids}).to_string();
    let got = post(&app, "/v1/completions", tokens).await;
    assert_eq!(got, StatusCode::NOT_FOUND, "token ids");
    let turns: Vec<_> = (0..20_000)
        .map(|_| json!({"role": "user", "content": "a short turn"}))
        .collect();
    let chat = json!({"model": "none", "messages": turns}).to_string();
    let got = post(&app, "/v1/chat/completions", chat).await;
    assert_eq!(got, StatusCode::NOT_FOUND, "many turns");
    let photo = base64::engine::general_purpose::STANDARD.encode(vec![7u8; 5 << 20]);
    let part = json!({"type": "image_url",
        "image_url": {"url": format!("data:image/jpeg;base64,{photo}")}});
    let chat = json!({"model": "none",
        "messages": [{"role": "user", "content": vec![part; 4]}]});
    let got = post(&app, "/v1/chat/completions", chat.to_string()).await;
    assert_eq!(got, StatusCode::NOT_FOUND, "four photos of 5 MiB");
}

#[tokio::test]
async fn a_body_over_the_limit_is_too_large() {
    let app = app();
    let limit = usize::try_from(ServerOptions::default().max_body_mib << 20).unwrap();
    let text = "x".repeat(limit);
    let chat = json!({"model": "none", "messages": [{"role": "user", "content": text}]});
    for path in ["/v1/chat/completions", "/v1/completions", "/v1/embeddings"] {
        let got = post(&app, path, chat.to_string()).await;
        assert_eq!(got, StatusCode::PAYLOAD_TOO_LARGE, "{path}");
    }
    let objects = format!("{{\"messages\":[{}]}}", vec!["{}"; 4 << 20].join(","));
    let got = post(&app, "/v1/chat/completions", objects).await;
    assert_eq!(
        got,
        StatusCode::PAYLOAD_TOO_LARGE,
        "a small body, a large tree"
    );
}
