// SPDX-License-Identifier: Apache-2.0

//! `[server.limits] max_buffered_mib` counts the bytes of a body, not what its JSON tree takes.
#![allow(clippy::unwrap_used)]
mod peak;

use axum::body::Body;
use axum::http::Request;
use konyok_runtime::{MemoryManager, ModelRegistry, RegistryConfig};
use konyok_server::config::ServerOptions;
use konyok_server::limits::Limits;
use konyok_server::{AppState, router};
use std::sync::Arc;
use tower::ServiceExt;

/// One request within `max_body_mib` names no model, so it is refused; reading it must not take
/// more than the budget for all bodies together.
#[tokio::test]
async fn one_body_stays_within_the_budget_of_all() {
    let registry = ModelRegistry::new(RegistryConfig::default(), MemoryManager::new()).unwrap();
    let state = AppState::with_options(Arc::new(registry), ServerOptions::default()).unwrap();
    let mut body = String::from("{\"messages\":[{\"\":0}");
    while body.len() < (31 << 20) {
        body.push_str(",{\"\":0}");
    }
    body.push_str("]}");
    let request = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();
    let before = peak::bytes();
    let status = router(state).oneshot(request).await.unwrap().status();
    let grown = (peak::bytes() - before) >> 20;
    let budget = Limits::default().max_buffered_mib as usize;
    assert!(
        grown < budget,
        "one body of 31 MiB took {grown} MiB ({status}); the budget of all bodies is {budget} MiB"
    );
}
