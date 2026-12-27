// SPDX-License-Identifier: Apache-2.0

//! Zone consent trust: once `[capture] zone_trusted_keys` names a trusted front end, a request's
//! `x-konyok-zone` header proves zone consent only when that request presents one of those
//! bearers. A spoofed zone claim from anyone else writes no row; the trusted caller's row records
//! `consent: "zone-proven"` (the field the dataset builders filter on).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use axum::body::Body;
use axum::http::{Request, StatusCode};
use konyok_loader::source::sha256_hex;
use konyok_runtime::{MemoryManager, ModelRegistry};
use konyok_server::config::ServeConfig;
use konyok_server::{AppState, router};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use tower::ServiceExt;

/// A private data dir per test, emptied first.
fn capture_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("konyok-zone-trust-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// The state of a serve config with one model and the given `[capture]` section. The requests
/// below name that model, whose file does not exist, so every reply is a fast error and the row's
/// model is the configured id.
fn state_with(capture: &str) -> AppState {
    let serve = ServeConfig::from_toml(&format!(
        "[budgets_mib]\nhost = 64\n\
         [[model]]\nid = \"m\"\npath = \"/nonexistent-m.gguf\"\ndevice = \"flex\"\n\
         [capture]\n{capture}\n[server]\n"
    ))
    .unwrap();
    let registry = ModelRegistry::new(serve.registry, MemoryManager::new()).unwrap();
    AppState::with_options(Arc::new(registry), serve.server).unwrap()
}

/// Zone `home` is on the allow-list and the trusted front end carries the bearer `front-facade`.
fn trusted_zone_policy(dir: &std::path::Path) -> String {
    format!(
        "enabled = true\ndata_dir = \"{}\"\nallow_zones = [\"home\"]\n\
         zone_trusted_keys = [\"front-facade\"]\n",
        dir.display()
    )
}

async fn post_chat(state: &AppState, headers: &[(&str, &str)], body: Value) -> StatusCode {
    let mut builder = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json");
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let resp = router(state.clone())
        .oneshot(builder.body(Body::from(body.to_string())).unwrap())
        .await
        .unwrap();
    resp.status()
}

fn today() -> String {
    konyok_server::activity::rfc3339(std::time::SystemTime::now())
        .get(..10)
        .unwrap_or_default()
        .to_string()
}

#[tokio::test]
async fn spoofed_zone_header_from_untrusted_caller_writes_no_row() {
    let dir = capture_dir("spoof");
    let state = state_with(&trusted_zone_policy(&dir));
    let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
    let status = post_chat(
        &state,
        &[("x-konyok-zone", "home"), ("x-konyok-capture", "opt-in")],
        body.clone(),
    )
    .await;
    assert_ne!(status, StatusCode::OK);
    let status = post_chat(
        &state,
        &[
            ("authorization", "Bearer stranger"),
            ("x-konyok-zone", "home"),
            ("x-konyok-capture", "opt-in"),
        ],
        body,
    )
    .await;
    assert_ne!(status, StatusCode::OK);
    assert!(!dir.join("capture").join("m").exists());
}

#[tokio::test]
async fn trusted_caller_zone_consent_records_zone_proven_row() {
    let dir = capture_dir("trusted");
    let state = state_with(&trusted_zone_policy(&dir));
    let status = post_chat(
        &state,
        &[
            ("authorization", "Bearer front-facade"),
            ("x-konyok-zone", "home"),
            ("x-konyok-capture", "opt-in"),
        ],
        json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_ne!(status, StatusCode::OK);
    let shard = dir
        .join("capture")
        .join("m")
        .join(format!("{}.jsonl", today()));
    let row: Value = serde_json::from_str(&std::fs::read_to_string(&shard).unwrap()).unwrap();
    assert_eq!(row["consent"], "zone-proven");
    assert_eq!(row["tenant"], format!("sha256:{}", sha256_hex(b"home")));
    assert_eq!(row["model"], "m");
    assert_eq!(row["turn"], 1);
}

#[tokio::test]
async fn trusted_zone_bearer_alone_grants_no_consent() {
    let dir = capture_dir("bearer-only");
    let state = state_with(&trusted_zone_policy(&dir));
    let status = post_chat(
        &state,
        &[
            ("authorization", "Bearer front-facade"),
            ("x-konyok-capture", "opt-in"),
        ],
        json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_ne!(status, StatusCode::OK);
    assert!(!dir.join("capture").join("m").exists());
}

#[tokio::test]
async fn trusted_caller_cannot_claim_zone_off_allow_list() {
    let dir = capture_dir("off-list");
    let state = state_with(&trusted_zone_policy(&dir));
    let status = post_chat(
        &state,
        &[
            ("authorization", "Bearer front-facade"),
            ("x-konyok-zone", "work"),
            ("x-konyok-capture", "opt-in"),
        ],
        json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_ne!(status, StatusCode::OK);
    assert!(!dir.join("capture").join("m").exists());
}
