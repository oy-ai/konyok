// SPDX-License-Identifier: Apache-2.0

//! Opt-in request capture (`[capture]`, docs/rfc/sleep-tune.md §Data flow): default off, consent
//! per API key or zone, one redacted JSONL row per captured request, retention purge at startup.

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
    let dir = std::env::temp_dir().join(format!("konyok-capture-{name}-{}", std::process::id()));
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

async fn activity(state: &AppState) -> Value {
    let resp = router(state.clone())
        .oneshot(
            Request::builder()
                .uri("/api/metrics/activity?limit=50")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
        .await
        .unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

fn chat_row(rows: &Value) -> Value {
    rows["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["task"] == "chat")
        .cloned()
        .unwrap()
}

fn today() -> String {
    konyok_server::activity::rfc3339(std::time::SystemTime::now())
        .get(..10)
        .unwrap_or_default()
        .to_string()
}

#[tokio::test]
async fn off_by_default_captures_nothing() {
    let dir = capture_dir("default");
    let state = state_with(&format!(
        "enabled = false\ndata_dir = \"{}\"\n",
        dir.display()
    ));
    let status = post_chat(
        &state,
        &[("x-konyok-capture", "opt-in")],
        json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_ne!(status, StatusCode::OK);
    assert!(!dir.join("capture").exists());
    let rows = activity(&state).await;
    assert_eq!(chat_row(&rows)["has_capture"], false);
    assert_eq!(rows["captures"], "off");
}

#[tokio::test]
async fn opt_in_writes_one_redacted_row() {
    let dir = capture_dir("optin");
    let state = state_with(&format!(
        "enabled = true\ndata_dir = \"{}\"\nretention_days = 30\nallow_keys = [\"key-one\"]\n",
        dir.display()
    ));
    let secret = format!("sk-{}", "a1b2c3d4e5f6g7h8".repeat(3));
    let aws = format!("AKIA{}", "IOSFODNN7EXAMPLE");
    let url = "https://user:secret@example.com/v1";
    let private_key = format!(
        "-----BEGIN{}PRIVATE KEY-----\nc2VjcmV0\n-----END{}PRIVATE KEY-----",
        " RSA ", " RSA "
    );
    let text =
        format!("key {secret} aws {aws} url {url} auth Bearer tok-secret-value\n{private_key}");
    let status = post_chat(
        &state,
        &[
            ("authorization", "Bearer key-one"),
            ("x-konyok-capture", "opt-in"),
        ],
        json!({"model": "m", "messages": [{"role": "user", "content": text}]}),
    )
    .await;
    assert_ne!(status, StatusCode::OK);
    let shard = dir
        .join("capture")
        .join("m")
        .join(format!("{}.jsonl", today()));
    let content = std::fs::read_to_string(&shard).unwrap();
    let written: Vec<Value> = content
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(written.len(), 1);
    let row = &written[0];
    assert_eq!(row["v"], 1);
    assert_eq!(row["tenant"], format!("sha256:{}", sha256_hex(b"key-one")));
    assert_eq!(
        row["conversation"],
        format!("sha256:{}", sha256_hex(text.as_bytes()))
    );
    assert_eq!(row["turn"], 1);
    assert_eq!(row["role"], "user");
    assert_eq!(row["consent"], "opt_in");
    assert_eq!(row["model"], "m");
    assert_eq!(row.get("tokens"), Some(&Value::Null));
    assert_eq!(row.get("spec"), Some(&Value::Null));
    assert_eq!(row.get("teacher"), Some(&Value::Null));
    let messages = row["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 1);
    let redacted = messages[0]["content"].as_str().unwrap();
    for secret_text in [
        "sk-",
        "AKIA",
        "PRIVATE KEY",
        "user:secret",
        "tok-secret-value",
    ] {
        assert!(
            !redacted.contains(secret_text),
            "{secret_text} in {redacted}"
        );
    }
    assert_eq!(redacted.matches("[redacted]").count(), 5);
    let rules: Vec<&str> = row["redaction"]["rules"]
        .as_array()
        .unwrap()
        .iter()
        .map(|rule| rule.as_str().unwrap())
        .collect();
    for rule in [
        "sk-key",
        "aws-key",
        "url-credentials",
        "bearer",
        "private-key",
    ] {
        assert!(rules.contains(&rule), "{rule} not in {rules:?}");
    }
    assert_eq!(row["redaction"]["hits"], 5);
    let rows = activity(&state).await;
    assert_eq!(chat_row(&rows)["has_capture"], true);
    assert_eq!(rows["captures"], "on");
}

#[tokio::test]
async fn no_consent_no_capture() {
    let dir = capture_dir("noconsent");
    let state = state_with(&format!(
        "enabled = true\ndata_dir = \"{}\"\nallow_keys = [\"other-key\"]\n",
        dir.display()
    ));
    let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
    post_chat(
        &state,
        &[
            ("authorization", "Bearer key-one"),
            ("x-konyok-capture", "opt-in"),
        ],
        body.clone(),
    )
    .await;
    post_chat(&state, &[("authorization", "Bearer other-key")], body).await;
    assert!(!dir.join("capture").join("m").exists());
    let rows = activity(&state).await;
    let chats: Vec<&Value> = rows["data"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|row| row["task"] == "chat")
        .collect();
    assert_eq!(chats.len(), 2);
    assert!(chats.iter().all(|row| row["has_capture"] == false));
}

#[tokio::test]
async fn zone_consent_captures() {
    let dir = capture_dir("zone");
    let state = state_with(&format!(
        "enabled = true\ndata_dir = \"{}\"\nallow_zones = [\"home\"]\n",
        dir.display()
    ));
    let status = post_chat(
        &state,
        &[("x-konyok-zone", "home"), ("x-konyok-capture", "opt-in")],
        json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_ne!(status, StatusCode::OK);
    let shard = dir
        .join("capture")
        .join("m")
        .join(format!("{}.jsonl", today()));
    let row: Value = serde_json::from_str(&std::fs::read_to_string(shard).unwrap()).unwrap();
    assert_eq!(row["tenant"], format!("sha256:{}", sha256_hex(b"home")));
    assert_eq!(chat_row(&activity(&state).await)["has_capture"], true);
}

#[test]
fn retention_purge_removes_old_shards() {
    let dir = capture_dir("purge");
    let root = dir.join("capture");
    std::fs::create_dir_all(root.join("m")).unwrap();
    std::fs::write(root.join("m").join("2000-01-01.jsonl"), "{}\n").unwrap();
    std::fs::write(root.join("m").join(format!("{}.jsonl", today())), "{}\n").unwrap();
    let policy = konyok_server::capture::CapturePolicy {
        enabled: true,
        data_dir: Some(dir.clone()),
        retention_days: 7,
        ..Default::default()
    };
    let capture = konyok_server::capture::Capture::open(&policy).unwrap();
    assert!(!root.join("m").join("2000-01-01.jsonl").exists());
    assert!(root.join("m").join(format!("{}.jsonl", today())).exists());
    assert_eq!(capture.purge_expired(), 0);
}
