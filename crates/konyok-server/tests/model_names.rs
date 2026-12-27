// SPDX-License-Identifier: Apache-2.0

//! Model-name resolution: llama-swap clients name a variant by the model's alias
//! (`bonsai:nothink`), while the config names it after the model's id
//! (`bonsai-2-27b:nothink`). The registry resolves `<alias>:<suffix>` to the variant
//! `<id>:<suffix>`; the server's OpenAI and llama-swap routes share that lookup.
//!
//! Covered here: the alias spelling reaches the variant (and its default params), an unknown
//! suffix is still a 404, an exact id or alias wins over the alias spelling, and a name that fits
//! two variants is a 400 — never a guess. A config that gives two models the same alias is
//! rejected outright, so the "two models with the same alias" ambiguity cannot be configured.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use axum::body::Body;
use axum::http::{Request, StatusCode};
use konyok_core::ErrorKind;
use konyok_runtime::{MemoryManager, ModelRegistry, RegistryConfig};
use konyok_server::{AppState, router};
use serde_json::{Value, json};
use std::sync::Arc;
use tower::ServiceExt;

/// `bonsai` is an alias of `bonsai-2-27b`; the variant is named after the id.
const MAIN: &str = r#"
[[model]]
id = "bonsai-2-27b"
aliases = ["bonsai", "backbone"]
path = "/models/bonsai.gguf"
device = "flex"
[model.variants]
"bonsai-2-27b:nothink" = { chat_template_kwargs = { enable_thinking = false } }
"#;

/// A literal model id `bonsai:nothink` shadows the alias spelling.
const EXACT_ID: &str = r#"
[[model]]
id = "bonsai-2-27b"
aliases = ["bonsai"]
path = "/models/bonsai.gguf"
device = "flex"
[model.variants]
"bonsai-2-27b:nothink" = { chat_template_kwargs = { enable_thinking = false } }

[[model]]
id = "bonsai:nothink"
path = "/models/literal.gguf"
device = "flex"
"#;

/// A literal alias `bonsai:nothink` shadows the alias spelling.
const EXACT_ALIAS: &str = r#"
[[model]]
id = "bonsai-2-27b"
aliases = ["bonsai"]
path = "/models/bonsai.gguf"
device = "flex"
[model.variants]
"bonsai-2-27b:nothink" = { chat_template_kwargs = { enable_thinking = false } }

[[model]]
id = "other"
aliases = ["bonsai:nothink"]
path = "/models/other.gguf"
device = "flex"
"#;

/// `p:q:r` fits two variants: `z1:q:r` (alias `p` + suffix `q:r`) and `z2:r` (alias `p:q` +
/// suffix `r`).
const AMBIGUOUS: &str = r#"
[[model]]
id = "z1"
aliases = ["p"]
path = "/models/z1.gguf"
device = "flex"
[model.variants]
"z1:q:r" = { chat_template_kwargs = { enable_thinking = false } }

[[model]]
id = "z2"
aliases = ["p:q"]
path = "/models/z2.gguf"
device = "flex"
[model.variants]
"z2:r" = { temperature = 0.0 }
"#;

fn registry(toml: &str) -> Arc<ModelRegistry> {
    Arc::new(
        ModelRegistry::new(
            RegistryConfig::from_toml(toml).unwrap(),
            MemoryManager::new(),
        )
        .unwrap(),
    )
}

fn app(toml: &str) -> AppState {
    AppState::new(registry(toml)).unwrap()
}

async fn call(
    state: &AppState,
    method: &str,
    path: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let req = Request::builder()
        .method(method)
        .uri(path)
        .header("content-type", "application/json")
        .body(match body {
            Some(b) => Body::from(b.to_string()),
            None => Body::empty(),
        })
        .unwrap();
    let resp = router(state.clone()).oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
        .await
        .unwrap();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

#[test]
fn alias_suffix_resolves_to_the_id_variant() {
    let reg = registry(MAIN);
    let want = json!({"chat_template_kwargs": {"enable_thinking": false}});
    for alias in ["bonsai", "backbone"] {
        let name = format!("{alias}:nothink");
        let (entry, params) = reg.resolve(&name).unwrap();
        assert_eq!(entry.id, "bonsai-2-27b", "{name}");
        assert_eq!(params, Some(&want), "{name}");
    }
    let (entry, params) = reg.resolve("bonsai-2-27b:nothink").unwrap();
    assert_eq!(entry.id, "bonsai-2-27b");
    assert_eq!(params, Some(&want));
    let (entry, params) = reg.resolve("bonsai").unwrap();
    assert_eq!((entry.id.as_str(), params), ("bonsai-2-27b", None));
    let (entry, params) = reg.resolve("bonsai-2-27b").unwrap();
    assert_eq!((entry.id.as_str(), params), ("bonsai-2-27b", None));
}

#[test]
fn unknown_suffix_is_not_found() {
    let reg = registry(MAIN);
    for name in [
        "bonsai:think",
        "backbone:think",
        "bonsai:nothink:extra",
        "bonsai:",
        "nosuch:nothink",
    ] {
        let e = reg.resolve(name).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::NotFound, "{name}: {e}");
        assert_eq!(e.to_string(), format!("not found: model {name:?}"));
    }
}

#[test]
fn exact_id_or_alias_wins_over_the_alias_spelling() {
    let reg = registry(EXACT_ID);
    let (entry, params) = reg.resolve("bonsai:nothink").unwrap();
    assert_eq!((entry.id.as_str(), params), ("bonsai:nothink", None));

    let reg = registry(EXACT_ALIAS);
    let (entry, params) = reg.resolve("bonsai:nothink").unwrap();
    assert_eq!((entry.id.as_str(), params), ("other", None));
}

#[test]
fn two_matching_variants_is_an_error_not_a_guess() {
    let reg = registry(AMBIGUOUS);
    assert_eq!(reg.resolve("p").unwrap().0.id, "z1");
    assert_eq!(reg.resolve("p:q").unwrap().0.id, "z2");
    assert!(reg.resolve("z1:q:r").unwrap().1.is_some());
    assert!(reg.resolve("z2:r").unwrap().1.is_some());
    let e = reg.resolve("p:q:r").unwrap_err();
    assert_eq!(e.kind(), ErrorKind::InvalidInput, "{e}");
    assert!(e.to_string().contains("\"z1:q:r\""), "{e}");
    assert!(e.to_string().contains("\"z2:r\""), "{e}");
}

#[test]
fn duplicate_alias_is_rejected_by_the_config() {
    let dup = r#"
[[model]]
id = "a"
aliases = ["same"]
path = "/models/a.gguf"
device = "flex"

[[model]]
id = "b"
aliases = ["same"]
path = "/models/b.gguf"
device = "flex"
"#;
    let e = RegistryConfig::from_toml(dup).unwrap_err();
    assert!(e.to_string().contains("\"same\""), "{e}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn openai_routes_resolve_the_alias_spelling() {
    let state = app(MAIN);
    let (s, r) = call(
        &state,
        "POST",
        "/v1/chat/completions",
        Some(json!({"model": "bonsai:think", "messages": [{"role": "user", "content": "hi"}]})),
    )
    .await;
    assert_eq!(s, StatusCode::NOT_FOUND, "{r}");
    assert_eq!(r["error"]["type"], "not_found");
    assert_eq!(r["error"]["message"], "not found: model \"bonsai:think\"");

    let state = app(AMBIGUOUS);
    let (s, r) = call(
        &state,
        "POST",
        "/v1/chat/completions",
        Some(json!({"model": "p:q:r", "messages": [{"role": "user", "content": "hi"}]})),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    assert_eq!(r["error"]["type"], "invalid_input");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn llamaswap_routes_resolve_the_alias_spelling() {
    let state = app(MAIN);
    let (s, r) = call(&state, "GET", "/upstream/bonsai%3Anothink/slots", None).await;
    assert_eq!(s, StatusCode::NOT_FOUND, "{r}");
    assert_eq!(r["error"]["code"], "not_found");
    assert!(
        r["error"]["message"]
            .as_str()
            .unwrap()
            .contains("does not serve"),
        "{r}"
    );
    let (s, r) = call(&state, "POST", "/api/models/unload/bonsai%3Anothink", None).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let (s, r) = call(&state, "GET", "/running", None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(r, json!({"running": []}));

    let state = app(AMBIGUOUS);
    let (s, r) = call(&state, "GET", "/upstream/p%3Aq%3Ar/health", None).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    assert_eq!(r["error"]["code"], "bad_request");

    let state = app(MAIN);
    for (method, path) in [
        ("GET", "/upstream/bonsai%3Athink/health"),
        ("GET", "/upstream/bonsai%3Athink/slots"),
        ("POST", "/api/models/unload/bonsai%3Athink"),
    ] {
        let (s, r) = call(&state, method, path, None).await;
        assert_eq!(s, StatusCode::NOT_FOUND, "{path}: {r}");
        assert_eq!(r["error"]["message"], "model not found", "{path}: {r}");
    }
}
