// SPDX-License-Identifier: Apache-2.0

//! The inference@1 facade (the mesh-home `packages/inference/src/llama-swap.ts` + `core.ts`) in
//! front of konyok: every llama-swap endpoint it reads on Apple M-series, answered the way its own parsing
//! expects. The parsing rules are ported here as they are written there, so a drift on either side
//! shows up as a failing test:
//!
//! * `captureState`: `GET /api/metrics/activity?limit=50` → `data` empty = `unknown`, any row
//!   `has_capture === true` = `on`, else `off`; non-public zones pass only on `off`. A fresh
//!   engine must already read `off` (incident 2026-12-02 22:12: an empty ring refused every client).
//! * `running`: `{running: [{model, state}]}` with llama-swap states; peers never listed.
//! * `watch`: `/api/events` SSE, envelope `{"type": "modelStatus", "data": "<JSON array>"}`, rows
//!   `{id, state, peerID, readySince}`; the snapshot's ids become the listed set, so the peer
//!   model's `llamaapp/...` name must be among them, also when DeepSeek runs natively under that
//!   name (incident 2026-12-03 12:51: 503 `not-listed`); peer rows stay out of `residentSet`.
//! * `probe`: `GET /v1/models` lists every instance's model name.
//! * `health`: `GET /health` is 2xx.
//!
//! And the privacy rule of the ring: a row never holds the prompt, the reply or the client's
//! model string when it does not resolve.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use axum::body::Body;
use axum::http::{Request, StatusCode};
use futures_util::StreamExt;
use konyok_runtime::{MemoryManager, ModelRegistry, RegistryConfig};
use konyok_server::{AppState, router};
use serde_json::{Value, json};
use std::sync::Arc;
use tower::ServiceExt;

/// The child side: serves only when re-executed with the fake's port variable.
#[test]
fn fake_upstream_main() {
    konyok_testkit::fake_upstream::serve_from_env();
}

/// Apple M-series's shape in small: a supervised child with an alias and a `:fast` variant, a router peer
/// whose alias is llama-swap's peer name (never contacted here), a native GGUF entry.
fn config() -> String {
    let exe = std::env::current_exe().unwrap();
    format!(
        "memory_policy = \"evict_idle\"\ncoreside_default = true\nswap_timeout_s = 5\n\
         [budgets_mib]\nhost = 1000\n[reserve_mib]\nhost = 0\n\
         [[model]]\nid = \"bonsai-2-27b\"\naliases = [\"backbone\"]\nmem_estimate_mib = 10\n\
         [model.variants]\n\"bonsai-2-27b:fast\" = {{ chat_template_kwargs = {{ enable_thinking = false }} }}\n\
         [model.upstream]\nkind = \"process\"\ncmd = \"{} fake_upstream_main --exact --test-threads=1\"\n\
         ready_timeout_s = 20\nstop_grace_s = 5\n[model.upstream.env]\n{} = \"${{PORT}}\"\n\
         [[model]]\nid = \"deepseek\"\naliases = [\"llamaapp/unsloth/DeepSeek-V4.1-Flash-1017-GGUF:IQ3_XXS\"]\n\
         mem_estimate_mib = 400\n[model.upstream]\nkind = \"peer\"\nurl = \"http://127.0.0.1:9\"\n\
         model = \"unsloth/DeepSeek-V4.1-Flash-1017-GGUF:IQ3_XXS\"\nready_timeout_s = 1\n",
        exe.display(),
        konyok_testkit::fake_upstream::ENV_PORT,
    )
}

fn app() -> AppState {
    let reg = ModelRegistry::new(
        RegistryConfig::from_toml(&config()).unwrap(),
        MemoryManager::new(),
    )
    .unwrap();
    AppState::new(Arc::new(reg)).unwrap()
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
        .body(body.map_or_else(Body::empty, |b| Body::from(b.to_string())))
        .unwrap();
    let resp = router(state.clone()).oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 22)
        .await
        .unwrap();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

/// `LlamaSwapClient.captureState`.
fn capture_state(j: &Value) -> &'static str {
    let rows = j
        .get("data")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if rows.is_empty() {
        return "unknown";
    }
    if rows
        .iter()
        .any(|r| r.get("has_capture") == Some(&Value::Bool(true)))
    {
        "on"
    } else {
        "off"
    }
}

/// `Upstream.zones` with `captures` not `ignore`: may a non-public zone pass?
fn non_public_allowed(captures: &str) -> bool {
    captures == "off"
}

/// `swapState`.
fn swap_state(s: Option<&str>) -> &'static str {
    match s {
        Some("ready") => "ready",
        Some("starting") => "loading",
        Some("stopping") => "unloading",
        Some("stopped") | Some("shutdown") | None => "unloaded",
        _ => "unknown",
    }
}

/// One `modelStatus` row as the facade keeps it: `(id, state, peer, readySince)`.
type WatchRow = (String, &'static str, bool, Option<String>);

/// `LlamaSwapClient.watch` on one SSE `data:` payload: `(id, state, peer, readySince)` rows.
fn watch_rows(data: &str) -> Option<Vec<WatchRow>> {
    if !data.contains("\"modelStatus\"") {
        return None;
    }
    let env: Value = serde_json::from_str(data).ok()?;
    if env["type"] != "modelStatus" {
        return None;
    }
    let models: Value = serde_json::from_str(env["data"].as_str()?).ok()?;
    Some(
        models
            .as_array()?
            .iter()
            .filter(|x| x["id"].is_string())
            .map(|x| {
                let peer = x["peerID"].as_str().is_some_and(|p| !p.is_empty());
                let st = if peer {
                    "unknown"
                } else {
                    swap_state(x["state"].as_str())
                };
                let rs = x["readySince"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                (x["id"].as_str().unwrap().to_string(), st, peer, rs)
            })
            .collect(),
    )
}

/// The first SSE event's `data:` of `/api/events`.
async fn first_event(state: &AppState) -> String {
    let req = Request::builder()
        .uri("/api/events")
        .body(Body::empty())
        .unwrap();
    let resp = router(state.clone()).oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(
        resp.headers()["content-type"]
            .to_str()
            .unwrap()
            .starts_with("text/event-stream")
    );
    let mut s = resp.into_body().into_data_stream();
    let mut buf = String::new();
    while !buf.contains("\n\n") {
        let piece = tokio::time::timeout(std::time::Duration::from_secs(5), s.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        buf.push_str(std::str::from_utf8(&piece).unwrap());
    }
    let ev = buf.split("\n\n").next().unwrap();
    ev.lines()
        .filter_map(|l| l.strip_prefix("data:"))
        .map(|d| d.strip_prefix(' ').unwrap_or(d))
        .collect::<Vec<_>>()
        .join("\n")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_facade_trusts_a_fresh_engine_and_sees_what_it_needs() {
    let state = app();

    let (s, _) = call(&state, "GET", "/health", None).await;
    assert!(s.is_success());

    let (s, act) = call(&state, "GET", "/api/metrics/activity?limit=50", None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(capture_state(&act), "off");
    assert!(non_public_allowed(capture_state(&act)));
    assert_eq!(act["data"][0]["task"], "startup");
    for k in ["page", "limit", "total", "total_pages"] {
        assert!(act[k].is_u64(), "{k} in {act}");
    }
    assert_eq!(act["limit"], 50);

    let (_, models) = call(&state, "GET", "/v1/models", None).await;
    let ids: Vec<&str> = models["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    for want in [
        "bonsai-2-27b",
        "llamaapp/unsloth/DeepSeek-V4.1-Flash-1017-GGUF:IQ3_XXS",
    ] {
        assert!(ids.contains(&want), "{want} not in {ids:?}");
    }

    let (_, run) = call(&state, "GET", "/running", None).await;
    assert_eq!(run["running"], json!([]));

    let rows = watch_rows(&first_event(&state).await).unwrap();
    let listed: Vec<&str> = rows.iter().map(|r| r.0.as_str()).collect();
    assert!(listed.contains(&"bonsai-2-27b"));
    assert!(listed.contains(&"llamaapp/unsloth/DeepSeek-V4.1-Flash-1017-GGUF:IQ3_XXS"));
    let bb = rows.iter().find(|r| r.0 == "bonsai-2-27b").unwrap();
    assert_eq!((bb.1, bb.2, bb.3.is_none()), ("unloaded", false, true));
    assert!(
        rows.iter()
            .filter(|r| r.0.starts_with("llamaapp/") || r.0 == "deepseek")
            .all(|r| r.2)
    );

    let secret = "PROMPT-MARKER-7f3a";
    let (s, reply) = call(
        &state,
        "POST",
        "/v1/chat/completions",
        Some(json!({"model": "backbone:fast", "messages": [{"role": "user", "content": secret}]})),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{reply}");
    let (s, _) = call(
        &state,
        "POST",
        "/v1/chat/completions",
        Some(json!({"model": "SECRET-NAME-91c2", "messages": []})),
    )
    .await;
    assert_eq!(s, StatusCode::NOT_FOUND);

    let (_, act) = call(&state, "GET", "/api/metrics/activity?limit=50", None).await;
    assert_eq!(capture_state(&act), "off");
    let text = act.to_string();
    assert!(!text.contains(secret), "prompt text in the ring: {text}");
    assert!(!text.contains("fake:"), "reply text in the ring: {text}");
    assert!(
        !text.contains("SECRET-NAME"),
        "client model string in the ring: {text}"
    );
    let rows = act["data"].as_array().unwrap();
    assert_eq!(rows.len(), 3);
    let (miss, hit) = (&rows[0], &rows[1]);
    assert_eq!(miss["resp_status_code"], 404);
    assert_eq!(miss["model"], "");
    assert_eq!(hit["model"], "bonsai-2-27b");
    assert_eq!(hit["task"], "chat");
    assert_eq!(hit["route"], "local");
    assert_eq!(hit["req_path"], "/v1/chat/completions");
    assert_eq!(hit["resp_status_code"], 200);
    assert_eq!(hit["has_capture"], false);
    assert_eq!(hit["tokens"]["input_tokens"], 7);
    assert_eq!(hit["tokens"]["output_tokens"], 2);
    assert_eq!(hit["tokens"]["tokens_per_second"], 20.0);
    assert!(hit["timestamp"].as_str().unwrap().ends_with('Z'));
    assert!(hit["duration_ms"].is_u64());
    assert!(miss["id"].as_u64().unwrap() > hit["id"].as_u64().unwrap());

    let (_, p2) = call(&state, "GET", "/api/metrics/activity?limit=1&page=3", None).await;
    assert_eq!(p2["data"][0]["task"], "startup");
    assert_eq!(p2["total_pages"], 3);

    let (_, run) = call(&state, "GET", "/running", None).await;
    assert_eq!(run["running"][0]["model"], "bonsai-2-27b");
    assert_eq!(swap_state(run["running"][0]["state"].as_str()), "ready");
    let rows = watch_rows(&first_event(&state).await).unwrap();
    let bb = rows.iter().find(|r| r.0 == "bonsai-2-27b").unwrap();
    assert_eq!(bb.1, "ready");
    assert!(bb.3.is_some());

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({"model": "bonsai-2-27b", "stream": true,
                   "messages": [{"role": "user", "content": "stream:3:0"}]})
            .to_string(),
        ))
        .unwrap();
    let resp = router(state.clone()).oneshot(req).await.unwrap();
    let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
        .await
        .unwrap();
    assert_eq!(String::from_utf8_lossy(&body).matches("data:").count(), 4);
    let (_, act) = call(&state, "GET", "/api/metrics/activity?limit=1", None).await;
    let row = &act["data"][0];
    assert_eq!(row["resp_content_type"], "text/event-stream");
    assert_eq!(row["model"], "bonsai-2-27b");
    assert_eq!(row["tokens"]["input_tokens"], -1);
    assert!(!act.to_string().contains("stream:3"));

    state.registry.shutdown();
}

#[test]
fn the_ported_capture_rule_matches_the_facade() {
    assert_eq!(capture_state(&json!({})), "unknown");
    assert_eq!(capture_state(&json!({"data": []})), "unknown");
    assert_eq!(
        capture_state(&json!({"data": [{"has_capture": false}, {"has_capture": true}]})),
        "on"
    );
    assert_eq!(capture_state(&json!({"data": [{"id": 1}]})), "off");
    assert!(!non_public_allowed("unknown"));
}

const DS_PEER_NAME: &str = "llamaapp/unsloth/DeepSeek-V4.1-Flash-1017-GGUF:IQ3_XXS";

/// serve.toml.native in small: bonsai (child) with alias + variant, DeepSeek native under the peer
/// name, the vision peer, and a supervised child under a peer name (a stand-in that can be made
/// ready here: the native GGUF cannot).
fn native_config() -> String {
    let exe = std::env::current_exe().unwrap();
    let child = format!(
        "[model.upstream]\nkind = \"process\"\ncmd = \"{} fake_upstream_main --exact --test-threads=1\"\n\
         ready_timeout_s = 20\nstop_grace_s = 5\n[model.upstream.env]\n{} = \"${{PORT}}\"\n",
        exe.display(),
        konyok_testkit::fake_upstream::ENV_PORT,
    );
    format!(
        "memory_policy = \"evict_idle\"\ncoreside_default = true\nswap_timeout_s = 5\n\
         [budgets_mib]\nhost = 1000\n[reserve_mib]\nhost = 0\n\
         [[model]]\nid = \"bonsai-2-27b\"\naliases = [\"backbone\"]\nmem_estimate_mib = 10\n\
         [model.variants]\n\"bonsai-2-27b:fast\" = {{ chat_template_kwargs = {{ enable_thinking = false }} }}\n\
         {child}\
         [[model]]\nid = \"deepseek\"\naliases = [\"{DS_PEER_NAME}\"]\n\
         path = \"/nonexistent/DeepSeek-V4.1-Flash-1017-UD-IQ3_XXS-00001-of-00007.gguf\"\n\
         mem_estimate_mib = 400\n\
         [[model]]\nid = \"deepseek-vision\"\nmem_estimate_mib = 400\n[model.upstream]\nkind = \"peer\"\n\
         url = \"http://127.0.0.1:9\"\nmodel = \"unsloth/DeepSeek-V4.1-Flash-1017-GGUF:IQ3_XXS\"\nready_timeout_s = 1\n\
         [[model]]\nid = \"stand-in\"\naliases = [\"llamaapp/fake/Stand-In:Q\"]\nmem_estimate_mib = 10\n\
         {child}",
    )
}

/// `Upstream.applyEvents`: the snapshot's ids become `listed`; non-peer rows not `unloaded` become
/// `states` (what `residentSet` and the load plans read).
fn apply_events(
    rows: &[WatchRow],
) -> (
    std::collections::BTreeSet<String>,
    std::collections::BTreeMap<String, &'static str>,
) {
    let listed = rows.iter().map(|r| r.0.clone()).collect();
    let states = rows
        .iter()
        .filter(|r| !r.2 && r.1 != "unloaded")
        .map(|r| (r.0.clone(), r.1))
        .collect();
    (listed, states)
}

/// The first gate of `Inference.residencyOf` that depends on the snapshot.
fn not_listed(listed: &std::collections::BTreeSet<String>, model: &str) -> bool {
    !listed.contains(model)
}

/// The engine's answer to a model name it cannot resolve (a failed load is another 404 message).
fn unknown_name(s: StatusCode, body: &Value) -> bool {
    s == StatusCode::NOT_FOUND
        && body["error"]["message"]
            .as_str()
            .is_some_and(|m| m.starts_with("not found: model ") && !m.contains("model file"))
}

/// The raw rows of the first `/api/events` snapshot.
async fn raw_rows(state: &AppState) -> Vec<Value> {
    let env: Value = serde_json::from_str(&first_event(state).await).unwrap();
    serde_json::from_str::<Value>(env["data"].as_str().unwrap())
        .unwrap()
        .as_array()
        .unwrap()
        .clone()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_facade_lists_and_routes_every_alias_of_a_native_model() {
    let reg = ModelRegistry::new(
        RegistryConfig::from_toml(&native_config()).unwrap(),
        MemoryManager::new(),
    )
    .unwrap();
    let state = AppState::new(Arc::new(reg)).unwrap();
    let facade_names = [
        "bonsai-2-27b",
        "embed",
        "qwen3-tts",
        "qwen3-tts-cpu",
        "hy4",
        DS_PEER_NAME,
    ];

    let rows = watch_rows(&first_event(&state).await).unwrap();
    let (listed, states) = apply_events(&rows);
    let mut checked = 0;
    for m in &state.registry.config.models {
        let native = m.upstream.is_none();
        let stand_in = !matches!(m.upstream, Some(konyok_runtime::UpstreamSpec::Peer(_)))
            && m.aliases.iter().any(|a| a.contains('/'));
        if !native && !stand_in {
            continue;
        }
        for n in std::iter::once(&m.id).chain(m.aliases.iter()) {
            checked += 1;
            assert!(!not_listed(&listed, n), "{n} not listed: {listed:?}");
            let (s, body) = call(
                &state,
                "POST",
                "/v1/chat/completions",
                Some(json!({"model": n, "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}]})),
            )
            .await;
            assert!(!unknown_name(s, &body), "{n} not routable: {body}");
            if !native {
                assert_eq!(s, StatusCode::OK, "{n}: {body}");
            }
        }
    }
    assert_eq!(checked, 4);
    assert!(!not_listed(&listed, DS_PEER_NAME));
    let (s, body) = call(
        &state,
        "POST",
        "/v1/chat/completions",
        Some(json!({"model": "no-such-model", "messages": []})),
    )
    .await;
    assert!(unknown_name(s, &body), "{body}");
    for r in rows
        .iter()
        .filter(|r| r.0 == "deepseek" || r.0 == DS_PEER_NAME)
    {
        assert!(r.2, "{r:?} is not a peer row");
    }
    assert!(states.is_empty(), "{states:?}");
    let raw = raw_rows(&state).await;
    let ds = raw.iter().find(|r| r["id"] == DS_PEER_NAME).unwrap();
    assert_eq!(
        (ds["peerID"].as_str(), ds["state"].as_str()),
        (Some("llamaapp"), Some("stopped"))
    );

    for model in ["backbone:fast", "llamaapp/fake/Stand-In:Q"] {
        let (s, reply) = call(
            &state,
            "POST",
            "/v1/chat/completions",
            Some(json!({"model": model, "messages": [{"role": "user", "content": "hi"}]})),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{model}: {reply}");
    }
    let raw = raw_rows(&state).await;
    for id in ["stand-in", "llamaapp/fake/Stand-In:Q"] {
        let r = raw.iter().find(|r| r["id"] == id).unwrap();
        assert_eq!(r["state"], "ready", "{r}");
        assert_eq!(r["peerID"], "llamaapp", "{r}");
        assert!(
            r["readySince"].as_str().is_some_and(|s| s.ends_with('Z')),
            "{r}"
        );
    }
    let rows = watch_rows(&first_event(&state).await).unwrap();
    let (listed, states) = apply_events(&rows);
    assert!(listed.contains("llamaapp/fake/Stand-In:Q"));
    assert_eq!(
        states.into_iter().collect::<Vec<_>>(),
        vec![("bonsai-2-27b".to_string(), "ready")]
    );
    let (_, run) = call(&state, "GET", "/running", None).await;
    let running: Vec<&str> = run["running"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["model"].as_str().unwrap())
        .collect();
    assert_eq!(running, vec!["bonsai-2-27b"]);
    for id in &running {
        assert!(facade_names.contains(id), "{id} unknown to the facade");
    }

    state.registry.shutdown();
}

/// `POST/DELETE /admin/gpu/lease`: loopback clients only; while a lease is held, a request relayed
/// to a supervised child (the llama-server path, like Apple M-series's lcpp model) waits instead of running,
/// and runs once the lease ends (nothing dropped).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_gpu_lease_is_local_only_and_holds_relayed_requests() {
    use axum::extract::connect_info::MockConnectInfo;
    use std::net::SocketAddr;
    let state = app();
    let with_peer = |ip: [u8; 4], method: &str, path: &str| {
        let request = Request::builder()
            .method(method)
            .uri(path)
            .body(Body::empty())
            .unwrap();
        router(state.clone())
            .layer(MockConnectInfo(SocketAddr::from((ip, 4000))))
            .oneshot(request)
    };
    let (s, _) = call(&state, "POST", "/admin/gpu/lease?secs=5", None).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    let r = with_peer([192, 168, 1, 5], "POST", "/admin/gpu/lease?secs=5")
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::FORBIDDEN);
    let chat = json!({"model": "backbone:fast", "messages": [{"role": "user", "content": "hi"}]});
    let (s, reply) = call(&state, "POST", "/v1/chat/completions", Some(chat.clone())).await;
    assert_eq!(s, StatusCode::OK, "{reply}");
    let r = with_peer([127, 0, 0, 1], "POST", "/admin/gpu/lease?secs=60&wait_s=10")
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    let r = with_peer([127, 0, 0, 1], "POST", "/admin/gpu/lease?secs=60&wait_s=1")
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::CONFLICT, "one lease at a time");
    let st = state.clone();
    let request =
        tokio::spawn(async move { call(&st, "POST", "/v1/chat/completions", Some(chat)).await });
    tokio::time::sleep(std::time::Duration::from_millis(700)).await;
    assert!(
        !request.is_finished(),
        "a relayed request ran during the GPU lease"
    );
    let r = with_peer([127, 0, 0, 1], "DELETE", "/admin/gpu/lease")
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    let (s, reply) = tokio::time::timeout(std::time::Duration::from_secs(20), request)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(s, StatusCode::OK, "{reply}");
}
