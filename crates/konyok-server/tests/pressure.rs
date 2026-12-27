// SPDX-License-Identifier: Apache-2.0

//! Memory pressure at the HTTP edge (docs/memory-guard.md): while the OS reports CRITICAL,
//! inference requests get 503 + `Retry-After` and reads still pass. Its own test binary: the
//! pressure level is process-wide.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use axum::body::Body;
use axum::http::{Request, StatusCode};
use konyok_memguard::PressureLevel;
use konyok_memguard::pressure::{self, ManualPressure, Monitor};
use konyok_runtime::{MemoryManager, ModelRegistry, RegistryConfig};
use konyok_server::{AppState, config::ServerOptions, router};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tower::ServiceExt;

async fn call(state: &AppState, method: &str, path: &str) -> (StatusCode, bool, String) {
    let req = Request::builder()
        .method(method)
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(
            r#"{"model":"none","messages":[{"role":"user","content":"hi"}]}"#,
        ))
        .unwrap();
    let r = router(state.clone()).oneshot(req).await.unwrap();
    let s = r.status();
    let retry = r.headers().contains_key("retry-after");
    let b = axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap();
    (s, retry, String::from_utf8_lossy(&b).into_owned())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[allow(clippy::await_holding_lock)]
async fn critical_pressure_refuses_new_requests_with_503() {
    let _g = pressure::test_lock();
    let reg = ModelRegistry::new(
        RegistryConfig::from_toml("[budgets_mib]\nhost = 64\n").unwrap(),
        MemoryManager::new(),
    )
    .unwrap();
    let state = AppState::with_options(Arc::new(reg), ServerOptions::default()).unwrap();
    let (s, _, b) = call(&state, "POST", "/v1/chat/completions").await;
    assert_eq!(s, StatusCode::NOT_FOUND, "{b}");

    let src = Arc::new(ManualPressure::default());
    let mon = Monitor::spawn(
        src.clone(),
        Duration::from_millis(5),
        Duration::from_secs(60),
    )
    .unwrap();
    src.set(PressureLevel::Critical);
    let t0 = Instant::now();
    while pressure::level() != PressureLevel::Critical && t0.elapsed() < Duration::from_secs(5) {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let (s, retry, b) = call(&state, "POST", "/v1/chat/completions").await;
    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{b}");
    assert!(retry, "Retry-After");
    assert!(b.contains("memory pressure is critical"), "{b}");
    let (s, _, b) = call(&state, "GET", "/v1/models").await;
    assert_eq!(s, StatusCode::OK, "{b}");
    let (s, _, _) = call(&state, "GET", "/status").await;
    assert_eq!(s, StatusCode::OK);

    src.set(PressureLevel::Normal);
    while pressure::level() != PressureLevel::Normal && t0.elapsed() < Duration::from_secs(10) {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    drop(mon);
    let (s, _, _) = call(&state, "POST", "/v1/chat/completions").await;
    assert_eq!(s, StatusCode::NOT_FOUND);
}
