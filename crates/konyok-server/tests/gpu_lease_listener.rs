// SPDX-License-Identifier: Apache-2.0

//! The GPU lease over a real listener: a client on this machine takes the lease and every other
//! peer gets refused, and no header can make a stranger look local.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use konyok_runtime::{MemoryManager, ModelRegistry, RegistryConfig};
use konyok_server::access::{Access, Exposure, with_access};
use konyok_server::config::ServerOptions;
use konyok_server::tls::{ListenerConfig, bind, serve};
use konyok_server::{AppState, router};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tower::ServiceExt;

/// A state without models: the lease only queues requests, it needs no model.
fn state() -> AppState {
    let registry = ModelRegistry::new(RegistryConfig::default(), MemoryManager::new()).unwrap();
    AppState::with_options(Arc::new(registry), ServerOptions::default()).unwrap()
}

/// A server bound to `settings` and serving `routes`; it stops once the value is dropped.
struct Server {
    address: std::net::SocketAddr,
    stop: tokio::sync::watch::Sender<bool>,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.stop.send(true);
    }
}

async fn serve_on(settings: ListenerConfig, routes: Router) -> Server {
    let bound = bind(&settings).await.unwrap();
    let address = bound.addr;
    let (stop, shutdown) = tokio::sync::watch::channel(false);
    tokio::spawn(serve(bound, routes, shutdown, Duration::from_secs(1)));
    Server { address, stop }
}

/// One plain HTTP/1.1 request over TCP; returns the status code and the body.
async fn request(address: std::net::SocketAddr, method: &str, path: &str) -> (u16, String) {
    let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
    let raw = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(raw.as_bytes()).await.unwrap();
    let mut answer = Vec::new();
    stream.read_to_end(&mut answer).await.unwrap();
    let text = String::from_utf8_lossy(&answer).into_owned();
    let (head, body) = match text.split_once("\r\n\r\n") {
        Some((head, body)) => (head, body),
        None => (text.as_str(), ""),
    };
    let code = head
        .split_whitespace()
        .nth(1)
        .and_then(|value| value.parse::<u16>().ok())
        .unwrap_or(0);
    (code, body.to_string())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_client_on_this_machine_gets_the_lease() {
    let server = serve_on(
        ListenerConfig {
            bind: "127.0.0.1:0".into(),
            ..ListenerConfig::default()
        },
        router(state()),
    )
    .await;
    let address = server.address;
    let (code, body) = request(address, "POST", "/admin/gpu/lease?secs=60&wait_s=1").await;
    assert_eq!(code, 200, "{body}");
    let (code, body) = request(address, "POST", "/admin/gpu/lease?secs=60&wait_s=1").await;
    assert_eq!(code, 409, "{body}");
    let (code, body) = request(address, "DELETE", "/admin/gpu/lease").await;
    assert_eq!(code, 200, "{body}");
    let (code, body) = request(address, "POST", "/admin/gpu/lease?secs=60&wait_s=1").await;
    assert_eq!(code, 200, "{body}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn both_local_addresses_count() {
    let settings = ListenerConfig {
        bind: "[::]:0".into(),
        insecure_open: Exposure::All,
        ..ListenerConfig::default()
    };
    let access = Access::open(&settings, vec![]).unwrap();
    let routes = with_access(router(state()), access);
    let server = serve_on(settings, routes).await;
    let port = server.address.port();
    let peers = [
        (
            "127.0.0.1",
            std::net::SocketAddr::from(([127, 0, 0, 1], port)),
        ),
        (
            "::1",
            std::net::SocketAddr::from(([0, 0, 0, 0, 0, 0, 0, 1], port)),
        ),
    ];
    for (host, address) in peers {
        let (code, body) = request(address, "POST", "/admin/gpu/lease?secs=60&wait_s=1").await;
        assert_eq!(code, 200, "{host} {body}");
        let (code, body) = request(address, "DELETE", "/admin/gpu/lease").await;
        assert_eq!(code, 200, "{host} {body}");
    }
}

#[tokio::test]
async fn a_header_does_not_make_a_peer_local() {
    use axum::extract::connect_info::MockConnectInfo;
    let state = state();
    let with_peer = |method: &str, path: &str| {
        let request = Request::builder()
            .method(method)
            .uri(path)
            .header("X-Forwarded-For", "127.0.0.1")
            .header("X-Real-IP", "127.0.0.1")
            .header("Forwarded", "for=127.0.0.1")
            .body(Body::empty())
            .unwrap();
        router(state.clone())
            .layer(MockConnectInfo(std::net::SocketAddr::from((
                [192, 0, 2, 7],
                4000,
            ))))
            .oneshot(request)
    };
    let response = with_peer("POST", "/admin/gpu/lease?secs=60&wait_s=1")
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
    let response = with_peer("DELETE", "/admin/gpu/lease").await.unwrap();
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn an_unknown_peer_stays_out() {
    let state = state();
    let without_peer = |method: &str, path: &str| {
        let request = Request::builder()
            .method(method)
            .uri(path)
            .header("X-Forwarded-For", "127.0.0.1")
            .header("X-Real-IP", "127.0.0.1")
            .header("Forwarded", "for=127.0.0.1")
            .body(Body::empty())
            .unwrap();
        router(state.clone()).oneshot(request)
    };
    let response = without_peer("POST", "/admin/gpu/lease?secs=60&wait_s=1")
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
    let response = without_peer("DELETE", "/admin/gpu/lease").await.unwrap();
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
}
