// SPDX-License-Identifier: Apache-2.0

//! The `x-api-key` header as a second way to present the API key (`konyok_server::access`): a
//! listener with a key answers a client that sends the key as `x-api-key`, a wrong `Authorization`
//! stays a refusal, and an admin key works in the header too.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use konyok_runtime::{MemoryManager, ModelRegistry, RegistryConfig};
use konyok_server::access::{Access, with_access};
use konyok_server::config::ServerOptions;
use konyok_server::tls::ListenerConfig;
use konyok_server::{AppState, ListenerAddress, router};
use std::path::PathBuf;
use std::sync::Arc;
use tower::ServiceExt;

const PUBLIC: &str = "192.0.2.4:8080";

struct Keys(PathBuf);

impl Keys {
    fn new(tag: &str) -> Keys {
        let name = format!("konyok-key-header-{}-{tag}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("user"), "user-key\n").unwrap();
        std::fs::write(dir.join("admin"), "admin-key\n").unwrap();
        Keys(dir)
    }

    fn file(&self, name: &str) -> Option<PathBuf> {
        Some(self.0.join(name))
    }
}

impl Drop for Keys {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn listener(bind: &str) -> ListenerConfig {
    ListenerConfig {
        bind: bind.into(),
        ..ListenerConfig::default()
    }
}

fn app() -> Router {
    let registry = ModelRegistry::new(RegistryConfig::default(), MemoryManager::new()).unwrap();
    router(AppState::with_options(Arc::new(registry), ServerOptions::default()).unwrap())
}

fn served(settings: &ListenerConfig) -> Router {
    let access = Access::open(settings, vec!["/health".into()]).unwrap();
    with_access(app(), access).layer(axum::Extension(ListenerAddress(
        settings.bind.parse().unwrap(),
    )))
}

async fn status(router: &Router, method: &str, path: &str, headers: &[(&str, &str)]) -> StatusCode {
    let mut builder = Request::builder().method(method).uri(path);
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let request = builder.body(Body::empty()).unwrap();
    router.clone().oneshot(request).await.unwrap().status()
}

#[tokio::test]
async fn the_other_header_opens_the_listener() {
    let keys = Keys::new("other");
    let settings = ListenerConfig {
        bearer_file: keys.file("user"),
        ..listener(PUBLIC)
    };
    let router = served(&settings);
    let got = status(&router, "GET", "/v1/models", &[("x-api-key", "user-key")]).await;
    assert_eq!(got, StatusCode::OK);
    let got = status(&router, "GET", "/v1/models", &[("x-api-key", "wrong")]).await;
    assert_eq!(got, StatusCode::UNAUTHORIZED);
    let got = status(&router, "GET", "/v1/models", &[("x-api-key", "")]).await;
    assert_eq!(got, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn the_authorization_header_goes_first() {
    let keys = Keys::new("first");
    let settings = ListenerConfig {
        bearer_file: keys.file("user"),
        ..listener(PUBLIC)
    };
    let router = served(&settings);
    let got = status(
        &router,
        "GET",
        "/v1/models",
        &[("authorization", "Bearer wrong"), ("x-api-key", "user-key")],
    )
    .await;
    assert_eq!(got, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn an_admin_key_works_in_it() {
    let keys = Keys::new("admin");
    let settings = ListenerConfig {
        bearer_file: keys.file("user"),
        admin_bearer_file: keys.file("admin"),
        ..listener(PUBLIC)
    };
    let router = served(&settings);
    let got = status(
        &router,
        "POST",
        "/api/models/unload/m",
        &[("x-api-key", "admin-key")],
    )
    .await;
    assert_ne!(got, StatusCode::UNAUTHORIZED);
    assert_ne!(got, StatusCode::FORBIDDEN);
    let got = status(
        &router,
        "POST",
        "/api/models/unload/m",
        &[("x-api-key", "user-key")],
    )
    .await;
    assert_eq!(got, StatusCode::FORBIDDEN);
}
