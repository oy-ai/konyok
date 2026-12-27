// SPDX-License-Identifier: Apache-2.0

//! Who may use a listener (`konyok_server::access`): a listener off the local machine asks for an
//! API key and serves no admin routes, a loopback listener answers everything, and a config that
//! would let strangers in is refused.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use konyok_runtime::{MemoryManager, ModelRegistry, RegistryConfig};
use konyok_server::access::{Access, Exposure, with_access};
use konyok_server::config::{ServeConfig, ServerOptions};
use konyok_server::tls::{ListenerConfig, TlsConfig};
use konyok_server::{AppState, ListenerAddress, router};
use std::path::PathBuf;
use std::sync::Arc;
use tower::ServiceExt;

const PUBLIC: &str = "192.0.2.4:8080";
const LOCAL: &str = "127.0.0.1:8080";
const ADMIN: [(&str, &str); 7] = [
    ("GET", "/unload"),
    ("POST", "/api/models/unload"),
    ("POST", "/api/models/unload/m"),
    ("POST", "/admin/models/m/load"),
    ("POST", "/admin/models/m/unload"),
    ("GET", "/upstream/m/health"),
    ("POST", "/upstream/m/slots/0"),
];

struct Keys(PathBuf);

impl Keys {
    fn new(tag: &str) -> Keys {
        let name = format!("konyok-frontdoor-{}-{tag}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("user"), "user-key\nnext-key\n").unwrap();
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

fn opened(settings: &ListenerConfig, insecure_open: Exposure) -> ListenerConfig {
    ListenerConfig {
        insecure_open,
        ..settings.clone()
    }
}

fn served(settings: &ListenerConfig) -> Router {
    let access = Access::open(settings, vec!["/health".into()]).unwrap();
    with_access(app(), access).layer(axum::Extension(ListenerAddress(
        settings.bind.parse().unwrap(),
    )))
}

async fn status(router: &Router, method: &str, path: &str, key: Option<&str>) -> StatusCode {
    let mut request = Request::builder().method(method).uri(path);
    if let Some(key) = key {
        request = request.header("authorization", format!("Bearer {key}"));
    }
    let request = request.body(Body::empty()).unwrap();
    router.clone().oneshot(request).await.unwrap().status()
}

#[tokio::test]
async fn a_public_listener_asks_for_a_key() {
    let keys = Keys::new("asks");
    let settings = ListenerConfig {
        bearer_file: keys.file("user"),
        ..listener(PUBLIC)
    };
    let router = served(&settings);
    for path in ["/v1/models", "/status", "/running", "/metrics", "/unload"] {
        for key in [None, Some("wrong")] {
            let got = status(&router, "GET", path, key).await;
            assert_eq!(got, StatusCode::UNAUTHORIZED, "{path}");
        }
    }
    for key in ["user-key", "next-key"] {
        let got = status(&router, "GET", "/v1/models", Some(key)).await;
        assert_eq!(got, StatusCode::OK, "{key}");
    }
    assert_eq!(
        status(&router, "GET", "/health", None).await,
        StatusCode::OK
    );
}

#[tokio::test]
async fn a_public_listener_serves_no_admin_route() {
    let keys = Keys::new("admin");
    let settings = ListenerConfig {
        bearer_file: keys.file("user"),
        ..listener(PUBLIC)
    };
    let router = served(&settings);
    let open = served(&opened(&listener(PUBLIC), Exposure::Api));
    for (method, path) in ADMIN {
        let got = status(&router, method, path, Some("user-key")).await;
        assert_eq!(got, StatusCode::FORBIDDEN, "{method} {path}");
        let got = status(&open, method, path, None).await;
        assert_eq!(got, StatusCode::FORBIDDEN, "{method} {path}");
    }
}

#[tokio::test]
async fn an_admin_key_opens_the_admin_routes() {
    let keys = Keys::new("admin-key");
    let settings = ListenerConfig {
        bearer_file: keys.file("user"),
        admin_bearer_file: keys.file("admin"),
        ..listener(PUBLIC)
    };
    let router = served(&settings);
    for (method, path) in ADMIN {
        let got = status(&router, method, path, Some("admin-key")).await;
        assert_ne!(got, StatusCode::FORBIDDEN, "{method} {path}");
        assert_ne!(got, StatusCode::UNAUTHORIZED, "{method} {path}");
        let got = status(&router, method, path, Some("user-key")).await;
        assert_eq!(got, StatusCode::FORBIDDEN, "{method} {path}");
        let got = status(&router, method, path, None).await;
        assert_eq!(got, StatusCode::UNAUTHORIZED, "{method} {path}");
    }
    let got = status(&router, "GET", "/v1/models", Some("admin-key")).await;
    assert_eq!(got, StatusCode::OK);
}

#[tokio::test]
async fn a_local_listener_answers_everything_unless_told_otherwise() {
    let router = served(&listener(LOCAL));
    assert_eq!(
        status(&router, "GET", "/unload", None).await,
        StatusCode::OK
    );
    assert_eq!(
        status(&router, "GET", "/v1/models", None).await,
        StatusCode::OK
    );
    let behind_a_proxy = ListenerConfig {
        admin: Some(false),
        ..listener(LOCAL)
    };
    let router = served(&behind_a_proxy);
    assert_eq!(
        status(&router, "GET", "/unload", None).await,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        status(&router, "GET", "/v1/models", None).await,
        StatusCode::OK
    );
}

#[tokio::test]
async fn the_admin_routes_are_closed_without_the_access_layer_too() {
    let public = app().layer(axum::Extension(ListenerAddress(PUBLIC.parse().unwrap())));
    let local = app().layer(axum::Extension(ListenerAddress(LOCAL.parse().unwrap())));
    assert_eq!(
        status(&public, "GET", "/unload", None).await,
        StatusCode::FORBIDDEN
    );
    assert_eq!(status(&local, "GET", "/unload", None).await, StatusCode::OK);
    assert_eq!(status(&app(), "GET", "/unload", None).await, StatusCode::OK);
}

#[tokio::test]
async fn report_only_lets_clients_without_a_key_pass() {
    let keys = Keys::new("report");
    let settings = ListenerConfig {
        bearer_file: keys.file("user"),
        bearer_report_only: true,
        ..listener(PUBLIC)
    };
    assert!(settings.check().is_err());
    let router = served(&opened(&settings, Exposure::Api));
    for key in [None, Some("wrong"), Some("user-key")] {
        let got = status(&router, "GET", "/v1/models", key).await;
        assert_eq!(got, StatusCode::OK, "{key:?}");
        let got = status(&router, "GET", "/unload", key).await;
        assert_eq!(got, StatusCode::FORBIDDEN, "{key:?}");
    }
    let router = served(&opened(&settings, Exposure::All));
    assert_eq!(
        status(&router, "GET", "/unload", None).await,
        StatusCode::OK
    );
}

#[test]
fn a_listener_open_to_strangers_is_refused() {
    let tls = |client_ca: Option<&str>| {
        Some(TlsConfig {
            cert: "/tls/server.crt".into(),
            key: "/tls/server.key".into(),
            client_ca: client_ca.map(PathBuf::from),
        })
    };
    for bind in [PUBLIC, "0.0.0.0:8080", "[::]:8080"] {
        let open = listener(bind);
        assert!(open.check().is_err(), "{bind}");
        assert!(opened(&open, Exposure::Api).check().is_ok(), "{bind}");
        let encrypted = ListenerConfig {
            tls: tls(None),
            ..open.clone()
        };
        assert!(encrypted.check().is_err(), "{bind}");
        let certified = ListenerConfig {
            tls: tls(Some("/tls/ca.crt")),
            ..open.clone()
        };
        assert!(certified.check().is_ok(), "{bind}");
        let keyed = ListenerConfig {
            bearer_file: Some("/keys".into()),
            ..open.clone()
        };
        assert!(keyed.check().is_ok(), "{bind}");
        let admin = ListenerConfig {
            admin: Some(true),
            ..keyed.clone()
        };
        assert!(admin.check().is_err(), "{bind}");
        assert!(opened(&admin, Exposure::All).check().is_ok(), "{bind}");
        let contradiction = ListenerConfig {
            admin: Some(false),
            admin_bearer_file: Some("/keys".into()),
            ..keyed
        };
        assert!(
            opened(&contradiction, Exposure::All).check().is_err(),
            "{bind}"
        );
    }
    assert!(listener(LOCAL).check().is_ok());
    assert!(listener("[::1]:8080").check().is_ok());
}

#[test]
fn the_listener_keys_parse() {
    let settings = ServeConfig::from_toml(
        "[server.limits]\nmax_requests = 3\n\
         [[listener]]\nbind = \"127.0.0.1:8080\"\n\
         [[listener]]\nbind = \"0.0.0.0:8080\"\nbearer_file = \"/a\"\nadmin_bearer_file = \"/b\"\n\
         bearer_report_only = true\n\
         [[listener]]\nbind = \"[::]:8080\"\ninsecure_open = \"all\"\n",
    )
    .unwrap();
    assert_eq!(settings.server.limits.max_requests, 3);
    assert_eq!(settings.listeners[0], listener("127.0.0.1:8080"));
    assert!(settings.listeners[1].bearer_report_only);
    assert_eq!(settings.listeners[1].admin, None);
    assert_eq!(settings.listeners[1].insecure_open, Exposure::Closed);
    assert_eq!(settings.listeners[2].insecure_open, Exposure::All);
}
