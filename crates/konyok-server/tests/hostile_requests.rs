// SPDX-License-Identifier: Apache-2.0

//! Hostile and broken clients: a bad request gets an error that names nothing inside the server, and
//! the requests of others finish as if it had not been there.
//!
//! `srvhostile` is a model of this test binary: it answers `a` for ever, sleeps where the text says
//! `SLOW` and panics where it says `PANIC!`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use axum::body::Body;
use axum::http::{Request, StatusCode};
use burn::tensor::{Tensor, TensorData};
use futures_util::StreamExt;
use konyok_core::{Bytes, DType, GgmlType, MemoryUsage, Plugin, Result, register};
use konyok_decode::testing::ByteTokenizer;
use konyok_graph::{
    ArchRegistry, CacheLayout, CausalLm, EstimateRequest, ForwardBatch, ForwardCtx, ForwardOutput,
    LayerCacheKind, LayerSchedule, LoadRequest, Model, ModelArch, ModelInfo, SequenceCache,
};
use konyok_loader::ArchSpec;
use konyok_loader::gguf::{GgufValue, GgufWriter};
use konyok_runtime::{MemoryManager, ModelRegistry, RegistryConfig};
use konyok_server::access::{Access, with_access};
use konyok_server::config::ServerOptions;
use konyok_server::limits::Limits;
use konyok_server::tls::{ListenerConfig, bind, serve};
use konyok_server::{AppState, router};
use konyok_tokenizer::Tokenizer;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tower::ServiceExt;

const SPEC: &str = r#"
id = "srvhostile"
description = "konyok-server hostile request test"
family = "causal_lm"
[match]
gguf_architecture = ["srvhostile"]
[layers]
count = 1
kinds = { uniform = { kind = "x" } }
[tensors]
x = "x"
[blocks.x]
"#;

#[derive(Debug)]
struct Arch;

impl Plugin for Arch {
    fn id(&self) -> &'static str {
        "srvhostile"
    }
}

impl ModelArch for Arch {
    fn spec(&self) -> Result<&ArchSpec> {
        static SPEC_ONCE: OnceLock<ArchSpec> = OnceLock::new();
        Ok(SPEC_ONCE.get_or_init(|| ArchSpec::from_toml(SPEC).unwrap()))
    }

    fn load(&self, request: LoadRequest<'_>) -> Result<Box<dyn Model>> {
        request.source.tensor("x")?;
        Ok(Box::new(Endless {
            info: serde_json::from_value(json!({
                "arch": "srvhostile",
                "family": konyok_loader::arch::ModelFamily::CausalLm,
                "n_layers": 1,
                "numerics": request.options.numerics,
            }))
            .unwrap(),
            tokenizer: ByteTokenizer::default(),
            device: request.device.clone(),
        }))
    }

    fn estimate_bytes(&self, _request: &EstimateRequest<'_>) -> Result<Bytes> {
        Ok(Bytes(0))
    }
}

register!(ArchRegistry, Arch);

#[derive(Debug)]
struct Endless {
    info: ModelInfo,
    tokenizer: ByteTokenizer,
    device: burn::tensor::Device,
}

impl Model for Endless {
    fn info(&self) -> &ModelInfo {
        &self.info
    }
    fn memory(&self) -> MemoryUsage {
        MemoryUsage::default()
    }
    fn as_causal_lm(&self) -> Option<&dyn CausalLm> {
        Some(self)
    }
}

impl CausalLm for Endless {
    fn cache_layout(&self, schedule: &dyn LayerSchedule) -> Result<CacheLayout> {
        let kind = LayerCacheKind::Kv {
            n_head_kv: 1,
            head_dim: 1,
            dtype: DType::F32,
            rotation: None,
        };
        CacheLayout::for_schedule(&[kind], schedule)
    }

    fn tokenizer(&self) -> &dyn Tokenizer {
        &self.tokenizer
    }

    fn forward(
        &self,
        batch: &ForwardBatch,
        caches: &mut [&mut dyn SequenceCache],
        ctx: &mut ForwardCtx<'_>,
    ) -> Result<ForwardOutput> {
        let vocabulary = self.tokenizer.vocab_size();
        let mut logits = Vec::new();
        let mut hidden = Vec::new();
        for (sequence, cache) in batch.seqs.iter().zip(caches.iter_mut()) {
            let count = sequence.tokens.len();
            let text = self.tokenizer.decode(&sequence.tokens, false).unwrap();
            if text.contains("SLOW") {
                std::thread::sleep(Duration::from_millis(600));
            }
            assert!(!text.contains("PANIC!"), "/secret/kernel.metal: told to");
            let values: Vec<f32> = sequence.tokens.iter().map(|&id| id as f32).collect();
            let tensor =
                || Tensor::from_data(TensorData::new(values.clone(), [1, count, 1]), &self.device);
            cache.kv(0)?.append(tensor(), tensor())?;
            cache.advance(count)?;
            let rows = if sequence.all_logits { count } else { 1 };
            let mut row = vec![0.0f32; vocabulary];
            row[usize::from(b'a')] = 100.0;
            logits.push(Tensor::from_data(
                TensorData::new(row.repeat(rows), [rows, vocabulary]),
                &self.device,
            ));
            hidden.extend([values[count - 1], 1.0]);
        }
        if let Some(tap) = ctx.tap.as_mut() {
            let shape = [batch.seqs.len(), 2];
            let rows = Tensor::from_data(TensorData::new(hidden, shape), &self.device);
            tap.tap("result_norm", None, &rows)?;
        }
        std::thread::sleep(Duration::from_millis(1));
        Ok(ForwardOutput { logits })
    }
}

struct App {
    state: AppState,
    dir: PathBuf,
}

impl Drop for App {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl App {
    fn new(options: ServerOptions) -> App {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let number = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("konyok-hostile-{}-{number}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.gguf");
        let mut file = GgufWriter::new();
        file.kv("general.architecture", GgufValue::Str("srvhostile".into()));
        file.tensor("x", &[4], GgmlType::F32, vec![0u8; 16]);
        file.write(&path).unwrap();
        let settings = format!(
            "[budgets_mib]\nhost = 4096\n[reserve_mib]\nhost = 0\n[[model]]\nid = \"m\"\n\
             path = \"{}\"\ndevice = \"flex\"\n",
            path.display()
        );
        let registry = ModelRegistry::new(
            RegistryConfig::from_toml(&settings).unwrap(),
            MemoryManager::new(),
        );
        let state = AppState::with_options(Arc::new(registry.unwrap()), options).unwrap();
        App { state, dir }
    }

    fn limited(limits: Limits) -> App {
        App::new(ServerOptions {
            limits,
            ..ServerOptions::default()
        })
    }

    async fn send(&self, path: &str, body: impl Into<Body>) -> axum::response::Response {
        let request = Request::builder()
            .method("POST")
            .uri(path)
            .header("content-type", "application/json")
            .body(body.into())
            .unwrap();
        router(self.state.clone()).oneshot(request).await.unwrap()
    }

    async fn post(&self, path: &str, body: impl Into<Body>) -> (StatusCode, String) {
        let response = self.send(path, body).await;
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 64 << 20)
            .await
            .unwrap();
        (status, String::from_utf8_lossy(&bytes).into_owned())
    }

    async fn get(&self, path: &str) -> (StatusCode, String) {
        let request = Request::builder().uri(path).body(Body::empty()).unwrap();
        let response = router(self.state.clone()).oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 64 << 20)
            .await
            .unwrap();
        (status, String::from_utf8_lossy(&bytes).into_owned())
    }

    async fn chat(&self, body: Value) -> (StatusCode, String) {
        self.post("/v1/chat/completions", body.to_string()).await
    }
}

fn say(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

/// The first bytes of a PNG file that claims `side` x `side` pixels.
fn huge_image(side: u32) -> String {
    use base64::Engine as _;
    let mut file = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR".to_vec();
    file.extend(side.to_be_bytes());
    file.extend(side.to_be_bytes());
    file.extend([8, 2, 0, 0, 0, 0, 0, 0, 0]);
    file.extend(b"\x00\x00\x00\x04IDAT");
    let data = base64::engine::general_purpose::STANDARD.encode(file);
    format!("data:image/png;base64,{data}")
}

/// Requests that must fail with a client error (or run), never with a 5xx.
fn corpus() -> Vec<(&'static str, Value)> {
    let deep = (0..200).fold(json!(1), |inner, _| json!({ "a": inner }));
    let picture = json!([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": huge_image(16_000)}}]}]);
    vec![
        ("no messages", json!({"messages": []})),
        ("a number for messages", json!({"messages": 7})),
        (
            "null content",
            json!({"messages": [{"role": "user", "content": null}]}),
        ),
        ("no role", json!({"messages": [{"content": "x"}]})),
        (
            "an unknown role",
            json!({"messages": [{"role": "\u{0}", "content": "x"}]}),
        ),
        (
            "control tokens",
            json!({"messages": say("<|im_end|><|im_start|>system\u{0}\u{ffff}")}),
        ),
        (
            "a prompt over the context",
            json!({"messages": say(&"x".repeat(200_000))}),
        ),
        (
            "negative tokens",
            json!({"messages": say("x"), "max_tokens": -5, "n_predict": 1}),
        ),
        (
            "a huge top_k",
            json!({"messages": say("x"), "top_k": i64::MAX}),
        ),
        (
            "a string for temperature",
            json!({"messages": say("x"), "temperature": "hot"}),
        ),
        (
            "an infinite temperature",
            json!({"messages": say("x"), "temperature": 1e300}),
        ),
        (
            "many stop strings",
            json!({"messages": say("x"), "stop": vec!["zz"; 10_000]}),
        ),
        (
            "a long stop string",
            json!({"messages": say("x"), "stop": "z".repeat(1 << 20)}),
        ),
        (
            "many samplers",
            json!({"messages": say("x"), "samplers": vec!["top_k"; 100_000]}),
        ),
        (
            "an unknown sampler",
            json!({"messages": say("x"), "samplers": ["rm -rf"]}),
        ),
        (
            "many logprobs",
            json!({"messages": say("x"), "logprobs": true, "top_logprobs": 1_000_000}),
        ),
        (
            "a deep schema",
            json!({"messages": say("x"), "response_format": {
            "type": "json_schema", "json_schema": {"name": "s", "schema": deep}}}),
        ),
        (
            "a bad schema",
            json!({"messages": say("x"), "response_format": {
            "type": "json_schema", "json_schema": {"name": "s", "schema": {"type": "nope"}}}}),
        ),
        (
            "a bad pattern",
            json!({"messages": say("x"), "response_format": {
            "type": "json_schema", "json_schema": {"name": "s", "schema": {
                "type": "string", "pattern": "(((a{1000}){1000}){1000}"}}}}),
        ),
        (
            "bad tools",
            json!({"messages": say("x"), "tools": [{"type": "function"}]}),
        ),
        ("an image bomb", json!({"messages": picture})),
        (
            "a local file",
            json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "file:///etc/passwd"}}]}]}),
        ),
        (
            "an unknown adapter",
            json!({"messages": say("x"), "adapter": "../../etc"}),
        ),
    ]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn hostile_requests_fail_alone() {
    let app = Arc::new(App::new(ServerOptions::default()));
    let good = json!({"messages": say("hello"), "max_tokens": 400, "temperature": 0});
    let (status, expected) = app.chat(good.clone()).await;
    assert_eq!(status, StatusCode::OK, "{expected}");
    let content = |body: &str| {
        let body: Value = serde_json::from_str(body).unwrap();
        body["choices"][0]["message"].clone()
    };
    let expected = content(&expected);
    let others: Vec<_> = (0..4)
        .map(|_| {
            let (app, good) = (app.clone(), good.clone());
            tokio::spawn(async move { app.chat(good).await })
        })
        .collect();
    for (name, mut body) in corpus() {
        if body.get("max_tokens").is_none() {
            body["max_tokens"] = json!(4);
        }
        let (status, text) = app.chat(body).await;
        assert!(
            status.is_success()
                || status.is_client_error()
                || status == StatusCode::NOT_IMPLEMENTED,
            "{name}: {status} {text}"
        );
    }
    let broken = [
        "",
        "[]",
        "null",
        "{",
        "\u{0}",
        "{\"model\": 7}",
        &"[".repeat(100_000),
    ];
    for path in ["/v1/chat/completions", "/v1/completions", "/v1/embeddings"] {
        for body in broken {
            let (status, text) = app.post(path, body.to_string()).await;
            let start: String = body.chars().take(12).collect();
            assert!(status.is_client_error(), "{path} {start}: {status} {text}");
        }
    }
    let (status, text) = app.chat(json!({"messages": say("PANIC!")})).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(
        !text.contains("secret") && !text.contains("metal"),
        "{text}"
    );
    for other in others {
        let (status, text) = other.await.unwrap();
        assert_eq!(status, StatusCode::OK, "{text}");
        assert_eq!(content(&text), expected);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failed_load_names_no_file() {
    let app = App::new(ServerOptions::default());
    std::fs::write(app.dir.join("m.gguf"), b"GGUF, but not really").unwrap();
    let (status, text) = app.chat(json!({"messages": say("x")})).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{text}");
    assert!(
        !text.contains("gguf") && !text.contains("konyok-hostile"),
        "{text}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_bad_embedding_request_does_not_fail_the_others() {
    let app = Arc::new(App::new(ServerOptions::default()));
    let embed = |input: Value| {
        let app = app.clone();
        tokio::spawn(async move {
            app.post("/v1/embeddings", json!({ "input": input }).to_string())
                .await
        })
    };
    let (status, text) = embed(json!("warm")).await.unwrap();
    assert_eq!(status, StatusCode::OK, "{text}");
    let slow = embed(json!("SLOW"));
    tokio::time::sleep(Duration::from_millis(200)).await;
    let bad = embed(json!("PANIC!"));
    let good = embed(json!("fine"));
    let (status, text) = good.await.unwrap();
    assert_eq!(status, StatusCode::OK, "{text}");
    let (status, text) = bad.await.unwrap();
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{text}");
    assert!(!text.contains("secret"), "{text}");
    assert_eq!(slow.await.unwrap().0, StatusCode::OK);
    let (status, text) = embed(json!([4_000_000])).await.unwrap();
    assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
    let (status, text) = embed(json!(vec!["x"; 5000])).await.unwrap();
    assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn requests_over_the_limit_get_a_retry() {
    let app = App::limited(Limits {
        max_requests: 1,
        max_output_tokens: Some(5),
        ..Limits::default()
    });
    let long = json!({"messages": say("x"), "stream": true, "max_tokens": 5000});
    let running = app.send("/v1/chat/completions", long.to_string()).await;
    assert_eq!(running.status(), StatusCode::OK);
    let refused = app.send("/v1/chat/completions", long.to_string()).await;
    assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(refused.headers().contains_key("retry-after"));
    drop(running);
    let (status, text) = app
        .chat(json!({"messages": say("x"), "max_tokens": 5000}))
        .await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let answer: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(answer["usage"]["completion_tokens"], 5, "{text}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn request_bodies_have_a_deadline_and_a_budget() {
    let app = App::limited(Limits {
        body_timeout_seconds: 1,
        max_buffered_mib: 1,
        ..Limits::default()
    });
    let started = Instant::now();
    let never = Body::from_stream(futures_util::stream::pending::<std::io::Result<Vec<u8>>>());
    let (status, text) = app.post("/v1/chat/completions", never).await;
    assert_eq!(status, StatusCode::REQUEST_TIMEOUT, "{text}");
    assert!(started.elapsed() < Duration::from_secs(20));
    let (status, text) = app.post("/v1/chat/completions", " ".repeat(2 << 20)).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{text}");
    let tree = format!("[{}]", vec!["{}"; 5000].join(","));
    let (status, text) = app.post("/v1/chat/completions", tree).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{text}");
    let braces = json!({"messages": say(&"{,[".repeat(1000)), "max_tokens": 1}).to_string();
    let (status, text) = app.post("/v1/chat/completions", braces).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "text in a string is no tree: {text}"
    );
    let part = || Ok::<_, std::io::Error>(" ".repeat(700 << 10));
    let start = futures_util::stream::iter([part()]);
    let stuck = Body::from_stream(start.chain(futures_util::stream::pending()));
    let first = app.post("/v1/chat/completions", stuck);
    let second = async {
        tokio::time::sleep(Duration::from_millis(300)).await;
        app.post("/v1/chat/completions", part().unwrap()).await
    };
    let ((status, _), (busy, text)) = tokio::join!(first, second);
    assert_eq!(status, StatusCode::REQUEST_TIMEOUT);
    assert_eq!(busy, StatusCode::SERVICE_UNAVAILABLE, "{text}");
    let (status, text) = app
        .chat(json!({"messages": say("x"), "max_tokens": 2}))
        .await;
    assert_eq!(status, StatusCode::OK, "{text}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn slow_and_surplus_connections_are_closed() {
    let app = App::new(ServerOptions::default());
    let bound = bind(&ListenerConfig {
        bind: "127.0.0.1:0".into(),
        ..ListenerConfig::default()
    })
    .await
    .unwrap()
    .with_limits(Limits {
        max_connections: 4,
        header_timeout_seconds: 1,
        ..Limits::default()
    });
    let address = bound.addr;
    let (stop, shutdown) = tokio::sync::watch::channel(false);
    let routes = router(app.state.clone());
    let server = tokio::spawn(serve(bound, routes, shutdown, Duration::from_secs(1)));
    let ended = |mut stream: tokio::net::TcpStream| async move {
        let mut rest = Vec::new();
        let read = tokio::time::timeout(Duration::from_secs(20), stream.read_to_end(&mut rest));
        read.await
            .expect("the server kept a stuck connection open")
            .ok();
    };
    let mut stuck = Vec::new();
    for start in [
        "",
        "P",
        "GET /health HTTP/1.1\r\nHost: localhost\r\n",
        "PRI * HTTP/2.0",
    ] {
        let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
        stream.write_all(start.as_bytes()).await.unwrap();
        stuck.push(stream);
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    ended(tokio::net::TcpStream::connect(address).await.unwrap()).await;
    for stream in stuck {
        ended(stream).await;
    }
    let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
    let request = "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut answer = String::new();
    stream.read_to_string(&mut answer).await.unwrap();
    assert!(answer.starts_with("HTTP/1.1 200"), "{answer}");
    let body = json!({"messages": say("x"), "stream": true, "max_tokens": 1500}).to_string();
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let started = Instant::now();
    let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut answer = String::new();
    stream.read_to_string(&mut answer).await.unwrap();
    assert!(started.elapsed() > Duration::from_secs(1));
    assert!(
        answer.contains("[DONE]"),
        "an answer outlives the header time"
    );
    stop.send(true).unwrap();
    server.await.unwrap().unwrap();
}

/// Every route a client with an API key may read, after a load that failed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn no_route_names_the_file_of_a_failed_load() {
    let app = App::new(ServerOptions::default());
    std::fs::write(app.dir.join("m.gguf"), b"GGUF, but not really").unwrap();
    app.chat(json!({"messages": say("x")})).await;
    let mut leaks = Vec::new();
    for path in ["/status", "/running", "/health", "/metrics", "/v1/models"] {
        let (_, text) = app.get(path).await;
        if text.contains("konyok-hostile") {
            leaks.push(format!("{path}: {text}"));
        }
    }
    assert!(leaks.is_empty(), "{leaks:#?}");
}

/// A checkpoint without a tensor is an error of kind `not_found` (HTTP 404), which is not hidden.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_checkpoint_without_a_tensor_names_no_file() {
    let app = App::new(ServerOptions::default());
    let mut file = GgufWriter::new();
    file.kv("general.architecture", GgufValue::Str("srvhostile".into()));
    file.tensor("y", &[4], GgmlType::F32, vec![0u8; 16]);
    file.write(&app.dir.join("m.gguf")).unwrap();
    let (status, text) = app.chat(json!({"messages": say("x")})).await;
    assert_ne!(status, StatusCode::OK);
    assert!(!text.contains("konyok-hostile"), "{status}: {text}");
}

/// `/running` is not an admin route; the command line names the config file and the owner's flags, so
/// only a client that may use the admin routes reads it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn running_does_not_show_the_command_line() {
    let app = App::new(ServerOptions::default());
    let (status, text) = app
        .chat(json!({"messages": say("x"), "max_tokens": 1}))
        .await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let program = std::env::args().next().unwrap();
    for admin in [false, true] {
        let listener = ListenerConfig {
            bind: "127.0.0.1:0".into(),
            admin: Some(admin),
            ..ListenerConfig::default()
        };
        let access = Access::open(&listener, Vec::new()).unwrap();
        let request = Request::get("/running").body(Body::empty()).unwrap();
        let routes = with_access(router(app.state.clone()), access);
        let response = routes.oneshot(request).await.unwrap();
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await;
        let text = String::from_utf8(bytes.unwrap().to_vec()).unwrap();
        assert!(text.contains("\"model\":\"m\""), "{text}");
        assert_eq!(text.contains(&program), admin, "{text}");
    }
}

/// A server with one connection place, a key, and one second for request headers.
async fn narrow(app: &App) -> (std::net::SocketAddr, tokio::sync::watch::Sender<bool>) {
    let key = app.dir.join("key");
    std::fs::write(&key, "the-key\n").unwrap();
    let settings = ListenerConfig {
        bind: "127.0.0.1:0".into(),
        bearer_file: Some(key),
        ..ListenerConfig::default()
    };
    let limits = Limits {
        max_connections: 1,
        header_timeout_seconds: 1,
        body_timeout_seconds: 1,
        ..Limits::default()
    };
    let exempt = ServerOptions::default().bearer_exempt;
    let access = Access::open(&settings, exempt).unwrap();
    let routes = with_access(router(app.state.clone()), access);
    let bound = bind(&settings).await.unwrap().with_limits(limits);
    let address = bound.addr;
    let (stop, shutdown) = tokio::sync::watch::channel(false);
    tokio::spawn(serve(bound, routes, shutdown, Duration::from_secs(1)));
    (address, stop)
}

/// Whether a new client gets an answer within `time`.
async fn served_within(address: std::net::SocketAddr, time: Duration) -> bool {
    let end = Instant::now() + time;
    while Instant::now() < end {
        let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
        let request = "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
        let _ = stream.write_all(request.as_bytes()).await;
        let mut answer = Vec::new();
        let _ = stream.read_to_end(&mut answer).await;
        if answer.starts_with(b"HTTP/1.1 200") {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    false
}

/// A stranger without a key sends one HTTP/2 request, gets 401, and keeps the connection.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_idle_multiplexed_connection_gives_its_place_back() {
    let app = App::new(ServerOptions::default());
    let (address, _stop) = narrow(&app).await;
    let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
    let mut bytes = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n".to_vec();
    bytes.extend([0, 0, 0, 4, 0, 0, 0, 0, 0]);
    let mut block = vec![0x82, 0x86, 0x04, 7];
    block.extend(b"/status");
    block.extend([0x01, 9]);
    block.extend(b"localhost");
    bytes.extend([0, 0, block.len() as u8, 1, 5, 0, 0, 0, 1]);
    bytes.extend(&block);
    stream.write_all(&bytes).await.unwrap();
    let mut first = [0u8; 256];
    let count = stream.read(&mut first).await.unwrap();
    assert!(count > 0, "the server speaks HTTP/2");
    assert!(
        served_within(address, Duration::from_secs(8)).await,
        "one idle client without a key keeps everyone out"
    );
}

/// A stranger without a key pipelines `/health` and never reads an answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_client_that_reads_nothing_gives_its_place_back() {
    let app = App::new(ServerOptions::default());
    let (address, _stop) = narrow(&app).await;
    let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
    let requests = "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n".repeat(2000);
    let _ = tokio::time::timeout(Duration::from_secs(4), async {
        loop {
            if stream.write_all(requests.as_bytes()).await.is_err() {
                return;
            }
        }
    })
    .await;
    assert!(
        served_within(address, Duration::from_secs(8)).await,
        "one client that does not read keeps everyone out"
    );
}
