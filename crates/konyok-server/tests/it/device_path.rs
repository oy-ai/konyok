// SPDX-License-Identifier: Apache-2.0

//! M3 W5-08: a model that decodes on its own device ([`CausalLm::device`]) is served through the
//! model's worker and its scheduler (`konyok_cache::device::run`, one request at a time); the
//! server's direct path is gone.
//!
//! `srvdev` is a real `ModelArch` registered in this test binary only: a tiny GGUF, a `CausalLm`
//! whose batched `forward` always fails (so a request that does not take the device path fails),
//! and a mock [`DeviceDecode`] that answers the byte `a` after every position. The mock records
//! its calls, so a test sees whether a request reached the device.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use futures_util::StreamExt;
use konyok_core::{Bytes, DType, Error, MemoryUsage, Plugin, Result, register};
use konyok_decode::testing::ByteTokenizer;
use konyok_graph::{
    ArchRegistry, CacheLayout, CausalLm, DeviceDecode, DeviceSampling, DraftSrc, EstimateRequest,
    ForwardBatch, ForwardCtx, ForwardOutput, LayerCacheKind, LayerSchedule, LoadRequest, Model,
    ModelArch, ModelInfo, SequenceCache, Snap, Verified,
};
use konyok_loader::ArchSpec;
use konyok_loader::gguf::{GgufValue, GgufWriter};
use konyok_runtime::{MemoryManager, ModelRegistry, RegistryConfig};
use konyok_server::config::ServerOptions;
use konyok_server::{AppState, router};
use konyok_tokenizer::{TokenId, Tokenizer};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use tower::ServiceExt;

const SPEC: &str = r#"
id = "srvdev"
description = "konyok-server device-model test"
family = "causal_lm"
[match]
gguf_architecture = ["srvdev"]
[layers]
count = 1
kinds = { uniform = { kind = "x" } }
[tensors]
x = "x"
[blocks.x]
"#;

/// The token the mock answers after every position.
const A: TokenId = b'a' as TokenId;
/// A prompt with this byte makes the device panic.
const PANICS: TokenId = b'!' as TokenId;
/// The context size of the model whose first [`DeviceDecode::spec`] panics: the worker calls it
/// outside the per-request guards, so its thread dies.
const WORKER_DIES: usize = 4100;
/// The context size of the model that drafts on its device.
const DRAFTS: usize = 4101;
/// One `stretch` token takes this long (a decode that is not stopped runs for a long time).
const STEP: Duration = Duration::from_millis(2);

/// What the device mocks did, per model id (`srvdev.n_ctx` tells the models apart).
#[derive(Debug, Default, Clone)]
struct Seen {
    prefills: usize,
    prefill_tokens: usize,
    stretched: usize,
    verified: usize,
}

static SEEN: Mutex<Vec<(usize, Seen)>> = Mutex::new(Vec::new());

fn seen(n_ctx: usize) -> Seen {
    SEEN.lock()
        .unwrap()
        .iter()
        .find(|(n, _)| *n == n_ctx)
        .map(|(_, s)| s.clone())
        .unwrap_or_default()
}

fn note(n_ctx: usize, f: impl FnOnce(&mut Seen)) {
    let mut v = SEEN.lock().unwrap();
    if let Some((_, s)) = v.iter_mut().find(|(n, _)| *n == n_ctx) {
        f(s);
    } else {
        let mut s = Seen::default();
        f(&mut s);
        v.push((n_ctx, s));
    }
}

#[derive(Debug)]
struct Dev {
    toks: Vec<TokenId>,
    n_ctx: usize,
}

impl DeviceDecode for Dev {
    fn pos(&self) -> usize {
        self.toks.len()
    }
    fn n_ctx(&self) -> usize {
        self.n_ctx
    }
    fn n_vocab(&self) -> usize {
        ByteTokenizer::default().vocab_size()
    }
    fn chunk(&self) -> usize {
        16
    }
    fn truncate(&mut self, pos: usize) {
        self.toks.truncate(pos);
    }
    fn prefill(
        &mut self,
        toks: &[TokenId],
        rows: Option<&konyok_media::Rows>,
        last: bool,
        _samp: Option<DeviceSampling>,
        _uni: &[f32],
    ) -> Result<Vec<f32>> {
        assert!(rows.is_none(), "no media in these tests");
        assert!(!toks.contains(&PANICS), "out of its buffer");
        assert!(toks.len() <= self.chunk() && self.pos() + toks.len() <= self.n_ctx);
        self.toks.extend_from_slice(toks);
        note(self.n_ctx, |s| {
            s.prefills += 1;
            s.prefill_tokens += toks.len();
        });
        if !last {
            return Ok(Vec::new());
        }
        let mut l = vec![0.0; self.n_vocab()];
        l[A as usize] = 10.0;
        Ok(l)
    }
    fn chosen(&self) -> TokenId {
        A
    }
    fn spec(&self) -> Option<konyok_mdf::resolved::Spec> {
        static DIED: AtomicUsize = AtomicUsize::new(0);
        let dies = self.n_ctx == WORKER_DIES && DIED.fetch_add(1, Ordering::SeqCst) == 0;
        assert!(!dies, "the worker dies here");
        (self.n_ctx == DRAFTS).then_some(konyok_mdf::resolved::Spec {
            mode: konyok_mdf::schema::SpecMode::Ngram,
            ..konyok_mdf::resolved::Spec::DEFAULT
        })
    }
    fn stretch(&mut self, last: TokenId, n: usize, _uni: &[f32]) -> Result<Vec<TokenId>> {
        self.toks.push(last);
        self.toks
            .extend(std::iter::repeat_n(A, n.saturating_sub(1)));
        std::thread::sleep(STEP * n as u32);
        note(self.n_ctx, |s| s.stretched += n);
        Ok(vec![A; n])
    }
    fn verify(&mut self, toks: &[TokenId], _drafts: bool, _uni: &[f32]) -> Result<Verified> {
        self.toks.extend_from_slice(toks);
        note(self.n_ctx, |s| s.verified += 1);
        Ok(Verified {
            chosen: vec![A; toks.len()],
            kept: Vec::new(),
            logits: Vec::new(),
        })
    }
    fn verify_cap(&self, m: usize) -> usize {
        m.max(1)
    }
    fn draft(
        &mut self,
        _src: DraftSrc,
        _last: TokenId,
        _n: usize,
    ) -> Result<(Vec<TokenId>, Vec<f32>)> {
        Ok((Vec::new(), Vec::new()))
    }
    fn align(&self) -> usize {
        1
    }
    fn window(&self) -> usize {
        0
    }
    fn fixed_kernels(&self) -> Option<String> {
        Some("mock".into())
    }
    fn export(&mut self, lo: usize, hi: usize) -> Result<Snap> {
        Ok(Snap {
            lo,
            hi,
            meta: self.toks[..hi].iter().map(|&t| u64::from(t)).collect(),
            sections: Vec::new(),
        })
    }
    fn import(&mut self, s: &Snap, p: usize) -> Result<()> {
        if p > s.meta.len() {
            return Err(Error::InvalidInput("restore past the snapshot".into()));
        }
        self.toks = s.meta[..p].iter().map(|&t| t as TokenId).collect();
        Ok(())
    }
}

#[derive(Debug)]
struct DevArch;

impl Plugin for DevArch {
    fn id(&self) -> &'static str {
        "srvdev"
    }
}

impl ModelArch for DevArch {
    fn spec(&self) -> Result<&ArchSpec> {
        static S: OnceLock<ArchSpec> = OnceLock::new();
        if let Some(s) = S.get() {
            return Ok(s);
        }
        let s = ArchSpec::from_toml(SPEC)?;
        Ok(S.get_or_init(|| s))
    }

    fn load(&self, req: LoadRequest<'_>) -> Result<Box<dyn Model>> {
        let n_ctx = req
            .source
            .metadata()
            .get("srvdev.n_ctx")
            .and_then(|v| v.as_u64())
            .unwrap() as usize;
        Ok(Box::new(DevModel {
            info: ModelInfo {
                arch: "srvdev".into(),
                family: konyok_loader::arch::ModelFamily::CausalLm,
                n_layers: 1,
                vocab_size: Some(ByteTokenizer::default().vocab_size()),
                n_ctx_train: None,
                weights_sha256: None,
                numerics: req.options.numerics,
            },
            tok: ByteTokenizer::default(),
            dev: Mutex::new(Box::new(Dev {
                toks: Vec::new(),
                n_ctx,
            })),
        }))
    }

    fn estimate_bytes(&self, _req: &EstimateRequest<'_>) -> Result<Bytes> {
        Ok(Bytes(1 << 20))
    }
}

register!(ArchRegistry, DevArch);

struct DevModel {
    info: ModelInfo,
    tok: ByteTokenizer,
    dev: Mutex<Box<dyn DeviceDecode>>,
}

impl std::fmt::Debug for DevModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DevModel")
    }
}

impl Model for DevModel {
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

impl CausalLm for DevModel {
    fn device(&self) -> Option<&Mutex<Box<dyn DeviceDecode>>> {
        Some(&self.dev)
    }
    fn cache_layout(&self, schedule: &dyn LayerSchedule) -> Result<CacheLayout> {
        CacheLayout::for_schedule(
            &[LayerCacheKind::Kv {
                n_head_kv: 1,
                head_dim: 1,
                dtype: DType::F32,
                rotation: None,
            }],
            schedule,
        )
    }
    fn tokenizer(&self) -> &dyn Tokenizer {
        &self.tok
    }
    fn forward(
        &self,
        _batch: &ForwardBatch,
        _caches: &mut [&mut dyn SequenceCache],
        _ctx: &mut ForwardCtx<'_>,
    ) -> Result<ForwardOutput> {
        Err(Error::Internal(
            "srvdev: a device model's batched forward ran".into(),
        ))
    }
}

struct Dir(PathBuf);

impl Dir {
    fn new() -> Dir {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let d = konyok_testkit::tiny::temp_root().join(format!(
            "konyok-server-device-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A server with one device model `dev` whose device holds `n_ctx` positions.
fn app(n_ctx: usize) -> (AppState, Dir) {
    app_with(n_ctx, ServerOptions::default())
}

fn app_with(context: usize, options: ServerOptions) -> (AppState, Dir) {
    let d = Dir::new();
    let mut w = GgufWriter::new();
    w.kv("general.architecture", GgufValue::Str("srvdev".into()))
        .kv("srvdev.n_ctx", GgufValue::U64(context as u64));
    w.tensor("x", &[4], konyok_core::GgmlType::F32, vec![0u8; 16]);
    let path = d.0.join("dev.gguf");
    w.write(&path).unwrap();
    (serve(&d, "", options), d)
}

/// A server with the model file of `folder`; `more` ends its entry.
fn serve(folder: &Dir, more: &str, options: ServerOptions) -> AppState {
    let toml = format!(
        "[budgets_mib]\nhost = 1024\n[reserve_mib]\nhost = 0\n[[model]]\nid = \"dev\"\n\
         path = \"{}\"\ndevice = \"flex\"\n{more}",
        folder.0.join("dev.gguf").display()
    );
    let reg = ModelRegistry::new(
        RegistryConfig::from_toml(&toml).unwrap(),
        MemoryManager::new(),
    )
    .unwrap();
    AppState::with_options(std::sync::Arc::new(reg), options).unwrap()
}

fn completion(prompt: &str, stream: bool, max_tokens: Option<usize>) -> Request<Body> {
    let mut b = json!({"model": "dev", "prompt": prompt, "stream": stream, "temperature": 0,
                       "cache_prompt": false});
    if let Some(n) = max_tokens {
        b["max_tokens"] = json!(n);
    }
    completion_of(&b)
}

/// A `/v1/completions` request carrying `payload` as its JSON body.
fn completion_of(payload: &Value) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri("/v1/completions")
        .header("content-type", "application/json")
        .body(Body::from(payload.to_string()))
        .unwrap()
}

async fn json_of(resp: axum::response::Response) -> Value {
    let b = axum::body::to_bytes(resp.into_body(), 1 << 20)
        .await
        .unwrap();
    serde_json::from_slice(&b).unwrap()
}

/// A device model's request runs on its device through the worker's scheduler: the prompt is
/// prefilled in the device's chunks, the tokens come from the device, and the scheduler's
/// `/status` lists the model.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_device_model_runs_through_the_scheduler() {
    const N_CTX: usize = 4096;
    let (state, _d) = app(N_CTX);
    let resp = router(state.clone())
        .oneshot(completion("hello there, device", false, Some(5)))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = json_of(resp).await;
    assert_eq!(v["choices"][0]["text"], "aaaaa", "{v}");
    assert_eq!(v["choices"][0]["finish_reason"], "length", "{v}");
    assert_eq!(v["usage"]["prompt_tokens"], 19, "{v}");
    let s = seen(N_CTX);
    assert_eq!((s.prefills, s.prefill_tokens), (2, 19), "{s:?}");
    assert!(s.stretched >= 4, "{s:?}");
    let resp = router(state.clone())
        .oneshot(
            Request::builder()
                .uri("/status")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let st = json_of(resp).await;
    let m = st["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["id"] == "dev")
        .unwrap();
    assert!(m["scheduler"].is_object(), "{st}");
    assert_eq!(m["device_drafts"], "model", "{st}");
}

/// A device model that drafts does so whether or not the server's own n-gram drafts are on, and
/// not for a request that forbids it or, unless it says so, wants exact products; the answer is the
/// same.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn device_drafts_do_not_need_the_servers() {
    let mut options = ServerOptions::default();
    options.spec.enabled = false;
    let (state, _scratch) = app_with(DRAFTS, options);
    let mut before = 0;
    for (asked, drafts) in [
        (json!({"speculative": false}), false),
        (json!({"fast": false}), false),
        (json!({"fast": false, "speculative": true}), true),
        (json!({}), true),
    ] {
        let mut payload = json!({"model": "dev", "prompt": "aaaaaaaaaaaaaaaa", "temperature": 0,
                                 "cache_prompt": false, "max_tokens": 24});
        for (key, value) in asked.as_object().unwrap() {
            payload[key] = value.clone();
        }
        let response = router(state.clone())
            .oneshot(completion_of(&payload))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let answer = json_of(response).await;
        assert_eq!(answer["choices"][0]["text"], "a".repeat(24), "{answer}");
        let verified = seen(DRAFTS).verified;
        assert_eq!(verified > before, drafts, "{asked}");
        before = verified;
    }
}

/// The context size of a device model's requests is its device's: a prompt that does not fit is
/// refused while the request is prepared (an HTTP 400, also for a stream), before it reaches the
/// device, and the default completion length is the device's room.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_device_bounds_the_context() {
    const N_CTX: usize = 24;
    let (state, _d) = app(N_CTX);
    let resp = router(state.clone())
        .oneshot(completion(&"x".repeat(30), true, None))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let v = json_of(resp).await;
    assert!(
        v.to_string()
            .contains("the prompt has 30 tokens; the context size is 24"),
        "{v}"
    );
    assert_eq!(seen(N_CTX).prefills, 0, "the request reached the device");
    let resp = router(state.clone())
        .oneshot(completion(&"y".repeat(10), false, None))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = json_of(resp).await;
    assert_eq!(v["choices"][0]["finish_reason"], "length", "{v}");
    assert_eq!(v["usage"]["completion_tokens"], 14, "{v}");
}

/// A client that drops its stream stops the device request at its next token, and the model is
/// free for the next request right away (the scheduler's cancel test of the direct path's
/// `direct_cancel.rs`).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_dropped_stream_stops_the_device_request() {
    const N_CTX: usize = 1 << 20;
    let (state, _d) = app(N_CTX);
    let resp = router(state.clone())
        .oneshot(completion("hello", true, Some(500_000)))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let mut body = resp.into_body().into_data_stream();
    let mut tokens = 0;
    while tokens < 3 {
        let chunk = body.next().await.expect("stream ended").unwrap();
        tokens += String::from_utf8_lossy(&chunk).matches("\"text\"").count();
    }
    drop(body);
    let t0 = Instant::now();
    let mut last = seen(N_CTX).stretched;
    loop {
        tokio::time::sleep(Duration::from_millis(300)).await;
        let now = seen(N_CTX).stretched;
        if now == last {
            break;
        }
        assert!(
            t0.elapsed() < Duration::from_secs(5),
            "still decoding: {now}"
        );
        last = now;
    }
    assert!(last < 10_000, "{last} tokens stretched");
    let t0 = Instant::now();
    let resp = router(state.clone())
        .oneshot(completion("hello", false, Some(4)))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = json_of(resp).await;
    assert_eq!(v["choices"][0]["text"], "aaaa", "{v}");
    assert!(t0.elapsed() < Duration::from_secs(2), "{:?}", t0.elapsed());
}

/// A model that decodes on its own device sequence does not apply per-request adapters: a
/// request naming an adapter gets a 400 `adapter_unsupported` error (not the base model's
/// answer), and the same request without the adapter runs on the device.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adapter_refused_on_plan_path() {
    let (state, _scratch) = app(4608);
    let mut payload = json!({"model": "dev", "prompt": "hello there, device", "stream": false,
                             "temperature": 0, "cache_prompt": false, "max_tokens": 5});
    payload["adapter"] = json!("lora-test");
    let refusal = router(state.clone())
        .oneshot(completion_of(&payload))
        .await
        .unwrap();
    assert_eq!(refusal.status(), StatusCode::BAD_REQUEST);
    let refusal = json_of(refusal).await;
    assert!(
        refusal.to_string().contains("adapter_unsupported"),
        "{refusal}"
    );
    let plain = router(state)
        .oneshot(completion("hello there, device", false, Some(5)))
        .await
        .unwrap();
    assert_eq!(plain.status(), StatusCode::OK);
    let plain = json_of(plain).await;
    assert_eq!(plain["choices"][0]["text"], "aaaaa", "{plain}");
}

async fn get(state: &AppState, path: &str) -> (StatusCode, Value) {
    let request = Request::builder().uri(path).body(Body::empty()).unwrap();
    let response = router(state.clone()).oneshot(request).await.unwrap();
    (response.status(), json_of(response).await)
}

async fn answer(state: &AppState, prompt: &str, stream: bool) -> axum::response::Response {
    router(state.clone())
        .oneshot(completion(prompt, stream, Some(4)))
        .await
        .unwrap()
}

/// A device panic fails its request with an HTTP error (a stream too) and turns `/health` red;
/// the next request gets a freshly loaded model and `/health` is green again.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lost_device_is_degraded_until_the_next_load() {
    let (state, _scratch) = app(4097);
    for stream in [false, true] {
        let failed = answer(&state, "boom!", stream).await;
        assert_eq!(failed.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let (code, health) = get(&state, "/health").await;
        assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE, "{health}");
        assert_eq!(health["status"], "degraded", "{health}");
        let cause = health["degraded"]["dev"].as_str().unwrap();
        assert!(cause.contains("out of its buffer"), "{health}");
        let (_, models) = get(&state, "/v1/models").await;
        assert_eq!(models["data"][0]["hh"]["degraded"], cause, "{models}");

        let served = answer(&state, "hello", false).await;
        assert_eq!(served.status(), StatusCode::OK);
        assert_eq!(json_of(served).await["choices"][0]["text"], "aaaa");
        let (code, health) = get(&state, "/health").await;
        assert_eq!(code, StatusCode::OK, "{health}");
        assert_eq!(health["status"], "ok", "{health}");
    }
}

/// A worker thread that died is `degraded`, and is replaced by the requests that follow.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_dead_worker_is_degraded_and_replaced() {
    let (state, _scratch) = app(WORKER_DIES);
    let failed = answer(&state, "hello", false).await;
    assert_eq!(failed.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let started = Instant::now();
    while get(&state, "/health").await.0 == StatusCode::OK {
        assert!(started.elapsed() < Duration::from_secs(5), "still green");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let retried = answer(&state, "hello", false).await;
    assert_eq!(retried.status(), StatusCode::SERVICE_UNAVAILABLE);
    let served = answer(&state, "hello", false).await;
    assert_eq!(served.status(), StatusCode::OK);
    assert_eq!(get(&state, "/health").await.0, StatusCode::OK);
}

/// With `prompt_cache_disk` a conversation goes on after an unload and after a restart of the
/// server; other load options leave its files unused, and a directory alone writes nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_conversation_outlives_its_model_and_its_server() {
    let (first, folder) = app(5000);
    first.engine.shutdown();
    let named = |more: &str| {
        let extra = format!(
            "[model.options.extra]\nprompt_cache_dir = \"{}\"\n\
             prompt_cache_disk_free_mib = 0\nprompt_cache_disk_min_tokens = 0\n{more}\n",
            folder.0.join("cache").display()
        );
        serve(&folder, &extra, ServerOptions::default())
    };
    let cached = |more: &str| named(&format!("prompt_cache_disk = true\n{more}"));
    let mut prompt = "a conversation ".repeat(100);
    let mut ask = async |state: &AppState| {
        prompt.push_str("goes on ");
        let body = json!({"model": "dev", "prompt": prompt, "temperature": 0, "max_tokens": 3});
        let response = router(state.clone())
            .oneshot(completion_of(&body))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let usage = json_of(response).await["usage"].clone();
        let reused = usage["prompt_tokens_details"]["cached_tokens"].as_u64();
        usage["prompt_tokens"].as_u64().unwrap() - reused.unwrap_or(0)
    };
    let state = named("");
    assert!(ask(&state).await > 1500);
    state.engine.shutdown();
    assert!(!folder.0.join("cache").exists());
    let state = cached("");
    assert!(ask(&state).await > 1500);
    assert!(state.registry.unload("dev").unwrap());
    assert!(ask(&state).await < 20);
    state.engine.shutdown();
    let state = cached("");
    assert!(ask(&state).await < 20);
    let files = folder.0.join("cache").join("dev");
    let newest = || {
        std::fs::read_dir(&files)
            .unwrap()
            .filter_map(|entry| std::fs::metadata(entry.unwrap().path().join("index")).ok())
            .filter_map(|index| index.modified().ok())
            .max()
    };
    let before = newest();
    ask(&state).await;
    let start = Instant::now();
    while newest() <= before && start.elapsed() < Duration::from_secs(20) {
        tokio::task::yield_now().await;
    }
    assert!(newest() > before, "written without an unload");
    state.engine.shutdown();
    let state = cached("prompt_cache_disk_mib = 100");
    assert!(ask(&state).await < 20);
    state.engine.shutdown();
    let state = cached("some_other_option = 1");
    assert!(ask(&state).await > 1500);
    state.engine.shutdown();
}
