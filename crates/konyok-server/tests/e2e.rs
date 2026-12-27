// SPDX-License-Identifier: Apache-2.0

//! End-to-end acceptance of the server (task server) with a tiny synthetic model, no model files.
//!
//! `srvfake` is a real `ModelArch` registered in this test binary only: a tiny GGUF whose metadata
//! carries the chat template (bonsai's, `tests/data`), scripted answers and the bytes the model
//! "holds". The model is a `CausalLm` with one KV layer: every token id is appended to the paged KV
//! cache and the next-token logits are computed from the token history read back from the cache, so
//! the scheduler, the prompt cache and the sampler chain run for real. It answers the script whose
//! keyword appears in the last user message, token by token; when the output leaves the script
//! (a constraint masked it) it falls back to a fixed "closing" preference, so constrained JSON ends.
//! A history containing `PANIC!` panics inside the forward. A request with an adapter is answered
//! from the `__adapter__` script iff the adapter's delta reaches the model.
//!
//! Covered: chat (plain, streaming, thinking → `reasoning_content`, variants), completions, models,
//! tool calls (auto, required, streaming, typed arguments, history with string arguments), the 20
//! pre-registered json_schema cases (validated with `jsonschema`), logprobs, stop strings, prompt
//! cache hits, per-request adapters, load on demand, TTL unload (KV memory returned), budget
//! refusal = 503, `/status` per-model memory, admin load/unload, a panicking model = 500 with the
//! server still up, client cancellation, mTLS (no / rogue certificate rejected), bearer 401,
//! graceful shutdown, and llama-swap's residency routes (`hh.upstream.llamaswap@1`: every vector of
//! the harness's file, `/running` and `/v1/models` shapes, passthrough paths that load nothing, the
//! unload drain then 409).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use axum::body::Body;
use axum::http::{Request, StatusCode};
use burn::tensor::{Tensor, TensorData};
use konyok_core::{Bytes, DType, Error, MemoryUsage, Plugin, Result, register};
use konyok_decode::testing::{ByteTokenizer, added_id, closing_logits};
use konyok_graph::{
    ArchRegistry, CacheLayout, CausalLm, EstimateRequest, ForwardBatch, ForwardCtx, ForwardOutput,
    LayerCacheKind, LayerSchedule, LoadRequest, Model, ModelArch, ModelInfo, SequenceCache,
};
use konyok_loader::ArchSpec;
use konyok_loader::gguf::{GgufValue, GgufWriter};
use konyok_runtime::{ManualClock, MemoryManager, ModelRegistry, RegistryConfig};
use konyok_server::config::ServerOptions;
use konyok_server::{AppState, router};
use konyok_tokenizer::{TokenId, Tokenizer};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tower::ServiceExt;

const SPEC: &str = r#"
id = "srvfake"
description = "konyok-server test causal LM"
family = "causal_lm"
[match]
gguf_architecture = ["srvfake"]
[layers]
count = 1
kinds = { uniform = { kind = "x" } }
[tensors]
x = "x"
[blocks.x]
"#;

const TEMPLATE: &str = include_str!("data/bonsai-chat-template.jinja");

#[derive(Debug)]
struct FakeArch;

impl Plugin for FakeArch {
    fn id(&self) -> &'static str {
        "srvfake"
    }
}

impl ModelArch for FakeArch {
    fn spec(&self) -> Result<&ArchSpec> {
        static S: OnceLock<ArchSpec> = OnceLock::new();
        if let Some(s) = S.get() {
            return Ok(s);
        }
        let s = ArchSpec::from_toml(SPEC)?;
        Ok(S.get_or_init(|| s))
    }

    fn load(&self, req: LoadRequest<'_>) -> Result<Box<dyn Model>> {
        let meta = req.source.metadata();
        let template = meta
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .map(str::to_string);
        let scripts: Vec<(String, String)> = meta
            .get("srvfake.scripts")
            .and_then(|v| v.as_str())
            .map(|s| {
                let v: Value = serde_json::from_str(s).unwrap();
                v.as_array()
                    .unwrap()
                    .iter()
                    .map(|p| {
                        (
                            p[0].as_str().unwrap().to_string(),
                            p[1].as_str().unwrap().to_string(),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        let bytes = meta
            .get("srvfake.bytes")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        Ok(Box::new(FakeModel {
            info: ModelInfo {
                arch: "srvfake".into(),
                family: konyok_loader::arch::ModelFamily::CausalLm,
                n_layers: 1,
                vocab_size: None,
                n_ctx_train: None,
                weights_sha256: Some("feedfacecafebeef".into()),
                numerics: req.options.numerics,
            },
            tok: ByteTokenizer::new(template),
            scripts,
            bytes: Bytes(bytes),
            device: req.device.clone(),
            forwards: AtomicUsize::new(0),
        }))
    }

    fn estimate_bytes(&self, req: &EstimateRequest<'_>) -> Result<Bytes> {
        Ok(Bytes(
            req.source
                .metadata()
                .get("srvfake.bytes")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
        ))
    }
}

register!(ArchRegistry, FakeArch);

struct FakeModel {
    info: ModelInfo,
    tok: ByteTokenizer,
    scripts: Vec<(String, String)>,
    bytes: Bytes,
    device: burn::tensor::Device,
    forwards: AtomicUsize,
}

impl std::fmt::Debug for FakeModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FakeModel")
    }
}

impl Model for FakeModel {
    fn info(&self) -> &ModelInfo {
        &self.info
    }
    fn memory(&self) -> MemoryUsage {
        MemoryUsage {
            weights: self.bytes,
            ..Default::default()
        }
    }
    fn as_causal_lm(&self) -> Option<&dyn CausalLm> {
        Some(self)
    }
}

fn find_last(h: &[TokenId], pat: &[TokenId]) -> Option<usize> {
    (0..=h.len().checked_sub(pat.len())?)
        .rev()
        .find(|&i| &h[i..i + pat.len()] == pat)
}

impl FakeModel {
    fn id(&self, s: &str) -> TokenId {
        added_id(s).unwrap()
    }

    /// The scripted next token for `history`, if the output is still on script.
    fn scripted(&self, h: &[TokenId], adapted: bool) -> Option<TokenId> {
        let im_start = self.id("<|im_start|>");
        let im_end = self.id("<|im_end|>");
        let (gen_start, key_text) =
            match find_last(h, &[im_start, self.id("assistant"), u32::from(b'\n')]) {
                Some(i) => {
                    let mut g = i + 3;
                    let think = self.id("<think>");
                    let off = [think, self.id("\n\n"), self.id("</think>"), self.id("\n\n")];
                    if h.get(g..g + 4) == Some(&off[..]) {
                        g += 4;
                    } else if h.get(g..g + 2) == Some(&[think, u32::from(b'\n')][..]) {
                        g += 2;
                    }
                    let user = find_last(&h[..i], &[im_start, self.id("user"), u32::from(b'\n')])
                        .map(|u| {
                            let end = h[u..i]
                                .iter()
                                .position(|&t| t == im_end)
                                .map_or(i, |e| u + e);
                            self.tok.decode(&h[u + 3..end], false).unwrap()
                        })
                        .unwrap_or_default();
                    (g, user)
                }
                None => {
                    let g = find_last(h, &[62, 62, 62]).map_or(h.len(), |i| i + 3);
                    (g, "__completion__".to_string())
                }
            };
        let script = if adapted {
            self.script("__adapter__")
        } else {
            self.scripts
                .iter()
                .find(|(k, _)| key_text.contains(k.as_str()))
                .map(|(_, v)| v.clone())
                .or_else(|| self.script("__default__"))
        }?;
        let r = self.tok.encode(&script, false).unwrap();
        let g = &h[gen_start.min(h.len())..];
        if g.len() < r.len() && r.starts_with(g) {
            Some(r[g.len()])
        } else if g == r.as_slice() {
            Some(im_end)
        } else {
            None
        }
    }

    fn script(&self, k: &str) -> Option<String> {
        self.scripts
            .iter()
            .find(|(x, _)| x == k)
            .map(|(_, v)| v.clone())
    }

    fn logits(&self, h: &[TokenId], adapted: bool) -> Vec<f32> {
        let mut l: Vec<f32> = closing_logits(&self.tok, h.len() as u64)
            .into_iter()
            .map(|v| v * 0.01)
            .collect();
        let tail = self
            .tok
            .decode(&h[h.len().saturating_sub(16)..], false)
            .unwrap();
        let line = tail.rsplit('\n').next().unwrap_or_default().len();
        if tail.ends_with('\n') {
            for t in ["</parameter>", "</function>", "</tool_call>"] {
                l[self.id(t) as usize] += 1.5;
            }
        } else if line >= 6 {
            l[usize::from(b'\n')] += 1.2;
        }
        if let Some(t) = self.scripted(h, adapted) {
            l[t as usize] = 100.0;
        }
        l
    }
}

const PANIC: &[u8] = b"PANIC!";

impl CausalLm for FakeModel {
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
        batch: &ForwardBatch,
        caches: &mut [&mut dyn SequenceCache],
        _ctx: &mut ForwardCtx<'_>,
    ) -> Result<ForwardOutput> {
        self.forwards.fetch_add(1, Ordering::Relaxed);
        let vocab = self.tok.vocab_size();
        let mut logits = Vec::new();
        for (seq, cache) in batch.seqs.iter().zip(caches.iter_mut()) {
            let t = seq.tokens.len();
            if cache.n_past() != seq.pos0 {
                return Err(Error::Internal("pos0 != n_past".into()));
            }
            let vals: Vec<f32> = seq.tokens.iter().map(|&x| x as f32).collect();
            let kv = cache.kv(0)?;
            kv.append(
                Tensor::from_data(TensorData::new(vals.clone(), [1, t, 1]), &self.device),
                Tensor::from_data(TensorData::new(vals, [1, t, 1]), &self.device),
            )?;
            let (_, v) = kv.view()?;
            let hist: Vec<TokenId> = v
                .into_data()
                .try_into_vec_as::<f32>()
                .unwrap()
                .into_iter()
                .map(|f| f as TokenId)
                .collect();
            let bytes = self.tok.decode(&hist, false).unwrap();
            if bytes.as_bytes().windows(PANIC.len()).any(|w| w == PANIC) {
                panic!("srvfake: told to panic");
            }
            let adapted = match &seq.adapter {
                Some(a) => {
                    let x =
                        Tensor::<2>::from_data(TensorData::new(vec![1.0f32], [1, 1]), &self.device);
                    a.delta("output", &x)?
                        .map(|d| d.into_data().try_into_vec_as::<f32>().unwrap()[0])
                        .is_some_and(|d| d > 0.5)
                }
                None => false,
            };
            cache.advance(t)?;
            let rows: Vec<usize> = if seq.all_logits {
                (0..t).collect()
            } else {
                vec![t - 1]
            };
            let mut out = Vec::with_capacity(rows.len() * vocab);
            for r in &rows {
                out.extend(self.logits(&hist[..seq.pos0 + r + 1], adapted));
            }
            logits.push(Tensor::from_data(
                TensorData::new(out, [rows.len(), vocab]),
                &self.device,
            ));
        }
        Ok(ForwardOutput { logits })
    }
}

static SEQ: AtomicUsize = AtomicUsize::new(0);

struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Dir {
        let d = std::env::temp_dir().join(format!(
            "konyok-server-{}-{tag}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }

    fn model(&self, name: &str, mib: u64, scripts: &[(&str, &str)]) -> PathBuf {
        let s = Value::Array(scripts.iter().map(|(k, v)| json!([k, v])).collect());
        let mut w = GgufWriter::new();
        w.kv("general.architecture", GgufValue::Str("srvfake".into()))
            .kv("tokenizer.chat_template", GgufValue::Str(TEMPLATE.into()))
            .kv("srvfake.scripts", GgufValue::Str(s.to_string()))
            .kv("srvfake.bytes", GgufValue::U64(mib << 20))
            .kv("general.sampling.top_k", GgufValue::I32(20));
        w.tensor("x", &[4], konyok_core::GgmlType::F32, vec![0u8; 16]);
        let p = self.0.join(format!("{name}.gguf"));
        w.write(&p).unwrap();
        p
    }

    fn adapter(&self, name: &str) -> PathBuf {
        use konyok_train::Adapter;
        let dev = konyok_backend::open(&"flex".parse().unwrap()).unwrap();
        let a = konyok_train::lora::LoraAdapter::from_host(
            name,
            konyok_train::lora::LoraParams {
                rank: 1,
                alpha: 1.0,
                dropout: 0.0,
            },
            vec![konyok_train::lora::LoraSiteHost {
                site: "output".into(),
                in_features: 1,
                out_features: 1,
                a: vec![1.0],
                b: vec![1.0],
            }],
            &dev,
        )
        .unwrap();
        let p = self.0.join(name);
        a.save(&p).unwrap();
        p
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

macro_rules! thrice {
    ($text:expr) => {
        concat!($text, $text, $text)
    };
}

const CIRCLE: &str = concat!(
    "</think>\n\n",
    thrice!(thrice!(thrice!(
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nVienna\n</parameter>\n</function>\n</tool_call>\n"
    )))
);

const SCRIPTS: &[(&str, &str)] = &[
    ("circle", CIRCLE),
    (
        "storm",
        "</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nVienna</tool_response>\n",
    ),
    (
        "weather",
        "The user asks about weather.\n</think>\n\nLet me check.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nVienna\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>",
    ),
    ("greet", "A greeting.\n</think>\n\nHello world"),
    ("count", "1 2 3 4 5 6 7 8 9 10 11 12"),
    (
        "json",
        "Plan: answer in JSON.\n</think>\n\nSure! Here it is",
    ),
    ("__completion__", " forty-two"),
    ("__adapter__", "ADAPTED"),
    ("__default__", "ok.\n</think>\n\nDone"),
];

fn entry(id: &str, path: &Path, extra: &str) -> String {
    format!(
        "[[model]]\nid = \"{id}\"\npath = \"{}\"\ndevice = \"flex\"\n{extra}\n",
        path.display()
    )
}

struct App {
    state: AppState,
    _dir: Dir,
    clock: Arc<ManualClock>,
}

impl App {
    fn new(registry_toml: &str, dir: Dir, opts: ServerOptions) -> App {
        let clock = Arc::new(ManualClock::default());
        let reg = ModelRegistry::with_clock(
            RegistryConfig::from_toml(registry_toml).unwrap(),
            MemoryManager::new(),
            clock.clone(),
        )
        .unwrap();
        let state = AppState::with_options(Arc::new(reg), opts).unwrap();
        App {
            state,
            _dir: dir,
            clock,
        }
    }

    /// One model `m` (alias `alpha`, variant `m:fast` without thinking).
    fn basic() -> App {
        let d = Dir::new("basic");
        let m = d.model("m", 10, SCRIPTS);
        let toml = format!(
            "[budgets_mib]\nhost = 4096\n[reserve_mib]\nhost = 0\n{}[model.variants]\n\"m:fast\" = {{ chat_template_kwargs = {{ enable_thinking = false }} }}\n",
            entry("m", &m, "aliases = [\"alpha\"]")
        );
        App::new(&toml, d, ServerOptions::default())
    }

    async fn call(&self, method: &str, path: &str, body: Option<Value>) -> (StatusCode, Value) {
        let (s, _, b) = self.raw(method, path, body).await;
        let v = serde_json::from_slice(&b)
            .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&b).into()));
        (s, v)
    }

    async fn raw(
        &self,
        method: &str,
        path: &str,
        body: Option<Value>,
    ) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
        let req = Request::builder()
            .method(method)
            .uri(path)
            .header("content-type", "application/json")
            .body(match body {
                Some(b) => Body::from(b.to_string()),
                None => Body::empty(),
            })
            .unwrap();
        let resp = router(self.state.clone()).oneshot(req).await.unwrap();
        let status = resp.status();
        let headers = resp.headers().clone();
        let bytes = axum::body::to_bytes(resp.into_body(), 64 << 20)
            .await
            .unwrap();
        (status, headers, bytes.to_vec())
    }

    async fn chat(&self, body: Value) -> (StatusCode, Value) {
        self.call("POST", "/v1/chat/completions", Some(body)).await
    }

    /// SSE events of a streaming request (the `data:` payloads, `[DONE]` included as a string).
    async fn stream(&self, path: &str, body: Value) -> (StatusCode, Vec<Value>) {
        let (s, _, b) = self.raw("POST", path, Some(body)).await;
        let text = String::from_utf8(b).unwrap();
        let events = text
            .split("\n\n")
            .filter_map(|e| e.strip_prefix("data: "))
            .map(|d| serde_json::from_str(d).unwrap_or_else(|_| Value::String(d.to_string())))
            .collect();
        (s, events)
    }
}

fn user(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

fn weather_tools() -> Value {
    json!([{"type": "function", "function": {"name": "get_weather", "description": "Current weather.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"},
            "unit": {"type": "string", "enum": ["c", "f"]},
            "days": {"type": "integer", "minimum": 1, "maximum": 7}},
        "required": ["city"]}}}])
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn chat_non_streaming_with_reasoning_and_usage() {
    let app = App::basic();
    let (s, r) = app
        .chat(json!({"model": "m", "messages": user("greet me"), "temperature": 0}))
        .await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let c = &r["choices"][0];
    assert_eq!(c["message"]["content"], "Hello world");
    assert_eq!(c["message"]["reasoning_content"], "A greeting.");
    assert_eq!(c["finish_reason"], "stop");
    assert_eq!(r["object"], "chat.completion");
    assert_eq!(r["model"], "m");
    let u = &r["usage"];
    assert!(u["prompt_tokens"].as_u64().unwrap() > 10);
    assert!(u["completion_tokens"].as_u64().unwrap() >= 5);
    assert_eq!(
        u["total_tokens"].as_u64(),
        Some(u["prompt_tokens"].as_u64().unwrap() + u["completion_tokens"].as_u64().unwrap())
    );
    let t = &r["timings"];
    assert!(t["predicted_n"].as_u64().unwrap() > 0);
    assert!(t["prompt_ms"].as_f64().unwrap() >= 0.0);
    let (s, r2) = app
        .chat(json!({"model": "alpha", "messages": user("greet me"), "seed": 7}))
        .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(r2["choices"][0]["message"]["content"], "Hello world");
    assert_eq!(r2["model"], "alpha");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn variant_disables_thinking() {
    let app = App::basic();
    let (s, r) = app
        .chat(json!({"model": "m:fast", "messages": user("count please"), "temperature": 0}))
        .await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let m = &r["choices"][0]["message"];
    assert_eq!(m["content"], "1 2 3 4 5 6 7 8 9 10 11 12");
    assert!(m.get("reasoning_content").is_none(), "{m}");
    let (_, r) = app
        .chat(json!({"model": "m:fast", "messages": user("greet"), "chat_template_kwargs": {"enable_thinking": true}, "temperature": 0}))
        .await;
    assert_eq!(
        r["choices"][0]["message"]["reasoning_content"],
        "A greeting."
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn chat_streaming() {
    let app = App::basic();
    let (s, ev) = app
        .stream(
            "/v1/chat/completions",
            json!({"model": "m", "messages": user("greet"), "stream": true, "temperature": 0,
                   "stream_options": {"include_usage": true}}),
        )
        .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(ev.last().unwrap(), "[DONE]");
    assert_eq!(ev[0]["choices"][0]["delta"]["role"], "assistant");
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut finish = None;
    let mut usage = None;
    for e in &ev {
        if let Some(c) = e["choices"][0]["delta"]["content"].as_str() {
            content.push_str(c);
        }
        if let Some(c) = e["choices"][0]["delta"]["reasoning_content"].as_str() {
            reasoning.push_str(c);
        }
        if let Some(f) = e["choices"][0]["finish_reason"].as_str() {
            finish = Some(f.to_string());
            assert!(e["timings"].is_object());
        }
        if e["choices"].as_array().is_some_and(|c| c.is_empty()) {
            usage = Some(e["usage"].clone());
        }
        if e.is_object() {
            assert_eq!(e["object"], "chat.completion.chunk");
        }
    }
    assert_eq!(content, "Hello world");
    assert_eq!(reasoning, "A greeting.");
    assert_eq!(finish.as_deref(), Some("stop"));
    assert!(usage.unwrap()["completion_tokens"].as_u64().unwrap() > 3);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn completions_plain_streaming_and_logprobs() {
    let app = App::basic();
    let (s, r) = app
        .call(
            "POST",
            "/v1/completions",
            Some(json!({"model": "m", "prompt": "The answer is>>>", "temperature": 0, "logprobs": 2})),
        )
        .await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert_eq!(r["object"], "text_completion");
    assert_eq!(r["choices"][0]["text"], " forty-two");
    let lp = &r["choices"][0]["logprobs"];
    assert_eq!(
        lp["tokens"].as_array().unwrap().len(),
        lp["token_logprobs"].as_array().unwrap().len()
    );
    assert_eq!(lp["top_logprobs"][0].as_object().unwrap().len(), 2);
    let (s, ev) = app
        .stream(
            "/v1/completions",
            json!({"model": "m", "prompt": "The answer is>>>", "temperature": 0, "stream": true}),
        )
        .await;
    assert_eq!(s, StatusCode::OK);
    let text: String = ev
        .iter()
        .filter_map(|e| e["choices"][0]["text"].as_str())
        .collect();
    assert_eq!(text, " forty-two");
    assert_eq!(ev.last().unwrap(), "[DONE]");
    let (_, r) = app
        .call(
            "POST",
            "/v1/completions",
            Some(json!({"model": "m", "prompt": "x>>>", "temperature": 0, "max_tokens": 3})),
        )
        .await;
    assert_eq!(r["choices"][0]["finish_reason"], "length");
    assert_eq!(r["usage"]["completion_tokens"], 3);
    let (_, r) = app
        .call(
            "POST",
            "/v1/completions",
            Some(json!({"model": "m", "prompt": "x>>>", "temperature": 0, "stop": ["-t"]})),
        )
        .await;
    assert_eq!(r["choices"][0]["text"], " forty");
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
    let ids: Vec<u32> = "x>>>".bytes().map(u32::from).collect();
    let (s, r) = app
        .call(
            "POST",
            "/v1/completions",
            Some(json!({"model": "m", "prompt": ids, "temperature": 0})),
        )
        .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(r["choices"][0]["text"], " forty-two");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn chat_logprobs() {
    let app = App::basic();
    let (s, r) = app
        .chat(
            json!({"model": "m:fast", "messages": user("count"), "temperature": 0,
                     "logprobs": true, "top_logprobs": 3, "max_tokens": 6}),
        )
        .await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let lp = r["choices"][0]["logprobs"]["content"].as_array().unwrap();
    assert_eq!(lp.len(), 6);
    for e in lp {
        assert!(e["logprob"].as_f64().unwrap() <= 0.0);
        assert_eq!(e["top_logprobs"].as_array().unwrap().len(), 3);
        assert_eq!(e["top_logprobs"][0]["token"], e["token"]);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn models_lists_ids_aliases_variants() {
    let app = App::basic();
    let (s, m) = app.call("GET", "/v1/models", None).await;
    assert_eq!(s, StatusCode::OK);
    let ids: Vec<&str> = m["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["m", "alpha", "m:fast"]);
    assert_eq!(m["data"][2]["hh"]["kind"], "variant");
    assert_eq!(m["data"][0]["owned_by"], konyok_core::ident::NAME);
    let (_, h, _) = app.raw("GET", "/v1/models", None).await;
    assert_eq!(
        h.get("server").and_then(|v| v.to_str().ok()),
        Some(konyok_core::ident::server_header().as_str())
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tool_calls_auto_required_and_streaming() {
    let app = App::basic();
    let req = |extra: Value| {
        let mut r = json!({"model": "m", "messages": user("weather in Vienna?"), "tools": weather_tools(), "temperature": 0});
        for (k, v) in extra.as_object().unwrap() {
            r[k] = v.clone();
        }
        r
    };
    let (s, r) = app.chat(req(json!({}))).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let c = &r["choices"][0];
    assert_eq!(c["finish_reason"], "tool_calls");
    assert_eq!(c["message"]["content"], "Let me check.");
    assert_eq!(
        c["message"]["reasoning_content"],
        "The user asks about weather."
    );
    let call = &c["message"]["tool_calls"][0];
    assert_eq!(call["type"], "function");
    assert_eq!(call["function"]["name"], "get_weather");
    let args: Value =
        serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"city": "Vienna", "days": 3}));

    let (s, r) = app
        .chat(
            json!({"model": "m", "messages": user("greet"), "tools": weather_tools(),
                     "tool_choice": "required", "temperature": 0, "max_tokens": 300}),
        )
        .await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let calls = r["choices"][0]["message"]["tool_calls"]
        .as_array()
        .unwrap_or_else(|| panic!("{r}"));
    assert!(!calls.is_empty(), "{r}");
    for call in calls {
        assert_eq!(call["function"]["name"], "get_weather");
        let args: Value =
            serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
        let schema = &weather_tools()[0]["function"]["parameters"];
        let v = jsonschema::validator_for(schema).unwrap();
        assert!(v.is_valid(&args), "{args}");
    }
    assert_eq!(r["choices"][0]["finish_reason"], "tool_calls");

    let (_, ev) = app
        .stream("/v1/chat/completions", req(json!({"stream": true})))
        .await;
    let mut content = String::new();
    let mut calls = Vec::new();
    for e in &ev {
        let d = &e["choices"][0]["delta"];
        if let Some(c) = d["content"].as_str() {
            content.push_str(c);
        }
        if let Some(tc) = d["tool_calls"].as_array() {
            calls.extend(tc.clone());
        }
    }
    assert_eq!(content, "Let me check.");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["name"], "get_weather");
    assert!(
        ev.iter()
            .any(|e| e["choices"][0]["finish_reason"] == "tool_calls")
    );

    let (_, r) = app.chat(req(json!({"tool_choice": "none"}))).await;
    assert!(r["choices"][0]["message"].get("tool_calls").is_none());
    assert!(
        r["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .contains("<tool_call>")
    );
}

/// An answer that makes the same call over and over ends with an error, streamed or not.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_answer_that_repeats_its_calls_is_stopped() {
    let app = App::basic();
    let (status, answer) = app.chat(circle(false)).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{answer}");
    let (_, events) = app.stream("/v1/chat/completions", circle(true)).await;
    for error in [&answer["error"], &events.last().unwrap()["error"]] {
        let message = error["message"].as_str().unwrap();
        assert!(
            message.contains("16 of its 17 tool calls repeat"),
            "{message}"
        );
    }
}

/// The same call in earlier answers of a conversation does not count, however often it was made.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn calls_of_other_answers_are_no_repeats() {
    let app = App::basic();
    let mut request = json!({"model": "m", "messages": user("weather"), "tools": weather_tools(),
        "temperature": 0});
    for _ in 0..20 {
        let (status, answer) = app.chat(request.clone()).await;
        assert_eq!(status, StatusCode::OK, "{answer}");
        let message = &answer["choices"][0]["message"];
        let calls = message["tool_calls"].as_array();
        assert_eq!(calls.map(Vec::len), Some(1), "{answer}");
        let result = json!({"role": "tool", "content": "weather",
            "tool_call_id": message["tool_calls"][0]["id"]});
        let messages = request["messages"].as_array_mut().unwrap();
        messages.extend([message.clone(), result]);
    }
}

/// At the limit of calls an answer ends after a finished call and says so. Both limits are settings.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_answer_ends_at_its_limit_of_calls() {
    for (max_calls, expected, stop_reason) in [(5, 5, json!("max_calls")), (0, 27, Value::Null)] {
        let dir = Dir::new("circle");
        let model = dir.model("m", 10, SCRIPTS);
        let toml = format!(
            "[budgets_mib]\nhost = 4096\n[reserve_mib]\nhost = 0\n{}",
            entry("m", &model, "")
        );
        let options = ServerOptions {
            max_repeated_calls: 0,
            max_calls,
            ..ServerOptions::default()
        };
        let app = App::new(&toml, dir, options);
        let (status, answer) = app.chat(circle(false)).await;
        assert_eq!(status, StatusCode::OK, "{answer}");
        let (_, events) = app.stream("/v1/chat/completions", circle(true)).await;
        let streamed = events
            .iter()
            .find_map(|event| event["choices"][0]["delta"]["tool_calls"].as_array());
        let whole = &answer["choices"][0];
        let calls = whole["message"]["tool_calls"].as_array();
        assert_eq!(calls.unwrap().len(), expected);
        assert_eq!(streamed.unwrap().len(), expected);
        let last = events
            .iter()
            .rfind(|event| event["choices"][0]["finish_reason"].is_string());
        for choice in [whole, &last.unwrap()["choices"][0]] {
            assert_eq!(choice["finish_reason"], "tool_calls");
            assert_eq!(choice["stop_reason"], stop_reason);
        }
    }
}

fn circle(stream: bool) -> Value {
    json!({"model": "m", "messages": user("circle"), "tools": weather_tools(), "temperature": 0,
        "stream": stream})
}

/// A call that the model leaves open, and one that `max_tokens` cuts: the client gets the call's name
/// with arguments that it cannot run, streamed or not, and `length` where the limit cut it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cut_tool_call_is_no_finished_answer() {
    use konyok_server::toolcall::CUT_ARGUMENTS;
    let app = App::basic();
    let request = |text: &str, max_tokens: u64, stream: bool| {
        json!({"model": "m", "messages": user(text), "tools": weather_tools(), "temperature": 0,
            "max_tokens": max_tokens, "stream": stream})
    };
    let (_, whole) = app.chat(request("weather in Vienna?", 400, false)).await;
    let tokens = whole["usage"]["completion_tokens"].as_u64().unwrap();
    for (text, max_tokens, reason) in [
        ("storm", 400, "tool_calls"),
        ("weather in Vienna?", tokens - 20, "length"),
    ] {
        let (status, answer) = app.chat(request(text, max_tokens, false)).await;
        assert_eq!(status, StatusCode::OK, "{answer}");
        let choice = &answer["choices"][0];
        assert_eq!(choice["finish_reason"], reason, "{answer}");
        assert!(answer["usage"]["completion_tokens"].as_u64().unwrap() < 400);
        let (_, events) = app
            .stream("/v1/chat/completions", request(text, max_tokens, true))
            .await;
        let deltas = events.iter().map(|event| &event["choices"][0]);
        assert!(deltas.clone().any(|delta| delta["finish_reason"] == reason));
        let streamed = deltas
            .clone()
            .find_map(|choice| choice["delta"]["tool_calls"].as_array())
            .unwrap();
        for calls in [
            choice["message"]["tool_calls"].as_array().unwrap(),
            streamed,
        ] {
            assert_eq!(calls.len(), 1, "{calls:?}");
            assert_eq!(calls[0]["function"]["name"], "get_weather");
            assert_eq!(calls[0]["function"]["arguments"], CUT_ARGUMENTS);
        }
        let text: String = deltas
            .filter_map(|choice| choice["delta"]["content"].as_str())
            .collect();
        assert!(!text.contains("<tool_call>"), "{text}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tool_history_with_string_arguments_renders() {
    let app = App::basic();
    let messages = json!([
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
            "function": {"name": "get_weather", "arguments": "{\"city\": \"Vienna\", \"days\": 2}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
        {"role": "user", "content": [{"type": "text", "text": "and"}, {"type": "text", "text": "greet"}]}
    ]);
    let (s, r) = app
        .chat(
            json!({"model": "m", "messages": messages, "tools": weather_tools(), "temperature": 0}),
        )
        .await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert_eq!(r["choices"][0]["message"]["content"], "Hello world");
    let bad = json!([{"role": "user", "content": "x"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
            "function": {"name": "get_weather", "arguments": "{not json"}}]},
        {"role": "user", "content": "y"}]);
    let (s, _) = app
        .chat(json!({"model": "m", "messages": bad, "tools": weather_tools()}))
        .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
}

fn schema_cases() -> Vec<(String, Value)> {
    let v: Value = serde_json::from_str(include_str!(
        "../../konyok-decode/tests/data/json_schema_cases.json"
    ))
    .unwrap();
    v["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| (c["name"].as_str().unwrap().to_string(), c["schema"].clone()))
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn twenty_json_schema_cases_end_to_end() {
    let app = App::basic();
    let cases = schema_cases();
    assert_eq!(cases.len(), 20);
    for (i, (name, schema)) in cases.iter().enumerate() {
        let thinking = i % 2 == 0;
        let (s, r) = app
            .chat(json!({
                "model": "m",
                "messages": user("json please"),
                "temperature": 0,
                "max_tokens": 600,
                "chat_template_kwargs": {"enable_thinking": thinking},
                "response_format": {"type": "json_schema", "json_schema": {"name": name, "schema": schema, "strict": true}},
            }))
            .await;
        assert_eq!(s, StatusCode::OK, "{name}: {r}");
        let c = &r["choices"][0];
        let text = c["message"]["content"].as_str().unwrap();
        let inst: Value =
            serde_json::from_str(text).unwrap_or_else(|e| panic!("{name}: {e}: {text}"));
        let v = jsonschema::validator_for(schema).unwrap();
        assert!(v.is_valid(&inst), "{name}: {text}");
        assert_eq!(c["finish_reason"], "stop", "{name}");
        if thinking {
            assert_eq!(
                c["message"]["reasoning_content"], "Plan: answer in JSON.",
                "{name}"
            );
        }
    }
    let (_, r) = app
        .chat(
            json!({"model": "m:fast", "messages": user("greet"), "temperature": 0,
                     "response_format": {"type": "json_object"}}),
        )
        .await;
    let text = r["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(
        serde_json::from_str::<Value>(text).unwrap().is_object(),
        "{text}"
    );
    let (_, r) = app
        .chat(
            json!({"model": "m:fast", "messages": user("greet"), "temperature": 0,
                     "response_format": {"type": "regex", "regex": "[0-9]{3}"}}),
        )
        .await;
    let text = r["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(
        text.len() == 3 && text.bytes().all(|b| b.is_ascii_digit()),
        "{text}"
    );
    let (_, r) = app
        .chat(
            json!({"model": "m:fast", "messages": user("greet"), "temperature": 0,
                     "response_format": {"type": "lark", "lark": "start: \"yes\" | \"no\""}}),
        )
        .await;
    let text = r["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(text == "yes" || text == "no", "{text}");
    let (s, _) = app
        .chat(json!({"model": "m", "messages": user("x"), "response_format": {"type": "json_schema", "json_schema": {"schema": 5}}}))
        .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn prompt_cache_hit_is_reported_and_identical() {
    let app = App::basic();
    let long = format!("greet {}", "lorem ipsum dolor sit amet ".repeat(30));
    let body = json!({"model": "m", "messages": user(&long), "temperature": 0});
    let (_, a) = app.chat(body.clone()).await;
    let (_, b) = app.chat(body).await;
    assert_eq!(a["choices"][0]["message"], b["choices"][0]["message"]);
    assert_eq!(a["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    let cached = b["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap();
    assert!(cached > 200, "{}", b["usage"]);
    assert_eq!(b["timings"]["cache_n"].as_u64().unwrap(), cached);
    let (_, st) = app.call("GET", "/status", None).await;
    let pc = &st["models"][0]["scheduler"]["prompt_cache"];
    assert!(pc.is_object(), "{st}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn panicking_model_is_a_500_and_the_server_stays_up() {
    let app = App::basic();
    let (s, r) = app
        .chat(json!({"model": "m", "messages": user("PANIC! now"), "temperature": 0}))
        .await;
    assert_eq!(s, StatusCode::INTERNAL_SERVER_ERROR, "{r}");
    assert_eq!(r["error"]["type"], "internal");
    assert!(
        r["error"]["message"].as_str().unwrap().contains("panic"),
        "{r}"
    );
    let (status, failed) = app
        .chat(json!({"model": "m", "messages": user("PANIC!"), "stream": true}))
        .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{failed}");
    assert_eq!(failed["error"]["type"], "internal");
    let (s, r) = app
        .chat(json!({"model": "m", "messages": user("greet"), "temperature": 0}))
        .await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert_eq!(r["choices"][0]["message"]["content"], "Hello world");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bad_requests_are_400_or_404() {
    let app = App::basic();
    let (s, _, _) = app.raw("POST", "/v1/chat/completions", None).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let (s, r) = app
        .chat(json!({"model": "nope", "messages": user("x")}))
        .await;
    assert_eq!(s, StatusCode::NOT_FOUND, "{r}");
    let (s, _) = app.chat(json!({"model": "m", "messages": []})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let (s, _) = app
        .chat(json!({"model": "m", "messages": user("x"), "temperature": -2}))
        .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let (s, _) = app
        .chat(json!({"model": "m", "messages": user("x"), "tool_choice": {"type": "function", "function": {"name": "zzz"}}, "tools": weather_tools()}))
        .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let (s, _) = app
        .chat(json!({"model": "m", "messages": user("x"), "n": 2}))
        .await;
    assert_eq!(s, StatusCode::NOT_IMPLEMENTED);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adapters_per_request() {
    let d = Dir::new("adapter");
    let m = d.model("m", 10, SCRIPTS);
    let ad = d.adapter("house");
    let mut opts = ServerOptions::default();
    opts.adapters.insert("house".into(), ad);
    let app = App::new(&entry("m", &m, ""), d, opts);
    let (s, r) = app
        .chat(
            json!({"model": "m", "messages": user("greet"), "temperature": 0, "adapter": "house",
                     "chat_template_kwargs": {"enable_thinking": false}}),
        )
        .await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert_eq!(r["choices"][0]["message"]["content"], "ADAPTED");
    let a = app.chat(json!({"model": "m", "messages": user("greet"), "temperature": 0}));
    let b = app.chat(
        json!({"model": "m", "messages": user("greet"), "temperature": 0, "adapter": "house",
                            "chat_template_kwargs": {"enable_thinking": false}}),
    );
    let ((_, ra), (_, rb)) = tokio::join!(a, b);
    assert_eq!(ra["choices"][0]["message"]["content"], "Hello world");
    assert_eq!(rb["choices"][0]["message"]["content"], "ADAPTED");
    let (s, _) = app
        .chat(json!({"model": "m", "messages": user("greet"), "adapter": "nope"}))
        .await;
    assert_eq!(s, StatusCode::NOT_FOUND);
}

fn pool_used(st: &Value) -> u64 {
    st["pools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["pool"] == "host")
        .map_or(0, |p| p["used"].as_u64().unwrap())
}

fn model_status<'a>(st: &'a Value, id: &str) -> &'a Value {
    st["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["id"] == id)
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn load_on_demand_ttl_budget_and_status() {
    let d = Dir::new("registry");
    let a = d.model("a", 100, SCRIPTS);
    let b = d.model("b", 150, SCRIPTS);
    let big = d.model("big", 400, SCRIPTS);
    let toml = format!(
        "sets = [[\"a\", \"b\", \"big\"]]\n[budgets_mib]\nhost = 300\n[reserve_mib]\nhost = 0\n{}{}{}",
        entry("a", &a, "ttl_s = 5"),
        entry("b", &b, "ttl_s = 0"),
        entry("big", &big, "")
    );
    let app = App::new(&toml, d, ServerOptions::default());
    let _reaper = app.state.registry.spawn_reaper();
    let (_, st) = app.call("GET", "/status", None).await;
    assert_eq!(model_status(&st, "a")["state"], "unloaded");
    assert_eq!(pool_used(&st), 0);

    let (s, r) = app
        .chat(json!({"model": "a", "messages": user("greet"), "temperature": 0}))
        .await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let (_, st) = app.call("GET", "/status", None).await;
    let ma = model_status(&st, "a");
    assert_eq!(ma["state"], "ready");
    assert_eq!(ma["memory"]["weights"], 100u64 << 20);
    assert_eq!(ma["measured"], 100u64 << 20);
    assert!(ma["scheduler"]["slots"].is_array(), "{ma}");
    let pool = st["pools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["pool"] == "host")
        .unwrap();
    assert_eq!(pool["by_owner"]["a"], 100u64 << 20);
    assert!(pool["by_owner"]["a/kv"].as_u64().unwrap() > 0, "{pool}");
    let (_, h) = app.call("GET", "/health", None).await;
    assert_eq!(h["weights_sha256"]["a"], "feedfacecafebeef");
    assert_eq!(h["engine"], "konyok");

    let (s, hdr, body) = app
        .raw(
            "POST",
            "/v1/chat/completions",
            Some(json!({"model": "big", "messages": user("x")})),
        )
        .await;
    assert_eq!(
        s,
        StatusCode::SERVICE_UNAVAILABLE,
        "{}",
        String::from_utf8_lossy(&body)
    );
    assert!(hdr.contains_key("retry-after"));
    let e: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(e["error"]["type"], "out_of_memory");
    let (_, st) = app.call("GET", "/status", None).await;
    assert_ne!(model_status(&st, "big")["state"], "ready");
    assert!(
        model_status(&st, "big")["last_error"]
            .as_str()
            .unwrap()
            .contains("budget"),
        "{st}"
    );
    assert_eq!(model_status(&st, "a")["state"], "ready");

    let (s, r) = app.call("POST", "/admin/models/b/load", None).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let (_, st) = app.call("GET", "/status", None).await;
    assert_eq!(model_status(&st, "b")["state"], "ready");
    let (s, r) = app.call("POST", "/admin/models/b/unload", None).await;
    assert_eq!((s, r["unloaded"].clone()), (StatusCode::OK, json!(true)));

    app.clock.advance(Duration::from_secs(6));
    let mut unloaded = false;
    for _ in 0..100 {
        let (_, st) = app.call("GET", "/status", None).await;
        if model_status(&st, "a")["state"] == "unloaded" {
            assert_eq!(pool_used(&st), 0, "{st}");
            unloaded = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(unloaded, "TTL did not unload a");
    let (s, r) = app
        .chat(json!({"model": "a", "messages": user("greet"), "temperature": 0}))
        .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(r["choices"][0]["message"]["content"], "Hello world");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn kv_pool_refusal_is_a_503_too() {
    let d = Dir::new("kv-refuse");
    let a = d.model("a", 100, SCRIPTS);
    let toml = format!(
        "memory_policy = \"refuse\"\n[budgets_mib]\nhost = 100\n[reserve_mib]\nhost = 0\n{}",
        entry("a", &a, "")
    );
    let app = App::new(&toml, d, ServerOptions::default());
    let (s, r) = app
        .chat(json!({"model": "a", "messages": user("greet")}))
        .await;
    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{r}");
    assert_eq!(r["error"]["type"], "out_of_memory");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_requests_and_client_cancel() {
    let app = Arc::new(App::basic());
    let mut tasks = Vec::new();
    for i in 0..6 {
        let app = app.clone();
        tasks.push(tokio::spawn(async move {
            let (model, msg) = if i % 2 == 0 {
                ("m", "greet")
            } else {
                ("m:fast", "count")
            };
            app.chat(json!({"model": model, "messages": user(msg), "temperature": 0}))
                .await
        }));
    }
    for (i, t) in tasks.into_iter().enumerate() {
        let (s, r) = t.await.unwrap();
        assert_eq!(s, StatusCode::OK);
        let want = if i % 2 == 0 {
            "Hello world"
        } else {
            "1 2 3 4 5 6 7 8 9 10 11 12"
        };
        assert_eq!(r["choices"][0]["message"]["content"], want);
    }
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({"model": "m:fast", "messages": user("count"), "stream": true, "max_tokens": 1000}).to_string(),
        ))
        .unwrap();
    let resp = router(app.state.clone()).oneshot(req).await.unwrap();
    let mut body = resp.into_body().into_data_stream();
    use futures_util::StreamExt;
    let _ = body.next().await;
    drop(body);
    let mut idle = false;
    for _ in 0..100 {
        let (_, st) = app.call("GET", "/status", None).await;
        if st["in_flight"] == 0 {
            idle = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    assert!(idle, "the cancelled stream kept running");
    let (s, _) = app
        .chat(json!({"model": "m", "messages": user("greet"), "temperature": 0}))
        .await;
    assert_eq!(s, StatusCode::OK);
}

fn tls_dir() -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/tls"))
}

fn client_config(cert: Option<(&str, &str)>) -> Arc<rustls::ClientConfig> {
    use rustls_pki_types::pem::PemObject;
    use rustls_pki_types::{CertificateDer, PrivateKeyDer};
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let mut roots = rustls::RootCertStore::empty();
    for c in CertificateDer::pem_file_iter(tls_dir().join("ca.crt")).unwrap() {
        roots.add(c.unwrap()).unwrap();
    }
    let b = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_root_certificates(roots);
    Arc::new(match cert {
        Some((c, k)) => {
            let certs = CertificateDer::pem_file_iter(tls_dir().join(c))
                .unwrap()
                .map(|c| c.unwrap())
                .collect();
            let key = PrivateKeyDer::from_pem_file(tls_dir().join(k)).unwrap();
            b.with_client_auth_cert(certs, key).unwrap()
        }
        None => b.with_no_client_auth(),
    })
}

/// One HTTP/1.1 request over TLS; `Err` when the handshake or the connection fails.
async fn https(
    addr: std::net::SocketAddr,
    cfg: Arc<rustls::ClientConfig>,
    path: &str,
    bearer: Option<&str>,
) -> std::result::Result<(u16, String), String> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let tcp = tokio::net::TcpStream::connect(addr)
        .await
        .map_err(|e| e.to_string())?;
    let name = rustls_pki_types::ServerName::try_from("127.0.0.1").unwrap();
    let mut s = tokio_rustls::TlsConnector::from(cfg)
        .connect(name, tcp)
        .await
        .map_err(|e| e.to_string())?;
    let auth = bearer
        .map(|b| format!("Authorization: Bearer {b}\r\n"))
        .unwrap_or_default();
    let req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{auth}Connection: close\r\n\r\n");
    s.write_all(req.as_bytes())
        .await
        .map_err(|e| e.to_string())?;
    let mut buf = Vec::new();
    s.read_to_end(&mut buf).await.map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&buf).into_owned();
    let code = text
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse().ok())
        .ok_or_else(|| format!("no HTTP response: {text:?}"))?;
    let body = text
        .split("\r\n\r\n")
        .nth(1)
        .unwrap_or_default()
        .to_string();
    Ok((code, body))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mtls_and_bearer() {
    use konyok_server::tls::{Bearer, ListenerConfig, TlsConfig, bind, serve, with_bearer};
    let app = App::basic();
    let dir = tls_dir();
    let cfg = ListenerConfig {
        bind: "127.0.0.1:0".into(),
        tls: Some(TlsConfig {
            cert: dir.join("server-chain.crt"),
            key: dir.join("server.key"),
            client_ca: Some(dir.join("ca.crt")),
        }),
        bearer_file: Some(dir.join("api-key")),
        ..ListenerConfig::default()
    };
    let bearer = Bearer::from_file(&dir.join("api-key")).unwrap();
    let r = with_bearer(router(app.state.clone()), bearer, vec!["/health".into()]);
    let bound = bind(&cfg).await.unwrap();
    let addr = bound.addr;
    let (sd_tx, sd_rx) = tokio::sync::watch::channel(false);
    let server = tokio::spawn(serve(bound, r, sd_rx, Duration::from_secs(5)));
    let token = std::fs::read_to_string(dir.join("api-key")).unwrap();
    let token = token.trim();

    let no_cert = https(addr, client_config(None), "/health", None).await;
    assert!(no_cert.is_err(), "{no_cert:?}");
    let rogue = https(
        addr,
        client_config(Some(("rogue-client.crt", "rogue-client.key"))),
        "/health",
        None,
    )
    .await;
    assert!(rogue.is_err(), "{rogue:?}");
    let good = client_config(Some(("client.crt", "client.key")));
    let (code, body) = https(addr, good.clone(), "/health", None).await.unwrap();
    assert_eq!(code, 200, "{body}");
    let (code, body) = https(addr, good.clone(), "/v1/models", None).await.unwrap();
    assert_eq!(code, 401);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap(),
        json!({"detail": "invalid or missing bearer token"})
    );
    let (code, _) = https(addr, good.clone(), "/v1/models", Some("wrong"))
        .await
        .unwrap();
    assert_eq!(code, 401);
    let (code, body) = https(addr, good.clone(), "/v1/models", Some(token))
        .await
        .unwrap();
    assert_eq!(code, 200, "{body}");
    assert!(body.contains("\"alpha\""));

    sd_tx.send(true).unwrap();
    tokio::time::timeout(Duration::from_secs(10), server)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(tokio::net::TcpStream::connect(addr).await.is_err());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tls_key_formats_and_bad_material() {
    use konyok_server::tls::{TlsConfig, server_config};
    let dir = tls_dir();
    for key in ["server.key", "server-sec1.key"] {
        server_config(&TlsConfig {
            cert: dir.join("server-chain.crt"),
            key: dir.join(key),
            client_ca: Some(dir.join("ca.crt")),
        })
        .unwrap();
    }
    assert!(
        server_config(&TlsConfig {
            cert: dir.join("server-chain.crt"),
            key: dir.join("client.key"),
            client_ca: None,
        })
        .is_err()
    );
    assert!(
        server_config(&TlsConfig {
            cert: dir.join("nope.crt"),
            key: dir.join("server.key"),
            client_ca: None,
        })
        .is_err()
    );
    assert!(
        server_config(&TlsConfig {
            cert: dir.join("server-chain.crt"),
            key: dir.join("server.key"),
            client_ca: Some(dir.join("api-key")),
        })
        .is_err()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plain_listener_graceful_shutdown_finishes_running_requests() {
    use konyok_server::tls::{ListenerConfig, bind, serve};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let app = App::basic();
    let bound = bind(&ListenerConfig {
        bind: "127.0.0.1:0".into(),
        ..ListenerConfig::default()
    })
    .await
    .unwrap();
    let addr = bound.addr;
    let (sd_tx, sd_rx) = tokio::sync::watch::channel(false);
    let server = tokio::spawn(serve(
        bound,
        router(app.state.clone()),
        sd_rx,
        Duration::from_secs(10),
    ));
    let body = json!({"model": "m:fast", "messages": user("count"), "temperature": 0}).to_string();
    let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
    s.write_all(
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .as_bytes(),
    )
    .await
    .unwrap();
    tokio::time::sleep(Duration::from_millis(20)).await;
    sd_tx.send(true).unwrap();
    let mut buf = Vec::new();
    s.read_to_end(&mut buf).await.unwrap();
    let text = String::from_utf8_lossy(&buf);
    assert!(text.starts_with("HTTP/1.1 200"), "{text}");
    assert!(text.contains("1 2 3 4 5 6 7 8 9 10 11 12"), "{text}");
    tokio::time::timeout(Duration::from_secs(10), server)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
}

const LLAMASWAP_VECTORS: &str = include_str!("data/llamaswap-vectors.json");

/// Python's `quote(s, safe='')`: every byte outside `[A-Za-z0-9_.~-]` as `%XX`.
fn quote(s: &str) -> String {
    s.bytes()
        .map(|b| {
            if b.is_ascii_alphanumeric() || b"_.~-".contains(&b) {
                (b as char).to_string()
            } else {
                format!("%{b:02X}")
            }
        })
        .collect()
}

/// The vector pattern grammar of `llamaswap-vectors.json`.
fn vmatch(p: &Value, v: &Value, at: &str) -> std::result::Result<(), String> {
    if let Some(s) = p.as_str()
        && s.starts_with('$')
    {
        let ok = match s {
            "$any" => true,
            "$num" => v.is_number(),
            "$int" => v.is_i64() || v.is_u64(),
            "$str" => v.is_string(),
            _ if s.starts_with("$re:") => v
                .as_str()
                .is_some_and(|t| s[4..].split('|').any(|alt| alt == t)),
            _ => p == v,
        };
        return if ok {
            Ok(())
        } else {
            Err(format!("{at}: {v} !~ {s}"))
        };
    }
    if let Some(o) = p.as_object() {
        for q in ["$each", "$some", "$none"] {
            if let Some(inner) = o.get(q) {
                let Some(items) = v.as_array() else {
                    return Err(format!("{at}: not a list"));
                };
                let hits: Vec<bool> = items.iter().map(|i| vmatch(inner, i, at).is_ok()).collect();
                let ok = match q {
                    "$each" => hits.iter().all(|h| *h),
                    "$some" => hits.iter().any(|h| *h),
                    _ => !hits.iter().any(|h| *h),
                };
                return if ok {
                    Ok(())
                } else {
                    Err(format!("{at}: {q} {inner} fails on {v}"))
                };
            }
        }
        let Some(vo) = v.as_object() else {
            return Err(format!("{at}: not an object: {v}"));
        };
        let keys: Vec<&String> = o.keys().filter(|k| *k != "$exact").collect();
        if o.get("$exact") == Some(&Value::Bool(true)) && vo.len() != keys.len() {
            return Err(format!("{at}: keys of {v} != {keys:?}"));
        }
        for k in keys {
            let Some(x) = vo.get(k) else {
                return Err(format!("{at}.{k}: missing"));
            };
            vmatch(&o[k], x, &format!("{at}.{k}"))?;
        }
        return Ok(());
    }
    if let Some(a) = p.as_array() {
        let Some(va) = v.as_array().filter(|va| va.len() == a.len()) else {
            return Err(format!("{at}: not a list of {}", a.len()));
        };
        for (i, (pi, vi)) in a.iter().zip(va).enumerate() {
            vmatch(pi, vi, &format!("{at}[{i}]"))?;
        }
        return Ok(());
    }
    if p == v {
        Ok(())
    } else {
        Err(format!("{at}: {v} != {p}"))
    }
}

/// Every vector of the harness file, read and write, in order, on `app` with `{model}` = `m`.
async fn run_llamaswap_vectors(app: &App, alias: &str) {
    let doc: Value = serde_json::from_str(LLAMASWAP_VECTORS).unwrap();
    assert_eq!(doc["contract"], "hh.upstream.llamaswap@1");
    let subst = |s: &str, enc: bool| {
        let f = |x: &str| if enc { quote(x) } else { x.to_string() };
        s.replace("{model}", &f("m"))
            .replace("{alias}", &f(alias))
            .replace("{unknown}", &f("konyok-no-such-model"))
    };
    let mut failed = Vec::new();
    let vectors = doc["vectors"].as_array().unwrap();
    assert!(vectors.len() >= 25);
    for v in vectors {
        let id = v["id"].as_str().unwrap();
        let path = subst(v["path"].as_str().unwrap(), true);
        let expect: Value = serde_json::from_str(&subst(&v["expect"].to_string(), false)).unwrap();
        if v.get("guard").and_then(|g| g.as_str()) == Some("ready") {
            let (_, r) = app.call("GET", "/running", None).await;
            let ready = r["running"]
                .as_array()
                .unwrap()
                .iter()
                .any(|e| e["model"] == "m" && e["state"] == "ready");
            assert!(ready, "{id}: the guarded vector would be skipped: {r}");
        }
        let (s, hdr, b) = app.raw(v["method"].as_str().unwrap(), &path, None).await;
        if expect["status"].as_u64() != Some(u64::from(s.as_u16())) {
            failed.push(format!(
                "{id}: status {s}, want {} ({})",
                expect["status"],
                String::from_utf8_lossy(&b)
            ));
            continue;
        }
        if let Some(t) = expect.get("text").and_then(|t| t.as_str()) {
            if b != t.as_bytes() {
                failed.push(format!(
                    "{id}: body {:?} != {t:?}",
                    String::from_utf8_lossy(&b)
                ));
            }
            let ct = hdr
                .get("content-type")
                .and_then(|c| c.to_str().ok())
                .unwrap_or("");
            assert!(ct.starts_with("text/plain"), "{id}: content-type {ct}");
        }
        if let Some(p) = expect.get("json") {
            match serde_json::from_slice::<Value>(&b) {
                Ok(body) => {
                    if let Err(why) = vmatch(p, &body, "$") {
                        failed.push(format!("{id}: {why}"));
                    }
                }
                Err(_) => failed.push(format!("{id}: not JSON: {}", String::from_utf8_lossy(&b))),
            }
        }
    }
    assert!(failed.is_empty(), "alias {alias}: {failed:#?}");
}

#[test]
fn llamaswap_vector_grammar() {
    assert_eq!(quote("m:fast"), "m%3Afast");
    assert_eq!(quote("bonsai-2-27b"), "bonsai-2-27b");
    let p = json!({"running": {"$some": {"model": "m", "state": "$re:starting|ready"}}});
    assert!(
        vmatch(
            &p,
            &json!({"running": [{"model": "x"}, {"model": "m", "state": "ready"}]}),
            "$"
        )
        .is_ok()
    );
    assert!(
        vmatch(
            &p,
            &json!({"running": [{"model": "m", "state": "readyx"}]}),
            "$"
        )
        .is_err()
    );
    assert!(
        vmatch(
            &json!({"$none": {"model": "m"}}),
            &json!([{"model": "m"}]),
            "$"
        )
        .is_err()
    );
    assert!(vmatch(&json!({"$each": "$str"}), &json!(["a", 1]), "$").is_err());
    assert!(
        vmatch(
            &json!({"$exact": true, "a": 1}),
            &json!({"a": 1, "b": 2}),
            "$"
        )
        .is_err()
    );
    assert!(
        vmatch(
            &json!({"$exact": true, "running": []}),
            &json!({"running": []}),
            "$"
        )
        .is_ok()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn llamaswap_vectors() {
    for alias in ["alpha", "m:fast"] {
        let app = App::basic();
        let (s, r) = app.call("POST", "/admin/models/m/load", None).await;
        assert_eq!(s, StatusCode::OK, "{r}");
        run_llamaswap_vectors(&app, alias).await;
        let (_, st) = app.call("GET", "/status", None).await;
        assert_eq!(
            model_status(&st, "m")["state"],
            "ready",
            "the last vector leaves m loaded"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn llamaswap_running_and_models_shapes() {
    let app = App::basic();
    let (_, r) = app.call("GET", "/running", None).await;
    assert_eq!(r, json!({"running": []}));
    let (s, h) = app.call("GET", "/upstream/alpha/health", None).await;
    assert_eq!((s, h), (StatusCode::OK, json!({"status": "ok"})));
    let (_, r) = app.call("GET", "/running", None).await;
    let e = &r["running"][0];
    assert_eq!(
        (e["model"].clone(), e["state"].clone(), e["ttl"].clone()),
        (json!("m"), json!("ready"), json!(0))
    );
    assert_eq!(e["proxy"], "");
    let me = std::env::args().collect::<Vec<_>>().join(" ");
    assert_eq!(e["cmd"], me.as_str());
    let (_, m) = app.call("GET", "/v1/models", None).await;
    assert_eq!(
        m["data"][0]["meta"],
        json!({"llamaswap": {"aliases": ["alpha", "m:fast"], "type": "model"}})
    );
    assert!(m["data"][1].get("meta").is_none(), "{m}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn llamaswap_passthrough_paths_load_nothing_but_v1_models_does() {
    let app = App::basic();
    for path in [
        "/upstream/m/slots",
        "/upstream/m/lora-adapters",
        "/upstream/m/props",
        "/upstream/m/v1/chat/completions",
    ] {
        let (s, e) = app.call("GET", path, None).await;
        assert_eq!(s, StatusCode::NOT_FOUND, "{path}: {e}");
        assert_eq!(
            (e["src"].clone(), e["error"]["code"].clone()),
            (json!("konyok"), json!("not_found"))
        );
    }
    let (s, _) = app
        .call(
            "POST",
            "/upstream/m/slots/0?action=save",
            Some(json!({"filename": "x"})),
        )
        .await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    let (_, r) = app.call("GET", "/running", None).await;
    assert_eq!(
        r,
        json!({"running": []}),
        "a passthrough path must not load the model"
    );
    let (s, m) = app.call("GET", "/upstream/m%3Afast/v1/models", None).await;
    assert_eq!(s, StatusCode::OK);
    assert!(m["data"].is_array());
    let (_, r) = app.call("GET", "/running", None).await;
    assert_eq!(r["running"][0]["model"], "m");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn llamaswap_unload_drains_running_requests_then_409() {
    for (drain_s, release_after, want) in [
        (0.3, None, StatusCode::CONFLICT),
        (10.0, Some(Duration::from_millis(300)), StatusCode::OK),
    ] {
        let d = Dir::new("drain");
        let m = d.model("m", 10, SCRIPTS);
        let toml = format!(
            "[budgets_mib]\nhost = 4096\n[reserve_mib]\nhost = 0\n{}",
            entry("m", &m, "")
        );
        let opts = ServerOptions {
            unload_drain_s: drain_s,
            ..ServerOptions::default()
        };
        let app = App::new(&toml, d, opts);
        let lease = app.state.registry.acquire("m").await.unwrap();
        let releaser = tokio::spawn(async move {
            match release_after {
                Some(after) => {
                    tokio::time::sleep(after).await;
                    drop(lease);
                }
                None => {
                    tokio::time::sleep(Duration::from_secs(2)).await;
                    drop(lease);
                }
            }
        });
        let t0 = std::time::Instant::now();
        let (s, b) = app.call("POST", "/api/models/unload/m", None).await;
        assert_eq!(s, want, "drain {drain_s}: {b}");
        if want == StatusCode::CONFLICT {
            assert_eq!(
                (b["error"]["code"].clone(), b["src"].clone()),
                (json!("conflict"), json!("konyok"))
            );
            assert!(
                t0.elapsed() >= Duration::from_millis(250),
                "it drained first"
            );
            let (_, r) = app.call("GET", "/running", None).await;
            assert_eq!(
                r["running"][0]["state"], "ready",
                "a request in flight is never cut"
            );
            let (s, _) = app.call("GET", "/unload", None).await;
            assert_eq!(s, StatusCode::CONFLICT);
        } else {
            assert_eq!(b, json!("OK"));
            let (_, r) = app.call("GET", "/running", None).await;
            assert_eq!(r, json!({"running": []}));
        }
        releaser.await.unwrap();
    }
}
