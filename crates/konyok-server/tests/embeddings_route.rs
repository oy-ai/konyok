// SPDX-License-Identifier: Apache-2.0

//! The native `/v1/embeddings` route: a fake `srvembed` model behind the real router, no model
//! file (a tiny GGUF the test writes). The model has one KV layer (1 head, dimension 1); its
//! forward panics on a token id not below the vocabulary size, advances each cache, and gives
//! `ctx.tap` one `result_norm` tensor with a row of three numbers per sequence: the last token
//! id, `pos0` plus the number of tokens of the chunk, and 1. It returns the same rows as logits.
//! A static counter counts the forwards.
//!
//! Covered: raw rows come back in input order, rows are unit length by default, the encoded
//! format holds the same numbers, token lists match text, a long input is cut into batches, an
//! unknown token id is refused before the model runs, and bad requests are refused.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use axum::body::Body;
use axum::http::{Request, StatusCode};
use base64::Engine as _;
use burn::tensor::{Device, Tensor, TensorData};
use konyok_core::{Bytes, DType, MemoryUsage, Plugin, Result, register};
use konyok_decode::testing::ByteTokenizer;
use konyok_graph::{
    ArchRegistry, CacheLayout, CausalLm, EstimateRequest, ForwardBatch, ForwardCtx, ForwardOutput,
    LayerCacheKind, LayerSchedule, LoadRequest, Model, ModelArch, ModelInfo, SequenceCache,
};
use konyok_loader::ArchSpec;
use konyok_loader::gguf::{GgufValue, GgufWriter};
use konyok_runtime::{MemoryManager, ModelRegistry, RegistryConfig};
use konyok_server::config::ServerOptions;
use konyok_server::{AppState, router};
use konyok_tokenizer::Tokenizer;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, OnceLock};
use tower::ServiceExt;

/// Forwards the fake model ran; the whole test binary shares it, so the tests run one at a time.
static FORWARDS: AtomicUsize = AtomicUsize::new(0);

/// The tests share the process-wide embedding lock and the forward counter: one at a time.
static ROUTE_LOCK: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(|| tokio::sync::Mutex::new(()));

async fn exclusive() -> tokio::sync::MutexGuard<'static, ()> {
    ROUTE_LOCK.lock().await
}

const SPEC: &str = r#"
id = "srvembed"
description = "konyok-server embeddings test"
family = "causal_lm"
[match]
gguf_architecture = ["srvembed"]
[layers]
count = 1
kinds = { uniform = { kind = "x" } }
[tensors]
x = "x"
[blocks.x]
"#;

/// The fake embedding model: one KV layer (1 head, dimension 1), a byte tokenizer.
struct EmbedModel {
    info: ModelInfo,
    tokenizer: ByteTokenizer,
    device: Device,
}

impl std::fmt::Debug for EmbedModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("EmbedModel")
    }
}

impl Model for EmbedModel {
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

impl CausalLm for EmbedModel {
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
        &self.tokenizer
    }

    fn forward(
        &self,
        batch: &ForwardBatch,
        caches: &mut [&mut dyn SequenceCache],
        ctx: &mut ForwardCtx<'_>,
    ) -> Result<ForwardOutput> {
        FORWARDS.fetch_add(1, Ordering::SeqCst);
        let vocabulary = self.tokenizer.vocab_size();
        let mut hidden_rows: Vec<f32> = Vec::with_capacity(batch.seqs.len() * 3);
        let mut logits = Vec::with_capacity(batch.seqs.len());
        for (seq, cache) in batch.seqs.iter().zip(caches.iter_mut()) {
            for &id in &seq.tokens {
                if id as usize >= vocabulary {
                    panic!("srvembed: token id {id} is not in the vocabulary");
                }
            }
            cache.advance(seq.tokens.len())?;
            let last = *seq.tokens.last().expect("a chunk has at least one token");
            let row = [last as f32, (seq.pos0 + seq.tokens.len()) as f32, 1.0];
            hidden_rows.extend(row);
            logits.push(Tensor::from_data(
                TensorData::new(row.to_vec(), [1, 3]),
                &self.device,
            ));
        }
        let hidden = Tensor::from_data(
            TensorData::new(hidden_rows, [batch.seqs.len(), 3]),
            &self.device,
        );
        if let Some(tap) = ctx.tap.as_deref_mut() {
            tap.tap("result_norm", None, &hidden)?;
        }
        Ok(ForwardOutput { logits })
    }
}

#[derive(Debug)]
struct EmbedArch;

impl Plugin for EmbedArch {
    fn id(&self) -> &'static str {
        "srvembed"
    }
}

impl ModelArch for EmbedArch {
    fn spec(&self) -> Result<&ArchSpec> {
        static S: OnceLock<ArchSpec> = OnceLock::new();
        if let Some(s) = S.get() {
            return Ok(s);
        }
        let s = ArchSpec::from_toml(SPEC)?;
        Ok(S.get_or_init(|| s))
    }

    fn load(&self, request: LoadRequest<'_>) -> Result<Box<dyn Model>> {
        let no_training_context = None;
        Ok(Box::new(EmbedModel {
            info: ModelInfo {
                arch: "srvembed".into(),
                family: konyok_loader::arch::ModelFamily::CausalLm,
                n_layers: 1,
                vocab_size: Some(ByteTokenizer::default().vocab_size()),
                n_ctx_train: no_training_context,
                weights_sha256: None,
                numerics: request.options.numerics,
            },
            tokenizer: ByteTokenizer::default(),
            device: request.device.clone(),
        }))
    }

    fn estimate_bytes(&self, _request: &EstimateRequest<'_>) -> Result<Bytes> {
        Ok(Bytes(1 << 20))
    }
}

register!(ArchRegistry, EmbedArch);

struct Dir(PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// One model `m` behind a fresh state: a tiny GGUF, `[budgets_mib] host = 1024`,
/// `[reserve_mib] host = 0`, device `flex`.
fn app(options: ServerOptions) -> (AppState, Dir) {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let dir = Dir(konyok_testkit::tiny::temp_root().join(format!(
        "konyok-server-embed-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::SeqCst)
    )));
    std::fs::create_dir_all(&dir.0).unwrap();
    let mut w = GgufWriter::new();
    w.kv("general.architecture", GgufValue::Str("srvembed".into()));
    w.tensor("x", &[4], konyok_core::GgmlType::F32, vec![0u8; 16]);
    let path = dir.0.join("m.gguf");
    w.write(&path).unwrap();
    let toml = format!(
        "[budgets_mib]\nhost = 1024\n[reserve_mib]\nhost = 0\n[[model]]\nid = \"m\"\npath = \"{}\"\ndevice = \"flex\"\n",
        path.display()
    );
    let registry = Arc::new(
        ModelRegistry::new(
            RegistryConfig::from_toml(&toml).unwrap(),
            MemoryManager::new(),
        )
        .unwrap(),
    );
    let state = AppState::with_options(registry, options).unwrap();
    (state, dir)
}

async fn post(state: &AppState, body: Value) -> (StatusCode, Value) {
    let request = Request::builder()
        .method("POST")
        .uri("/v1/embeddings")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let response = router(state.clone()).oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .unwrap();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rows_come_back_raw_in_input_order() {
    let _exclusive = exclusive().await;
    FORWARDS.store(0, Ordering::SeqCst);
    let (state, _dir) = app(ServerOptions::default());
    let (status, body) = post(
        &state,
        json!({"model": "m", "input": ["ab", "c"], "embd_normalize": -1}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["object"], json!("list"));
    let data = body["data"].as_array().expect("data");
    assert_eq!(data.len(), 2);
    assert_eq!(data[0]["embedding"], json!([98.0, 2.0, 1.0]));
    assert_eq!(data[1]["embedding"], json!([99.0, 1.0, 1.0]));
    assert_eq!(data[0]["index"], json!(0));
    assert_eq!(data[1]["index"], json!(1));
    assert_eq!(data[0]["object"], json!("embedding"));
    assert_eq!(data[1]["object"], json!("embedding"));
    assert_eq!(body["usage"]["prompt_tokens"], json!(3));
    assert_eq!(body["usage"]["total_tokens"], json!(3));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rows_are_unit_length_by_default() {
    let _exclusive = exclusive().await;
    FORWARDS.store(0, Ordering::SeqCst);
    let (state, _dir) = app(ServerOptions::default());
    let (status, body) = post(&state, json!({"model": "m", "input": "ab"})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let row = body["data"][0]["embedding"].as_array().expect("embedding");
    assert_eq!(row.len(), 3);
    let norm = (98.0f64 * 98.0 + 2.0 * 2.0 + 1.0 * 1.0).sqrt();
    for (value, unit) in row.iter().zip([98.0, 2.0, 1.0]) {
        let want = unit / norm;
        let got = value.as_f64().expect("a number");
        assert!((got - want).abs() < 1e-6, "{got} vs {want}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn encoded_format_holds_the_same_numbers() {
    let _exclusive = exclusive().await;
    FORWARDS.store(0, Ordering::SeqCst);
    let (state, _dir) = app(ServerOptions::default());
    let (status, plain) = post(&state, json!({"model": "m", "input": "ab"})).await;
    assert_eq!(status, StatusCode::OK, "{plain}");
    let (status, encoded) = post(
        &state,
        json!({"model": "m", "input": "ab", "encoding_format": "base64"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{encoded}");
    let text = encoded["data"][0]["embedding"].as_str().expect("a string");
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(text)
        .expect("base64");
    assert_eq!(bytes.len() % 4, 0);
    let floats: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|group| f32::from_le_bytes(group.try_into().expect("4 bytes")))
        .collect();
    let want: Vec<f32> = plain["data"][0]["embedding"]
        .as_array()
        .expect("embedding")
        .iter()
        .map(|value| value.as_f64().expect("a number") as f32)
        .collect();
    assert_eq!(floats, want);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn token_lists_match_text() {
    let _exclusive = exclusive().await;
    FORWARDS.store(0, Ordering::SeqCst);
    let (state, _dir) = app(ServerOptions::default());
    let mut rows = Vec::new();
    for input in [json!("ab"), json!([97, 98]), json!([[97, 98]])] {
        let (status, body) = post(
            &state,
            json!({"model": "m", "input": input, "embd_normalize": -1}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        rows.push(body["data"][0]["embedding"].clone());
    }
    assert_eq!(rows[0], json!([98.0, 2.0, 1.0]));
    assert_eq!(rows[1], rows[0]);
    assert_eq!(rows[2], rows[0]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_long_input_is_cut_into_batches() {
    let _exclusive = exclusive().await;
    FORWARDS.store(0, Ordering::SeqCst);
    let (state, _dir) = app(ServerOptions {
        embed_batch_tokens: 4,
        ..ServerOptions::default()
    });
    let (status, body) = post(
        &state,
        json!({"model": "m", "input": "abcdefghij", "embd_normalize": -1}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["data"][0]["embedding"], json!([106.0, 10.0, 1.0]));
    assert_eq!(FORWARDS.load(Ordering::SeqCst), 3);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_unknown_token_id_is_refused_before_the_model_runs() {
    let _exclusive = exclusive().await;
    FORWARDS.store(0, Ordering::SeqCst);
    let (state, _dir) = app(ServerOptions::default());
    let vocabulary = ByteTokenizer::default().vocab_size();
    let (status, body) = post(
        &state,
        json!({"model": "m", "input": [[97], [97, 4000000]]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let message = body["error"]["message"].as_str().expect("a message");
    assert!(message.contains("input 1"), "{message}");
    assert!(message.contains("4000000"), "{message}");
    assert!(message.contains("vocabulary"), "{message}");
    assert_eq!(FORWARDS.load(Ordering::SeqCst), 0);
    let (status, body) = post(&state, json!({"model": "m", "input": [[97, vocabulary]]})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let (status, body) = post(
        &state,
        json!({"model": "m", "input": [[97, vocabulary - 1]], "embd_normalize": -1}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        body["data"][0]["embedding"],
        json!([(vocabulary as f64) - 1.0, 2.0, 1.0])
    );
    assert_eq!(FORWARDS.load(Ordering::SeqCst), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bad_requests_are_refused() {
    let _exclusive = exclusive().await;
    FORWARDS.store(0, Ordering::SeqCst);
    let (state, _dir) = app(ServerOptions::default());
    for body in [
        json!({"model": "m"}),
        json!({"model": "m", "input": []}),
        json!({"model": "m", "input": ""}),
        json!({"model": "m", "input": "ab", "encoding_format": "hex"}),
    ] {
        let (status, reply) = post(&state, body.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {reply}");
        assert!(reply["error"]["message"].is_string(), "{reply}");
    }
}
