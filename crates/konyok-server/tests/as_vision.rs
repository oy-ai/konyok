// SPDX-License-Identifier: Apache-2.0

//! M3 W5-09: the images of a chat request are prepared by the model's vision encoder
//! ([`Model::as_vision`]); each media marker of the rendered prompt becomes the image's
//! `n_tokens` placeholder rows. A model without one answers `Unsupported`.
//!
//! `srvvis` is a real `ModelArch` registered in this test binary only: a tiny GGUF and a
//! scheduler-driven `CausalLm` (its forward always fails: no request here gets that far). With
//! `srvvis.rows` in its metadata it has a stub [`VisionEncoder`] whose images become that many
//! rows; `prepare` records the bytes it was given and refuses the image `no`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use axum::body::Body;
use axum::http::{Request, StatusCode};
use konyok_core::{Bytes, DType, Error, MemoryUsage, Plugin, Result, register};
use konyok_decode::testing::ByteTokenizer;
use konyok_graph::{
    ArchRegistry, CacheLayout, CausalLm, EstimateRequest, ForwardBatch, ForwardCtx, ForwardOutput,
    LayerCacheKind, LayerSchedule, LoadRequest, Model, ModelArch, ModelInfo, SequenceCache,
};
use konyok_loader::ArchSpec;
use konyok_loader::gguf::{GgufValue, GgufWriter};
use konyok_media::{Media, Pre, Rows, VisionEncoder};
use konyok_runtime::{MemoryManager, ModelRegistry, RegistryConfig};
use konyok_server::config::ServerOptions;
use konyok_server::{AppState, router};
use konyok_tokenizer::Tokenizer;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use tower::ServiceExt;

const SPEC: &str = r#"
id = "srvvis"
description = "konyok-server vision-prompt test"
family = "causal_lm"
[match]
gguf_architecture = ["srvvis"]
[layers]
count = 1
kinds = { uniform = { kind = "x" } }
[tensors]
x = "x"
[blocks.x]
"#;

const TEMPLATE: &str = include_str!("data/bonsai-chat-template.jinja");

/// The image bytes every encoder's `prepare` was given, in order.
static PREPARED: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

#[derive(Debug)]
struct Enc {
    rows: usize,
}

impl VisionEncoder for Enc {
    fn prepare(&self, bytes: &[u8]) -> Result<Media> {
        PREPARED.lock().unwrap().push(bytes.to_vec());
        if bytes == b"no" {
            return Err(Error::InvalidInput("srvvis: not an image".into()));
        }
        Ok(Media {
            key: bytes.iter().map(|&b| u64::from(b)).sum(),
            n_tokens: self.rows,
            pre: Pre {
                entries: Vec::new(),
                tiles: [1, 1],
                overview: None,
            },
            lead: Vec::new(),
            tail: Vec::new(),
            pad: 0,
            grid: [1, self.rows as u32],
        })
    }
    fn encode(&self, m: &Media) -> Result<Rows> {
        Ok(Rows {
            n: m.n_tokens,
            dim: 1,
            data: vec![0.0; m.n_tokens],
            grid: m.grid,
        })
    }
}

#[derive(Debug)]
struct VisArch;

impl Plugin for VisArch {
    fn id(&self) -> &'static str {
        "srvvis"
    }
}

impl ModelArch for VisArch {
    fn spec(&self) -> Result<&ArchSpec> {
        static S: OnceLock<ArchSpec> = OnceLock::new();
        if let Some(s) = S.get() {
            return Ok(s);
        }
        let s = ArchSpec::from_toml(SPEC)?;
        Ok(S.get_or_init(|| s))
    }

    fn load(&self, req: LoadRequest<'_>) -> Result<Box<dyn Model>> {
        let rows = req
            .source
            .metadata()
            .get("srvvis.rows")
            .and_then(|v| v.as_u64());
        Ok(Box::new(VisModel {
            info: ModelInfo {
                arch: "srvvis".into(),
                family: konyok_loader::arch::ModelFamily::CausalLm,
                n_layers: 1,
                vocab_size: Some(ByteTokenizer::default().vocab_size()),
                n_ctx_train: None,
                weights_sha256: None,
                numerics: req.options.numerics,
            },
            tok: ByteTokenizer::new(Some(TEMPLATE.into())),
            enc: rows.map(|r| Enc { rows: r as usize }),
        }))
    }

    fn estimate_bytes(&self, _req: &EstimateRequest<'_>) -> Result<Bytes> {
        Ok(Bytes(1 << 20))
    }
}

register!(ArchRegistry, VisArch);

struct VisModel {
    info: ModelInfo,
    tok: ByteTokenizer,
    enc: Option<Enc>,
}

impl std::fmt::Debug for VisModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("VisModel")
    }
}

impl Model for VisModel {
    fn info(&self) -> &ModelInfo {
        &self.info
    }
    fn memory(&self) -> MemoryUsage {
        MemoryUsage::default()
    }
    fn as_causal_lm(&self) -> Option<&dyn CausalLm> {
        Some(self)
    }
    fn as_vision(&self) -> Option<&dyn VisionEncoder> {
        self.enc.as_ref().map(|e| e as &dyn VisionEncoder)
    }
}

impl CausalLm for VisModel {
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
        Err(Error::Internal("srvvis: forward ran".into()))
    }
}

struct Dir(PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A server with model `vis` (a vision encoder of `rows` rows per image) and `text` (none).
fn app(rows: u64) -> (AppState, Dir) {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let d = Dir(std::env::temp_dir().join(format!(
        "konyok-server-vision-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::SeqCst)
    )));
    std::fs::create_dir_all(&d.0).unwrap();
    let mut toml = String::from("[budgets_mib]\nhost = 1024\n[reserve_mib]\nhost = 0\n");
    for (id, rows) in [("vis", Some(rows)), ("text", None)] {
        let mut w = GgufWriter::new();
        w.kv("general.architecture", GgufValue::Str("srvvis".into()))
            .kv("tokenizer.chat_template", GgufValue::Str(TEMPLATE.into()));
        if let Some(r) = rows {
            w.kv("srvvis.rows", GgufValue::U64(r));
        }
        w.tensor("x", &[4], konyok_core::GgmlType::F32, vec![0u8; 16]);
        let p = d.0.join(format!("{id}.gguf"));
        w.write(&p).unwrap();
        toml.push_str(&format!(
            "[[model]]\nid = \"{id}\"\npath = \"{}\"\ndevice = \"flex\"\n",
            p.display()
        ));
    }
    let reg = ModelRegistry::new(
        RegistryConfig::from_toml(&toml).unwrap(),
        MemoryManager::new(),
    )
    .unwrap();
    (
        AppState::with_options(Arc::new(reg), ServerOptions::default()).unwrap(),
        d,
    )
}

/// A chat request with the images `imgs` (their bytes, as data URLs) after a text part.
fn chat(model: &str, imgs: &[&[u8]]) -> Request<Body> {
    use base64::Engine as _;
    let mut parts = vec![json!({"type": "text", "text": "What is this?"})];
    for b in imgs {
        let url = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(b)
        );
        parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
    }
    let body = json!({"model": model, "max_tokens": 4,
                      "messages": [{"role": "user", "content": parts}]});
    Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

async fn call(state: &AppState, req: Request<Body>) -> (StatusCode, String) {
    let resp = router(state.clone()).oneshot(req).await.unwrap();
    let status = resp.status();
    let b = axum::body::to_bytes(resp.into_body(), 1 << 20)
        .await
        .unwrap();
    let v: Value = serde_json::from_slice(&b).unwrap();
    (status, v.to_string())
}

/// The images among `ours` that an encoder prepared since `n` (the tests run in parallel and
/// share [`PREPARED`]; each sends bytes of its own).
fn prepared_since(n: usize, ours: &[&[u8]]) -> Vec<Vec<u8>> {
    PREPARED.lock().unwrap()[n..]
        .iter()
        .filter(|b| ours.contains(&b.as_slice()))
        .cloned()
        .collect()
}

/// The prompt length a context-overflow error names.
fn prompt_tokens(body: &str) -> usize {
    body.split("the prompt has ")
        .nth(1)
        .and_then(|s| s.split(' ').next())
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("{body}"))
}

/// Every image of the request is prepared by `as_vision`, in order, and becomes its `n_tokens`
/// rows of the prompt: two images of 2,500 rows overflow the 4,096-token context, and with
/// 3,000 rows each the prompt is exactly 1,000 tokens longer.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn images_go_through_as_vision() {
    let mut lens = Vec::new();
    for rows in [2500, 3000] {
        let (state, _d) = app(rows);
        let n = PREPARED.lock().unwrap().len();
        let (status, body) = call(&state, chat("vis", &[b"one", b"two"])).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(body.contains("the context size is 4096"), "{body}");
        lens.push(prompt_tokens(&body));
        assert_eq!(
            prepared_since(n, &[b"one", b"two"]),
            vec![b"one".to_vec(), b"two".to_vec()]
        );
    }
    assert!((5000..5500).contains(&lens[0]), "{lens:?}");
    assert_eq!(lens[1] - lens[0], 1000, "{lens:?}");
}

/// A small image fits: it is prepared by the encoder and the request gets past the prompt (what
/// the scheduler does with it is not this task's).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_image_that_fits_is_prepared() {
    let (state, _d) = app(8);
    let n = PREPARED.lock().unwrap().len();
    let (_, body) = call(&state, chat("vis", &[b"hi"])).await;
    assert!(!body.contains("not supported by this model"), "{body}");
    assert_eq!(prepared_since(n, &[b"hi"]), vec![b"hi".to_vec()]);
}

/// The encoder's refusal is the request's error.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_refused_image_fails_the_request() {
    let (state, _d) = app(8);
    let (status, body) = call(&state, chat("vis", &[b"no"])).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body.contains("srvvis: not an image"), "{body}");
}

/// A model without a vision encoder answers `Unsupported` (501) to an image.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_model_without_as_vision_is_unsupported() {
    let (state, _d) = app(8);
    let (status, body) = call(&state, chat("text", &[b"hi"])).await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
    assert!(
        body.contains("image input is not supported by this model"),
        "{body}"
    );
}

/// 6S03c (): `media_route` keeps images-only requests of a model with a
/// vision attachment (here a native `srvvis` model with an `mmproj` FIELD, not `extra.mmproj`)
/// on this server; a model without one still goes to its `media_upstream`.
#[test]
fn media_route_keeps_images_of_a_model_with_a_vision_attachment() {
    let d = Dir(std::env::temp_dir().join(format!("konyok-server-route-{}", std::process::id())));
    std::fs::create_dir_all(&d.0).unwrap();
    let mut toml = String::from("[budgets_mib]\nhost = 1024\n[reserve_mib]\nhost = 0\n");
    for (id, field) in [("withenc", "mmproj = \"enc.gguf\"\n"), ("noenc", "")] {
        let mut w = GgufWriter::new();
        w.kv("general.architecture", GgufValue::Str("srvvis".into()));
        w.tensor("x", &[4], konyok_core::GgmlType::F32, vec![0u8; 16]);
        let p = d.0.join(format!("{id}.gguf"));
        w.write(&p).unwrap();
        toml.push_str(&format!(
            "[[model]]\nid = \"{id}\"\npath = \"{}\"\ndevice = \"flex\"\n{field}\
             [model.options.extra]\nmedia_upstream = \"peer\"\n",
            p.display()
        ));
    }
    let reg = ModelRegistry::new(
        RegistryConfig::from_toml(&toml).unwrap(),
        MemoryManager::new(),
    )
    .unwrap();
    let state = AppState::with_options(Arc::new(reg), ServerOptions::default()).unwrap();
    let body = |model: &str| {
        json!({"model": model, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "What is this?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}]})
        .to_string()
        .into_bytes()
    };
    let out = konyok_server::upstream::media_route(&state, &body("noenc"));
    assert_eq!(out.map(|(peer, _)| peer).as_deref(), Some("peer"));
    let kept = konyok_server::upstream::media_route(&state, &body("withenc"));
    assert!(
        kept.is_none(),
        "routed upstream: {:?}",
        kept.map(|(p, _)| p)
    );
}
