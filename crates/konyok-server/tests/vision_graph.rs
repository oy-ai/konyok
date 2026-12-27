// SPDX-License-Identifier: Apache-2.0

//! M2a X01 (qwen35): the registry serves `qwen35` by the graph executor (konyok-exec `DefaultArch`), so
//! an image request goes media_prompt (V12-15) → scheduler (V12-14, V12-12) → `GraphModel` with its
//! vision encoder (V12-21, V12-19) → `run_in` with `media` (V12-20). The model is the tiny qwen35
//! (MDF tiny checkpoint, the tiny byte-level vocabulary) beside the tiny qwen35v mmproj, the vision
//! opts set to the tiny vocabulary's special tokens through the entry's MDF patches; the mmproj is
//! found as a sidecar sibling or named by the registry's `mmproj =` key.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use axum::body::Body;
use axum::http::{Request, StatusCode};
use konyok_runtime::{MemoryManager, ModelRegistry, RegistryConfig};
use konyok_server::config::ServerOptions;
use konyok_server::{AppState, router};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tower::ServiceExt;

struct Dir(PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The tiny qwen35 checkpoint of its MDF (`konyok_mdf::tiny`) with konyok-testkit's tiny vocabulary.
fn tiny_qwen35(path: &Path) {
    use konyok_loader::MetaValue as M;
    std::hint::black_box(konyok_exec::__konyok_plugin_anchor());
    let yaml = konyok_mdf::MdfRegistry::require("qwen35")
        .unwrap()
        .def()
        .yaml;
    let mut dims = konyok_mdf::tiny::tiny_dims("qwen35").unwrap();
    let (toks, types) = konyok_testkit::tiny::qwen35::vocab();
    let strs = |v: Vec<String>| M::Array(v.into_iter().map(M::Str).collect());
    let merges = konyok_testkit::tiny::qwen35::MERGES
        .iter()
        .map(|(a, b)| format!("{a} {b}"));
    dims.extend([
        ("tokenizer.ggml.model".to_string(), M::Str("gpt2".into())),
        ("tokenizer.ggml.pre".to_string(), M::Str("qwen35".into())),
        ("tokenizer.ggml.tokens".to_string(), strs(toks)),
        (
            "tokenizer.ggml.token_type".to_string(),
            M::Array(types.into_iter().map(|t| M::Int(i64::from(t))).collect()),
        ),
        ("tokenizer.ggml.merges".to_string(), strs(merges.collect())),
        ("tokenizer.ggml.eos_token_id".to_string(), M::UInt(0)),
    ]);
    let dims: Vec<(&str, M)> = dims.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let bytes =
        konyok_mdf::tiny::tiny_gguf(yaml, &dims, &|_| konyok_core::GgmlType::F32, 7).unwrap();
    std::fs::write(path, bytes).unwrap();
}

/// A server with model `q`: the tiny qwen35, its mmproj a sibling (`key = false`) or in another
/// directory named by `mmproj =` (`key = true`).
fn app(key: bool) -> (AppState, Dir) {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let d = Dir(std::env::temp_dir().join(format!(
        "konyok-server-vgraph-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::SeqCst)
    )));
    let (mdir, pdir) = (d.0.join("m"), d.0.join("p"));
    std::fs::create_dir_all(&mdir).unwrap();
    std::fs::create_dir_all(&pdir).unwrap();
    let model = mdir.join("tiny-qwen35.gguf");
    tiny_qwen35(&model);
    let fixture =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/vision/tiny/qwen35v.gguf");
    let proj = if key {
        pdir.join("encoder.gguf")
    } else {
        mdir.join("tiny-mmproj.gguf")
    };
    std::fs::copy(fixture, &proj).unwrap();
    let pad = konyok_testkit::tiny::qwen35::token_id("<tool_call>").unwrap();
    let mut toml = format!(
        "[budgets_mib]\nhost = 4096\n[reserve_mib]\nhost = 0\n[[model]]\nid = \"q\"\npath = \"{}\"\n\
         device = \"flex\"\n",
        model.display()
    );
    if key {
        toml.push_str(&format!("mmproj = \"{}\"\n", proj.display()));
    }
    toml.push_str(&format!(
        "[model.options]\nn_ctx = 512\n[model.options.extra.mdf.set]\n\"hparams.img.value\" = {pad}\n\
         \"attach.vision.opts.begin\" = \"<|im_start|>\"\n\"attach.vision.opts.end\" = \"<|im_end|>\"\n\
         \"attach.vision.opts.pad\" = \"<tool_call>\"\n"
    ));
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

fn chat(img: Option<&[u8]>) -> Request<Body> {
    use base64::Engine as _;
    let mut parts = vec![json!({"type": "text", "text": "What is this?"})];
    if let Some(b) = img {
        let url = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(b)
        );
        parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
    }
    let body = json!({"model": "q", "max_tokens": 2, "temperature": 0,
                      "messages": [{"role": "user", "content": parts}]});
    Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

async fn call(state: &AppState, req: Request<Body>) -> (StatusCode, Value) {
    let resp = router(state.clone()).oneshot(req).await.unwrap();
    let status = resp.status();
    let b = axum::body::to_bytes(resp.into_body(), 1 << 20)
        .await
        .unwrap();
    (status, serde_json::from_slice(&b).unwrap())
}

async fn image_request(key: bool) {
    let (state, _d) = app(key);
    let png = std::fs::read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/vision/icon.png"),
    )
    .unwrap();
    let (s, text) = call(&state, chat(None)).await;
    assert_eq!(s, StatusCode::OK, "text request: {text}");
    let (s, img) = call(&state, chat(Some(&png))).await;
    assert_eq!(s, StatusCode::OK, "image request: {img}");
    let n = |v: &Value| v["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(
        n(&img) > n(&text) + 2,
        "image prompt {} vs text {}",
        n(&img),
        n(&text)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_image_runs_through_the_graph_executor_sibling_mmproj() {
    image_request(false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_image_runs_through_the_graph_executor_registry_mmproj() {
    image_request(true).await;
}
