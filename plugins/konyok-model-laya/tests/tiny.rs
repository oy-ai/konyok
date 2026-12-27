// SPDX-License-Identifier: Apache-2.0

//! The plugin end to end on the tiny Laya-shaped snapshot of konyok-testkit (no model files): loading
//! both checkpoints through the architecture registry, the service call, the wire's error cases, the
//! HTTP routes through konyok-server's router and the model registry, and the memory estimate.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use axum::body::Body;
use axum::http::{Request, StatusCode};
use konyok_graph::{LoadOptions, ServiceCtx};
use konyok_model_laya::service::LayaModel;
use konyok_model_laya::systemone::{self, Reply};
use konyok_ops::NumericsProfile;
use konyok_runtime::{MemoryManager, ModelRegistry, RegistryConfig};
use konyok_server::AppState;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tower::ServiceExt;

fn options() -> LoadOptions {
    LoadOptions {
        numerics: NumericsProfile::TorchF32,
        ..LoadOptions::default()
    }
}

fn snapshot(tag: &str) -> PathBuf {
    let dir = konyok_testkit::tiny::scratch_dir(tag);
    konyok_testkit::tiny::laya::write(&dir, 7).unwrap()
}

fn model(tag: &str) -> (LayaModel, PathBuf) {
    let p = snapshot(tag);
    (konyok_model_laya::open(&p, "flex", &options()).unwrap(), p)
}

fn request() -> Value {
    json!({
        "state": {"text": "the choice on the table"},
        "questions": {
            "c": {"type": "choice", "instructions": "which one?", "criteria": {"a": "the first", "b": null, "c": ""}},
            "s": {"type": "score", "instructions": "how much?", "criteria": ["none", "some", "a lot"]},
            "n": {"type": "noul", "instructions": "is it?"},
            "one": {"type": "choice", "instructions": "only", "criteria": ["x"]}
        }
    })
}

#[test]
fn loads_both_checkpoints_and_answers() {
    let (m, _) = model("laya-plugin-answers");
    assert!(m.multilingual.is_some());
    assert_eq!(m.loaded(), vec!["english", "multilingual"]);
    for ck in [&m.english, m.multilingual.as_ref().unwrap()] {
        assert_eq!(ck.encoder.attention_kernels(), ("attn_host", "attn_host"));
    }
    let sha = m.info.weights_sha256.clone().unwrap();
    assert_eq!(sha.len(), 64);
    let d = m.systemone_detailed(&request(), None).unwrap();
    let r = &d.reply;
    assert_eq!(r["model"], "laya-rl-agent");
    assert_eq!(r["routing"]["model"], "english");
    let a = r["answers"].as_object().unwrap();
    assert_eq!(a.keys().collect::<Vec<_>>(), vec!["c", "s", "n", "one"]);
    let p: f64 = a["c"]["probabilities"]
        .as_object()
        .unwrap()
        .values()
        .map(|v| v.as_f64().unwrap())
        .sum();
    assert!((p - 1.0).abs() < 5e-4, "{p}");
    assert!(a["s"]["score"].as_f64().unwrap() >= 0.0);
    assert_eq!(a["s"]["legend"]["2"], "a lot");
    assert_eq!(a["one"]["probabilities"]["x"], 1.0);
    assert_eq!(a["one"]["confidence"], 1.0);
    let tokens: usize = d.rows.iter().map(|r| r.ids.len()).sum();
    assert_eq!(r["usage"]["input_tokens"], tokens);
    assert_eq!(r["usage"]["output_tokens"], 0);
    assert_eq!(
        m.systemone_detailed(&request(), None).unwrap().reply,
        d.reply
    );
    for (qid, q) in request()["questions"].as_object().unwrap() {
        let one = json!({"state": request()["state"], "questions": {qid.clone(): q}});
        let single = m.systemone_detailed(&one, None).unwrap();
        let (x, y) = (
            &single.rows[0].unrounded.probs,
            &d.rows
                .iter()
                .find(|r| &r.qid == qid)
                .unwrap()
                .unrounded
                .probs,
        );
        for (a, b) in x.iter().zip(y.iter()) {
            assert!((a - b).abs() < 1e-5, "{qid}: {a} vs {b}");
        }
    }
    let ru = json!({"state": "Привет, как дела у тебя сегодня?", "questions": {"n": {"type": "noul", "instructions": "?"}}});
    let r = m.systemone_detailed(&ru, None).unwrap().reply;
    assert_eq!(r["routing"]["model"], "multilingual");
    assert!(r["answers"]["n"]["noul"].is_number());
}

#[test]
fn wire_errors_match_laya_serve() {
    let (m, _) = model("laya-plugin-errors");
    let key = Some("k3y");
    let call = |auth: Option<&str>, body: &str| -> Reply {
        match systemone::pre_check(key, auth.map(str::as_bytes), body.as_bytes()) {
            Err(r) => r,
            Ok(req) => systemone::reply_of(konyok_graph::ServiceModel::call(
                &m,
                &req,
                &ServiceCtx::default(),
            )),
        }
    };
    let ok = request().to_string();
    assert_eq!(call(None, &ok).status(), StatusCode::UNAUTHORIZED);
    assert_eq!(
        call(Some("Bearer nope"), &ok).body(),
        json!({"detail": "invalid or missing bearer token"})
    );
    assert_eq!(call(Some("Bearer k3y"), &ok).status(), StatusCode::OK);
    assert_eq!(
        call(Some("Bearer k3y"), "{\"questions\": "),
        Reply::internal_server_error()
    );
    for b in ["{}", "[1]", "\"x\"", "42", "{\"state\": 1}"] {
        assert_eq!(
            call(Some("Bearer k3y"), b).status(),
            StatusCode::BAD_REQUEST,
            "{b}"
        );
    }
    let detail = |body: Value| {
        let r = call(Some("Bearer k3y"), &body.to_string());
        assert_eq!(r.status(), StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        r.body()["detail"].as_str().unwrap().to_string()
    };
    assert_eq!(
        detail(json!({"questions": {"q": {"instructions": "?", "type": "rank"}}})),
        "question 'q': unknown type 'rank'; use one of ['choice', 'noul', 'score']"
    );
    assert_eq!(
        detail(json!({"questions": [{"type": "noul"}], "state": "x"})),
        "unhashable type: 'dict'"
    );
    assert_eq!(
        detail(json!({"questions": null})),
        "'NoneType' object has no attribute 'keys'"
    );
    let many: Vec<String> = (0..200)
        .map(|i| format!("option number {i} with a long tail of words"))
        .collect();
    assert_eq!(
        detail(
            json!({"questions": {"q": {"type": "choice", "instructions": "?", "criteria": many}}})
        ),
        "question 'q' options exceed head_max_len=192"
    );
    assert_eq!(
        detail(
            json!({"model": "typed", "questions": {"q": {"type": "noul", "instructions": "?"}}})
        ),
        "the typed-decisions checkpoint is not served by this engine"
    );
    let r = call(Some("Bearer k3y"), "{\"questions\": {}, \"state\": \"hi\"}").body();
    assert_eq!(r["answers"], json!({}));
    assert_eq!(r["usage"], json!({"input_tokens": 0, "output_tokens": 0}));
    assert_eq!(r["routing"]["model"], "english");
}

fn app(path: &Path, key_file: &Path) -> axum::Router {
    let cfg = format!(
        "[[model]]\nid = \"laya\"\npath = {:?}\ndevice = \"flex\"\n[model.options]\nn_ctx = 512\nkv_dtype = \"f32\"\nnumerics = \"torch_f32\"\n[model.options.extra]\nservice = \"systemone\"\napi_key_file = {:?}\n",
        path.display().to_string(),
        key_file.display().to_string()
    );
    let cfg = RegistryConfig::from_toml(&cfg).unwrap();
    let registry = Arc::new(ModelRegistry::new(cfg, MemoryManager::new()).unwrap());
    konyok_server::router(AppState::new(registry).unwrap())
}

async fn send(app: &axum::Router, req: Request<Body>) -> (StatusCode, Value) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 22)
        .await
        .unwrap();
    let body = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&bytes).into_owned()));
    (status, body)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http_routes_through_the_registry() {
    let p = snapshot("laya-plugin-http");
    let key_file = p.parent().unwrap().join("api-key");
    std::fs::write(&key_file, "s3cret\n").unwrap();
    let app = app(&p, &key_file);
    let post = |auth: Option<&str>, body: String| {
        let mut b = Request::builder()
            .method("POST")
            .uri("/v1/systemone")
            .header("content-type", "application/json");
        if let Some(a) = auth {
            b = b.header("authorization", a);
        }
        b.body(Body::from(body)).unwrap()
    };
    let (s, h) = send(
        &app,
        Request::builder()
            .uri("/v1/systemone/health")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(
        h["loaded"],
        json!([]),
        "nothing loaded before the first call"
    );
    let (s, b) = send(&app, post(Some("Bearer s3cret"), request().to_string())).await;
    assert_eq!(s, StatusCode::OK, "{b}");
    assert_eq!(b["answers"].as_object().unwrap().len(), 4);
    let (s, b) = send(&app, post(None, request().to_string())).await;
    assert_eq!(
        (s, b),
        (
            StatusCode::UNAUTHORIZED,
            json!({"detail": "invalid or missing bearer token"})
        )
    );
    let (s, b) = send(&app, post(Some("Bearer s3cret"), "state=x".into())).await;
    assert_eq!(
        (s, b),
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            json!("Internal Server Error")
        )
    );
    let (s, _) = send(&app, post(Some("Bearer s3cret"), "{}".into())).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let (s, h) = send(
        &app,
        Request::builder()
            .uri("/v1/systemone/health")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(h["loaded"], json!(["english", "multilingual"]));
    let sha = h["weights_sha256"].as_str().unwrap().to_string();
    assert_eq!(sha.len(), 64);
    let (s, g) = send(
        &app,
        Request::builder()
            .uri("/health")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(g["weights_sha256"]["laya"], json!(sha));
    let (_, st) = send(
        &app,
        Request::builder()
            .uri("/status")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert!(st.is_object());
}

#[test]
fn estimate_covers_both_checkpoints_at_f32() {
    let p = snapshot("laya-plugin-estimate");
    let prepared = konyok_graph::PreparedModel::open(&p).unwrap();
    let est = prepared.estimate_bytes(&options()).unwrap().0;
    let m = prepared
        .load(
            konyok_backend::open(&"flex".parse().unwrap()).unwrap(),
            Default::default(),
            &options(),
        )
        .unwrap();
    let held = konyok_graph::Model::memory(m.as_ref()).total().0;
    assert_eq!(est, held);
    let en_only: u64 = std::fs::metadata(p.join("model.safetensors"))
        .unwrap()
        .len();
    assert!(
        est > en_only,
        "estimate {est} must cover more than the english file ({en_only})"
    );
}
