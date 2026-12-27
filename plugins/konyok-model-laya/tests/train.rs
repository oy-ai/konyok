// SPDX-License-Identifier: Apache-2.0

//! DoD L6 for Laya: a head-only LoRA trained with konyok-train on the tiny Laya snapshot, against the
//! pre-registration in `tests/preregistration.toml` (committed before the first run): the loss
//! falls below the bar, the adapter saves and loads with its sha256 identity, a zero-B adapter is the
//! base model exactly, and the trained adapter is served per request through `/v1/systemone`
//! (requests without it are unchanged). The served-accuracy bar failed on this tiny model and is
//! reported, not asserted (amendment 3); `tests/train_real.rs` runs it on the real checkpoint.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use axum::body::Body;
use axum::http::{Request, StatusCode};
use konyok_graph::{AdapterHook, LoadOptions, ServiceCtx, ServiceModel};
use konyok_model_laya::service::LayaModel;
use konyok_model_laya::train::TrainView;
use konyok_ops::NumericsProfile;
use konyok_runtime::{MemoryManager, ModelRegistry, RegistryConfig};
use konyok_server::AppState;
use konyok_train::lora::LoraTrainer;
use konyok_train::{FineTuneRegistry, StepReport, TrainBatch, TrainConfig, Trainable};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tower::ServiceExt;

fn prereg() -> toml::Table {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/preregistration.toml");
    std::fs::read_to_string(p).unwrap().parse().unwrap()
}

fn get<'a>(t: &'a toml::Table, path: &str) -> &'a toml::Value {
    let mut parts = path.split('.');
    let mut v = t.get(parts.next().unwrap()).unwrap();
    for p in parts {
        v = v.get(p).unwrap();
    }
    v
}

fn f(t: &toml::Table, p: &str) -> f64 {
    let v = get(t, p);
    v.as_float()
        .unwrap_or_else(|| v.as_integer().unwrap() as f64)
}

fn u(t: &toml::Table, p: &str) -> usize {
    get(t, p).as_integer().unwrap() as usize
}

fn options() -> LoadOptions {
    LoadOptions {
        numerics: NumericsProfile::TorchF32,
        ..LoadOptions::default()
    }
}

fn snapshot(tag: &str) -> PathBuf {
    let dir = konyok_testkit::tiny::scratch_dir(tag);
    konyok_testkit::tiny::laya::write(&dir, u(&prereg(), "model.seed") as u64).unwrap()
}

/// The 8 pre-registered examples.
fn examples() -> Vec<Value> {
    let choice = |s: &str, t: &str| {
        json!({"state": s, "target": t, "question": {"type": "choice",
            "instructions": "which one is it?", "criteria": {"red": "the red one", "green": null, "blue": "the blue one"}}})
    };
    let score = |s: &str, t: u64| {
        json!({"state": s, "target": t, "question": {"type": "score",
            "instructions": "how much?", "criteria": ["none", "little", "some", "a lot"]}})
    };
    let noul = |s: &str, t: bool| json!({"state": s, "target": t, "question": {"type": "noul", "instructions": "is it on?"}});
    let mut v = vec![
        choice("the cherry on the table", "red"),
        choice("the grass on the hill", "green"),
        choice("the sky over the sea", "blue"),
        choice("the choice is the red one", "red"),
        score("nothing at all", 0),
        score("the whole lot of them", 3),
        noul("the light is on", true),
        noul("the light is off", false),
    ];
    for (i, ex) in v.iter_mut().enumerate() {
        ex["act"] = json!(if (4..6).contains(&i) { 1 } else { 0 });
    }
    v
}

fn batch() -> TrainBatch {
    TrainBatch::new(json!({ "examples": examples() }))
}

fn cfg() -> TrainConfig {
    let p = prereg();
    TrainConfig {
        name: "laya-head-prereg".into(),
        steps: u(&p, "lora.steps"),
        learning_rate: f(&p, "lora.learning_rate"),
        weight_decay: f(&p, "lora.weight_decay"),
        batch_size: u(&p, "lora.batch_size"),
        max_grad_norm: None,
        seed: u(&p, "lora.seed") as u64,
        targets: get(&p, "lora.targets")
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect(),
        method: json!({"rank": u(&p, "lora.rank"), "alpha": f(&p, "lora.alpha")}),
    }
}

fn loss(view: &TrainView<'_>, hook: &Arc<dyn AdapterHook>) -> f64 {
    let l = view.loss(&batch(), hook).unwrap();
    l.into_data().try_to_vec::<f32>().unwrap()[0] as f64
}

fn argmax_target_hits(m: &LayaModel, hook: Option<Arc<dyn AdapterHook>>) -> usize {
    let mut hits = 0;
    for ex in examples() {
        let req = json!({"state": ex["state"], "questions": {"q": ex["question"]}});
        let r = m
            .call(
                &req,
                &ServiceCtx {
                    adapter: hook.clone(),
                },
            )
            .unwrap();
        let a = &r["answers"]["q"];
        let hit = match &ex["target"] {
            Value::String(t) => a["choice"] == *t,
            Value::Number(n) => {
                let p = a["probabilities"].as_object().unwrap();
                let best = p
                    .iter()
                    .max_by(|x, y| x.1.as_f64().unwrap().total_cmp(&y.1.as_f64().unwrap()))
                    .unwrap()
                    .0;
                best == &n.to_string()
            }
            Value::Bool(b) => (a["noul"].as_f64().unwrap() >= 0.5) == *b,
            _ => false,
        };
        hits += usize::from(hit);
    }
    hits
}

#[test]
fn head_lora_meets_the_preregistered_bar_and_is_served_per_request() {
    let p = prereg();
    let snap = snapshot("laya-train");
    let m = konyok_model_laya::open(&snap, "flex", &options()).unwrap();
    let view = TrainView::new(&m.english);
    let cfg = cfg();
    let trainer = LoraTrainer::new(&view, &cfg).unwrap();
    let sites: Vec<String> = trainer.sites().into_iter().map(|s| s.site).collect();
    assert_eq!(sites.len(), 12, "{sites:?}");
    assert!(sites.iter().all(|s| !s.starts_with("layers.")), "{sites:?}");
    let fresh = trainer.adapter().unwrap();
    let initial = loss(&view, &konyok_train::Adapter::hook(&fresh));
    let base_rows = |hook: Option<Arc<dyn AdapterHook>>| {
        let req =
            json!({"state": "the light is on", "questions": {"q": examples()[6]["question"]}});
        m.call(&req, &ServiceCtx { adapter: hook }).unwrap()
    };
    assert_eq!(
        base_rows(None),
        base_rows(Some(konyok_train::Adapter::hook(&fresh)))
    );

    let lora = FineTuneRegistry::require("lora").unwrap();
    let mut reports: Vec<StepReport> = Vec::new();
    let adapter = lora
        .train(&view, &[batch()], &cfg, &mut |r| reports.push(*r))
        .unwrap();
    assert_eq!(reports.len(), cfg.steps);
    assert!((reports[0].loss - initial).abs() < 1e-5 * initial.max(1.0));
    let final_loss = loss(&view, &adapter.hook());
    let ratio = final_loss / initial;
    let trace: Vec<String> = reports
        .iter()
        .map(|r| format!("{:.4}/{:.2e}", r.loss, r.grad_norm))
        .collect();
    println!(
        "laya head LoRA: initial {initial:.5}, final {final_loss:.5}, ratio {ratio:.4} after {} steps; trace {}",
        cfg.steps,
        trace.join(" ")
    );
    assert!(
        ratio < f(&p, "bars.final_over_initial_max"),
        "final/initial {ratio:.4}"
    );

    let dir = snap.parent().unwrap().join("adapter");
    adapter.save(&dir).unwrap();
    let dev = konyok_backend::open(&"flex".parse().unwrap()).unwrap();
    let loaded = lora.load(&dir, &dev).unwrap();
    assert_eq!(loaded.id(), adapter.id());
    assert!(loaded.id().starts_with("laya-head-prereg@sha256:"));
    let req =
        json!({"state": "the grass on the hill", "questions": {"q": examples()[1]["question"]}});
    let a1 = m
        .call(
            &req,
            &ServiceCtx {
                adapter: Some(adapter.hook()),
            },
        )
        .unwrap();
    let a2 = m
        .call(
            &req,
            &ServiceCtx {
                adapter: Some(loaded.hook()),
            },
        )
        .unwrap();
    assert_eq!(a1, a2);
    let base = m.call(&req, &ServiceCtx::default()).unwrap();
    assert_ne!(
        a1["answers"], base["answers"],
        "the adapter changes the answer"
    );
    let hits = argmax_target_hits(&m, Some(loaded.hook()));
    let n = examples().len();
    println!(
        "served with the adapter: {hits}/{n} targets hit (base model: {}/{n})",
        argmax_target_hits(&m, None)
    );
    let bar = f(&p, "bars.served_target_accuracy_min");
    println!(
        "served-accuracy bar {bar}: {} ({hits}/{n})",
        if hits as f64 / n as f64 >= bar {
            "passed"
        } else {
            "FAILED (recorded in amendment 3)"
        }
    );

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let toml = format!(
            "[[model]]\nid = \"laya\"\npath = {:?}\ndevice = \"flex\"\n[model.options]\nn_ctx = 512\nkv_dtype = \"f32\"\nnumerics = \"torch_f32\"\n",
            snap.display().to_string(),
        );
        let registry = Arc::new(
            ModelRegistry::new(RegistryConfig::from_toml(&toml).unwrap(), MemoryManager::new())
                .unwrap(),
        );
        let mut opts = konyok_server::config::ServerOptions::default();
        opts.adapters.insert("head".into(), dir.clone());
        let app = konyok_server::router(AppState::with_options(registry, opts).unwrap());
        let post = |body: Value| {
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };
        let send = |r: Request<Body>| {
            let app = app.clone();
            async move {
                let resp = app.oneshot(r).await.unwrap();
                let s = resp.status();
                let b = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
                (s, serde_json::from_slice::<Value>(&b).unwrap())
            }
        };
        let mut with = req.clone();
        with["adapter"] = json!("head");
        let (s, b) = send(post(with)).await;
        assert_eq!(s, StatusCode::OK, "{b}");
        assert_eq!(b["answers"], a1["answers"]);
        let (s, b) = send(post(req.clone())).await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!(b["answers"], base["answers"]);
        let mut bad = req.clone();
        bad["adapter"] = json!("nope");
        let (s, b) = send(post(bad)).await;
        assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY);
        assert!(b["detail"].as_str().unwrap().contains("adapter \"nope\""), "{b}");
    });
    let _ = std::fs::remove_dir_all(snap.parent().unwrap());
}

#[test]
fn bad_batches_are_errors() {
    let snap = snapshot("laya-train-bad");
    let m = konyok_model_laya::open(&snap, "flex", &options()).unwrap();
    let view = TrainView::new(&m.english);
    let fresh = LoraTrainer::new(&view, &cfg()).unwrap().adapter().unwrap();
    let hook = konyok_train::Adapter::hook(&fresh);
    for payload in [
        json!({}),
        json!({"examples": []}),
        json!({"examples": [{"state": "x", "question": {"type": "noul", "instructions": "?"}}]}),
        json!({"examples": [{"state": "x", "target": 5, "question": {"type": "noul", "instructions": "?"}}]}),
        json!({"examples": [{"state": "x", "target": "z", "question": {"type": "choice", "instructions": "?", "criteria": ["a"]}}]}),
        json!({"examples": [{"state": "x", "target": 0, "question": {"type": "rank", "instructions": "?"}}]}),
    ] {
        assert!(
            view.loss(&TrainBatch::new(payload.clone()), &hook).is_err(),
            "{payload}"
        );
    }
    let _ = std::fs::remove_dir_all(snap.parent().unwrap());
}
