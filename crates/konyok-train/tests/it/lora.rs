// SPDX-License-Identifier: Apache-2.0

//! Acceptance tests for task `train` (L6) on the tiny bonsai-shaped model, against the numbers
//! pre-registered in `tests/preregistration.toml`.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout
)]

use burn::tensor::{Device, Tensor};
use konyok_core::ErrorKind;
use konyok_graph::AdapterHook;
use konyok_train::lora::{LoraAdapter, LoraParams, LoraSiteHost, LoraTrainer, sha256_hex};
use konyok_train::tiny::{TinyConfig, TinyDims, TinyLm, TinySeq, TinyWeights};
use konyok_train::{Adapter, FineTuneRegistry, StepReport, TrainBatch, TrainConfig, Trainable};
use std::path::PathBuf;
use std::sync::Arc;

fn dev() -> Device {
    konyok_backend::open(&"flex".parse().unwrap()).unwrap()
}

fn prereg() -> toml::Table {
    let text = include_str!("../preregistration.toml");
    text.parse::<toml::Table>().unwrap()
}

fn get<'a>(t: &'a toml::Table, path: &str) -> &'a toml::Value {
    let mut parts = path.split('.');
    let mut v = t.get(parts.next().unwrap()).unwrap();
    for p in parts {
        v = v
            .get(p)
            .unwrap_or_else(|| panic!("preregistration: no {path}"));
    }
    v
}

fn f(t: &toml::Table, path: &str) -> f64 {
    let v = get(t, path);
    v.as_float()
        .or_else(|| v.as_integer().map(|i| i as f64))
        .unwrap()
}

fn u(t: &toml::Table, path: &str) -> usize {
    get(t, path).as_integer().unwrap() as usize
}

/// The pre-registered corpus: 2 batches x 2 sequences x 24 tokens.
fn corpus() -> Vec<TrainBatch> {
    let seq =
        |step: u32, off: u32| -> Vec<u32> { (0..24).map(|j| (step * j + off) % 96).collect() };
    vec![
        TrainBatch::new(serde_json::json!({"tokens": [seq(5, 3), seq(7, 40)]})),
        TrainBatch::new(serde_json::json!({"tokens": [seq(11, 17), seq(3, 70)]})),
    ]
}

fn weights(kind: &str) -> TinyWeights {
    match kind {
        "q2_0" => TinyWeights::Q2_0 { hadamard_block: 64 },
        "f32" => TinyWeights::F32,
        other => panic!("weights {other}"),
    }
}

fn model(w: TinyWeights, trainable: bool) -> TinyLm {
    let p = prereg();
    let seed = u(&p, "model.seed") as u64;
    let cfg = if trainable {
        TinyConfig::trainable(TinyDims::default(), w, seed)
    } else {
        TinyConfig::serving(TinyDims::default(), w, seed)
    };
    TinyLm::new(&cfg, &dev()).unwrap()
}

fn train_cfg() -> TrainConfig {
    let p = prereg();
    let targets = get(&p, "lora.targets")
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    TrainConfig {
        name: "tiny-prereg".into(),
        steps: u(&p, "lora.steps"),
        learning_rate: f(&p, "lora.learning_rate"),
        weight_decay: f(&p, "lora.weight_decay"),
        batch_size: u(&p, "lora.batch_size"),
        max_grad_norm: None,
        seed: u(&p, "lora.seed") as u64,
        targets,
        method: serde_json::json!({"rank": u(&p, "lora.rank"), "alpha": f(&p, "lora.alpha")}),
    }
}

/// Mean corpus loss with `hook` (plain device, no autodiff).
fn corpus_loss(m: &TinyLm, hook: &Arc<dyn AdapterHook>) -> f64 {
    let b = corpus();
    let mut s = 0.0;
    for batch in &b {
        let l = m.loss(batch, hook).unwrap();
        s += l.into_data().try_to_vec::<f32>().unwrap()[0] as f64;
    }
    s / b.len() as f64
}

fn host(t: Tensor<2>) -> Vec<f32> {
    t.into_data().try_to_vec::<f32>().unwrap()
}

fn same_values(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x == y)
}

fn seqs_for(batch: &TrainBatch, m: &TinyLm, adapter: Option<Arc<dyn AdapterHook>>) -> Vec<TinySeq> {
    m.batch_tokens(batch)
        .unwrap()
        .into_iter()
        .map(|tokens| TinySeq {
            tokens,
            adapter: adapter.clone(),
        })
        .collect()
}

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("konyok-train-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Train with the registry's `lora` plugin; returns (step reports, adapter).
fn train(m: &TinyLm, cfg: &TrainConfig) -> (Vec<StepReport>, Box<dyn Adapter>) {
    let lora = FineTuneRegistry::require("lora").unwrap();
    let mut reports = Vec::new();
    let a = lora
        .train(m, &corpus(), cfg, &mut |r| reports.push(*r))
        .unwrap();
    (reports, a)
}

#[test]
fn zero_b_adapter_is_exactly_the_base_model() {
    for w in [weights("q2_0"), weights("f32")] {
        let m = model(w, true);
        let trainer = LoraTrainer::new(&m, &train_cfg()).unwrap();
        let fresh = trainer.adapter().unwrap();
        assert!(
            fresh
                .host_sites()
                .iter()
                .all(|s| s.b.iter().all(|&v| v == 0.0))
        );
        assert!(
            fresh
                .host_sites()
                .iter()
                .any(|s| s.a.iter().any(|&v| v != 0.0))
        );
        for batch in corpus() {
            let base = host(m.logits(&seqs_for(&batch, &m, None)).unwrap());
            let with = host(m.logits(&seqs_for(&batch, &m, Some(fresh.hook()))).unwrap());
            assert!(same_values(&base, &with), "{w:?}: B = 0 changed the logits");
        }
        let s = model(w, false);
        for batch in corpus() {
            let base = host(s.logits(&seqs_for(&batch, &s, None)).unwrap());
            let with = host(s.logits(&seqs_for(&batch, &s, Some(fresh.hook()))).unwrap());
            assert!(same_values(&base, &with));
        }
    }
}

#[test]
fn lora_training_meets_the_preregistered_bar() {
    let p = prereg();
    let m = model(weights(get(&p, "model.weights").as_str().unwrap()), true);
    let cfg = train_cfg();
    let fresh = LoraTrainer::new(&m, &cfg).unwrap().adapter().unwrap();
    let initial = corpus_loss(&m, &fresh.hook());
    let (reports, adapter) = train(&m, &cfg);
    assert_eq!(reports.len(), cfg.steps);
    assert!(
        (reports[0].loss - initial).abs() < 1e-5 * initial.abs(),
        "{} vs {initial}",
        reports[0].loss
    );
    let final_loss = corpus_loss(&m, &adapter.hook());
    let ratio = final_loss / initial;
    let trace: Vec<String> = reports.iter().map(|r| format!("{:.4}", r.loss)).collect();
    println!(
        "q2_0 LoRA: initial {initial:.5}, final {final_loss:.5}, ratio {ratio:.4} after {} steps; trace {}",
        cfg.steps,
        trace.join(" ")
    );
    assert!(
        ratio < f(&p, "bars.final_over_initial_max"),
        "final/initial = {ratio:.4} (initial {initial}, final {final_loss})"
    );

    let (again, adapter2) = train(&m, &cfg);
    for (a, b) in reports.iter().zip(&again) {
        assert_eq!(a.loss.to_bits(), b.loss.to_bits(), "step {}", a.step);
        assert_eq!(
            a.grad_norm.to_bits(),
            b.grad_norm.to_bits(),
            "step {}",
            a.step
        );
    }
    assert_eq!(adapter.sha256(), adapter2.sha256());
    assert_eq!(adapter.id(), adapter2.id());
    assert!(adapter.id().starts_with("tiny-prereg@sha256:"));

    let s = model(weights("q2_0"), false);
    let served = corpus_loss(&s, &adapter.hook());
    assert!(
        (served - final_loss).abs() < 1e-3 * final_loss,
        "serving kernels: {served} vs training kernel {final_loss}"
    );
}

#[test]
fn dense_lora_training_meets_the_bar() {
    let p = prereg();
    let m = model(weights("f32"), true);
    let mut cfg = train_cfg();
    cfg.name = "tiny-dense".into();
    let fresh = LoraTrainer::new(&m, &cfg).unwrap().adapter().unwrap();
    let initial = corpus_loss(&m, &fresh.hook());
    let (_, adapter) = train(&m, &cfg);
    let final_loss = corpus_loss(&m, &adapter.hook());
    let ratio = final_loss / initial;
    println!("f32 LoRA: initial {initial:.5}, final {final_loss:.5}, ratio {ratio:.4}");
    assert!(
        ratio < f(&p, "bars.dense_final_over_initial_max"),
        "{ratio}"
    );
}

/// Central finite difference of the corpus loss w.r.t. one element of a site's A or B.
/// `at = (site index, in A?, element index)`.
fn fd(
    m: &TinyLm,
    params: LoraParams,
    sites: &[LoraSiteHost],
    at: (usize, bool, usize),
    eps: f32,
) -> f64 {
    let (site, in_a, idx) = at;
    let eval = |delta: f32| {
        let mut s = sites.to_vec();
        if in_a {
            s[site].a[idx] += delta;
        } else {
            s[site].b[idx] += delta;
        }
        let a = LoraAdapter::from_host("fd", params, s, &dev()).unwrap();
        corpus_loss(m, &a.hook())
    };
    (eval(eps) - eval(-eps)) / (2.0 * eps as f64)
}

fn largest(v: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[b].abs().total_cmp(&v[a].abs()));
    idx.truncate(k);
    idx
}

#[test]
fn gradients_match_finite_differences_through_the_quantised_base() {
    let p = prereg();
    let tol = f(&p, "bars.fd_rel_tol");
    let m = model(weights("q2_0"), true);
    let cfg = train_cfg();
    let batches = corpus();
    let refs: Vec<&TrainBatch> = batches.iter().collect();
    let check = |trainer: &LoraTrainer<'_>, in_a: bool, what: &str| {
        let (_, grads) = trainer.gradients(&refs).unwrap();
        let sites = trainer.host_sites().unwrap();
        let mut checked = 0;
        for name in [
            "layers.0.wqkv",
            "layers.1.wq",
            "layers.2.ffn_down",
            "output",
        ] {
            let si = sites.iter().position(|s| s.site == name).unwrap();
            let g = if in_a { &grads[si].a } else { &grads[si].b };
            assert_eq!(grads[si].site, name);
            for i in largest(g, 3) {
                let num = fd(&m, *trainer.params(), &sites, (si, in_a, i), 1e-2);
                let ana = g[i] as f64;
                let rel = (num - ana).abs() / ana.abs().max(1e-6);
                println!(
                    "{what} {name}[{i}]: autodiff {ana:.6e}, finite difference {num:.6e}, rel {rel:.2e}"
                );
                assert!(ana.abs() > 1e-5, "{what} {name}: vanishing gradient {ana}");
                assert!(
                    rel <= tol,
                    "{what} {name}[{i}]: autodiff {ana} vs fd {num} (rel {rel})"
                );
                checked += 1;
            }
        }
        assert_eq!(checked, 12);
    };
    let mut trainer = LoraTrainer::new(&m, &cfg).unwrap();
    check(&trainer, false, "B@init");
    for _ in 0..3 {
        trainer.step(&refs).unwrap();
    }
    check(&trainer, true, "A@step3");
}

#[test]
fn save_load_round_trips_bit_exactly() {
    let m = model(weights("q2_0"), true);
    let mut cfg = train_cfg();
    cfg.steps = 5;
    cfg.name = "roundtrip".into();
    let (_, adapter) = train(&m, &cfg);
    let dir = tmpdir("roundtrip");
    adapter.save(&dir).unwrap();
    let file = std::fs::read(dir.join("adapter_model.safetensors")).unwrap();
    assert_eq!(sha256_hex(&file), adapter.sha256());
    let lora = FineTuneRegistry::require("lora").unwrap();
    let loaded = lora.load(&dir, &dev()).unwrap();
    assert_eq!(loaded.id(), adapter.id());
    assert_eq!(loaded.sha256(), adapter.sha256());
    assert_eq!(loaded.name(), "roundtrip");
    assert_eq!(loaded.sites(), adapter.sites());
    let a = LoraAdapter::load(&dir, &dev()).unwrap();
    let b = LoraAdapter::load(&dir.join("adapter_model.safetensors"), &dev()).unwrap();
    let t = m.batch_tokens(&corpus()[0]).unwrap();
    for (x, y) in a.host_sites().iter().zip(b.host_sites()) {
        assert_eq!(x.site, y.site);
        assert!(
            x.a.iter()
                .zip(&y.a)
                .all(|(p, q)| p.to_bits() == q.to_bits())
        );
        assert!(
            x.b.iter()
                .zip(&y.b)
                .all(|(p, q)| p.to_bits() == q.to_bits())
        );
    }
    let dir2 = tmpdir("roundtrip2");
    loaded.save(&dir2).unwrap();
    assert_eq!(
        std::fs::read(dir2.join("adapter_model.safetensors")).unwrap(),
        file
    );
    assert_eq!(
        std::fs::read(dir2.join("adapter_config.json")).unwrap(),
        std::fs::read(dir.join("adapter_config.json")).unwrap()
    );
    let cfg_json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("adapter_config.json")).unwrap()).unwrap();
    assert_eq!(cfg_json["peft_type"], "LORA");
    assert_eq!(cfg_json["r"], 4);
    assert_eq!(cfg_json["lora_alpha"], 8.0);
    assert_eq!(cfg_json["target_modules"].as_array().unwrap().len(), 27);
    let st = safetensors::SafeTensors::deserialize(&file).unwrap();
    let mut names: Vec<&str> = st.names();
    names.sort();
    assert!(names.contains(&"base_model.model.layers.1.wq.lora_A.weight"));
    assert!(names.contains(&"base_model.model.output.lora_B.weight"));
    assert_eq!(names.len(), 54);
    let seqs = |h: Arc<dyn AdapterHook>| -> Vec<TinySeq> {
        t.iter()
            .map(|tokens| TinySeq {
                tokens: tokens.clone(),
                adapter: Some(Arc::clone(&h)),
            })
            .collect()
    };
    let y1 = host(m.logits(&seqs(adapter.hook())).unwrap());
    let y2 = host(m.logits(&seqs(loaded.hook())).unwrap());
    assert!(y1.iter().zip(&y2).all(|(p, q)| p.to_bits() == q.to_bits()));
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&dir2);
}

#[test]
fn in_a_mixed_batch_an_adapter_changes_only_its_own_rows() {
    let tm = model(weights("q2_0"), true);
    let mut ca = train_cfg();
    ca.steps = 5;
    ca.name = "adapter-a".into();
    let (_, a) = train(&tm, &ca);
    let mut cb = ca.clone();
    cb.name = "adapter-b".into();
    cb.seed = 99;
    cb.targets = vec!["layers.*.ffn_*".into(), "output".into()];
    let (_, b) = train(&tm, &cb);
    assert_ne!(a.id(), b.id());

    let serve = model(weights("q2_0"), false);
    let toks = [
        (0..20).map(|j| (5 * j + 3) % 96).collect::<Vec<u32>>(),
        (0..13).map(|j| (7 * j + 1) % 96).collect(),
        (0..17).map(|j| (11 * j + 2) % 96).collect(),
        (0..9).map(|j| (3 * j + 50) % 96).collect(),
    ];
    let hooks: [Option<Arc<dyn AdapterHook>>; 4] =
        [Some(a.hook()), None, Some(b.hook()), Some(a.hook())];
    for m in [&serve, &tm] {
        let mixed: Vec<TinySeq> = toks
            .iter()
            .zip(&hooks)
            .map(|(t, h)| TinySeq {
                tokens: t.clone(),
                adapter: h.clone(),
            })
            .collect();
        let y = host(m.logits(&mixed).unwrap());
        let v = m.dims().vocab;
        let mut row = 0;
        for (t, h) in toks.iter().zip(&hooks) {
            let alone = host(
                m.logits(&[TinySeq {
                    tokens: t.clone(),
                    adapter: h.clone(),
                }])
                .unwrap(),
            );
            let base = host(
                m.logits(&[TinySeq {
                    tokens: t.clone(),
                    adapter: None,
                }])
                .unwrap(),
            );
            let mine = &y[row * v..(row + t.len()) * v];
            let max_diff = mine
                .iter()
                .zip(&alone)
                .map(|(p, q)| (p - q).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff <= 1e-5,
                "rows of a sequence differ from its own forward by {max_diff}"
            );
            match h {
                None => assert!(
                    mine.iter().zip(&base).all(|(p, q)| (p - q).abs() <= 1e-5),
                    "an adapter leaked into the base rows"
                ),
                Some(_) => assert!(
                    mine.iter().zip(&base).any(|(p, q)| (p - q).abs() > 1e-3),
                    "the adapter did not change its rows"
                ),
            }
            row += t.len();
        }
    }
}

#[test]
fn mixed_batch_is_bit_identical_on_the_serving_build() {
    let tm = model(weights("q2_0"), true);
    let mut c = train_cfg();
    c.steps = 3;
    let (_, a) = train(&tm, &c);
    let serve = model(weights("q2_0"), false);
    let t1: Vec<u32> = (0..10).map(|j| (5 * j + 3) % 96).collect();
    let t2: Vec<u32> = (0..7).map(|j| (7 * j + 1) % 96).collect();
    let mixed = serve
        .logits(&[
            TinySeq {
                tokens: t1.clone(),
                adapter: Some(a.hook()),
            },
            TinySeq {
                tokens: t2.clone(),
                adapter: None,
            },
        ])
        .unwrap();
    let base2 = serve
        .logits(&[TinySeq {
            tokens: t2,
            adapter: None,
        }])
        .unwrap();
    let y = host(mixed);
    let b = host(base2);
    let v = serve.dims().vocab;
    let rows = &y[10 * v..];
    let n_same = rows
        .iter()
        .zip(&b)
        .filter(|(p, q)| p.to_bits() == q.to_bits())
        .count();
    println!(
        "base rows in a mixed batch: {n_same}/{} values bit-identical",
        b.len()
    );
    assert!(rows.iter().zip(&b).all(|(p, q)| (p - q).abs() <= 1e-5));
}

#[test]
fn the_trainer_refuses_a_graph_cutting_model() {
    let s = model(weights("q2_0"), false);
    let e = LoraTrainer::new(&s, &train_cfg()).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Unsupported, "{e}");
    assert!(e.to_string().contains("qmatmul_autodiff"), "{e}");
    let mut c = train_cfg();
    c.targets = vec!["output".into()];
    c.steps = 3;
    let (reports, a) = train(&s, &c);
    assert_eq!(a.sites(), ["output"]);
    assert!(reports.last().unwrap().loss < reports[0].loss);
}

#[test]
fn bad_configs_and_batches_are_errors() {
    let m = model(weights("f32"), true);
    let lora = FineTuneRegistry::require("lora").unwrap();
    let base = TrainConfig {
        steps: 1,
        ..train_cfg()
    };
    let bad = |c: TrainConfig, batches: &[TrainBatch]| {
        lora.train(&m, batches, &c, &mut |_| {}).unwrap_err()
    };
    let mut c = base.clone();
    c.learning_rate = 0.0;
    assert_eq!(bad(c, &corpus()).kind(), ErrorKind::InvalidInput);
    let mut c = base.clone();
    c.targets = vec!["nope.*".into()];
    assert_eq!(bad(c, &corpus()).kind(), ErrorKind::InvalidInput);
    let mut c = base.clone();
    c.method = serde_json::json!({"rank": 4, "alpha": 8, "dropout": 0.1});
    assert_eq!(bad(c, &corpus()).kind(), ErrorKind::Unsupported);
    let mut c = base.clone();
    c.batch_size = 0;
    assert_eq!(bad(c, &corpus()).kind(), ErrorKind::InvalidInput);
    assert_eq!(bad(base.clone(), &[]).kind(), ErrorKind::InvalidInput);
    for payload in [
        serde_json::json!({"tokens": [[1, 2, 96]]}),
        serde_json::json!({"tokens": [[1]]}),
        serde_json::json!({"tokens": []}),
        serde_json::json!({"tokens": [[]]}),
        serde_json::json!({"tokens": [[-1, 2]]}),
        serde_json::json!({"toks": [[1, 2]]}),
        serde_json::json!(null),
    ] {
        let e = bad(base.clone(), &[TrainBatch::new(payload.clone())]);
        assert_eq!(e.kind(), ErrorKind::InvalidInput, "{payload}: {e}");
    }
}

/// A model whose loss panics: the step must return `Err(Internal)`, not unwind.
struct Panicky(TinyLm);

impl konyok_graph::LinearSites for Panicky {
    fn visit_linears(&self, f: &mut dyn FnMut(&konyok_graph::Linear)) {
        self.0.visit_linears(f)
    }
}

impl Trainable for Panicky {
    fn device(&self) -> Device {
        self.0.device()
    }
    fn loss(
        &self,
        _batch: &TrainBatch,
        _hook: &Arc<dyn AdapterHook>,
    ) -> konyok_core::Result<Tensor<1>> {
        panic!("shape mismatch [2, 3] vs [3, 2]")
    }
}

#[test]
fn a_panicking_step_is_an_internal_error() {
    let p = Panicky(model(weights("f32"), true));
    let lora = FineTuneRegistry::require("lora").unwrap();
    let mut c = train_cfg();
    c.steps = 1;
    let e = lora.train(&p, &corpus(), &c, &mut |_| {}).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Internal);
    assert!(e.to_string().contains("shape mismatch"), "{e}");
}

#[test]
fn corrupt_adapter_files_are_errors_never_panics() {
    let m = model(weights("f32"), true);
    let mut c = train_cfg();
    c.steps = 1;
    c.targets = vec!["layers.0.*".into()];
    let (_, a) = train(&m, &c);
    let good = LoraAdapter::load(
        &{
            let d = tmpdir("corrupt");
            a.save(&d).unwrap();
            d
        },
        &dev(),
    )
    .unwrap();
    let img = good.image().to_vec();
    let d = dev();
    let try_parse = |bytes: Vec<u8>| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            LoraAdapter::from_image(bytes, None, &d).map(|a| a.sha256().to_string())
        }))
        .expect("parsing panicked")
    };
    assert!(try_parse(img.clone()).is_ok());
    for cut in [0, 4, 8, 9, 50, img.len() / 2, img.len() - 1] {
        assert!(
            try_parse(img[..cut].to_vec()).is_err(),
            "truncated at {cut}"
        );
    }
    let mut ok_flips = 0;
    for pos in (0..img.len()).step_by(7) {
        let mut b = img.clone();
        b[pos] ^= 0x5a;
        if try_parse(b).is_ok() {
            ok_flips += 1;
        }
    }
    println!("byte flips that still parse: {ok_flips}");

    use konyok_loader::safetensors::{StTensor, write_image};
    use std::collections::BTreeMap;
    let t = |shape: Vec<usize>| StTensor {
        dtype: "F32".into(),
        shape: shape.clone(),
        data: vec![0u8; shape.iter().product::<usize>() * 4],
    };
    let meta = |r: &str| {
        BTreeMap::from([
            ("lora.rank".to_string(), r.to_string()),
            ("lora.alpha".to_string(), "8".to_string()),
        ])
    };
    let only_a = BTreeMap::from([(
        "base_model.model.x.lora_A.weight".to_string(),
        t(vec![4, 8]),
    )]);
    assert!(try_parse(write_image(&only_a, &meta("4")).unwrap()).is_err());
    let pair = BTreeMap::from([
        (
            "base_model.model.x.lora_A.weight".to_string(),
            t(vec![4, 8]),
        ),
        (
            "base_model.model.x.lora_B.weight".to_string(),
            t(vec![6, 4]),
        ),
    ]);
    assert!(try_parse(write_image(&pair, &meta("4")).unwrap()).is_ok());
    assert!(try_parse(write_image(&pair, &meta("2")).unwrap()).is_err());
    assert!(try_parse(write_image(&pair, &BTreeMap::new()).unwrap()).is_err());
    let mut wrong = pair.clone();
    wrong.insert("model.y.weight".into(), t(vec![2, 2]));
    assert!(try_parse(write_image(&wrong, &meta("4")).unwrap()).is_err());
    let mut f16 = pair.clone();
    f16.insert(
        "base_model.model.z.lora_A.weight".into(),
        StTensor {
            dtype: "F16".into(),
            shape: vec![4, 8],
            data: vec![0u8; 64],
        },
    );
    assert!(try_parse(write_image(&f16, &meta("4")).unwrap()).is_err());
    let nan = BTreeMap::from([
        (
            "base_model.model.x.lora_A.weight".to_string(),
            StTensor {
                dtype: "F32".into(),
                shape: vec![1, 1],
                data: f32::NAN.to_le_bytes().to_vec(),
            },
        ),
        (
            "base_model.model.x.lora_B.weight".to_string(),
            t(vec![1, 1]),
        ),
    ]);
    assert!(try_parse(write_image(&nan, &meta("1")).unwrap()).is_err());
    assert!(LoraAdapter::load(std::path::Path::new("/nonexistent/adapter"), &d).is_err());
}

#[test]
fn hook_rejects_a_wrong_width_activation() {
    let m = model(weights("f32"), true);
    let a = LoraTrainer::new(&m, &train_cfg())
        .unwrap()
        .adapter()
        .unwrap();
    let h = a.hook();
    let x = Tensor::<2>::zeros([3, 7], &dev());
    assert_eq!(
        h.delta("layers.1.wq", &x).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert!(h.delta("not.a.site", &x).unwrap().is_none());
    let x = Tensor::<2>::zeros([3, 64], &dev());
    assert_eq!(
        h.delta("layers.1.wq", &x).unwrap().unwrap().dims(),
        [3, 128]
    );
}
