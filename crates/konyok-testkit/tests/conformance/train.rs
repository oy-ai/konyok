// SPDX-License-Identifier: Apache-2.0

//! Fine-tune methods and the training matmul kernel (task train).
//!
//! * every registered [`FineTuneMethod`](konyok_train::FineTuneMethod), on the tiny bonsai-shaped model
//!   (`konyok_train::tiny`, Q2_0 + Hadamard): a 0-step adapter is exactly the base model; a few steps
//!   lower the loss; save → load keeps the identity and the outputs bit for bit; the hook ignores
//!   foreign sites; bad input is `Err`;
//! * every `QMatmulKernel` that claims [`input_differentiable`](konyok_quant::QMatmulKernel::input_differentiable):
//!   matches the reference kernel on the vec_dot oracle cases (incl. real bonsai PQ2_0 rows), its
//!   output gradient w.r.t. the input equals `matmul_input_grad`, it is never selected without
//!   `force`, and bad shapes are `Err`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use burn::tensor::{Device, Tensor, TensorData};
use konyok_core::{ErrorKind, SharedBytes};
use konyok_graph::AdapterHook;
use konyok_ops::{KernelCtx, NumericsProfile};
use konyok_quant::oracle::load_vecdot_oracle;
use konyok_quant::{QMatmulKernel, QMatmulRegistry, QWeight, format_for_ggml};
use konyok_train::tiny::{TinyConfig, TinyDims, TinyLm, TinySeq, TinyWeights};
use konyok_train::{FineTuneRegistry, TrainBatch, TrainConfig};
use std::sync::Arc;

fn flex() -> Device {
    konyok_backend::open(&"flex".parse().unwrap()).unwrap()
}

fn kctx(numerics: NumericsProfile) -> KernelCtx {
    KernelCtx {
        caps: konyok_backend::BackendCaps::default(),
        numerics,
    }
}

fn differentiable_kernels() -> Vec<&'static dyn QMatmulKernel> {
    QMatmulRegistry::all()
        .into_iter()
        .filter(|k| k.input_differentiable() && !k.needs_cubecl())
        .collect()
}

#[test]
fn differentiable_kernels_match_the_reference_on_the_oracle() {
    let _ = super::linked();
    let ks = differentiable_kernels();
    assert!(
        ks.iter().any(|k| k.id() == "qmatmul_autodiff"),
        "qmatmul_autodiff is not registered"
    );
    let reference = QMatmulRegistry::require("qmatmul_reference").unwrap();
    let ctx = kctx(NumericsProfile::F32);
    let dev = flex();
    let mut checked = 0;
    for case in load_vecdot_oracle().unwrap() {
        let w = QWeight {
            name: case.name.clone(),
            format: format_for_ggml(case.wtype).unwrap(),
            rows: case.rows,
            cols: case.cols,
            host: SharedBytes::from_vec(case.w.clone()),
            device: None,
            ternary: false,
        };
        let x = || {
            Tensor::<2>::from_data(
                TensorData::new(case.x.clone(), [case.tokens, case.cols]),
                &dev,
            )
        };
        let want = reference
            .matmul(&w, x(), &ctx)
            .unwrap()
            .try_to_vec_as::<f32>()
            .unwrap();
        let dense = konyok_train::kernel::dense_weight(&w).unwrap();
        for k in &ks {
            if !k.supports(w.format) {
                continue;
            }
            let wk = k.prepare(w.clone(), &dev).unwrap();
            let got = k
                .matmul(&wk, x(), &ctx)
                .unwrap()
                .try_to_vec_as::<f32>()
                .unwrap();
            assert_eq!(got.len(), want.len());
            for t in 0..case.tokens {
                for r in 0..case.rows {
                    let mag: f32 = (0..case.cols)
                        .map(|c| (dense[r * case.cols + c] * case.x[t * case.cols + c]).abs())
                        .sum();
                    let (g, e) = (got[t * case.rows + r], want[t * case.rows + r]);
                    let tol = 1e-6 + 2e-6 * mag;
                    assert!(
                        (g - e).abs() <= tol,
                        "{} on {} [t{t} r{r}]: {g:e} vs reference {e:e} (tol {tol:e})",
                        k.id(),
                        case.name
                    );
                }
            }
            checked += 1;
        }
    }
    assert!(checked > 0);
}

#[test]
fn differentiable_kernels_carry_the_input_gradient() {
    let _ = super::linked();
    let dev = flex();
    let ad = dev.clone().autodiff();
    let ctx = kctx(NumericsProfile::F32);
    let case = load_vecdot_oracle()
        .unwrap()
        .into_iter()
        .find(|c| c.tokens > 1 && c.rows > 1)
        .unwrap();
    let w = QWeight {
        name: case.name.clone(),
        format: format_for_ggml(case.wtype).unwrap(),
        rows: case.rows,
        cols: case.cols,
        host: SharedBytes::from_vec(case.w.clone()),
        device: None,
        ternary: false,
    };
    for k in differentiable_kernels() {
        if !k.supports(w.format) {
            continue;
        }
        let x = Tensor::<2>::from_data(
            TensorData::new(case.x.clone(), [case.tokens, case.cols]),
            &ad,
        )
        .require_grad();
        let g: Vec<f32> = (0..case.tokens * case.rows)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
            .collect();
        let gy = Tensor::<2>::from_data(TensorData::new(g.clone(), [case.tokens, case.rows]), &dev);
        let y = k.matmul(&w, x.clone(), &ctx).unwrap();
        assert!(
            y.is_tracked(),
            "{}: output is not on the autodiff graph",
            k.id()
        );
        let loss = (y * gy.clone()).sum();
        let grads = loss.backward();
        let dx = x.grad(&grads).unwrap().try_to_vec_as::<f32>().unwrap();
        let want = k
            .matmul_input_grad(&w, gy, &ctx)
            .unwrap()
            .try_to_vec_as::<f32>()
            .unwrap();
        for (a, b) in dx.iter().zip(&want) {
            assert!(
                (a - b).abs() <= 1e-4 * (1.0 + b.abs()),
                "{}: {a} vs {b}",
                k.id()
            );
        }
        let bad = Tensor::<2>::zeros([2, case.cols + 1], &dev);
        assert_eq!(
            k.matmul(&w, bad, &ctx).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        let bad = Tensor::<2>::zeros([2, case.rows + 1], &dev);
        assert_eq!(
            k.matmul_input_grad(&w, bad, &ctx).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
}

#[test]
fn the_training_kernel_is_never_selected_without_force() {
    let _ = super::linked();
    for p in [
        NumericsProfile::F32,
        NumericsProfile::TorchF32,
        NumericsProfile::GgmlCpu,
        NumericsProfile::GgmlCuda,
    ] {
        let k = konyok_ops::select(QMatmulRegistry::all(), &kctx(p), None).unwrap();
        assert_ne!(k.id(), "qmatmul_autodiff", "{p:?}");
    }
    let k = konyok_ops::select(
        QMatmulRegistry::all(),
        &kctx(NumericsProfile::F32),
        Some("qmatmul_autodiff"),
    )
    .unwrap();
    assert!(k.input_differentiable());
}

fn corpus() -> Vec<TrainBatch> {
    let seq = |a: u32, b: u32| -> Vec<u32> { (0..16).map(|j| (a * j + b) % 96).collect() };
    vec![
        TrainBatch::new(serde_json::json!({"tokens": [seq(5, 1), seq(9, 30)]})),
        TrainBatch::new(serde_json::json!({"tokens": [seq(13, 7)]})),
    ]
}

fn tiny(trainable: bool) -> TinyLm {
    let w = TinyWeights::Q2_0 { hadamard_block: 64 };
    let cfg = if trainable {
        TinyConfig::trainable(TinyDims::default(), w, 3)
    } else {
        TinyConfig::serving(TinyDims::default(), w, 3)
    };
    TinyLm::new(&cfg, &flex()).unwrap()
}

fn logits(m: &TinyLm, tokens: &[u32], h: Option<Arc<dyn AdapterHook>>) -> Vec<f32> {
    m.logits(&[TinySeq {
        tokens: tokens.to_vec(),
        adapter: h,
    }])
    .unwrap()
    .try_to_vec_as::<f32>()
    .unwrap()
}

#[test]
fn every_fine_tune_method_trains_saves_and_serves() {
    let _ = super::linked();
    FineTuneRegistry::validate().unwrap();
    assert!(FineTuneRegistry::get("lora").is_some());
    let m = tiny(true);
    let serve = tiny(false);
    let toks: Vec<u32> = (0..12).map(|j| (5 * j + 1) % 96).collect();
    for method in FineTuneRegistry::all() {
        let id = method.id();
        let cfg = TrainConfig {
            name: format!("conf-{id}"),
            steps: 0,
            learning_rate: 1e-2,
            batch_size: 2,
            targets: vec!["*".into()],
            ..TrainConfig::default()
        };
        let zero = method.train(&m, &corpus(), &cfg, &mut |_| {}).unwrap();
        assert_eq!(
            logits(&serve, &toks, None),
            logits(&serve, &toks, Some(zero.hook())),
            "{id}"
        );
        let mut losses = Vec::new();
        let cfg = TrainConfig { steps: 6, ..cfg };
        let a = method
            .train(&m, &corpus(), &cfg, &mut |r| losses.push(r.loss))
            .unwrap();
        assert_eq!(losses.len(), 6, "{id}");
        assert!(losses.iter().all(|l| l.is_finite()), "{id}: {losses:?}");
        assert!(losses[5] < losses[0], "{id}: {losses:?}");
        assert_eq!(a.method(), id);
        assert!(
            a.id().contains(a.sha256()) && a.sha256().len() == 64,
            "{id}"
        );
        assert!(
            a.hook()
                .delta("no.such.site", &Tensor::<2>::zeros([1, 64], &flex()))
                .unwrap()
                .is_none()
        );
        let dir = konyok_testkit::tiny::temp_root()
            .join(format!("konyok-conf-train-{id}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        a.save(&dir).unwrap();
        let b = method.load(&dir, &flex()).unwrap();
        assert_eq!(a.id(), b.id(), "{id}");
        assert_eq!(a.sites(), b.sites(), "{id}");
        let ya = logits(&serve, &toks, Some(a.hook()));
        let yb = logits(&serve, &toks, Some(b.hook()));
        assert!(
            ya.iter().zip(&yb).all(|(p, q)| p.to_bits() == q.to_bits()),
            "{id}"
        );
        assert_ne!(
            ya,
            logits(&serve, &toks, None),
            "{id}: the adapter changes nothing"
        );
        let _ = std::fs::remove_dir_all(&dir);
        assert!(method.load(&dir, &flex()).is_err(), "{id}");
        let bad = TrainBatch::new(serde_json::json!({"tokens": [[1, 2, 4096]]}));
        assert!(
            method
                .train(
                    &m,
                    &[bad],
                    &TrainConfig {
                        steps: 1,
                        ..cfg.clone()
                    },
                    &mut |_| {}
                )
                .is_err()
        );
    }
}
