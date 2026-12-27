// SPDX-License-Identifier: Apache-2.0

//! Rules every kernel family obeys, and the core ops (konyok-ops) against their oracles (task ops).
//!
//! * selection rules over every kernel registry;
//! * konyok-ops references == ggml CPU (`golden/ops/ggml_ops.bin`, the fork's CPU build) and torch fp32
//!   (`golden/ops/torch_ops.bin`, the Laya image) within 1e-6 (relative to `max(|want|, 1)`);
//! * every burn-tensor op == its reference within 1e-6 on every test device ([`test_devices`]:
//!   flex, cube-cpu when compiled in, extra devices from `KONYOK_TEST_DEVICES`);
//! * the block Hadamard == the dense normalised Sylvester product within 1e-5 (blocks 128, 1024,
//!   with signs and the grouped permutation).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use burn::tensor::{Device, Tensor, TensorData};
use konyok_backend::{BackendCaps, DeviceSpec};
use konyok_ops::{KernelCtx, KernelPlugin, NumericsProfile};
use std::collections::BTreeMap;
use std::path::PathBuf;

fn no_cube_ctx(numerics: NumericsProfile) -> KernelCtx {
    KernelCtx {
        caps: BackendCaps {
            cubecl_kernels: false,
            ..BackendCaps::default()
        },
        numerics,
    }
}

fn check_family(name: &str, kernels: Vec<&'static dyn KernelPlugin>) {
    for p in [
        NumericsProfile::F32,
        NumericsProfile::GgmlCpu,
        NumericsProfile::GgmlCuda,
        NumericsProfile::TorchF32,
    ] {
        let ctx = no_cube_ctx(p);
        for k in &kernels {
            if k.needs_cubecl() {
                assert_eq!(k.priority(&ctx), None, "{name}/{}", k.id());
            }
        }
        assert!(
            konyok_ops::select(kernels.clone(), &ctx, None).is_ok() || kernels.is_empty(),
            "{name}: no kernel for {p:?} on flex"
        );
    }
}

#[test]
fn cubecl_kernels_never_claim_a_device_without_cubecl() {
    let _ = super::linked();
    let up = |v: Vec<&'static dyn konyok_quant::QMatmulKernel>| -> Vec<&'static dyn KernelPlugin> {
        v.into_iter()
            .map(|k| k as &'static dyn KernelPlugin)
            .collect()
    };
    check_family("qmatmul", up(konyok_quant::QMatmulRegistry::all()));
    check_family(
        "attention",
        konyok_attn::AttentionRegistry::all()
            .into_iter()
            .map(|k| k as &'static dyn KernelPlugin)
            .collect(),
    );
    check_family(
        "gdn",
        konyok_gdn::GdnRegistry::all()
            .into_iter()
            .map(|k| k as &'static dyn KernelPlugin)
            .collect(),
    );
    check_family(
        "short_conv",
        konyok_gdn::ShortConvRegistry::all()
            .into_iter()
            .map(|k| k as &'static dyn KernelPlugin)
            .collect(),
    );
}

/// A named-tensor golden file (`HHOP0001`, written by `tools/ops-golden/*`).
pub(crate) struct Hhop(BTreeMap<String, (Vec<usize>, Vec<f32>)>);

impl Hhop {
    pub(crate) fn load(file: &str) -> Hhop {
        let path = golden_dir().join(file);
        let b = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert_eq!(&b[..8], b"HHOP0001", "{}", path.display());
        let mut at = 8;
        let u32_at = |at: &mut usize| {
            let v = u32::from_le_bytes(b[*at..*at + 4].try_into().unwrap());
            *at += 4;
            v as usize
        };
        let n = u32_at(&mut at);
        let mut map = BTreeMap::new();
        for _ in 0..n {
            let len = u32_at(&mut at);
            let name = String::from_utf8(b[at..at + len].to_vec()).unwrap();
            at += len;
            let nd = u32_at(&mut at);
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(u64::from_le_bytes(b[at..at + 8].try_into().unwrap()) as usize);
                at += 8;
            }
            let cnt: usize = dims.iter().product();
            let data: Vec<f32> = b[at..at + 4 * cnt]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            at += 4 * cnt;
            map.insert(name, (dims, data));
        }
        assert_eq!(at, b.len(), "{}: trailing bytes", path.display());
        Hhop(map)
    }

    pub(crate) fn get(&self, name: &str) -> &[f32] {
        &self.dims_data(name).1
    }

    pub(crate) fn dims(&self, name: &str) -> &[usize] {
        &self.dims_data(name).0
    }

    fn dims_data(&self, name: &str) -> &(Vec<usize>, Vec<f32>) {
        self.0
            .get(name)
            .unwrap_or_else(|| panic!("golden tensor {name:?} missing"))
    }
}

/// `<repo>/golden/ops`, derived lexically (`Path::parent`, not `..`): a test binary run in a GPU job
/// container sees only the goldens mounted at `/work/golden`, without `/work/crates/konyok-testkit`, and
/// the kernel cannot resolve `..` through a directory that does not exist (engine-ops-cuda 11-05).
pub(crate) fn golden_dir() -> PathBuf {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest
        .parent()
        .and_then(std::path::Path::parent)
        .unwrap_or(manifest)
        .join("golden/ops")
}

/// Max of `|got − want| / max(|want|, 1)`.
pub(crate) fn rel_err(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(g, w)| {
            if g.is_nan() || w.is_nan() {
                assert_eq!(g.is_nan(), w.is_nan(), "NaN mismatch");
                0.0
            } else if g == w {
                0.0
            } else {
                (g - w).abs() / w.abs().max(1.0)
            }
        })
        .fold(0.0, f32::max)
}

pub(crate) fn assert_close(what: &str, got: &[f32], want: &[f32], tol: f32) {
    let e = rel_err(got, want);
    assert!(e <= tol, "{what}: max rel err {e:e} > {tol:e}");
}

/// Devices every tensor/kernel test runs on: flex, cube-cpu when compiled in, and the selectors in
/// `KONYOK_TEST_DEVICES` (comma-separated, e.g. `cuda:0` inside a job-runner job).
pub(crate) fn test_devices() -> Vec<(String, Device, BackendCaps)> {
    let mut specs = vec!["flex".to_string()];
    if konyok_backend::BackendRegistry::require("cpu").is_ok() {
        specs.push("cpu".to_string());
    }
    if let Some(extra) = &konyok_testkit::knobs::test::get().test_devices {
        specs.extend(extra.split(',').filter(|s| !s.is_empty()).map(String::from));
    }
    specs
        .into_iter()
        .map(|s| {
            let spec: DeviceSpec = s.parse().unwrap();
            let (d, c) =
                konyok_backend::open_with_caps(&spec).unwrap_or_else(|e| panic!("{s}: {e}"));
            (s, d, c)
        })
        .collect()
}

pub(crate) fn tensor<const D: usize>(v: &[f32], dims: [usize; D], dev: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(v.to_vec(), dims), dev)
}

pub(crate) fn host<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    konyok_ops::tensor::to_host(t).unwrap()
}

/// Deterministic pseudo-random values in `[-scale, scale)`.
pub(crate) fn data(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            ((s >> 8) as f32 / (1u32 << 23) as f32 - 1.0) * scale
        })
        .collect()
}

#[test]
fn references_match_ggml_cpu_ops() {
    use konyok_ops::{ggml, reference as r};
    let g = Hhop::load("ggml_ops.bin");
    let tol = 1e-6;

    let (x, w) = (g.get("rms_norm.x"), g.get("rms_norm.w"));
    let mut y = vec![0.0; x.len()];
    r::rms_norm(x, w, 1e-6, &mut y).unwrap();
    assert_close("rms_norm", &y, g.get("rms_norm.y"), tol);

    let mut y = g.get("l2_norm.x").to_vec();
    r::l2_norm_rows(&mut y, 128, 1e-6).unwrap();
    assert_close("l2_norm", &y, g.get("l2_norm.y"), tol);

    for (case, n, scale) in [("soft_max37", 37, 0.7f32), ("soft_max256", 256, 1.0)] {
        let mut y = g.get(&format!("{case}.x")).to_vec();
        ggml::soft_max_rows(&mut y, n, scale).unwrap();
        assert_close(case, &y, g.get(&format!("{case}.y")), tol);
    }

    let x = g.get("act.x");
    let mut y = x.to_vec();
    ggml::silu_rows(&mut y, 37).unwrap();
    assert_close("silu (ggml_v_expf body)", &y, g.get("silu.y"), tol);
    let mut y = vec![0.0; x.len()];
    ggml::swiglu_rows(x, g.get("act.up"), 37, &mut y).unwrap();
    assert_close("swiglu", &y, g.get("swiglu.y"), tol);
    let mut y = x.to_vec();
    r::sigmoid(&mut y);
    assert_close("sigmoid", &y, g.get("sigmoid.y"), tol);
    let mut y = g.get("act.big").to_vec();
    r::softplus(&mut y);
    assert_close("softplus", &y, g.get("softplus.y"), tol);
    let mut y = x.to_vec();
    ggml::gelu_rows(&mut y);
    assert_close("gelu (f16 table)", &y, g.get("gelu.y"), tol);
    let mut y = x.to_vec();
    r::gelu_erf(&mut y).unwrap();
    assert_close("gelu_erf", &y, g.get("gelu_erf.y"), tol);

    for (case, block) in [("fwht128", 128), ("fwht1024", 1024)] {
        let mut y = g.get(&format!("{case}.x")).to_vec();
        konyok_ops::hadamard::fwht_blocks(&mut y, block).unwrap();
        assert_eq!(
            &y[..],
            g.get(&format!("{case}.y")),
            "{case} must be bit-exact"
        );
    }
}

#[test]
fn references_match_torch_ops() {
    use konyok_ops::reference as r;
    let t = Hhop::load("torch_ops.bin");
    let tol = 1e-6;
    let mut y = t.get("act.x").to_vec();
    r::gelu_erf(&mut y).unwrap();
    assert_close("gelu_erf vs torch", &y, t.get("gelu_erf.y"), tol);
    let mut y = t.get("act.x").to_vec();
    r::softmax_rows(&mut y, 37).unwrap();
    assert_close("softmax vs torch", &y, t.get("softmax.y"), tol);
    let x = t.get("layer_norm.x");
    let mut y = vec![0.0; x.len()];
    r::layer_norm(
        x,
        t.get("layer_norm.w"),
        Some(t.get("layer_norm.b")),
        1e-5,
        &mut y,
    )
    .unwrap();
    assert_close("layer_norm vs torch", &y, t.get("layer_norm.y"), tol);
    let x = t.get("layer_norm_nb.x");
    let mut y = vec![0.0; x.len()];
    r::layer_norm(x, t.get("layer_norm_nb.w"), None, 1e-5, &mut y).unwrap();
    assert_close(
        "layer_norm (no bias) vs torch",
        &y,
        t.get("layer_norm_nb.y"),
        tol,
    );
}

#[test]
fn tensor_ops_match_references() {
    use konyok_ops::{reference as r, tensor as t};
    let tol = 1e-6;
    let (rows, n) = (3usize, 5120usize);
    let x = data(rows * n, 1, 3.0);
    let up = data(rows * n, 2, 1.0);
    let w = data(n, 3, 1.0);
    let b = data(n, 4, 1.0);
    for (name, dev, _) in test_devices() {
        let tx = || tensor(&x, [rows, n], &dev);
        let tw = || tensor(&w, [n], &dev);
        let mut want = vec![0.0; x.len()];
        r::rms_norm(&x, &w, 1e-6, &mut want).unwrap();
        let got = host(t::try_rms_norm(tx(), tw(), 1e-6).unwrap());
        assert_close(&format!("{name} rms_norm"), &got, &want, tol);
        r::layer_norm(&x, &w, Some(&b), 1e-5, &mut want).unwrap();
        let ln = t::layer_norm(tx(), tw(), Some(tensor(&b, [n], &dev)), 1e-5).unwrap();
        assert_close(&format!("{name} layer_norm"), &host(ln), &want, tol);

        type Unary = (&'static str, fn(&mut [f32]), fn(Tensor<2>) -> Tensor<2>);
        let unary: [Unary; 5] = [
            ("silu", r::silu, t::silu),
            ("sigmoid", r::sigmoid, t::sigmoid),
            ("softplus", r::softplus, t::softplus),
            ("gelu_tanh", r::gelu_tanh, t::gelu_tanh),
            ("gelu_erf", |v| r::gelu_erf(v).unwrap(), t::gelu_erf),
        ];
        for (op, rf, tf) in unary {
            let mut want = x.clone();
            rf(&mut want);
            assert_close(&format!("{name} {op}"), &host(tf(tx())), &want, tol);
        }
        type GluRef = fn(&[f32], &[f32], &mut [f32]) -> konyok_core::Result<()>;
        let glus: [(t::Glu, GluRef); 3] = [
            (t::Glu::Silu, r::swiglu),
            (t::Glu::GeluErf, r::geglu_erf),
            (t::Glu::GeluTanh, r::geglu_tanh),
        ];
        for (kind, rf) in glus {
            rf(&x, &up, &mut want).unwrap();
            let got = t::glu(kind, tx(), tensor(&up, [rows, n], &dev)).unwrap();
            assert_close(&format!("{name} {kind:?}"), &host(got), &want, tol);
        }
        let mut want = x.clone();
        r::softmax_rows(&mut want, n).unwrap();
        assert_close(
            &format!("{name} softmax"),
            &host(t::softmax_last(tx())),
            &want,
            tol,
        );
        let mut want = x.clone();
        r::l2_norm_rows(&mut want, n, 1e-6).unwrap();
        assert_close(
            &format!("{name} l2_norm"),
            &host(t::l2_norm(tx(), 1e-6)),
            &want,
            tol,
        );
        let ids = [2u32, 0, 1];
        let mut want = vec![0.0; 3 * n];
        r::embedding(&x, n, &ids, &mut want).unwrap();
        assert_eq!(
            host(t::embedding(tx(), &ids).unwrap()),
            want,
            "{name} embedding"
        );
        assert!(
            t::embedding(tx(), &[3]).is_err(),
            "{name}: out-of-range id is Err"
        );
        let mut want = x.clone();
        konyok_ops::hadamard::fwht_blocks(&mut want, 1024).unwrap();
        assert_close(
            &format!("{name} fwht"),
            &host(t::fwht(tx(), 1024).unwrap()),
            &want,
            tol,
        );
        assert!(t::try_rms_norm(tx(), tensor(&w[..10], [10], &dev), 1e-6).is_err());
        assert!(t::glu(t::Glu::Silu, tx(), tensor(&up[..n], [1, n], &dev)).is_err());
        assert!(t::fwht(tx(), 3).is_err());
    }
}

#[test]
fn fused_prologues_equal_their_compositions() {
    use konyok_ops::tensor as t;
    let rows = 3usize;
    for (name, dev, _) in test_devices() {
        if !t::is_cube_device(&dev) {
            continue;
        }
        let sg = |n: usize| -> Tensor<1> {
            let s: Vec<f32> = data(n, 9, 1.0)
                .iter()
                .map(|v| if *v < 0.0 { -1.0 } else { 1.0 })
                .collect();
            tensor(&s, [n], &dev)
        };
        let args = |n: usize, block: usize, perm| t::HadamardArgs {
            block,
            signs: Some(sg(n)),
            perm,
            half: false,
            skip_normed: false,
        };
        let had = |x: Tensor<2>, h: &t::HadamardArgs| {
            host(
                t::hadamard_fused(&x, h.signs.as_ref(), h.block, h.perm, false)
                    .unwrap()
                    .unwrap(),
            )
        };
        let n = 5120;
        let (a, b) = (
            tensor(&data(rows * n, 1, 3.0), [rows, n], &dev),
            tensor(&data(rows * n, 2, 1.0), [rows, n], &dev),
        );
        let w = tensor(&data(n, 3, 1.0), [n], &dev);
        let h = args(n, 1024, None);
        for with_b in [false, true] {
            let (sum, normed, xt) = t::norm_hadamard(&a, with_b.then_some(&b), &w, 1e-6, &h)
                .unwrap()
                .unwrap_or_else(|| panic!("{name}: norm_hadamard not fused"));
            let s = if with_b {
                a.clone() + b.clone()
            } else {
                a.clone()
            };
            if with_b {
                assert_eq!(host(sum.unwrap()), host(s.clone()), "{name} sum");
            }
            let want = t::rms_norm(s, w.clone(), 1e-6);
            assert_eq!(
                host(normed),
                host(want.clone()),
                "{name} normed (b {with_b})"
            );
            assert_eq!(host(xt), had(want, &h), "{name} norm_hadamard (b {with_b})");
        }
        let n = 2048;
        let (g, u) = (
            tensor(&data(rows * n, 4, 4.0), [rows, n], &dev),
            tensor(&data(rows * n, 5, 2.0), [rows, n], &dev),
        );
        let h = args(n, 1024, None);
        let (mid, xt) = t::swiglu_hadamard(&g, &u, &h).unwrap().unwrap();
        let want = t::swiglu(g, u);
        assert_eq!(host(mid), host(want.clone()), "{name} swiglu");
        assert_eq!(host(xt), had(want, &h), "{name} swiglu_hadamard");
        let (hd, nh) = (256usize, 8usize);
        let n = hd * nh;
        let att = tensor(&data(rows * n, 6, 2.0), [rows, n], &dev);
        let qg = tensor(&data(rows * 2 * n, 7, 3.0), [rows, 2 * n], &dev);
        let h = args(n, 1024, None);
        let (gated, xt) = t::gate_hadamard(&att, &qg, hd, 2 * hd, hd, &h)
            .unwrap()
            .unwrap();
        let want = t::sigmoid_gate(att, qg, hd, 2 * hd, hd).unwrap();
        assert_eq!(host(gated), host(want.clone()), "{name} gate");
        assert_eq!(host(xt), had(want, &h), "{name} gate_hadamard");
        let (d, nk, rep) = (128usize, 16usize, 3usize);
        let n = d * nk * rep;
        let x = tensor(&data(rows * n, 8, 2.0), [rows, n], &dev);
        let z = tensor(&data(rows * n, 10, 3.0), [rows, n], &dev);
        let wd = tensor(&data(d, 11, 1.0), [d], &dev);
        for perm in [None, Some((d, nk, rep))] {
            let h = args(n, 1024, perm);
            let (y, xt) = t::norm_gated_hadamard(&x, &wd, &z, 1e-6, &h)
                .unwrap()
                .unwrap();
            let want = t::rms_norm_gated(
                x.clone().reshape([rows * n / d, d]),
                wd.clone(),
                z.clone().reshape([rows * n / d, d]),
                1e-6,
            )
            .unwrap()
            .reshape([rows, n]);
            assert_eq!(host(y), host(want.clone()), "{name} norm_gated");
            assert_eq!(
                host(xt),
                had(want, &h),
                "{name} norm_gated_hadamard {perm:?}"
            );
        }
    }
}

#[test]
fn hadamard_equals_dense_sylvester_product() {
    use konyok_ops::hadamard as h;
    for (block, n, perm) in [
        (128usize, 768usize, Some((128usize, 2usize, 3usize))),
        (1024, 6144, Some((128, 16, 3))),
        (1024, 5120, None),
    ] {
        let rows = 2;
        let x = data(rows * n, block as u32, 2.0);
        let signs: Vec<f32> = data(n, 99, 1.0)
            .iter()
            .map(|v| if *v < 0.0 { -1.0 } else { 1.0 })
            .collect();
        let hm = h::hadamard_matrix(block).unwrap();
        let mut want = vec![0.0f32; x.len()];
        for r in 0..rows {
            let mut row = x[r * n..(r + 1) * n].to_vec();
            if let Some(p) = perm {
                let mut tmp = vec![0.0; n];
                h::grouped_perm_row(&row, p, &mut tmp).unwrap();
                row = tmp;
            }
            for (v, s) in row.iter_mut().zip(&signs) {
                *v *= s;
            }
            for blk in 0..n / block {
                for i in 0..block {
                    let acc: f64 = (0..block)
                        .map(|j| f64::from(hm[i * block + j]) * f64::from(row[blk * block + j]))
                        .sum();
                    want[r * n + blk * block + i] = acc as f32;
                }
            }
        }
        let mut got = x.clone();
        h::hadamard_input(&mut got, n, block, Some(&signs), perm).unwrap();
        let e = rel_err(&got, &want);
        assert!(e < 1e-5, "block {block}: {e}");
        for (name, dev, _) in test_devices() {
            let tg = konyok_ops::tensor::hadamard_input(
                tensor(&x, [rows, n], &dev),
                block,
                Some(tensor(&signs, [n], &dev)),
                perm,
            )
            .unwrap();
            let e = rel_err(&host(tg), &want);
            assert!(e < 1e-5, "{name} block {block}: {e}");
        }
    }
}
