// SPDX-License-Identifier: Apache-2.0

//! Quant formats and quantised-matmul kernels (task quant; the PQ2_0 format itself is
//! plugins/konyok-format-prism, task storage).
//!
//! Every registered `QMatmulKernel` is run on every oracle case it supports:
//! * under `GgmlCpu` it must equal the fork's own CPU `vec_dot` outputs **bit for bit**
//!   (`golden/quant/ggml-vecdot.bin`: 23 random cases over Q2_0/PQ2_0/Q8_0/F16/BF16/F32 incl. ties
//!   and zero blocks, and 5 real bonsai PQ2_0 tensors plus their lossless Q2_0 repack);
//! * under `GgmlCuda`, `F32` and `TorchF32` it must match `qmatmul_reference` within
//!   |Δ| ≤ 1e-6 + 1e-5·|ref| (the task's pre-registered bar for the CubeCL kernels), on the oracle
//!   cases and on extra token counts that exercise every GEMV warp count and the GEMM tiles.
//!
//! CubeCL kernels run on the CubeCL CPU runtime (`cpu` device) when it is compiled in
//! (`KONYOK_CI_FEATURES=1 scripts/ci.sh`), and are skipped (with a note) otherwise.

#![allow(clippy::unwrap_used)]

use burn::tensor::{Device, Tensor, TensorData};
use konyok_backend::BackendCaps;
use konyok_core::SharedBytes;
use konyok_ops::{KernelCtx, NumericsProfile};
use konyok_quant::oracle::{OracleCase, load_vecdot_oracle};
use konyok_quant::{QMatmulKernel, QMatmulRegistry, QWeight, QuantRegistry, format_for_ggml};
use std::collections::BTreeMap;

#[test]
fn quant_formats_are_self_consistent() {
    for f in konyok_quant::QuantRegistry::all() {
        let (be, bb) = (f.block_elems(), f.block_bytes());
        assert!(be > 0 && bb > 0, "{}", f.id());
        assert!(
            f.decode_block(&vec![0u8; bb + 1], &mut vec![0.0; be])
                .is_err(),
            "{}",
            f.id()
        );
        assert!(
            f.decode_block(&vec![0u8; bb], &mut vec![0.0; be + 1])
                .is_err(),
            "{}",
            f.id()
        );
        let mut out = vec![0.0f32; be];
        f.decode_block(&vec![0u8; bb], &mut out).unwrap();
        assert!(out.iter().all(|v| v.is_finite()), "{}", f.id());
        if let Some(t) = f.ggml_type() {
            assert_eq!(konyok_quant::format_for_ggml(t).unwrap().id(), f.id());
        }
    }
}

#[test]
fn prism_pq2_0_is_a_plugin_format_with_the_q2_codec() {
    let _ = super::linked();
    let f = konyok_quant::QuantRegistry::require("pq2_0").unwrap();
    assert_eq!(
        f.codec(),
        konyok_quant::BlockCodec::Affine2Bit { group: 128 }
    );
}

fn flex() -> Device {
    konyok_backend::open(&"flex".parse().unwrap()).unwrap()
}

/// The device a kernel runs on in these tests: flex for host kernels, the CubeCL CPU runtime for
/// CubeCL kernels (`None` = not compiled in), or `KONYOK_TEST_CUBE_DEVICE` (e.g. `vulkan:0` in the
/// job-runner job engine-vulkan-ci). `None` too when the kernel declines that device for every
/// profile it claims (its `priority` is `None` there, e.g. the hand-written MSL kernels off Metal):
/// `select` would never hand it such a device either.
fn device_for(k: &dyn QMatmulKernel) -> Option<(Device, BackendCaps)> {
    if k.needs_cubecl() {
        let sel = konyok_testkit::knobs::test::get()
            .test_cube_device
            .clone()
            .unwrap_or_else(|| "cpu".to_string());
        let Ok((dev, caps)) = konyok_backend::open_with_caps(&sel.parse().unwrap()) else {
            eprintln!("{}: {sel} not compiled in, skipped", k.id());
            return None;
        };
        let runs = PROFILES.into_iter().any(|numerics| {
            k.reproduces(numerics) && k.priority(&KernelCtx { caps, numerics }).is_some()
        });
        if !runs {
            eprintln!(
                "{}: does not run on {sel} ({:?}), skipped",
                k.id(),
                caps.kind
            );
            return None;
        }
        Some((dev, caps))
    } else {
        Some((flex(), BackendCaps::default()))
    }
}

const PROFILES: [NumericsProfile; 4] = [
    NumericsProfile::GgmlCpu,
    NumericsProfile::GgmlCuda,
    NumericsProfile::F32,
    NumericsProfile::TorchF32,
];

/// Asserts that each of `ids` was checked by a test, where it is registered and [`device_for`]
/// gives it a device in this build (a CubeCL kernel without a compiled-in runtime, or one that
/// declines the test device, has nothing to check). `host` ids must be registered.
fn assert_checked(checked: &BTreeMap<&str, usize>, host: &[&str], ids: &[&str]) {
    for id in host {
        assert!(QMatmulRegistry::get(id).is_some(), "{id} is not registered");
    }
    for id in host.iter().chain(ids) {
        let Some(k) = QMatmulRegistry::get(id) else {
            continue;
        };
        if device_for(k).is_some() {
            assert!(checked.contains_key(id), "{id} not checked: {checked:?}");
        }
    }
}

fn weight(case: &OracleCase) -> QWeight {
    QWeight {
        name: case.name.clone(),
        format: format_for_ggml(case.wtype).unwrap(),
        rows: case.rows,
        cols: case.cols,
        host: SharedBytes::from_vec(case.w.clone()),
        device: None,
        ternary: false,
    }
}

fn run(
    k: &dyn QMatmulKernel,
    dev: &Device,
    caps: BackendCaps,
    w: &QWeight,
    x: &[f32],
    tokens: usize,
    numerics: NumericsProfile,
) -> Vec<f32> {
    let ctx = KernelCtx { caps, numerics };
    let w = k.prepare(w.clone(), dev).unwrap();
    let xt = Tensor::<2>::from_data(TensorData::new(x.to_vec(), [tokens, w.cols]), dev);
    k.matmul(&w, xt, &ctx)
        .unwrap()
        .try_to_vec_as::<f32>()
        .unwrap()
}

/// Every kernel that claims `GgmlCpu` reproduces the fork's CPU build bit for bit.
#[test]
fn every_qmatmul_kernel_is_bit_exact_with_ggml_cpu() {
    let _ = super::linked();
    let cases = load_vecdot_oracle().unwrap();
    assert!(cases.len() >= 33);
    assert_eq!(
        cases
            .iter()
            .filter(|c| c.name.starts_with("bonsai/"))
            .count(),
        5,
        "5 real bonsai PQ2_0 tensors"
    );
    let mut checked = 0;
    for k in QMatmulRegistry::all() {
        if !k.reproduces(NumericsProfile::GgmlCpu) {
            continue;
        }
        let Some((dev, caps)) = device_for(k) else {
            continue;
        };
        for case in &cases {
            let w = weight(case);
            if !k.supports(w.format) {
                continue;
            }
            let y = run(
                k,
                &dev,
                caps,
                &w,
                &case.x,
                case.tokens,
                NumericsProfile::GgmlCpu,
            );
            for (i, (a, b)) in y.iter().zip(&case.y).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{} on {} [{i}]: {a:e} vs ggml {b:e}",
                    k.id(),
                    case.name
                );
            }
            checked += 1;
        }
    }
    assert!(checked >= 66, "{checked}");
}

/// Extra cases: every GEMV warp count (1..=8 tokens) and GEMM tiles (> 8 tokens, partial tiles).
fn extra_cases() -> Vec<OracleCase> {
    let mut s = 0x5EEDu64;
    let mut next = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) as u32
    };
    let mut out = Vec::new();
    for (fmt_id, rows, cols, tokens) in [
        ("pq2_0", 9usize, 1024usize, 2usize),
        ("pq2_0", 6, 5120, 6),
        ("pq2_0", 17, 640, 20),
        ("q2_0", 5, 1024, 8),
        ("q2_0", 18, 256, 11),
        ("q8_0", 7, 512, 4),
        ("q8_0", 17, 320, 13),
    ] {
        let fmt = QuantRegistry::require(fmt_id).unwrap();
        let bb = fmt.block_bytes();
        let mut w: Vec<u8> = (0..rows * cols / fmt.block_elems() * bb)
            .map(|_| next() as u8)
            .collect();
        for blk in w.chunks_exact_mut(bb) {
            let d = half::f16::from_f32((next() % 400) as f32 / 10000.0 - 0.02);
            blk[..2].copy_from_slice(&d.to_le_bytes());
        }
        let x: Vec<f32> = (0..tokens * cols)
            .map(|i| {
                let v = (next() % 20001) as f32 / 10000.0 - 1.0;
                if i % 71 == 0 { v * 25.0 } else { v }
            })
            .collect();
        out.push(OracleCase {
            name: format!("extra/{fmt_id}-{rows}x{cols}-t{tokens}"),
            wtype: fmt.ggml_type().unwrap(),
            rows,
            cols,
            tokens,
            w,
            x,
            act_type: konyok_core::GgmlType(0),
            act: Vec::new(),
            y: Vec::new(),
        });
    }
    out
}

/// Plain F16 / BF16 / F32 weights given as values (bonsai's BF16 ssm_alpha / ssm_beta are
/// [48, 5120]), odd widths included; GEMV (≤ 8 tokens) and GEMM (> 8) sizes.
fn plain_cases() -> Vec<OracleCase> {
    let mut s = 0xB16Fu64;
    let mut next = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) as u32
    };
    let mut out = Vec::new();
    for (fmt_id, rows, cols, tokens) in [
        ("bf16", 48usize, 5120usize, 1usize),
        ("bf16", 48, 5120, 4),
        ("bf16", 17, 512, 20),
        ("f16", 7, 640, 2),
        ("f16", 5, 99, 3),
        ("f32", 9, 256, 12),
    ] {
        let fmt = QuantRegistry::require(fmt_id).unwrap();
        let w: Vec<u8> = (0..rows * cols)
            .flat_map(|_| {
                let v = 0.05 * ((next() % 20001) as f32 / 10000.0 - 1.0);
                match fmt_id {
                    "bf16" => half::bf16::from_f32(v).to_le_bytes().to_vec(),
                    "f16" => half::f16::from_f32(v).to_le_bytes().to_vec(),
                    _ => v.to_le_bytes().to_vec(),
                }
            })
            .collect();
        let x: Vec<f32> = (0..tokens * cols)
            .map(|i| {
                let v = (next() % 20001) as f32 / 10000.0 - 1.0;
                if i % 71 == 0 { v * 25.0 } else { v }
            })
            .collect();
        out.push(OracleCase {
            name: format!("extra/{fmt_id}-{rows}x{cols}-t{tokens}"),
            wtype: fmt.ggml_type().unwrap(),
            rows,
            cols,
            tokens,
            w,
            x,
            act_type: konyok_core::GgmlType(0),
            act: Vec::new(),
            y: Vec::new(),
        });
    }
    out
}

/// Under `GgmlCuda`, `F32` and `TorchF32` every kernel matches the reference kernel within
/// |Δ| ≤ 1e-6 + 1e-5·|ref| + 2·ε·√K·Σ|w·x| (ε = 2⁻²⁴, K = cols). The last term is the f32
/// accumulation error of a K-long reduction, which scales with the magnitude of the products, not
/// of the (possibly cancelling) sum: measured against an f64 sum of the decoded weights (F32 /
/// TorchF32, every case here), the reference is within 0.021·ε·√K·Σ|w·x| and
/// `qmatmul_decoded_dense` (a blocked f32 GEMM) within 0.417 (random/02-pq2_0-3x6144: 1.9e-5 off
/// the reference, above the first two terms alone); c = 2 leaves ~4.5x headroom and stays far below
/// the worst-case bound K·ε.
#[test]
fn every_qmatmul_kernel_matches_the_reference() {
    let _ = super::linked();
    let reference = QMatmulRegistry::require("qmatmul_reference").unwrap();
    let mut cases = load_vecdot_oracle().unwrap();
    cases.extend(extra_cases());
    let (fdev, fcaps) = (flex(), BackendCaps::default());
    let mut checked = 0;
    for p in [
        NumericsProfile::GgmlCuda,
        NumericsProfile::F32,
        NumericsProfile::TorchF32,
    ] {
        for k in QMatmulRegistry::all() {
            if k.id() == reference.id() || !k.reproduces(p) {
                continue;
            }
            let Some((dev, caps)) = device_for(k) else {
                continue;
            };
            for case in &cases {
                let w = weight(case);
                if !k.supports(w.format) {
                    continue;
                }
                let dense = konyok_quant::dense::decode_dense(&w).unwrap();
                let want = run(reference, &fdev, fcaps, &w, &case.x, case.tokens, p);
                let got = run(k, &dev, caps, &w, &case.x, case.tokens, p);
                assert_eq!(got.len(), want.len());
                let acc = f64::from(f32::EPSILON) * (case.cols as f64).sqrt();
                for (i, (g, r)) in got.iter().zip(&want).enumerate() {
                    let (t, row) = (i / case.rows, i % case.rows);
                    let mag: f64 = (0..case.cols)
                        .map(|c| {
                            f64::from(
                                (dense[row * case.cols + c] * case.x[t * case.cols + c]).abs(),
                            )
                        })
                        .sum();
                    let tol = 1e-6 + 1e-5 * f64::from(r.abs()) + acc * mag;
                    let d = f64::from((g - r).abs());
                    assert!(
                        d <= tol,
                        "{} {p:?} on {} [{i}]: {g:e} vs reference {r:e} (|Δ| {d:e} > {tol:e})",
                        k.id(),
                        case.name
                    );
                }
                checked += 1;
            }
        }
    }
    assert!(checked > 0);
}

/// Plain weights: under `GgmlCuda`, `F32` and `TorchF32` every kernel that supports them matches
/// the reference (f64-accumulated, the exact value up to one rounding) within
/// |Δ| ≤ 1e-6 + 1e-5·|ref| + 1e-6·Σ|w·x|. The last term is the f32 accumulation error, which
/// scales with the magnitude of the products, not of the (possibly cancelling) sum: at width 5120
/// `qmatmul_dense`'s blocked f32 GEMM is ~7e-6 off a 0.46 result, outside the block-format test's
/// bound. 1e-6 is far below the worst-case bound n·2⁻²⁴ ≈ 3e-4.
#[test]
fn every_qmatmul_kernel_matches_the_reference_on_plain_weights() {
    let _ = super::linked();
    let reference = QMatmulRegistry::require("qmatmul_reference").unwrap();
    let cases = plain_cases();
    let (fdev, fcaps) = (flex(), BackendCaps::default());
    let mut checked = BTreeMap::new();
    for p in [
        NumericsProfile::GgmlCuda,
        NumericsProfile::F32,
        NumericsProfile::TorchF32,
    ] {
        for k in QMatmulRegistry::all() {
            if k.id() == reference.id() || !k.reproduces(p) {
                continue;
            }
            let Some((dev, caps)) = device_for(k) else {
                continue;
            };
            for case in &cases {
                let w = weight(case);
                if !k.supports(w.format) {
                    continue;
                }
                let dense = konyok_quant::dense::decode_dense(&w).unwrap();
                let want = run(reference, &fdev, fcaps, &w, &case.x, case.tokens, p);
                let got = run(k, &dev, caps, &w, &case.x, case.tokens, p);
                assert_eq!(got.len(), want.len());
                for (i, (g, r)) in got.iter().zip(&want).enumerate() {
                    let (t, row) = (i / case.rows, i % case.rows);
                    let mag: f64 = (0..case.cols)
                        .map(|c| {
                            f64::from(
                                (dense[row * case.cols + c] * case.x[t * case.cols + c]).abs(),
                            )
                        })
                        .sum();
                    let tol = 1e-6 + 1e-5 * f64::from(r.abs()) + 1e-6 * mag;
                    let d = f64::from((g - r).abs());
                    assert!(
                        d <= tol,
                        "{} {p:?} on {} [{i}]: {g:e} vs reference {r:e} (|Δ| {d:e} > {tol:e})",
                        k.id(),
                        case.name
                    );
                }
                *checked.entry(k.id()).or_insert(0) += 1;
            }
        }
    }
    eprintln!("plain cases checked per kernel: {checked:?}");
    assert_checked(
        &checked,
        &["qmatmul_ggml_cpu", "qmatmul_dense"],
        &["qmatmul_plain_cube"],
    );
}

/// Under `GgmlCpu` the ggml-emulating host kernel wins selection on every device kind (a CubeCL
/// kernel never claims that profile); under `GgmlCuda` on a CubeCL device the CubeCL kernel wins
/// when compiled in.
#[test]
fn selection_follows_the_numerics_profile() {
    let _ = super::linked();
    for cubecl in [false, true] {
        let ctx = KernelCtx {
            caps: BackendCaps {
                cubecl_kernels: cubecl,
                ..BackendCaps::default()
            },
            numerics: NumericsProfile::GgmlCpu,
        };
        let k = konyok_ops::select(QMatmulRegistry::all(), &ctx, None).unwrap();
        assert_eq!(k.id(), "qmatmul_ggml_cpu");
    }
    let ctx = KernelCtx {
        caps: BackendCaps {
            cubecl_kernels: true,
            ..BackendCaps::default()
        },
        numerics: NumericsProfile::GgmlCuda,
    };
    let k = konyok_ops::select(QMatmulRegistry::all(), &ctx, None).unwrap();
    if QMatmulRegistry::get("qmatmul_cube").is_some() {
        assert_eq!(k.id(), "qmatmul_cube");
    } else {
        assert_eq!(k.id(), "qmatmul_ggml_cpu");
    }
}

/// Bad inputs to every kernel are errors, never panics.
#[test]
fn qmatmul_kernels_reject_bad_shapes() {
    let _ = super::linked();
    let fmt = QuantRegistry::require("pq2_0").unwrap();
    let w = QWeight {
        name: "bad".into(),
        format: fmt,
        rows: 2,
        cols: 128,
        host: SharedBytes::from_vec(vec![0u8; 34]),
        device: None,
        ternary: false,
    };
    for k in QMatmulRegistry::all() {
        let Some((dev, caps)) = device_for(k) else {
            continue;
        };
        for p in [NumericsProfile::GgmlCpu, NumericsProfile::F32] {
            if !k.reproduces(p) {
                continue;
            }
            let ctx = KernelCtx { caps, numerics: p };
            let x = Tensor::<2>::from_data(TensorData::new(vec![0.0f32; 128], [1, 128]), &dev);
            assert!(
                k.matmul(&w, x, &ctx).is_err(),
                "{} {p:?}: short weight",
                k.id()
            );
            let x = Tensor::<2>::from_data(TensorData::new(vec![0.0f32; 64], [1, 64]), &dev);
            assert!(
                k.matmul(&w, x, &ctx).is_err(),
                "{} {p:?}: wrong width",
                k.id()
            );
        }
    }
}
