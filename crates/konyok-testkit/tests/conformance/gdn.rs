// SPDX-License-Identifier: Apache-2.0

//! GDN step/chunked and short-conv kernels == reference (owner: task gdn).
//!
//! Every registered `GdnKernel` and `ShortConvKernel` that can run on a test device (flex always;
//! the CubeCL CPU runtime when built with `konyok-backend/cube-cpu`) is checked against
//! `gdn_reference` / `short_conv_reference` on random inputs (odd shapes, GQA tiling, raw gates,
//! multi-chunk lengths), and must refuse a malformed call with `Err`. The pre-registered real-data
//! comparison against llama.cpp-hh lives in `crates/konyok-gdn/tests/fork_golden.rs`.
#![allow(clippy::unwrap_used)]

use burn::tensor::{Device, Tensor, TensorData};
use konyok_backend::BackendCaps;
use konyok_gdn::{GdnGates, GdnInputs, GdnRegistry, GdnShape, ShortConvRegistry};
use konyok_ops::{KernelCtx, NumericsProfile};

/// Pre-registered (crates/konyok-gdn/tests/preregistration.toml `[cube_vs_reference]`, `[chunked_vs_step]`).
const REL: f32 = 1e-5;

/// flex, cube-cpu when compiled in, and the selectors in `KONYOK_TEST_DEVICES` (as `kernels::test_devices`).
fn devices() -> Vec<(Device, BackendCaps)> {
    let mut v = vec!["flex".to_string()];
    if konyok_backend::CUBE_RUNTIME && konyok_backend::BackendRegistry::get("cpu").is_some() {
        v.push("cpu".to_string());
    }
    if let Some(extra) = &konyok_testkit::knobs::test::get().test_devices {
        v.extend(extra.split(',').filter(|s| !s.is_empty()).map(String::from));
    }
    v.into_iter()
        .map(|s| konyok_backend::open_with_caps(&s.parse().unwrap()).unwrap())
        .collect()
}

fn t<const D: usize>(data: &[f32], dims: [usize; D], dev: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(data.to_vec(), dims), dev)
}

fn host<const D: usize>(x: Tensor<D>) -> Vec<f32> {
    x.into_data().try_into_vec::<f32>().unwrap()
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    let m = b.iter().fold(0.0f32, |m, x| m.max(x.abs())).max(1e-30);
    a.iter().zip(b).fold(0.0f32, |e, (x, y)| {
        if x.is_nan() {
            f32::INFINITY
        } else {
            e.max((x - y).abs())
        }
    }) / m
}

struct Lcg(u64);

impl Lcg {
    fn f(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn v(&mut self, n: usize, s: f32) -> Vec<f32> {
        (0..n).map(|_| self.f() * s).collect()
    }
    fn normed(&mut self, rows: usize, d: usize) -> Vec<f32> {
        let mut v = self.v(rows * d, 1.0);
        for r in v.chunks_mut(d) {
            let n = r.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            r.iter_mut().for_each(|x| *x /= n);
        }
        v
    }
}

fn inputs(shape: &GdnShape, b: usize, s: usize, seed: u64, dev: &Device) -> GdnInputs {
    let mut r = Lcg(seed + 1);
    let (hk, hv, d) = (shape.n_k_heads, shape.n_v_heads, shape.d_state);
    let a: Vec<f32> = (0..hv).map(|_| -(r.f().abs() * 4.0 + 0.1)).collect();
    GdnInputs {
        q: t(&r.normed(b * s * hk, d), [b, s, hk, d], dev),
        k: t(&r.normed(b * s * hk, d), [b, s, hk, d], dev),
        v: t(&r.v(b * s * hv * d, 1.0), [b, s, hv, d], dev),
        gates: GdnGates::Raw {
            alpha: t(&r.v(b * s * hv, 3.0), [b, s, hv], dev),
            beta: t(&r.v(b * s * hv, 3.0), [b, s, hv], dev),
            dt_bias: t(&r.v(hv, 1.0), [hv], dev),
            a: t(&a, [hv], dev),
        },
        state: t(&r.v(b * hv * d * d, 0.05), [b, hv, d, d], dev),
    }
}

fn shape(d_state: usize, n_k_heads: usize, n_v_heads: usize, d_conv: usize) -> GdnShape {
    GdnShape {
        d_state,
        n_k_heads,
        n_v_heads,
        d_conv,
    }
}

#[test]
fn every_gdn_kernel_matches_the_reference() {
    let _ = super::linked();
    let reference = GdnRegistry::require("gdn_reference").unwrap();
    let cases = [
        (shape(128, 2, 6, 4), 1, 1),
        (shape(128, 1, 3, 4), 2, 130),
        (shape(32, 2, 4, 4), 3, 65),
        (shape(48, 1, 1, 2), 1, 17),
    ];
    for (dev, caps) in devices() {
        let ctx = KernelCtx {
            caps,
            numerics: NumericsProfile::F32,
        };
        let kernels: Vec<_> = GdnRegistry::all()
            .into_iter()
            .filter(|k| k.priority(&ctx).is_some() && (!k.needs_cubecl() || caps.cubecl_kernels))
            .collect();
        assert!(kernels.len() >= 2, "reference + chunked reference at least");
        for (i, (sh, b, s)) in cases.iter().enumerate() {
            let (wo, ws) = reference
                .forward(sh, inputs(sh, *b, *s, i as u64, &dev), &ctx)
                .unwrap();
            let (wo, ws) = (host(wo), host(ws));
            for k in &kernels {
                let (o, st) = k
                    .forward(sh, inputs(sh, *b, *s, i as u64, &dev), &ctx)
                    .unwrap();
                let (eo, es) = (rel(&host(o), &wo), rel(&host(st), &ws));
                assert!(
                    eo <= REL && es <= REL,
                    "{} on {sh:?} b{b} s{s}: {eo:.2e} {es:.2e}",
                    k.id()
                );
            }
        }
        let sh = cases[0].0;
        for k in &kernels {
            let mut bad = inputs(&sh, 1, 2, 1, &dev);
            bad.k = t(&[0.0; 2 * 3 * 128], [1, 2, 3, 128], &dev);
            assert!(k.forward(&sh, bad, &ctx).is_err(), "{}", k.id());
        }
    }
}

#[test]
fn every_short_conv_kernel_matches_the_reference() {
    let _ = super::linked();
    let reference = ShortConvRegistry::require("short_conv_reference").unwrap();
    for (dev, caps) in devices() {
        let ctx = KernelCtx {
            caps,
            numerics: NumericsProfile::F32,
        };
        let mut r = Lcg(42);
        for &(b, s, ch, k) in &[
            (1usize, 1usize, 33usize, 4usize),
            (2, 9, 64, 4),
            (1, 5, 16, 2),
        ] {
            let x = r.v(b * s * ch, 1.0);
            let w0 = r.v(b * (k - 1) * ch, 1.0);
            let wt = r.v(ch * k, 0.7);
            let run = |kern: &dyn konyok_gdn::ShortConvKernel| {
                let (o, nw) = kern
                    .forward(
                        t(&x, [b, s, ch], &dev),
                        t(&w0, [b, k - 1, ch], &dev),
                        t(&wt, [ch, k], &dev),
                        &ctx,
                    )
                    .unwrap();
                (host(o), host(nw))
            };
            let (wo, ww) = run(reference);
            for kern in ShortConvRegistry::all().into_iter().filter(|kk| {
                kk.priority(&ctx).is_some() && (!kk.needs_cubecl() || caps.cubecl_kernels)
            }) {
                let (o, nw) = run(kern);
                assert!(rel(&o, &wo) <= REL, "{}", kern.id());
                assert_eq!(nw, ww, "{}", kern.id());
                let bad = kern.forward(
                    t(&x, [b, s, ch], &dev),
                    t(&vec![0.0; b * k * ch], [b, k, ch], &dev),
                    t(&wt, [ch, k], &dev),
                    &ctx,
                );
                assert!(bad.is_err(), "{}", kern.id());
            }
        }
    }
}

#[test]
fn selection_per_profile() {
    let _ = super::linked();
    let flex = KernelCtx {
        caps: BackendCaps::default(),
        numerics: NumericsProfile::GgmlCpu,
    };
    assert_eq!(
        konyok_gdn::select_gdn(&flex, None).unwrap().id(),
        "gdn_reference"
    );
    assert_eq!(
        konyok_gdn::select_short_conv(&flex, None).unwrap().id(),
        "short_conv_reference"
    );
    let cube = KernelCtx {
        caps: BackendCaps {
            cubecl_kernels: true,
            ..BackendCaps::default()
        },
        numerics: NumericsProfile::GgmlCpu,
    };
    assert_eq!(
        konyok_gdn::select_gdn(&cube, None).unwrap().id(),
        "gdn_reference"
    );
    if konyok_backend::CUBE_RUNTIME {
        let f32ctx = KernelCtx {
            numerics: NumericsProfile::F32,
            ..cube
        };
        assert_eq!(
            konyok_gdn::select_gdn(&f32ctx, None).unwrap().id(),
            "gdn_cube_step"
        );
    }
}
