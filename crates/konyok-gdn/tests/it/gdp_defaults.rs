// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! The default `verify` / `rollback` bodies of the `GdpKernel` trait: a kernel that brings only
//! `forward` must agree with the reference's own `verify` and `rollback`.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout
)]

use crate::common;

use burn::tensor::{Device, Tensor, TensorData};
use common::*;
use konyok_core::{Plugin, Result};
use konyok_gdn::gdp::reference;
use konyok_gdn::ggml::{raw_log_decay, sigmoid};
use konyok_gdn::{GdpGates, GdpInputs, GdpKernel, GdpRegistry, GdpShape};
use konyok_ops::NumericsProfile;
use konyok_ops::kernel::{KernelCtx, KernelPlugin};

const SHAPE: GdpShape = GdpShape {
    key_dim: 32,
    value_dim: 16,
    key_heads: 2,
    value_heads: 4,
    householder: 3,
};

/// Host data of one random GDP call, in the ranges of the `gdp` tests' cases.
struct DefaultsCase {
    batch: usize,
    seq: usize,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    dt_bias: Vec<f32>,
    a: Vec<f32>,
    state: Vec<f32>,
    l2: Option<f32>,
}

impl DefaultsCase {
    fn new(batch: usize, seq: usize, l2: bool, seed: u64) -> Self {
        let mut r = Rng::new(seed);
        let (key_heads, value_heads, key_dim, value_dim, nh) = (
            SHAPE.key_heads,
            SHAPE.value_heads,
            SHAPE.key_dim,
            SHAPE.value_dim,
            SHAPE.householder,
        );
        let qk = |r: &mut Rng, rows: usize| {
            if l2 {
                r.vec(rows * key_dim, 1.5)
            } else {
                r.normed(rows, key_dim)
            }
        };
        DefaultsCase {
            batch,
            seq,
            q: qk(&mut r, batch * seq * key_heads),
            k: qk(&mut r, batch * seq * nh * key_heads),
            v: r.vec(batch * seq * nh * value_heads * value_dim, 1.0),
            alpha: r.vec(batch * seq * value_heads, 4.0),
            beta: r.vec(batch * seq * nh * value_heads, 4.0),
            dt_bias: r.vec(value_heads, 2.0),
            a: (0..value_heads)
                .map(|_| -(r.f().abs() * 8.0 + 0.05))
                .collect(),
            state: r.vec(batch * value_heads * value_dim * key_dim, 0.05),
            l2: l2.then_some(1e-6),
        }
    }

    fn inputs(&self, dev: &Device, activated: bool) -> GdpInputs {
        let (b, sq, key_heads, value_heads, key_dim, value_dim, nh) = (
            self.batch,
            self.seq,
            SHAPE.key_heads,
            SHAPE.value_heads,
            SHAPE.key_dim,
            SHAPE.value_dim,
            SHAPE.householder,
        );
        let gates = if activated {
            let g: Vec<f32> = self
                .alpha
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    raw_log_decay(*x, self.dt_bias[i % value_heads], self.a[i % value_heads])
                })
                .collect();
            let beta: Vec<f32> = self.beta.iter().map(|x| sigmoid(*x)).collect();
            GdpGates::Activated {
                g: t(&g, [b, sq, value_heads], dev),
                beta: t(&beta, [b, sq, nh, value_heads], dev),
            }
        } else {
            GdpGates::Raw {
                alpha: t(&self.alpha, [b, sq, value_heads], dev),
                beta: t(&self.beta, [b, sq, nh, value_heads], dev),
                dt_bias: t(&self.dt_bias, [value_heads], dev),
                a: t(&self.a, [value_heads], dev),
            }
        };
        GdpInputs {
            q: t(&self.q, [b, sq, key_heads, key_dim], dev),
            k: t(&self.k, [b, sq, nh, key_heads, key_dim], dev),
            v: t(&self.v, [b, sq, nh, value_heads, value_dim], dev),
            gates,
            state: t(&self.state, [b, value_heads, value_dim, key_dim], dev),
            l2_eps: self.l2,
        }
    }
}

/// A kernel that brings only `forward`: it delegates to `gdp_reference`, so `verify` and
/// `rollback` come from the trait's default bodies. Not registered: the tests call it directly.
#[derive(Debug, Clone, Copy)]
struct OnlyForward;

impl Plugin for OnlyForward {
    fn id(&self) -> &'static str {
        "only_forward"
    }
    fn description(&self) -> &'static str {
        "forward-only GDP kernel: verify and rollback from the trait defaults"
    }
}

impl KernelPlugin for OnlyForward {
    fn priority(&self, _ctx: &KernelCtx) -> Option<i32> {
        Some(1)
    }
}

impl GdpKernel for OnlyForward {
    fn forward(
        &self,
        shape: &GdpShape,
        inputs: GdpInputs,
        ctx: &KernelCtx,
    ) -> Result<(Tensor<4>, Tensor<4>)> {
        GdpRegistry::require("gdp_reference")?.forward(shape, inputs, ctx)
    }
}

fn bar() -> f32 {
    tol("gdp", "rel")
}

#[test]
fn verify_equals_the_reference() {
    for (dev_name, dev, caps) in devices() {
        let ctx = ctx(caps, NumericsProfile::F32);
        let oracle = GdpRegistry::require("gdp_reference").unwrap();
        for (kind, activated) in [("raw", false), ("activated", true)] {
            for t in 1..=4usize {
                let case = DefaultsCase::new(3, t, true, 900 + t as u64);
                let (out, snaps) = OnlyForward
                    .verify(&SHAPE, case.inputs(&dev, activated), &ctx)
                    .unwrap();
                let (want_out, want_snaps) = oracle
                    .verify(&SHAPE, case.inputs(&dev, activated), &ctx)
                    .unwrap();
                let (out_error, snap_error) = (
                    rel(&host(out), &host(want_out)),
                    rel(&host(snaps), &host(want_snaps)),
                );
                println!(
                    "{dev_name} {kind} gates T={t}: out {out_error:.2e} snaps {snap_error:.2e}"
                );
                assert!(
                    out_error <= bar() && snap_error <= bar(),
                    "{dev_name} {kind} gates T={t}"
                );
            }
        }
    }
}

#[test]
fn rollback_picks_the_right_state() {
    for (dev_name, dev, caps) in devices() {
        let ctx = ctx(caps, NumericsProfile::F32);
        let case = DefaultsCase::new(3, 4, false, 777);
        let inputs = case.inputs(&dev, false);
        let initial_state = inputs.state.clone();
        let (_out, snaps) = OnlyForward.verify(&SHAPE, inputs, &ctx).unwrap();
        let snaps_host = host(snaps.clone());
        let keep = [0i32, 2, 4];
        let keep_tensor = Tensor::from_data(TensorData::new(keep.to_vec(), [keep.len()]), &dev);
        let got = OnlyForward
            .rollback(&SHAPE, initial_state, snaps, keep_tensor, &ctx)
            .unwrap();
        let want = reference::rollback(&case.state, &snaps_host, &[0u32, 2, 4], 4).unwrap();
        assert_eq!(host(got), want, "{dev_name}");
    }
}

#[test]
fn no_tokens_is_an_error() {
    for (dev_name, dev, caps) in devices() {
        let ctx = ctx(caps, NumericsProfile::F32);
        let case = DefaultsCase::new(1, 0, false, 5);
        assert!(
            OnlyForward
                .verify(&SHAPE, case.inputs(&dev, false), &ctx)
                .is_err(),
            "{dev_name}"
        );
    }
}
