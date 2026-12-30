// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Gated `DeltaProduct`: the host reference against the vLLM recurrence (f64 transcription of
//! `gdp_recur.py`), the chunked form and llama.cpp's emulation against the step form, and every
//! registered GDP kernel on every test device (`KONYOK_GDN_DEVICES=metal` on Apple M-series, with
//! `--features konyok-backend/metal`) against the reference at the real `NemoChonk` shapes.
//! Tolerances: `tests/preregistration.toml` (`[gdp]`, the GDN kernels' bars).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout
)]

use crate::common;

use burn::tensor::{Device, Int, Tensor, TensorData};
use common::*;
use konyok_gdn::gdp::reference::{self, GdpOut};
use konyok_gdn::gdp::{GDP_CHUNK, GdpHostGates, HostGdp, select_gdp};
use konyok_gdn::{GdpGates, GdpInputs, GdpKernel, GdpRegistry, GdpShape};
use konyok_ops::NumericsProfile;

const SHAPE: GdpShape = GdpShape::MISTRAL_FLASH;

/// A GDP shape with grouped heads, for the host-only checks.
const SMALL: GdpShape = GdpShape {
    key_dim: 32,
    value_dim: 16,
    key_heads: 2,
    value_heads: 4,
    householder: 3,
};

/// Host data of one random GDP call (raw gates in the GDN tests' ranges; q / k raw when `l2`,
/// else normalised).
#[derive(Clone)]
struct GdpCase {
    shape: GdpShape,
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

impl GdpCase {
    fn random(shape: GdpShape, batch: usize, seq: usize, l2: bool, seed: u64) -> Self {
        let mut r = Rng::new(seed);
        let (key_heads, value_heads, key_dim, value_dim, nh) = (
            shape.key_heads,
            shape.value_heads,
            shape.key_dim,
            shape.value_dim,
            shape.householder,
        );
        let qk = |r: &mut Rng, rows: usize| {
            if l2 {
                r.vec(rows * key_dim, 1.5)
            } else {
                r.normed(rows, key_dim)
            }
        };
        GdpCase {
            shape,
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

    fn host(&self) -> HostGdp<'_> {
        let s = &self.shape;
        HostGdp {
            batch: self.batch,
            seq: self.seq,
            key_heads: s.key_heads,
            value_heads: s.value_heads,
            key_dim: s.key_dim,
            value_dim: s.value_dim,
            householder: s.householder,
            q: &self.q,
            k: &self.k,
            v: &self.v,
            gates: GdpHostGates::Raw {
                alpha: &self.alpha,
                beta: &self.beta,
                dt_bias: &self.dt_bias,
                a: &self.a,
            },
            state: &self.state,
            l2_eps: self.l2,
        }
    }

    /// Activated gates on the host (the fork's formulas).
    fn activated(&self) -> (Vec<f32>, Vec<f32>) {
        let (value_heads, nh) = (self.shape.value_heads, self.shape.householder);
        let g = self
            .alpha
            .iter()
            .enumerate()
            .map(|(i, x)| {
                konyok_gdn::ggml::raw_log_decay(
                    *x,
                    self.dt_bias[i % value_heads],
                    self.a[i % value_heads],
                )
            })
            .collect();
        let _ = nh;
        let be = self
            .beta
            .iter()
            .map(|x| konyok_gdn::ggml::sigmoid(*x))
            .collect();
        (g, be)
    }

    fn inputs(&self, dev: &Device, activated: bool) -> GdpInputs {
        let s = &self.shape;
        let (b, sq, key_heads, value_heads, key_dim, value_dim, nh) = (
            self.batch,
            self.seq,
            s.key_heads,
            s.value_heads,
            s.key_dim,
            s.value_dim,
            s.householder,
        );
        let gates = if activated {
            let (g, be) = self.activated();
            GdpGates::Activated {
                g: t(&g, [b, sq, value_heads], dev),
                beta: t(&be, [b, sq, nh, value_heads], dev),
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

/// vLLM `gdp_recur.py`'s recurrence (its docstring), transcribed in f64: `alpha =
/// exp(-exp(A_log) softplus(a + dt_bias))` (threshold 20), `S = alpha S`, per step `kq = k
/// rsqrt(|k|² + 1e-6)`, `S += sigmoid(b) (v − S kq) ⊗ kq`, `out = S (q rsqrt(|q|² + 1e-6)
/// scale)`, `scale = d_k^-0.5`. `a` here is `−exp(A_log)` (GGUF `ssm_a`).
fn vllm_f64(c: &GdpCase) -> (Vec<f64>, Vec<f64>) {
    let s = &c.shape;
    let (batch, tn, key_heads, value_heads, key_dim, value_dim, nh) = (
        c.batch,
        c.seq,
        s.key_heads,
        s.value_heads,
        s.key_dim,
        s.value_dim,
        s.householder,
    );
    let scale = (key_dim as f64).powf(-0.5);
    let norm = |x: &[f32]| -> Vec<f64> {
        let ss: f64 = x.iter().map(|v| (*v as f64).powi(2)).sum();
        let n = 1.0 / (ss + 1e-6).sqrt();
        x.iter().map(|v| *v as f64 * n).collect()
    };
    let mut out = vec![0f64; batch * tn * value_heads * value_dim];
    let mut state = vec![0f64; batch * value_heads * value_dim * key_dim];
    for b in 0..batch {
        for h in 0..value_heads {
            let hq = h % key_heads;
            let state_offset = (b * value_heads + h) * value_dim * key_dim;
            let mut m: Vec<f64> = c.state[state_offset..state_offset + value_dim * key_dim]
                .iter()
                .map(|x| *x as f64)
                .collect();
            for t in 0..tn {
                let x = c.alpha[(b * tn + t) * value_heads + h] as f64 + c.dt_bias[h] as f64;
                let sp = if x <= 20.0 { x.exp().ln_1p() } else { x };
                let al = (c.a[h] as f64 * sp).exp();
                m.iter_mut().for_each(|v| *v *= al);
                for r in 0..nh {
                    let ko = (((b * tn + t) * nh + r) * key_heads + hq) * key_dim;
                    let kq = norm(&c.k[ko..ko + key_dim]);
                    let bi = ((b * tn + t) * nh + r) * value_heads + h;
                    let beta = 1.0 / (1.0 + (-(c.beta[bi] as f64)).exp());
                    let value_offset = (((b * tn + t) * nh + r) * value_heads + h) * value_dim;
                    for j in 0..value_dim {
                        let row = &mut m[j * key_dim..(j + 1) * key_dim];
                        let u: f64 = row.iter().zip(&kq).map(|(x, y)| x * y).sum();
                        let d = beta * (c.v[value_offset + j] as f64 - u);
                        row.iter_mut().zip(&kq).for_each(|(x, y)| *x += d * y);
                    }
                }
                let query_offset = ((b * tn + t) * key_heads + hq) * key_dim;
                let queries: Vec<f64> = norm(&c.q[query_offset..query_offset + key_dim])
                    .iter()
                    .map(|x| x * scale)
                    .collect();
                for j in 0..value_dim {
                    out[((b * tn + t) * value_heads + h) * value_dim + j] = m
                        [j * key_dim..(j + 1) * key_dim]
                        .iter()
                        .zip(&queries)
                        .map(|(x, y)| x * y)
                        .sum();
                }
            }
            state[state_offset..state_offset + value_dim * key_dim].copy_from_slice(&m);
        }
    }
    (out, state)
}

fn rel_f64(got: &[f32], want: &[f64]) -> f32 {
    let w: Vec<f32> = want.iter().map(|x| *x as f32).collect();
    rel(got, &w)
}

fn bar() -> f32 {
    tol("gdp", "rel")
}

#[test]
fn reference_matches_the_vllm_recurrence() {
    for (shape, b, t) in [(SHAPE, 2, 5), (SMALL, 3, 9)] {
        let c = GdpCase::random(shape, b, t, true, 11 + t as u64);
        let (want_out, want_state) = vllm_f64(&c);
        let r = reference::step(&c.host(), false).unwrap();
        let (out_error, state_error) = (rel_f64(&r.out, &want_out), rel_f64(&r.state, &want_state));
        println!(
            "{shape:?} b={b} T={t}: step vs vLLM f64: out {out_error:.2e} state {state_error:.2e}"
        );
        assert!(
            out_error <= bar() && state_error <= bar(),
            "out {out_error:.2e} state {state_error:.2e}"
        );
        let ch = reference::chunked(&c.host(), 2).unwrap();
        assert!(rel_f64(&ch.out, &want_out) <= bar() && rel_f64(&ch.state, &want_state) <= bar());
    }
}

#[test]
fn chunked_equals_step() {
    for shape in [SMALL, SHAPE] {
        for t in [1usize, 15, 16, 17, 50] {
            let c = GdpCase::random(shape, 2, t, t % 2 == 0, 100 + t as u64);
            let s = reference::step(&c.host(), false).unwrap();
            for chunk in [16usize, 5] {
                let ch = reference::chunked(&c.host(), chunk).unwrap();
                let (out_error, state_error) = (rel(&ch.out, &s.out), rel(&ch.state, &s.state));
                assert!(
                    out_error <= bar() && state_error <= bar(),
                    "{shape:?} T={t} chunk {chunk}: out {out_error:.2e} state {state_error:.2e}"
                );
            }
        }
    }
}

#[test]
fn llama_emulation_is_the_same_math() {
    for (shape, t) in [(SMALL, 7), (SHAPE, 4)] {
        let c = GdpCase::random(shape, 2, t, true, 300 + t as u64);
        let p = c.host();
        let s = reference::step(&p, false).unwrap();
        let ex = reference::expand_to_gdn(&p).unwrap();
        assert_eq!(ex.seq, t * shape.householder);
        assert_eq!(ex.d, shape.key_dim.max(shape.value_dim));
        let g = konyok_gdn::reference::step_ggml(&ex.view()).unwrap();
        let e: GdpOut = ex.collapse(&p, &g);
        let (out_error, state_error) = (rel(&e.out, &s.out), rel(&e.state, &s.state));
        assert!(
            out_error <= bar() && state_error <= bar(),
            "{shape:?}: out {out_error:.2e} state {state_error:.2e}"
        );
        let d = ex.d;
        for head_row in 0..2 * shape.value_heads {
            for j in shape.value_dim..d {
                assert!(
                    g.state[(head_row * d + j) * d..(head_row * d + j + 1) * d]
                        .iter()
                        .all(|x| *x == 0.0)
                );
            }
        }
    }
}

#[test]
fn snapshots_are_the_prefix_states_and_rollback_picks_them() {
    let c = GdpCase::random(SMALL, 3, 4, false, 77);
    let full = reference::step(&c.host(), true).unwrap();
    let snaps = full.snaps.clone().unwrap();
    let per = SMALL.state_elems();
    for t in 1..=4 {
        let mut pc = c.clone();
        pc.seq = t;
        let (key_heads, value_heads, key_dim, value_dim, nh) = (2, 4, 32, 16, 3);
        let cut = |v: &[f32], row: usize| -> Vec<f32> {
            (0..3)
                .flat_map(|b| v[b * 4 * row..b * 4 * row + t * row].to_vec())
                .collect()
        };
        pc.q = cut(&c.q, key_heads * key_dim);
        pc.k = cut(&c.k, nh * key_heads * key_dim);
        pc.v = cut(&c.v, nh * value_heads * value_dim);
        pc.alpha = cut(&c.alpha, value_heads);
        pc.beta = cut(&c.beta, nh * value_heads);
        let prefix = reference::step(&pc.host(), false).unwrap();
        for b in 0..3 {
            let sn = &snaps[(b * 4 + t - 1) * per..(b * 4 + t) * per];
            assert_eq!(sn, &prefix.state[b * per..(b + 1) * per], "b={b} t={t}");
        }
    }
    let st = reference::rollback(&c.state, &snaps, &[0, 2, 4], 4).unwrap();
    assert_eq!(&st[..per], &c.state[..per]);
    assert_eq!(&st[per..2 * per], &snaps[(4 + 1) * per..(4 + 2) * per]);
    assert_eq!(&st[2 * per..], &full.state[2 * per..]);
    assert!(reference::rollback(&c.state, &snaps, &[0, 5, 1], 4).is_err());
}

fn gdp_kernels(caps: konyok_backend::BackendCaps) -> Vec<&'static dyn GdpKernel> {
    let c = ctx(caps, NumericsProfile::F32);
    GdpRegistry::all()
        .into_iter()
        .filter(|k| (!k.needs_cubecl() || caps.cubecl_kernels) && k.priority(&c).is_some())
        .collect()
}

fn on_metal(caps: &konyok_backend::BackendCaps) -> bool {
    caps.cubecl_kernels && caps.kind == konyok_backend::DeviceKind::Metal
}

/// Every kernel against the step reference: decode rows, short prefills (scan) and long ones
/// (chunked + scan tail), raw / activated gates, in-kernel / caller L2 norm.
#[test]
fn every_kernel_equals_the_reference() {
    let cases: &[(usize, usize)] = &[
        (1, 1),
        (4, 1),
        (2, 4),
        (1, 16),
        (2, 33),
        (1, 63),
        (1, 64),
        (1, 65),
        (1, 512),
        (1, 1000),
    ];
    for (dev_name, dev, caps) in devices() {
        let c = ctx(caps, NumericsProfile::F32);
        for k in gdp_kernels(caps) {
            for &(b, t) in cases {
                if t > 65 && !on_metal(&caps) {
                    continue;
                }
                for (i, l2) in [false, true].into_iter().enumerate() {
                    let case = GdpCase::random(SHAPE, b, t, l2, 1000 + (t * 7 + b) as u64);
                    let want = reference::step(&case.host(), false).unwrap();
                    let (o, s) = k.forward(&SHAPE, case.inputs(&dev, i == 1), &c).unwrap();
                    let (out_error, state_error) =
                        (rel(&host(o), &want.out), rel(&host(s), &want.state));
                    println!(
                        "{dev_name} {} b={b} T={t} l2={l2}: out {out_error:.2e} \
                             state {state_error:.2e}",
                        k.id()
                    );
                    assert!(
                        out_error <= bar() && state_error <= bar(),
                        "{dev_name} {} b={b} T={t} l2={l2}: out {out_error:.2e} \
                             state {state_error:.2e}",
                        k.id()
                    );
                }
            }
        }
    }
}

/// The `GgmlCpu` profile has a kernel on every device, and it runs prompts of any length token by
/// token: bit for bit the step reference, also past [`GDP_CHUNK`].
#[test]
fn ggml_cpu_profile_runs_token_by_token() {
    for (dev_name, dev, caps) in devices() {
        let context = ctx(caps, NumericsProfile::GgmlCpu);
        let kernel = select_gdp(&context, None).unwrap();
        for seq in [1, GDP_CHUNK, GDP_CHUNK + 1, 40] {
            let case = GdpCase::random(SMALL, 2, seq, true, 500 + seq as u64);
            let want = reference::step(&case.host(), false).unwrap();
            let (out, state) = kernel
                .forward(&SMALL, case.inputs(&dev, false), &context)
                .unwrap();
            assert_eq!(host(out), want.out, "{dev_name} T={seq}: out");
            assert_eq!(host(state), want.state, "{dev_name} T={seq}: state");
        }
    }
}

#[test]
fn split_prefill_equals_one_call() {
    for (dev_name, dev, caps) in devices() {
        let c = ctx(caps, NumericsProfile::F32);
        for k in gdp_kernels(caps) {
            let case = GdpCase::random(SHAPE, 1, 100, true, 4242);
            let (o, s) = k.forward(&SHAPE, case.inputs(&dev, false), &c).unwrap();
            let mut a = case.clone();
            let mut rest = case.clone();
            let (key_heads, value_heads, key_dim, value_dim, nh) = (24, 24, 128, 64, 3);
            let split = |v: &[f32], row: usize| (v[..64 * row].to_vec(), v[64 * row..].to_vec());
            (a.q, rest.q) = split(&case.q, key_heads * key_dim);
            (a.k, rest.k) = split(&case.k, nh * key_heads * key_dim);
            (a.v, rest.v) = split(&case.v, nh * value_heads * value_dim);
            (a.alpha, rest.alpha) = split(&case.alpha, value_heads);
            (a.beta, rest.beta) = split(&case.beta, nh * value_heads);
            a.seq = 64;
            rest.seq = 36;
            let (first_out, first_state) = k.forward(&SHAPE, a.inputs(&dev, false), &c).unwrap();
            let mut rest_inputs = rest.inputs(&dev, false);
            rest_inputs.state = first_state;
            let (rest_out, rest_state) = k.forward(&SHAPE, rest_inputs, &c).unwrap();
            let mut cat = host(first_out);
            cat.extend(host(rest_out));
            let (out_error, state_error) = (rel(&cat, &host(o)), rel(&host(rest_state), &host(s)));
            println!(
                "{dev_name} {}: split vs one call: out {out_error:.2e} state {state_error:.2e}",
                k.id()
            );
            assert!(
                out_error <= bar() && state_error <= bar(),
                "{dev_name} {}",
                k.id()
            );
        }
    }
}

fn keep_tensor(keep: &[u32], dev: &Device) -> Tensor<1, Int> {
    let v: Vec<i32> = keep.iter().map(|x| *x as i32).collect();
    Tensor::from_data(TensorData::new(v, [keep.len()]), dev)
}

#[test]
fn verify_snapshots_and_rollback_on_every_kernel() {
    for (dev_name, dev, caps) in devices() {
        let c = ctx(caps, NumericsProfile::F32);
        for k in gdp_kernels(caps) {
            for t in 1..=4usize {
                let case = GdpCase::random(SHAPE, 3, t, true, 500 + t as u64);
                let want = reference::step(&case.host(), true).unwrap();
                let want_snaps = want.snaps.clone().unwrap();
                let (o, snaps) = k.verify(&SHAPE, case.inputs(&dev, false), &c).unwrap();
                let (out_error, snap_error) = (
                    rel(&host(o), &want.out),
                    rel(&host(snaps.clone()), &want_snaps),
                );
                println!(
                    "{dev_name} {} verify T={t}: out {out_error:.2e} snaps {snap_error:.2e}",
                    k.id()
                );
                assert!(
                    out_error <= bar() && snap_error <= bar(),
                    "{dev_name} {} T={t}",
                    k.id()
                );
                let keep = [0u32, (t as u32).div_ceil(2), t as u32];
                let initial_state = case.inputs(&dev, false).state;
                let got = k
                    .rollback(
                        &SHAPE,
                        initial_state,
                        snaps.clone(),
                        keep_tensor(&keep, &dev),
                        &c,
                    )
                    .unwrap();
                let sn_host = host(snaps);
                let exact = reference::rollback(&case.state, &sn_host, &keep, t).unwrap();
                assert_eq!(host(got), exact, "{dev_name} {} rollback T={t}", k.id());
            }
        }
    }
}

#[test]
fn bad_shapes_are_errors() {
    let (_, dev, caps) = devices().remove(0);
    let c = ctx(caps, NumericsProfile::F32);
    let k = GdpRegistry::require("gdp_reference").unwrap();
    let case = GdpCase::random(SMALL, 1, 2, false, 1);
    let mut inputs = case.inputs(&dev, false);
    inputs.v = Tensor::zeros([1, 2, 3, 4, 8], &dev);
    assert!(k.forward(&SMALL, inputs, &c).is_err());
    let bad = GdpShape {
        value_heads: 3,
        ..SMALL
    };
    assert!(bad.check().is_err());
}
