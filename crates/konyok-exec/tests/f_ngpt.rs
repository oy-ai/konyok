// SPDX-License-Identifier: Apache-2.0

//! konyok-m2b DY1–DY5: each dory (nGPT) lift alone against the `Brick::eval` chain of its pattern
//! (`common::lift::check_lift`, tolerance 1e-4), on the node chains of `models/dory.mdf.yaml`
//! (§4): F32 and `GgmlCpu`, decode, prefill and two sequences. Filter by lift file:
//! `cargo test -p konyok-exec --test f_ngpt -- <stem>`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::lift::*;
use common::*;
use konyok_ir::ty::SeqRows;

const E: u64 = 32;
const H: u64 = 2;
const HK: u64 = 1;
const D: u64 = 16;
const F: u64 = 64;
const V: u64 = 48;

fn x(t: usize, d: u64, seed: u64) -> konyok_ir::ty::HostVal {
    act(&[t, d as usize], seed)
}

fn l2(ch: &mut Chain, v: u32, over: Option<u64>) -> u32 {
    let mut at = vec![("mode", w("add")), ("eps", f(1e-6))];
    if let Some(o) = over {
        at.push(("over", i(o as i64)));
    }
    ch.op("l2_norm", &at, &[v], &[])
}

fn lin(ch: &mut Chain, v: u32, o: u64, i_: u64) -> u32 {
    ch.op("linear", &[("out", i(o as i64))], &[v], &[("w", &[o, i_])])
}

fn view(ch: &mut Chain, v: u32, heads: u64) -> u32 {
    ch.op(
        "view",
        &[("heads", i(heads as i64)), ("width", i(D as i64))],
        &[v],
        &[],
    )
}

fn rope(ch: &mut Chain, v: u32) -> u32 {
    let at = [
        ("kind", w("neox")),
        ("n_rot", i(D as i64)),
        ("theta", f(1e4)),
    ];
    ch.op("rope", &at, &[v], &[])
}

fn ngpt_kv(t: usize) -> Case {
    let mut ch = Chain::new(1);
    let k = lin(&mut ch, 1, HK * D, E);
    let v = lin(&mut ch, 1, HK * D, E);
    let k3 = view(&mut ch, k, HK);
    let v3 = view(&mut ch, v, HK);
    let kr = rope(&mut ch, k3);
    let kn = l2(&mut ch, kr, None);
    ch.op("kv_append", &[], &[kn, v3], &[]);
    ch.case(vec![x(t, E, 1)], Some((HK, D)))
}

/// The q side over the cache filled from inputs 2, 3.
fn ngpt_attn(t: usize, window: Option<i64>) -> Case {
    let mut ch = Chain::new(3);
    ch.op("kv_append", &[], &[2, 3], &[]);
    let q = lin(&mut ch, 1, H * D, E);
    let g = lin(&mut ch, 1, H * D, E);
    let q3 = view(&mut ch, q, H);
    let qr = rope(&mut ch, q3);
    let qn = l2(&mut ch, qr, None);
    let at = [
        ("over", i((H * D) as i64)),
        ("mul", f((D as f64).sqrt())),
        ("fn", w("sq")),
    ];
    let qs = ch.op("scale", &at, &[qn], &[("s", &[H * D])]);
    let mut at = vec![("mask", w("causal"))];
    if let Some(wn) = window {
        at.push(("window", i(wn)));
    }
    let a = ch.op("attend", &at, &[qs], &[]);
    let at = [("mul", f(1.0)), ("fn", w("sq"))];
    let gs = ch.op("scale", &at, &[g], &[("s", &[H * D])]);
    let g3 = view(&mut ch, gs, H);
    let ag = ch.op("gate", &[("fn", w("sigmoid"))], &[a, g3], &[]);
    let an = l2(&mut ch, ag, Some(H * D));
    lin(&mut ch, an, E, H * D);
    let kv = |s| act(&[t, HK as usize, D as usize], s);
    ch.case(vec![x(t, E, 1), kv(2), kv(3)], Some((HK, D)))
}

fn ngpt_mlp(t: usize) -> Case {
    let mut ch = Chain::new(1);
    let g = lin(&mut ch, 1, F, E);
    let u = lin(&mut ch, 1, F, E);
    let mul = [("mul", f((E as f64).sqrt()))];
    let gs = ch.op("scale", &mul, &[g], &[("s", &[F])]);
    let us = ch.op("scale", &mul, &[u], &[("s", &[F])]);
    let h = ch.op("glu", &[("fn", w("swiglu"))], &[gs, us], &[]);
    let hn = l2(&mut ch, h, None);
    lin(&mut ch, hn, E, F);
    ch.case(vec![x(t, E, 1)], None)
}

/// `l2(lerp(l2(x), l2(f)))`, with `end` one more norm (inputs: `x`, `f`).
fn ngpt_res(t: usize, end: bool) -> Case {
    let mut ch = Chain::new(2);
    let a = l2(&mut ch, 1, None);
    let b = l2(&mut ch, 2, None);
    let at = [("mul", f(0.1)), ("fn", w("abs"))];
    let mut c = ch.op("lerp", &at, &[a, b], &[("s", &[E])]);
    if end {
        c = l2(&mut ch, c, None);
    }
    l2(&mut ch, c, None);
    ch.case(vec![x(t, E, 1), x(t, E, 2)], None)
}

fn ngpt_reinject(t: usize) -> Case {
    let mut ch = Chain::new(2);
    let xr = ch.op("add", &[], &[1, 2], &[]);
    l2(&mut ch, xr, None);
    ch.case(vec![x(t, E, 1), x(t, E, 2)], None)
}

fn ngpt_head(t: usize) -> Case {
    let mut ch = Chain::new(1);
    let z = lin(&mut ch, 1, V, E);
    ch.op("scale", &[("mul", f(1.0))], &[z], &[("s", &[V])]);
    ch.case(vec![x(t, E, 1)], None)
}

/// GgmlCpu's attention is ggml's flash attention (Q, K, V and the V accumulator in F16): the same
/// 2e-3 bound as `f_g4.rs::attn_tol`; F32 keeps 1e-4.
fn check_attn_shapes(mk: impl Fn(usize) -> Case) {
    use konyok_ops::NumericsProfile;
    for p in [NumericsProfile::F32, NumericsProfile::GgmlCpu] {
        for (t, split) in [(1, None), (5, None), (5, Some(3))] {
            let mut c = mk(t);
            c.profile = p;
            if let Some(s) = split {
                c.seqs = vec![
                    SeqRows {
                        rows: 0..s,
                        pos0: 0,
                        slot: 0,
                        shift: 0,
                    },
                    SeqRows {
                        rows: s..t,
                        pos0: 0,
                        slot: 1,
                        shift: 0,
                    },
                ];
            }
            let tol = if p == NumericsProfile::GgmlCpu {
                2e-3
            } else {
                1e-4
            };
            check_lift(&c, "f_ngpt_attn", tol);
        }
    }
}

#[test]
fn ngpt_kv_append() {
    check_lift_shapes(ngpt_kv, "f_ngpt_kv");
}

#[test]
fn ngpt_attn_full() {
    check_attn_shapes(|t| ngpt_attn(t, None));
}

#[test]
fn ngpt_attn_window() {
    check_attn_shapes(|t| ngpt_attn(t, Some(2)));
}

#[test]
fn ngpt_mlp_swiglu() {
    check_lift_shapes(ngpt_mlp, "f_ngpt_mlp");
}

#[test]
fn ngpt_res_layer() {
    check_lift_shapes(|t| ngpt_res(t, false), "f_ngpt_res");
}

#[test]
fn ngpt_res_loop_end() {
    check_lift_shapes(|t| ngpt_res(t, true), "f_ngpt_res_end");
}

#[test]
fn ngpt_glue_reinject() {
    check_lift_shapes(ngpt_reinject, "f_ngpt_reinject");
}

#[test]
fn ngpt_glue_head() {
    check_lift_shapes(ngpt_head, "f_ngpt_head");
}
