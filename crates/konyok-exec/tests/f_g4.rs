// SPDX-License-Identifier: Apache-2.0

//! konyok-m2b GM3–GM9: each gemma4 lift alone against the `Brick::eval` chain of its pattern
//! (`common::lift::check_lift`, tolerance 1e-4), on the node chains of `models/gemma4.mdf.yaml`
//! (§4): F32 and `GgmlCpu`, decode, prefill and two sequences. Filter by lift file:
//! `cargo test -p konyok-exec --test f_g4 -- <stem>`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::lift::*;
use common::*;
use konyok_ir::ty::SeqRows;
use konyok_ops::NumericsProfile;

const E: u64 = 32;
const H: u64 = 2;
const HK: u64 = 1;
const D: u64 = 16;
const F: u64 = 64;
const X: u64 = 4;
const FX: u64 = 16;
const V: u64 = 48;

fn x(t: usize, d: u64, seed: u64) -> konyok_ir::ty::HostVal {
    act(&[t, d as usize], seed)
}

fn norm(ch: &mut Chain, v: u32, width: Option<u64>) -> u32 {
    match width {
        Some(g) => ch.op("rms_norm", &[("eps", f(1e-6))], &[v], &[("g", &[g])]),
        None => ch.op("rms_norm", &[("eps", f(1e-6))], &[v], &[]),
    }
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

fn rope(ch: &mut Chain, v: u32, freqs: bool) -> u32 {
    let mut at = vec![
        ("kind", w("neox")),
        ("n_rot", i(D as i64)),
        ("theta", f(1e4)),
    ];
    if freqs {
        at.push(("freqs", b(true)));
        ch.op("rope", &at, &[v], &[("freqs", &[D / 2])])
    } else {
        ch.op("rope", &at, &[v], &[])
    }
}

/// k/v side of `attn_swa` / `attn_full` (`tied`: no `attn_v`, V = `rms_norm(k3)`).
fn qkn_kv(t: usize, tied: bool, freqs: bool) -> Case {
    let mut ch = Chain::new(1);
    let h = norm(&mut ch, 1, Some(E));
    let k = lin(&mut ch, h, HK * D, E);
    let v = (!tied).then(|| lin(&mut ch, h, HK * D, E));
    let k3 = view(&mut ch, k, HK);
    let v3 = v.map(|v| view(&mut ch, v, HK));
    let kn = norm(&mut ch, k3, Some(D));
    let vn = norm(&mut ch, v3.unwrap_or(k3), None);
    let kr = rope(&mut ch, kn, freqs);
    ch.op("kv_append", &[], &[kr, vn], &[]);
    ch.case(vec![x(t, E, 1)], Some((HK, D)))
}

/// q side: `wo(attend(rope(q_norm(view(wq(h))))))` over the cache filled from inputs 2, 3.
fn qkn_attn(t: usize, window: Option<i64>) -> Case {
    let mut ch = Chain::new(3);
    ch.op("kv_append", &[], &[2, 3], &[]);
    let q = lin(&mut ch, 1, H * D, E);
    let q3 = view(&mut ch, q, H);
    let qn = norm(&mut ch, q3, Some(D));
    let qr = rope(&mut ch, qn, false);
    let mut at = vec![("mask", w("causal")), ("scale", f(1.0))];
    if let Some(wn) = window {
        at.push(("window", i(wn)));
    }
    let a = ch.op("attend", &at, &[qr], &[]);
    lin(&mut ch, a, E, H * D);
    let kv = |s| act(&[t, HK as usize, D as usize], s);
    ch.case(vec![x(t, E, 1), kv(2), kv(3)], Some((HK, D)))
}

/// GgmlCpu's attention is ggml's one_chunk flash attention (konyok-attn `ggml_cpu.rs`: Q, K, V and
/// the V accumulator in F16), so the lift differs from the f32 brick chain by F16 rounding through
/// `wo`: a sweep over the shapes below fails at 5e-4 and passes at 1e-3 (F16 epsilon 2^-10 ≈ 9.8e-4;
/// the same 2e-3 bound as k_attend `ggml_profile_pads_the_view`). F32 keeps the 1e-4 of
/// `check_lift`.
fn attn_tol(p: NumericsProfile) -> f32 {
    match p {
        NumericsProfile::GgmlCpu => 2e-3,
        _ => 1e-4,
    }
}

/// `check_lift_shapes` with [`attn_tol`] per profile (f_qkn_attn).
fn check_attn_shapes(mk: impl Fn(usize) -> Case) {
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
            check_lift(&c, "f_qkn_attn", attn_tol(p));
        }
    }
}

fn postnorm(t: usize, out_scale: bool) -> Case {
    let mut ch = Chain::new(2);
    let on = norm(&mut ch, 2, Some(E));
    let s = ch.op("add", &[], &[1, on], &[]);
    if out_scale {
        ch.op("scale", &[("over", i(1))], &[s], &[("s", &[1])]);
    }
    ch.case(vec![x(t, E, 1), x(t, E, 2)], None)
}

fn glu_ffn(t: usize, post: bool) -> Case {
    let mut ch = Chain::new(1);
    let n = norm(&mut ch, 1, Some(E));
    let g = lin(&mut ch, n, F, E);
    let u = lin(&mut ch, n, F, E);
    let gu = ch.op("glu", &[("fn", w("geglu_tanh"))], &[g, u], &[]);
    let m = lin(&mut ch, gu, E, F);
    if post {
        norm(&mut ch, m, Some(E));
    }
    ch.case(vec![x(t, E, 1)], None)
}

/// The MoE half and `m1 + e` (inputs: `a`, `m1`).
fn geglu_moe(t: usize, merged: bool) -> Case {
    let mut ch = Chain::new(2);
    let rn = norm(&mut ch, 1, None);
    let mul = f(1.0 / (E as f64).sqrt());
    let rs = ch.op("scale", &[("mul", mul)], &[rn], &[("s", &[E])]);
    let rl = lin(&mut ch, rs, X, E);
    let sel = ch.op(
        "route",
        &[("k", i(2)), ("fn", w("softmax")), ("renorm", b(true))],
        &[rl],
        &[],
    );
    let xin = norm(&mut ch, 1, Some(E));
    let ex = |o: u64| [("experts", i(X as i64)), ("out", i(o as i64))];
    let ea = if merged {
        let gu = ch.op(
            "linear_id",
            &ex(2 * FX),
            &[xin, sel],
            &[("bank", &[X, 2 * FX, E])],
        );
        let at = [("fn", w("geglu_tanh")), ("merged", b(true))];
        ch.op("glu", &at, &[gu], &[])
    } else {
        let ge = ch.op("linear_id", &ex(FX), &[xin, sel], &[("bank", &[X, FX, E])]);
        let ue = ch.op("linear_id", &ex(FX), &[xin, sel], &[("bank", &[X, FX, E])]);
        ch.op("glu", &[("fn", w("geglu_tanh"))], &[ge, ue], &[])
    };
    let de = ch.op("linear_id", &ex(E), &[ea, sel], &[("bank", &[X, E, FX])]);
    let at = [("experts", i(X as i64))];
    let mo = ch.op("combine", &at, &[de, sel], &[("scale", &[X])]);
    let e = norm(&mut ch, mo, Some(E));
    ch.op("add", &[], &[2, e], &[]);
    ch.case(vec![x(t, E, 1), x(t, E, 2)], None)
}

fn capped_head(t: usize) -> Case {
    let mut ch = Chain::new(1);
    let xn = norm(&mut ch, 1, Some(E));
    let z = lin(&mut ch, xn, V, E);
    ch.op("softcap", &[("cap", f(30.0))], &[z], &[]);
    ch.case(vec![x(t, E, 1)], None)
}

#[test]
fn qkn_kv_swa() {
    check_lift_shapes(|t| qkn_kv(t, false, false), "f_qkn_kv");
}

#[test]
fn qkn_kv_full_freqs() {
    check_lift_shapes(|t| qkn_kv(t, false, true), "f_qkn_kv");
}

#[test]
fn qkn_kv_tied() {
    check_lift_shapes(|t| qkn_kv(t, true, true), "f_qkn_kv_tied");
}

#[test]
fn qkn_attn_full() {
    check_attn_shapes(|t| qkn_attn(t, None));
}

#[test]
fn qkn_attn_window() {
    check_attn_shapes(|t| qkn_attn(t, Some(2)));
}

#[test]
fn postnorm_add() {
    check_lift_shapes(|t| postnorm(t, false), "f_postnorm_add");
}

#[test]
fn postnorm_out() {
    check_lift_shapes(|t| postnorm(t, true), "f_postnorm_out");
}

#[test]
fn glu_ffn_dense() {
    check_lift_shapes(|t| glu_ffn(t, false), "f_glu_ffn");
}

#[test]
fn glu_ffn_post() {
    check_lift_shapes(|t| glu_ffn(t, true), "f_glu_ffn_post");
}

#[test]
fn geglu_moe_merged() {
    check_lift_shapes(|t| geglu_moe(t, true), "f_geglu_moe");
}

#[test]
fn geglu_moe_split() {
    check_lift_shapes(|t| geglu_moe(t, false), "f_geglu_moe_split");
}

/// GM8: no device path on a CPU (`dev_moe` answers none), and the lift runs its host experts.
#[test]
fn geglu_moe_dev_on_cpu() {
    let (device, _) = dev();
    let fmt = konyok_quant::QuantRegistry::require("f32").unwrap();
    let m = |rows: usize, cols: usize| {
        let bytes = vec![0u8; 4 * X as usize * rows * cols];
        let shape = [X as usize, rows, cols];
        konyok_exec::f::expert_rows::ExpertMatrix::new(
            "e".into(),
            fmt,
            shape,
            konyok_core::SharedBytes::from_vec(bytes),
        )
        .unwrap()
    };
    let (e, ff) = (E as usize, FX as usize);
    let experts = konyok_exec::f::expert_rows::Experts {
        gate_up: konyok_exec::f::expert_rows::GateUp::Merged(m(2 * ff, e)),
        down: m(e, ff),
        down_scale: vec![1.0; X as usize],
        n_used: 2,
        n_ff: ff,
        n_embd: e,
    };
    let router = vec![0.0; X as usize * e];
    #[allow(
        clippy::let_unit_value,
        reason = "dev_moe returns () in builds without a cube runtime"
    )]
    let d =
        konyok_exec::f::geglu_moe_dev::dev_moe(&router, &vec![1.0; e], &experts, &device).unwrap();
    assert!(matches!(format!("{d:?}").as_str(), "None" | "()"), "{d:?}");
    check_lift_shapes(|t| geglu_moe(t, true), "f_geglu_moe");
}

#[test]
fn capped_head_softcap() {
    check_lift_shapes(capped_head, "f_capped_head");
}

/// 3v V14-09 prep: `attend(q, lim)` with `span: true` (gemma4v's non-causal image span) through
/// f_qkn_attn = the `Brick::eval` chain (lim -> `MaskSpec::until`), with and without a window,
/// one and two sequences, F32 and `GgmlCpu`.
fn qkn_attn_span_case(t: usize, window: Option<i64>, lim: &[u32]) -> Case {
    let mut ch = Chain::new(4);
    ch.op("kv_append", &[], &[2, 3], &[]);
    let q = lin(&mut ch, 1, H * D, E);
    let q3 = view(&mut ch, q, H);
    let qn = norm(&mut ch, q3, Some(D));
    let qr = rope(&mut ch, qn, false);
    let mut at = vec![("mask", w("causal")), ("scale", f(1.0)), ("span", b(true))];
    if let Some(wn) = window {
        at.push(("window", i(wn)));
    }
    let a = ch.op("attend", &at, &[qr, 4], &[]);
    lin(&mut ch, a, E, H * D);
    let kv = |s| act(&[t, HK as usize, D as usize], s);
    ch.case(vec![x(t, E, 1), kv(2), kv(3), ids(lim)], Some((HK, D)))
}

#[test]
fn qkn_attn_span() {
    for p in [NumericsProfile::F32, NumericsProfile::GgmlCpu] {
        for window in [None, Some(2)] {
            let mut c = qkn_attn_span_case(5, window, &[1, 4, 4, 4, 5]);
            c.profile = p;
            check_lift(&c, "f_qkn_attn", attn_tol(p));
            let mut c = qkn_attn_span_case(5, window, &[1, 3, 3, 2, 2]);
            c.profile = p;
            c.seqs = vec![
                SeqRows {
                    rows: 0..3,
                    pos0: 0,
                    slot: 0,
                    shift: 0,
                },
                SeqRows {
                    rows: 3..5,
                    pos0: 0,
                    slot: 1,
                    shift: 0,
                },
            ];
            check_lift(&c, "f_qkn_attn", attn_tol(p));
        }
    }
}

/// The guard declines `rope(q, pos)` and an `attend` with a second input but no `span`.
#[test]
fn qkn_attn_declines_pos_and_bare_extra_inputs() {
    let mut ch = Chain::new(4);
    ch.op("kv_append", &[], &[2, 3], &[]);
    let q = lin(&mut ch, 1, H * D, E);
    let q3 = view(&mut ch, q, H);
    let qn = norm(&mut ch, q3, Some(D));
    let qr = ch.op(
        "rope",
        &[
            ("kind", w("neox")),
            ("n_rot", i(D as i64)),
            ("theta", f(1e4)),
        ],
        &[qn, 4],
        &[],
    );
    let a = ch.op(
        "attend",
        &[("mask", w("causal")), ("scale", f(1.0))],
        &[qr],
        &[],
    );
    lin(&mut ch, a, E, H * D);
    let kv = |s| act(&[3, HK as usize, D as usize], s);
    let pos = konyok_ir::ty::HostVal::U32 {
        shape: vec![3, 4],
        data: vec![0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2],
    };
    let mut c = ch.case(vec![x(3, E, 1), kv(2), kv(3), pos], Some((HK, D)));
    c.tys[3] = Some(konyok_ir::VTy::new(
        konyok_ir::VKind::Ids,
        &[konyok_ir::Dim::T, konyok_ir::Dim::C(4)],
    ));
    let (_, _, _, ok) = matched(&c, "f_qkn_attn");
    assert!(!ok, "rope(q, pos) must be declined");
    let (_, _, _, ok) = matched(&qkn_attn(3, None), "f_qkn_attn");
    assert!(ok);
}
