// SPDX-License-Identifier: Apache-2.0

//! konyok-m2b GX ×5 (seam 1): each M2a lift's `guard` holds on the node its moved code assumes
//! and is false when an attr differs: `glu.fn != swiglu` (`f_ffn`), `attend` with `scale` or
//! `window` or `mask != causal` (`f_attn`), `route.fn != softmax` (`f_moe`), a weightless
//! `rms_norm` (`f_norm_lead`, `f_head`). Filter by lift file: `-- <stem>`.

use crate::common;
use common::lift::*;
use common::*;
use konyok_mdf::resolved::AttrVal;

const E: u64 = 32;
const D: u64 = 16;

fn guard(c: Case, kernel: &str) -> bool {
    matched(&c, kernel).3
}

fn lin(ch: &mut Chain, v: u32, o: u64, i_: u64) -> u32 {
    ch.op("linear", &[("out", i(o as i64))], &[v], &[("w", &[o, i_])])
}

fn ffn(fun: &str) -> Case {
    let mut ch = Chain::new(1);
    let g = lin(&mut ch, 1, 64, E);
    let u = lin(&mut ch, 1, 64, E);
    let a = ch.op("glu", &[("fn", w(fun))], &[g, u], &[]);
    lin(&mut ch, a, E, 64);
    ch.case(vec![act(&[3, E as usize], 1)], None)
}

fn attn(attrs: &[(&str, AttrVal)]) -> Case {
    let mut ch = Chain::new(3);
    ch.op("kv_append", &[], &[2, 3], &[]);
    let q = lin(&mut ch, 1, 2 * D, E);
    let at = [("heads", i(2)), ("width", i(D as i64))];
    let q3 = ch.op("view", &at, &[q], &[]);
    let qn = ch.op("rms_norm", &[("eps", f(1e-6))], &[q3], &[("g", &[D])]);
    let at = [
        ("kind", w("neox")),
        ("n_rot", i(D as i64)),
        ("theta", f(1e4)),
    ];
    let qr = ch.op("rope", &at, &[qn], &[]);
    let a = ch.op("attend", attrs, &[qr], &[]);
    lin(&mut ch, a, E, 2 * D);
    let kv = |s| act(&[3, 1, D as usize], s);
    ch.case(vec![act(&[3, E as usize], 1), kv(2), kv(3)], Some((1, D)))
}

fn gated_attn(gate: &str) -> Case {
    let mut ch = Chain::new(3);
    ch.op("kv_append", &[], &[2, 3], &[]);
    let wide = lin(&mut ch, 1, 4 * D, E);
    let half = |off: i64| {
        [
            ("heads", i(2)),
            ("stride", i(2 * D as i64)),
            ("off", i(off)),
            ("width", i(D as i64)),
        ]
    };
    let query = ch.op("view", &half(0), &[wide], &[]);
    let g = ch.op("view", &half(D as i64), &[wide], &[]);
    let normed = ch.op("rms_norm", &[("eps", f(1e-6))], &[query], &[("g", &[D])]);
    let at = [
        ("kind", w("neox")),
        ("n_rot", i(D as i64)),
        ("theta", f(1e4)),
    ];
    let turned = ch.op("rope", &at, &[normed], &[]);
    let a = ch.op("attend", &[("mask", w("causal"))], &[turned], &[]);
    let ag = ch.op("gate", &[("fn", w(gate))], &[a, g], &[]);
    lin(&mut ch, ag, E, 2 * D);
    let kv = |s| act(&[3, 1, D as usize], s);
    ch.case(vec![act(&[3, E as usize], 1), kv(2), kv(3)], Some((1, D)))
}

fn moe(fun: &str) -> Case {
    let mut ch = Chain::new(1);
    let rl = lin(&mut ch, 1, 4, E);
    let at = [("k", i(2)), ("fn", w(fun)), ("renorm", b(true))];
    let sel = ch.op("route", &at, &[rl], &[]);
    let ex = |o: u64| [("experts", i(4)), ("out", i(o as i64))];
    let ge = ch.op("linear_id", &ex(16), &[1, sel], &[("bank", &[4, 16, E])]);
    let ue = ch.op("linear_id", &ex(16), &[1, sel], &[("bank", &[4, 16, E])]);
    let g = ch.op("glu", &[("fn", w("swiglu"))], &[ge, ue], &[]);
    let de = ch.op("linear_id", &ex(E), &[g, sel], &[("bank", &[4, E, 16])]);
    let m = ch.op("combine", &[("experts", i(4))], &[de, sel], &[]);
    ch.op("id", &[], &[m], &[]);
    ch.case(vec![act(&[3, E as usize], 1)], None)
}

fn norm_lead(weighted: bool) -> Case {
    let mut ch = Chain::new(2);
    let s = ch.op("add", &[], &[1, 2], &[]);
    let g: &[(&'static str, &[u64])] = if weighted { &[("g", &[E])] } else { &[] };
    ch.op("rms_norm", &[("eps", f(1e-6))], &[s], g);
    let x = |s| act(&[3, E as usize], s);
    ch.case(vec![x(1), x(2)], None)
}

fn head(weighted: bool) -> Case {
    let mut ch = Chain::new(1);
    let xs = ch.op("select_rows", &[], &[1], &[]);
    let g: &[(&'static str, &[u64])] = if weighted { &[("g", &[E])] } else { &[] };
    let xn = ch.op("rms_norm", &[("eps", f(1e-6))], &[xs], g);
    lin(&mut ch, xn, 48, E);
    ch.case(vec![act(&[3, E as usize], 1)], None)
}

fn gdn(conv: &str, gate: &str) -> Case {
    let mut ch = Chain::new(1);
    let c = lin(&mut ch, 1, 3 * D, E);
    let at = [("taps", i(4)), ("act", w(conv))];
    let cc = ch.op("short_conv", &at, &[c], &[("k", &[3 * D, 4])]);
    let al = lin(&mut ch, 1, 1, E);
    let be = lin(&mut ch, 1, 1, E);
    let at = [
        ("k_heads", i(1)),
        ("v_heads", i(1)),
        ("d", i(D as i64)),
        ("eps", f(1e-6)),
    ];
    let o = ch.op("gdn", &at, &[cc, al, be], &[("dt", &[1]), ("a", &[1])]);
    let on = ch.op("rms_norm", &[("eps", f(1e-6))], &[o], &[("g", &[D])]);
    let z = lin(&mut ch, 1, D, E);
    let og = ch.op("gate", &[("fn", w(gate))], &[on, z], &[]);
    lin(&mut ch, og, E, D);
    ch.case(vec![act(&[3, E as usize], 1)], None)
}

#[test]
fn ffn_swiglu_only() {
    assert!(guard(ffn("swiglu"), "f_ffn"));
    for fun in ["geglu", "geglu_tanh"] {
        assert!(!guard(ffn(fun), "f_ffn"), "{fun}");
    }
}

#[test]
fn attn_causal_unscaled_only() {
    assert!(guard(attn(&[("mask", w("causal"))]), "f_attn"));
    for bad in [
        vec![("mask", w("causal")), ("scale", f(1.0))],
        vec![("mask", w("causal")), ("window", i(2))],
        vec![("mask", w("window:2"))],
        vec![("mask", w("none"))],
    ] {
        assert!(!guard(attn(&bad), "f_attn"), "{bad:?}");
    }
}

#[test]
fn attn_sigmoid_gate_only() {
    assert!(guard(gated_attn("sigmoid"), "f_attn_gated"));
    for fun in ["id", "silu"] {
        assert!(!guard(gated_attn(fun), "f_attn_gated"), "{fun}");
    }
}

#[test]
fn moe_softmax_only() {
    assert!(guard(moe("softmax"), "f_moe"));
    assert!(!guard(moe("sigmoid"), "f_moe"));
}

#[test]
fn norm_lead_weighted_only() {
    assert!(guard(norm_lead(true), "f_norm_lead"));
    assert!(!guard(norm_lead(false), "f_norm_lead"));
}

#[test]
fn head_weighted_only() {
    assert!(guard(head(true), "f_head"));
    assert!(!guard(head(false), "f_head"));
}

#[test]
fn gdn_silu_only() {
    assert!(guard(gdn("silu", "silu"), "f_gdn"));
    assert!(!guard(gdn("silu", "sigmoid"), "f_gdn"), "output gate");
    assert!(!guard(gdn("none", "silu"), "f_gdn"), "convolution");
}
