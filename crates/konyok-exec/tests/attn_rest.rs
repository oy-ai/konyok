// SPDX-License-Identifier: Apache-2.0

//! 3v `Pat::Rest` on the M2a attention lifts (5c1774ae): `seams::Q_CHAIN` and `seams::P_ATTN_KV`
//! end the args of their `rope` / `attend` with `Pat::Rest`, so `rope(q, pos)` and
//! `attend(q, lim)` match `f_attn`, `f_attn_gated` (q rope, attend) and `f_attn_kv` (k rope).
//! * V12-17: `f_attn` and `f_attn_gated` take `rope(q, pos)` (positions = the rows of `pos`, 4 per
//!   row) and equal the `Brick::eval` chain (M-RoPE positions, `imrope`; decode, prefill, two
//!   sequences; F32 and `GgmlCpu`); a pos rope with attrs the lift does not read (`off`) is
//!   declined (single-brick `k_rope_pos`).
//! * V12-18: `f_attn_kv` takes `rope(k, pos)` the same way; the cache it fills equals the host
//!   `Kv` state (`check_lift`), and a pos rope with `off` is declined.
//! * Silent-wrong → refuse: a rope (no pos input) with an attr the lifts do not implement
//!   (`freqs`, `off`, `inverse`, `yarn`) is declined by all three (single-brick `rope` instead);
//!   neutral values (`off: 0`, `inverse: false`) still lift.
//! * `attend(q, lim)` stays declined (the gemma4 span, `f_qkn_attn`; V14-09).
//!
//! Filter: `-- attn_rest`.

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
const T: usize = 3;

/// The q side's extra input, if any.
#[derive(Clone, Copy, Debug)]
enum Extra {
    None,
    /// `rope(q, pos)` (`imrope`), pos = ids[T, 4]
    Pos,
    /// `rope(q, pos)` with `off`, which the lifts decline
    PosOff,
    /// `attend(q, lim)` with `span: true`, lim = ids[T]
    Lim,
    /// `rope(q)` (neox, no pos) with one more brick attr: `freqs`, `off`, `inverse`, `yarn`, or
    /// the neutral `off0` / `inverse0` (off: 0, inverse: false)
    Attr(&'static str),
}

fn guard(c: &Case, kernel: &str) -> bool {
    matched(c, kernel).3
}

/// The attention's tolerance per profile (the `GgmlCpu` attention is ggml's F16 path; f_g4).
fn attn_tol(p: NumericsProfile) -> f32 {
    match p {
        NumericsProfile::GgmlCpu => 2e-3,
        _ => 1e-4,
    }
}

fn lin(ch: &mut Chain, v: u32, o: u64, i_: u64) -> u32 {
    ch.op("linear", &[("out", i(o as i64))], &[v], &[("w", &[o, i_])])
}

fn view(ch: &mut Chain, v: u32, heads: u64, off: u64) -> u32 {
    let mut at = vec![("heads", i(heads as i64)), ("width", i(D as i64))];
    if off > 0 {
        at.push(("off", i(off as i64)));
    }
    ch.op("view", &at, &[v], &[])
}

fn norm(ch: &mut Chain, v: u32) -> u32 {
    ch.op("rms_norm", &[("eps", f(1e-6))], &[v], &[("g", &[D])])
}

/// `rope(v)` (neox) or, with `pos`, `rope(v, pos)` as qwen35's (`imrope`, sections over the 8
/// pairs); `PosOff` rotates the upper half only (`off`).
fn rope(ch: &mut Chain, v: u32, extra: Extra) -> u32 {
    match extra {
        Extra::Pos | Extra::PosOff => {
            let mut at = vec![
                ("kind", w("imrope")),
                ("n_rot", i(D as i64)),
                ("theta", f(1e4)),
                ("sections", ints(&[3, 3, 2, 0])),
            ];
            if matches!(extra, Extra::PosOff) {
                at = vec![
                    ("kind", w("imrope")),
                    ("n_rot", i(D as i64 / 2)),
                    ("theta", f(1e4)),
                    ("sections", ints(&[2, 1, 1, 0])),
                    ("off", i(D as i64 / 2)),
                ];
            }
            ch.op("rope", &at, &[v, 4], &[])
        }
        Extra::Attr(a) => {
            let mut at = vec![
                ("kind", w("neox")),
                ("n_rot", i(D as i64)),
                ("theta", f(1e4)),
            ];
            let mut wt: Vec<(&'static str, &[u64])> = vec![];
            match a {
                "freqs" => {
                    at.push(("freqs", b(true)));
                    wt.push(("freqs", &[D / 2]));
                }
                "off" => {
                    at[1] = ("n_rot", i(D as i64 / 2));
                    at.push(("off", i(D as i64 / 2)));
                }
                "inverse" => at.push(("inverse", b(true))),
                "yarn" => at.push(("yarn", ints(&[2, 32, 1, 4096]))),
                "off0" => at.push(("off", i(0))),
                "inverse0" => at.push(("inverse", b(false))),
                a => panic!("attr {a}"),
            }
            ch.op("rope", &at, &[v], &wt)
        }
        _ => {
            let at = [
                ("kind", w("neox")),
                ("n_rot", i(D as i64)),
                ("theta", f(1e4)),
            ];
            ch.op("rope", &at, &[v], &[])
        }
    }
}

/// M-RoPE rows (`inject`, Appendix B3): text at 0, then a 2-wide image grid from position 1
/// ((1, 1 + y, 1 + x, 0)), so no stream is the row index.
fn pos_ids(t: usize) -> konyok_ir::ty::HostVal {
    let data = (0..t as u32)
        .flat_map(|j| match j {
            0 => [0, 0, 0, 0],
            j => [1, 1 + (j - 1) / 2, 1 + (j - 1) % 2, 0],
        })
        .collect();
    konyok_ir::ty::HostVal::U32 {
        shape: vec![t, 4],
        data,
    }
}

/// Inputs 1 = x, 2 / 3 = k / v (the cache fill), 4 = the extra input; `t` rows.
fn finish(ch: Chain, extra: Extra, t: usize) -> Case {
    let kv = |s| act(&[t, HK as usize, D as usize], s);
    let mut ins = vec![act(&[t, E as usize], 1), kv(2), kv(3)];
    match extra {
        Extra::None | Extra::Attr(_) => ch.case(ins, Some((HK, D))),
        Extra::Pos | Extra::PosOff => {
            ins.push(pos_ids(t));
            let mut c = ch.case(ins, Some((HK, D)));
            c.tys[3] = Some(konyok_ir::VTy::new(
                konyok_ir::VKind::Ids,
                &[konyok_ir::Dim::T, konyok_ir::Dim::C(4)],
            ));
            c
        }
        Extra::Lim => {
            ins.push(ids(&(1..=t as u32).collect::<Vec<_>>()));
            ch.case(ins, Some((HK, D)))
        }
    }
}

fn n_ins(extra: Extra) -> usize {
    if matches!(extra, Extra::None | Extra::Attr(_)) {
        3
    } else {
        4
    }
}

/// The q chain `attend(rope(rms_norm(view(q))))` over `q`, with `extra`.
fn q_chain(ch: &mut Chain, q3: u32, extra: Extra) -> u32 {
    let qn = norm(ch, q3);
    let qr = rope(ch, qn, extra);
    match extra {
        Extra::Lim => {
            let at = [("mask", w("causal")), ("span", b(true))];
            ch.op("attend", &at, &[qr, 4], &[])
        }
        _ => ch.op("attend", &[("mask", w("causal"))], &[qr], &[]),
    }
}

/// `f_attn`: `linear(attend(rope(rms_norm(view(linear(x))))))`, `t` rows.
fn attn_t(extra: Extra, t: usize) -> Case {
    let mut ch = Chain::new(n_ins(extra));
    ch.op("kv_append", &[], &[2, 3], &[]);
    let q = lin(&mut ch, 1, H * D, E);
    let q3 = view(&mut ch, q, H, 0);
    let a = q_chain(&mut ch, q3, extra);
    lin(&mut ch, a, E, H * D);
    finish(ch, extra, t)
}

fn attn(extra: Extra) -> Case {
    attn_t(extra, T)
}

/// `f_attn_gated`: `linear(gate(attend(..), view(qg)))`, q and gate interleaved per head in one
/// projection (qwen35: stride 2·D, the gate at offset D); `t` rows.
fn attn_gated_t(extra: Extra, t: usize) -> Case {
    let mut ch = Chain::new(n_ins(extra));
    ch.op("kv_append", &[], &[2, 3], &[]);
    let qg = lin(&mut ch, 1, 2 * H * D, E);
    let q3 = view(&mut ch, qg, H, 0);
    let a = q_chain(&mut ch, q3, extra);
    let g3 = view(&mut ch, qg, H, D);
    let ag = ch.op("gate", &[("fn", w("sigmoid"))], &[a, g3], &[]);
    lin(&mut ch, ag, E, H * D);
    finish(ch, extra, t)
}

fn attn_gated(extra: Extra) -> Case {
    attn_gated_t(extra, T)
}

/// `f_attn_kv`: `kv_append(rope(rms_norm(view(linear(x)))), view(linear(x)))`, `extra` on the
/// rope; `t` rows.
fn attn_kv_t(extra: Extra, t: usize) -> Case {
    let mut ch = Chain::new(n_ins(extra));
    let k = lin(&mut ch, 1, HK * D, E);
    let k3 = view(&mut ch, k, HK, 0);
    let kn = norm(&mut ch, k3);
    let kr = rope(&mut ch, kn, extra);
    let v = lin(&mut ch, 1, HK * D, E);
    let v3 = view(&mut ch, v, HK, 0);
    ch.op("kv_append", &[], &[kr, v3], &[]);
    finish(ch, extra, t)
}

fn attn_kv(extra: Extra) -> Case {
    attn_kv_t(extra, T)
}

/// [`check_lift`] of `mk(t)` over F32 and `GgmlCpu`: decode (1 row), prefill (5 rows) and two
/// sequences (3 + 2 rows, two cache slots) — `check_lift_shapes` with the attention tolerance.
fn check_shapes(mk: impl Fn(usize) -> Case, kernel: &str) {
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
            check_lift(&c, kernel, attn_tol(p));
        }
    }
}

#[test]
fn attn_rest_plain_graphs_pass_the_guard() {
    assert!(guard(&attn(Extra::None), "f_attn"));
    assert!(guard(&attn_gated(Extra::None), "f_attn_gated"));
    assert!(guard(&attn_kv(Extra::None), "f_attn_kv"));
}

/// V12-17: `rope(q, pos)` passes the guard of `f_attn` / `f_attn_gated` and the lift equals the
/// `Brick::eval` chain at the rows of `pos`; one with `off` falls back to the single bricks.
#[test]
fn attn_rest_q_rope_pos_matches() {
    assert!(guard(&attn(Extra::Pos), "f_attn"), "f_attn: rope(q, pos)");
    assert!(
        guard(&attn_gated(Extra::Pos), "f_attn_gated"),
        "f_attn_gated: rope(q, pos)"
    );
    check_shapes(|t| attn_t(Extra::Pos, t), "f_attn");
    check_shapes(|t| attn_gated_t(Extra::Pos, t), "f_attn_gated");
    assert!(
        !guard(&attn(Extra::PosOff), "f_attn"),
        "f_attn: rope(q, pos) off"
    );
    assert!(
        !guard(&attn_gated(Extra::PosOff), "f_attn_gated"),
        "f_attn_gated: rope(q, pos) off"
    );
    single("rope", 2);
}

/// V12-18: `rope(k, pos)` passes the guard of `f_attn_kv`, and the cache it fills equals the
/// host `Kv` state (keys rotated at the rows of `pos`); one with `off` falls back.
#[test]
fn attn_rest_kv_rope_pos_matches() {
    assert!(
        guard(&attn_kv(Extra::Pos), "f_attn_kv"),
        "f_attn_kv: rope(k, pos)"
    );
    check_shapes(|t| attn_kv_t(Extra::Pos, t), "f_attn_kv");
    assert!(
        !guard(&attn_kv(Extra::PosOff), "f_attn_kv"),
        "f_attn_kv: rope(k, pos) off"
    );
}

#[test]
fn attn_rest_declines_attend_lim() {
    assert!(
        !guard(&attn(Extra::Lim), "f_attn"),
        "f_attn: attend(q, lim)"
    );
    assert!(
        !guard(&attn_gated(Extra::Lim), "f_attn_gated"),
        "f_attn_gated: attend(q, lim)"
    );
    single("attend", 2);
}

/// Silent-wrong → refuse: the lifts read only kind / n_rot / theta / sections of a rope, so one
/// with `freqs`, `off` (≠ 0), `inverse` (true) or `yarn` is declined by f_attn, f_attn_gated and
/// f_attn_kv (the single-brick `rope` takes it); neutral values still lift.
#[test]
fn attn_rest_decline_unhandled_rope_attrs() {
    for a in ["freqs", "off", "inverse", "yarn"] {
        let x = Extra::Attr(a);
        assert!(!guard(&attn(x), "f_attn"), "f_attn: rope {a}");
        assert!(
            !guard(&attn_gated(x), "f_attn_gated"),
            "f_attn_gated: rope {a}"
        );
        assert!(!guard(&attn_kv(x), "f_attn_kv"), "f_attn_kv: rope {a}");
    }
    single("rope", 1);
    for a in ["off0", "inverse0"] {
        let x = Extra::Attr(a);
        assert!(guard(&attn(x), "f_attn"), "f_attn: rope {a}");
        assert!(
            guard(&attn_gated(x), "f_attn_gated"),
            "f_attn_gated: rope {a}"
        );
        assert!(guard(&attn_kv(x), "f_attn_kv"), "f_attn_kv: rope {a}");
    }
    check_shapes(|t| attn_t(Extra::Attr("off0"), t), "f_attn");
    check_shapes(|t| attn_kv_t(Extra::Attr("inverse0"), t), "f_attn_kv");
}
