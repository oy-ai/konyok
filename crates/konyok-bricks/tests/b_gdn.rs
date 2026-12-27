// SPDX-License-Identifier: Apache-2.0

//! B14 `gdn`: `c` = [q | k | v]; q and k L2-normed per head (`konyok_ops::reference::l2_norm_rows`),
//! then reference `konyok_gdn::reference::step_ggml` with raw gates per sequence over the last
//! `Gv·d·d` values of the `Recurrent` state.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_gdn::reference::{HostGates, HostGdn, step_ggml};

#[test]
fn gdn_infer_accepts() {
    ok(
        "gdn",
        "k_heads=2 v_heads=4 d=4 | a T,32; a T,4; a T,4 | a T,16 | dt 4; a 4 | rec",
    );
    ok(
        "gdn",
        "k_heads=1 v_heads=1 d=8 eps=1e-6 | a T,24; a T,1; a T,1 | a T,8 | dt 1; a 1 | rec",
    );
}

#[test]
fn gdn_infer_rejects() {
    for (a, i) in [
        ("v_heads=4 d=4", "a T,32; a T,4; a T,4"),
        ("k_heads=2 d=4", "a T,32; a T,4; a T,4"),
        ("k_heads=2 v_heads=4", "a T,32; a T,4; a T,4"),
        ("k_heads=3 v_heads=4 d=4", "a T,32; a T,4; a T,4"),
        ("k_heads=2 v_heads=4 d=0", "a T,32; a T,4; a T,4"),
        ("k_heads=2 v_heads=4 d=4 eps=0", "a T,32; a T,4; a T,4"),
        ("k_heads=2 v_heads=4 d=4 chunk=64", "a T,32; a T,4; a T,4"),
        ("k_heads=2 v_heads=4 d=4", "a T,30; a T,4; a T,4"),
        ("k_heads=2 v_heads=4 d=4", "a T,32; a T,2; a T,4"),
        ("k_heads=2 v_heads=4 d=4", "a T,32; a T,4; a T,2"),
        ("k_heads=2 v_heads=4 d=4", "a T,32; a T,4"),
        ("k_heads=2 v_heads=4 d=4", "a T,4,8; a T,4; a T,4"),
    ] {
        no("gdn", a, i);
    }
}

#[test]
fn gdn_eval_matches_reference() {
    let (gk, gv, d) = (2, 4, 4);
    let ch = 2 * gk * d + gv * d;
    let cells = gv * d * d;
    let c = rnd(5 * ch, 52);
    let (al, be) = (rnd(5 * gv, 53), rnd(5 * gv, 54));
    let dt = Wt::f32(&[4], &rnd(gv, 55));
    let a = Wt::f32(&[4], &rnd(gv, 56));
    let (win, s1) = (rnd(6, 57), rnd(cells, 58));
    let mut st = HostState {
        per_seq: vec![
            [win.clone(), vec![0.0; cells]].concat(),
            [win.clone(), s1.clone()].concat(),
        ],
    };
    let s = seqs(&[(3, 0), (2, 3)]);
    let ins = [
        fv(&[5, ch], c.clone()),
        fv(&[5, gv], al.clone()),
        fv(&[5, gv], be.clone()),
    ];
    let out = eval(
        "gdn",
        "k_heads=2 v_heads=4 d=4 eps=1e-6",
        &ins,
        &[Some(&dt), Some(&a)],
        Some(&mut st),
        &s,
    )
    .unwrap();
    let (mut y, mut states) = (vec![], vec![]);
    for (rows, state) in [(0..3, vec![0.0; cells]), (3..5, s1)] {
        let n = rows.len();
        let cs: Vec<&[f32]> = c[rows.start * ch..rows.end * ch].chunks(ch).collect();
        let part = |lo: usize, w: usize| -> Vec<f32> {
            cs.iter().flat_map(|r| r[lo..lo + w].to_vec()).collect()
        };
        let (mut q, mut k, v) = (
            part(0, gk * d),
            part(gk * d, gk * d),
            part(2 * gk * d, gv * d),
        );
        konyok_ops::reference::l2_norm_rows(&mut q, d, 1e-6).unwrap();
        konyok_ops::reference::l2_norm_rows(&mut k, d, 1e-6).unwrap();
        let (dtv, av) = (dt.vals(), a.vals());
        let gates = HostGates::Raw {
            alpha: &al[rows.start * gv..rows.end * gv],
            beta: &be[rows.start * gv..rows.end * gv],
            dt_bias: &dtv,
            a: &av,
        };
        let p = HostGdn {
            batch: 1,
            seq: n,
            n_k_heads: gk,
            n_v_heads: gv,
            d,
            q: &q,
            k: &k,
            v: &v,
            gates,
            state: &state,
        };
        let o = step_ggml(&p).unwrap();
        y.extend(o.out);
        states.push([win.clone(), o.state].concat());
    }
    assert_eq!(out, vec![fv(&[5, gv * d], y)]);
    assert_eq!(st.per_seq, states);
}
