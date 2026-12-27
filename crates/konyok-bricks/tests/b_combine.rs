// SPDX-License-Identifier: Apache-2.0

//! B05 `combine`: `y[t] = Σ_k (w[t,k] · scale[id]) · x[t,k]`, summed in pick order in f32 (the
//! meaning of konyok-quant `cube/moe.rs::combine`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn combine_infer_accepts() {
    ok("combine", " | a T,2,6; sel T,2 | a T,6 | ");
    ok("combine", "experts=4 | a T,2,6; sel T,2 | a T,6 | scale? 4");
    ok("combine", " | a T,1,3; sel T,1 | a T,3 | ");
}

#[test]
fn combine_infer_rejects() {
    for (a, i) in [
        ("", "a T,3,6; sel T,2"),
        ("", "a T,6; sel T,2"),
        ("", "sel T,2; a T,2,6"),
        ("", "a T,2,6"),
        ("experts=0", "a T,2,6; sel T,2"),
        ("k=2", "a T,2,6; sel T,2"),
        ("", "a T,2,6; ids T"),
    ] {
        no("combine", a, i);
    }
}

#[test]
fn combine_eval_matches_reference() {
    let (t, k, o) = (3, 2, 6);
    let x = rnd(t * k * o, 13);
    let ids = vec![1u32, 3, 0, 2, 2, 1];
    let w = rnd(t * k, 14);
    let sc = Wt::f32(&[4], &rnd(4, 15));
    for (a, scale) in [("", None), ("experts=4", Some(&sc))] {
        let sel = HostVal::Sel {
            k,
            ids: ids.clone(),
            w: w.clone(),
        };
        let out = run("combine", a, &[fv(&[t, k, o], x.clone()), sel], &[scale]);
        let mut want = vec![0.0f32; t * o];
        for p in 0..t * k {
            let wk = w[p] * scale.map_or(1.0, |s| s.vals()[ids[p] as usize]);
            for c in 0..o {
                want[(p / k) * o + c] += wk * x[p * o + c];
            }
        }
        assert_eq!(out, vec![fv(&[t, o], want)], "{a}");
    }
}
