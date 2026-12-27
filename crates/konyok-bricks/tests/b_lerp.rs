// SPDX-License-Identifier: Apache-2.0

//! B08 `lerp`: `x + (f − x) · α`, α = `s` along the last dim, else the attr `t` (the inner step of
//! konyok-ops `tensor.rs::ngpt_residual`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn lerp_infer_accepts() {
    ok("lerp", " | a T,8; a T,8 | a T,8 | s? 8");
    ok("lerp", "t=0.25 | a T,2,4; a T,2,4 | a T,2,4 | s? 4");
}

#[test]
fn lerp_infer_rejects() {
    for (a, i) in [
        ("t=x", "a T,8; a T,8"),
        ("alpha=1", "a T,8; a T,8"),
        ("", "a T,8; a T,4"),
        ("", "a T,8"),
        ("", "ids T; ids T"),
    ] {
        no("lerp", a, i);
    }
}

#[test]
fn lerp_eval_matches_reference() {
    let (x, f) = (rnd(24, 32), rnd(24, 33));
    let s = Wt::f32(&[8], &rnd(8, 34));
    let sv = s.vals();
    let ins = [fv(&[3, 8], x.clone()), fv(&[3, 8], f.clone())];
    let out = run("lerp", "", &ins, &[Some(&s)]);
    let want: Vec<f32> = (0..24).map(|i| x[i] + (f[i] - x[i]) * sv[i % 8]).collect();
    assert_eq!(out, vec![fv(&[3, 8], want)]);
    let out = run("lerp", "t=0.25", &ins, &[None]);
    let want: Vec<f32> = (0..24).map(|i| x[i] + (f[i] - x[i]) * 0.25).collect();
    assert_eq!(out, vec![fv(&[3, 8], want)]);
    assert!(fails("lerp", "", &ins, &[None]));
}
