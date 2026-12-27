// SPDX-License-Identifier: Apache-2.0

//! B06 `layer_norm`: reference `konyok_ops::reference::layer_norm` over groups of `over` values.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn layer_norm_infer_accepts() {
    ok("layer_norm", "eps=1e-6 | a T,8 | a T,8 | g? 8; b? 8");
    ok("layer_norm", " | a T,4,16 | a T,4,16 | g? 16; b? 16");
    ok(
        "layer_norm",
        "eps=1e-5 over=4 | a T,16 | a T,16 | g? 4; b? 4",
    );
}

#[test]
fn layer_norm_infer_rejects() {
    for (a, i) in [
        ("eps=0", "a T,8"),
        ("eps=2", "a T,8"),
        ("over=3", "a T,8"),
        ("over=0", "a T,8"),
        ("eps=1e-6 bias=true", "a T,8"),
        ("", "ids T"),
        ("", "a T,8; a T,8"),
    ] {
        no("layer_norm", a, i);
    }
}

#[test]
fn layer_norm_eval_matches_reference() {
    let x = rnd(3 * 16, 19);
    let g = Wt::f32(&[16], &rnd(16, 20));
    let b = Wt::f32(&[16], &rnd(16, 21));
    for (a, eps, g, b) in [
        ("eps=1e-5", 1e-5, Some(&g), Some(&b)),
        ("", 1e-6, None, None),
        ("", 1e-6, Some(&g), None),
    ] {
        let gv = g.map_or(vec![1.0; 16], Wt::vals);
        let bv = b.map(Wt::vals);
        let mut want = vec![0.0; x.len()];
        konyok_ops::reference::layer_norm(&x, &gv, bv.as_deref(), eps, &mut want).unwrap();
        let out = run("layer_norm", a, &[fv(&[3, 16], x.clone())], &[g, b]);
        assert_eq!(out, vec![fv(&[3, 16], want)], "{a}");
    }
    let mut want = vec![0.0; x.len()];
    konyok_ops::reference::layer_norm(&x, &[1.0; 4], None, 1e-6, &mut want).unwrap();
    let out = run(
        "layer_norm",
        "over=4",
        &[fv(&[3, 2, 8], x.clone())],
        &[None, None],
    );
    assert_eq!(out, vec![fv(&[3, 2, 8], want)]);
}
