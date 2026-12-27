// SPDX-License-Identifier: Apache-2.0

//! B06 `rms_norm`: reference `konyok_ops::reference::rms_norm` over groups of `over` values.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn rms_norm_infer_accepts() {
    ok("rms_norm", "eps=1e-6 | a T,8 | a T,8 | g? 8");
    ok("rms_norm", " | a T,4,16 | a T,4,16 | g? 16");
    ok("rms_norm", "eps=1e-5 over=4 | a T,16 | a T,16 | g? 4");
    ok("rms_norm", "over=8 | a T,2,4 | a T,2,4 | g? 8");
}

#[test]
fn rms_norm_infer_rejects() {
    for (a, i) in [
        ("eps=0", "a T,8"),
        ("eps=-1e-6", "a T,8"),
        ("eps=2", "a T,8"),
        ("over=3", "a T,8"),
        ("over=0", "a T,8"),
        ("over=16", "a T,8"),
        ("eps=1e-6 gain=1", "a T,8"),
        ("", "ids T"),
        ("", "a T,8; a T,8"),
        ("", ""),
    ] {
        no("rms_norm", a, i);
    }
}

#[test]
fn rms_norm_eval_matches_reference() {
    let x = rnd(3 * 16, 16);
    for (a, over, eps, g) in [
        ("eps=1e-6", 16, 1e-6, Some(Wt::f32(&[16], &rnd(16, 17)))),
        ("eps=1e-5 over=4", 4, 1e-5, Some(Wt::f16(&[4], &rnd(4, 18)))),
        ("", 16, 1e-6, None),
    ] {
        let gv = g.as_ref().map_or(vec![1.0; over], Wt::vals);
        let mut want = vec![0.0; x.len()];
        konyok_ops::reference::rms_norm(&x, &gv, eps, &mut want).unwrap();
        let out = run("rms_norm", a, &[fv(&[3, 16], x.clone())], &[g.as_ref()]);
        assert_eq!(out, vec![fv(&[3, 16], want)], "{a}");
    }
}
