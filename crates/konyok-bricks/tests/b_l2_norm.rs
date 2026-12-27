// SPDX-License-Identifier: Apache-2.0

//! B06 `l2_norm`: reference `konyok_ops::reference::l2_norm_rows` over groups of `over` values.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn l2_norm_infer_accepts() {
    ok("l2_norm", "eps=1e-6 | a T,8 | a T,8 | ");
    ok("l2_norm", " | a T,4,16 | a T,4,16 | ");
    ok("l2_norm", "over=4 | a T,16 | a T,16 | ");
}

#[test]
fn l2_norm_infer_rejects() {
    for (a, i) in [
        ("eps=0", "a T,8"),
        ("eps=2", "a T,8"),
        ("over=3", "a T,8"),
        ("over=0", "a T,8"),
        ("eps=1e-6 p=2", "a T,8"),
        ("", "ids T"),
        ("", "a T,8; a T,8"),
    ] {
        no("l2_norm", a, i);
    }
}

#[test]
fn l2_norm_eval_matches_reference() {
    let x = rnd(3 * 16, 22);
    for (a, over, eps) in [("", 16, 1e-6), ("eps=1e-3 over=4", 4, 1e-3)] {
        let mut want = x.clone();
        konyok_ops::reference::l2_norm_rows(&mut want, over, eps).unwrap();
        let out = run("l2_norm", a, &[fv(&[3, 16], x.clone())], &[]);
        assert_eq!(out, vec![fv(&[3, 16], want)], "{a}");
    }
}
