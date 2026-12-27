// SPDX-License-Identifier: Apache-2.0

//! B08 `id`: `x`; the optional weight `s` only binds a tensor to a site and is not read.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn id_infer_accepts() {
    ok("id", " | a T,8 | a T,8 | s? 8");
    ok("id", " | a T,2,4 | a T,2,4 | s? 4");
}

#[test]
fn id_infer_rejects() {
    for (a, i) in [
        ("x=1", "a T,8"),
        ("", "a T,8; a T,8"),
        ("", "ids T"),
        ("", ""),
    ] {
        no("id", a, i);
    }
}

#[test]
fn id_eval_matches_reference() {
    let x = rnd(24, 36);
    let s = Wt::f32(&[8], &rnd(8, 37));
    for w in [None, Some(&s)] {
        let out = run("id", "", &[fv(&[3, 8], x.clone())], &[w]);
        assert_eq!(out, vec![fv(&[3, 8], x.clone())]);
    }
}
