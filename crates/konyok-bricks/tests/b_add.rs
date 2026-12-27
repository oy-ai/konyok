// SPDX-License-Identifier: Apache-2.0

//! B08 `add`: `x + y`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn add_infer_accepts() {
    ok("add", " | a T,8; a T,8 | a T,8 | ");
    ok("add", " | a T,2,4; a T,2,4 | a T,2,4 | ");
}

#[test]
fn add_infer_rejects() {
    for (a, i) in [
        ("", "a T,8; a T,4"),
        ("", "a T,8"),
        ("", "a T,8; a T,8; a T,8"),
        ("alpha=1", "a T,8; a T,8"),
        ("", "ids T; ids T"),
    ] {
        no("add", a, i);
    }
}

#[test]
fn add_eval_matches_reference() {
    let (x, y) = (rnd(24, 28), rnd(24, 29));
    let out = run(
        "add",
        "",
        &[fv(&[3, 8], x.clone()), fv(&[3, 8], y.clone())],
        &[],
    );
    assert_eq!(
        out,
        vec![fv(&[3, 8], x.iter().zip(&y).map(|(a, b)| a + b).collect())]
    );
}
