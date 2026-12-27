// SPDX-License-Identifier: Apache-2.0

//! `concat` (opset-1 amendment): activations joined along the last axis; the oracle is the
//! per-row concatenation (hy:model.rs:268–300 at 4c1df10: key rows and absorbed queries
//! `[latent | rope]`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn concat_infer_accepts() {
    ok("concat", " | a T,1,512; a T,1,64 | a T,1,576 | ");
    ok("concat", " | a T,8,512; a T,8,64 | a T,8,576 | ");
    ok("concat", " | a T,3; a T,5; a T,1 | a T,9 | ");
    ok("concat", " | a T,2,3,4; a T,2,3,1 | a T,2,3,5 | ");
}

#[test]
fn concat_infer_rejects() {
    for (a, i) in [
        ("", "a T,8"),
        ("", ""),
        ("axis=1", "a T,8; a T,8"),
        ("", "a T,8; ids T"),
        ("", "a T,8; idx T,8"),
        ("", "a T,4,8; a T,8"),
        ("", "a T,4,8; a T,2,8"),
        ("", "a T,8; a 3,8"),
        ("", "a T,4,8; a T,T,8"),
    ] {
        no("concat", a, i);
    }
}

#[test]
fn concat_eval_matches_reference() {
    let (t, h) = (3, 2);
    let (a, b, c) = (rnd(t * h * 5, 40), rnd(t * h * 2, 41), rnd(t * h, 42));
    let out = run(
        "concat",
        "",
        &[
            fv(&[t, h, 5], a.clone()),
            fv(&[t, h, 2], b.clone()),
            fv(&[t, h, 1], c.clone()),
        ],
        &[],
    );
    let want: Vec<f32> = (0..t * h)
        .flat_map(|r| [&a[r * 5..][..5], &b[r * 2..][..2], &c[r..][..1]].concat())
        .collect();
    assert_eq!(out, vec![fv(&[t, h, 8], want)]);
    assert!(fails(
        "concat",
        "",
        &[fv(&[3, 2, 5], a.clone()), fv(&[2, 3, 2], b.clone())],
        &[]
    ));
    assert!(fails("concat", "", &[fv(&[3, 2, 5], a.clone())], &[]));
    assert!(fails(
        "concat",
        "",
        &[fv(&[3, 2, 5], a), uv(&[3], vec![0; 3])],
        &[]
    ));
}
