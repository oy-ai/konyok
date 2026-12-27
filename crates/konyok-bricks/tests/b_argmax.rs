// SPDX-License-Identifier: Apache-2.0

//! B15 `argmax`: reference `konyok_decode::sampler::argmax` per row (lowest id on ties; an all-NaN
//! row is an error).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_decode::sampler::argmax;

#[test]
fn argmax_infer_accepts() {
    ok("argmax", " | a T,50 | ids T | ");
}

#[test]
fn argmax_infer_rejects() {
    for (a, i) in [
        ("k=1", "a T,50"),
        ("", "a T,2,25"),
        ("", "ids T"),
        ("", "a T,50; a T,50"),
        ("", ""),
    ] {
        no("argmax", a, i);
    }
}

#[test]
fn argmax_eval_matches_reference() {
    let mut x = rnd(4 * 50, 60);
    x[10] = 5.0;
    x[20] = 5.0;
    x[60] = f32::NAN;
    let out = run("argmax", "", &[fv(&[4, 50], x.clone())], &[]);
    let want: Vec<u32> = x.chunks(50).map(|r| argmax(r).unwrap()).collect();
    assert_eq!(want[0], 10);
    assert_eq!(out, vec![uv(&[4], want)]);
    assert!(fails("argmax", "", &[fv(&[1, 2], vec![f32::NAN; 2])], &[]));
}
