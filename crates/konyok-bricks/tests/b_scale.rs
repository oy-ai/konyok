// SPDX-License-Identifier: Apache-2.0

//! B08 `scale`: `x · s` along the last dim (no `s`: `x`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn scale_infer_accepts() {
    ok("scale", " | a T,8 | a T,8 | s? 8; b? 8");
    ok("scale", " | a T,2,4 | a T,2,4 | s? 4; b? 4");
}

#[test]
fn scale_infer_rejects() {
    for (a, i) in [
        ("by=wide", "a T,8"),
        ("bias=2", "a T,8"),
        ("by=true", "a T,8"),
        ("", "a T,8; a T,8"),
        ("", "ids T"),
        ("", ""),
    ] {
        no("scale", a, i);
    }
}

#[test]
fn scale_eval_matches_reference() {
    let x = rnd(24, 30);
    let s = Wt::f32(&[4], &rnd(4, 31));
    let sv = s.vals();
    let out = run("scale", "", &[fv(&[3, 2, 4], x.clone())], &[Some(&s)]);
    let want: Vec<f32> = x.iter().enumerate().map(|(i, v)| v * sv[i % 4]).collect();
    assert_eq!(out, vec![fv(&[3, 2, 4], want)]);
    let out = run("scale", "", &[fv(&[3, 8], x.clone())], &[None]);
    assert_eq!(out, vec![fv(&[3, 8], x)]);
}

/// 3v NV1 / V14-01: `y = (x·by − b)·fn(s·mul)`; `by` a number or `sqrt_width` (√ of the last
/// dim), weight `b?[last dim]` (gemma4v `(h·√E − std_bias)·std_scale`).
#[test]
fn by_and_b() {
    ok("scale", "by=2 | a T,8 | a T,8 | s? 8; b? 8");
    ok(
        "scale",
        "by=sqrt_width over=1 | a T,2,4 | a T,2,4 | s? 1; b? 4",
    );
    no("scale", "by=0", "a T,8");
    no("scale", "by=sqrt", "a T,8");
    let x = rnd(12, 32);
    let (s, b) = (Wt::f32(&[4], &rnd(4, 33)), Wt::f32(&[4], &rnd(4, 34)));
    let (sv, bv) = (s.vals(), b.vals());
    let out = run(
        "scale",
        "by=sqrt_width",
        &[fv(&[3, 4], x.clone())],
        &[Some(&s), Some(&b)],
    );
    let want: Vec<f32> = x
        .iter()
        .enumerate()
        .map(|(i, v)| (v * 2.0 - bv[i % 4]) * sv[i % 4])
        .collect();
    assert_eq!(out, vec![fv(&[3, 4], want)]);
    let out = run("scale", "by=0.5", &[fv(&[3, 4], x.clone())], &[None, None]);
    assert_eq!(out, vec![fv(&[3, 4], x.iter().map(|v| v * 0.5).collect())]);
    let out = run(
        "scale",
        "mul=3 fn=sq",
        &[fv(&[3, 4], x.clone())],
        &[None, Some(&b)],
    );
    let want: Vec<f32> = x
        .iter()
        .enumerate()
        .map(|(i, v)| (v - bv[i % 4]) * 9.0)
        .collect();
    assert_eq!(out, vec![fv(&[3, 4], want)]);
}
