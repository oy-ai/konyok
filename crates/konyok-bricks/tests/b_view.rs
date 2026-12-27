// SPDX-License-Identifier: Apache-2.0

//! B09 `view`: head `h` of row `t` = `x[t, h·stride + off ..][..width]` (konyok-attn
//! `rope.rs::HeadLayout`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn view_infer_accepts() {
    ok("view", "heads=4 | a T,32 | a T,4,8 | ");
    ok(
        "view",
        "heads=4 stride=8 off=4 width=4 | a T,32 | a T,4,4 | ",
    );
    ok("view", "heads=2 off=3 | a T,8 | a T,2,1 | ");
    ok(
        "view",
        "heads=1 stride=5 off=0 width=5 | a T,5 | a T,1,5 | ",
    );
    ok(
        "view",
        "heads=4 stride=10 off=0 width=8 flat=true | a T,4,10 | a T,4,8 | ",
    );
    ok("view", "heads=2 flat=true | a T,8 | a T,2,4 | ");
    ok("view", "heads=6 flat=true | a T,2,3,4 | a T,6,4 | ");
}

#[test]
fn view_infer_rejects() {
    for (a, i) in [
        ("", "a T,32"),
        ("heads=0", "a T,32"),
        ("heads=3", "a T,32"),
        ("heads=4 stride=6", "a T,32"),
        ("heads=4 off=8", "a T,32"),
        ("heads=4 off=4 width=5", "a T,32"),
        ("heads=4 width=0", "a T,32"),
        ("heads=4 dim=8", "a T,32"),
        ("heads=4", "a T,4,8"),
        ("heads=4", "ids T"),
        ("heads=4", "a T,32; a T,32"),
        ("heads=4 flat=false", "a T,4,8"),
        ("heads=4 flat=1", "a T,32"),
        ("heads=3 flat=true", "a T,4,8"),
        ("heads=4 stride=10 off=4 width=8 flat=true", "a T,4,10"),
        ("heads=4 flat=true", "a 4,8"),
    ] {
        no("view", a, i);
    }
}

#[test]
fn view_eval_matches_reference() {
    let x = rnd(3 * 32, 38);
    for (a, h, st, off, w) in [
        ("heads=4", 4, 8, 0, 8),
        ("heads=4 stride=8 off=4 width=4", 4, 8, 4, 4),
        ("heads=2 off=3", 2, 16, 3, 13),
    ] {
        let out = run("view", a, &[fv(&[3, 32], x.clone())], &[]);
        let want: Vec<f32> = (0..3 * h)
            .flat_map(|r| x[(r / h) * 32 + (r % h) * st + off..][..w].to_vec())
            .collect();
        assert_eq!(out, vec![fv(&[3, h, w], want)], "{a}");
    }
}

#[test]
fn view_flat_equals_the_2d_view() {
    let x = rnd(3 * 40, 39);
    for a in [
        "heads=4 stride=10 off=0 width=8",
        "heads=4 off=8",
        "heads=2",
    ] {
        let flat = run(
            "view",
            &format!("{a} flat=true"),
            &[fv(&[3, 4, 10], x.clone())],
            &[],
        );
        assert_eq!(flat, run("view", a, &[fv(&[3, 40], x.clone())], &[]), "{a}");
    }
    assert!(fails("view", "heads=4", &[fv(&[3, 4, 10], x)], &[]));
}
