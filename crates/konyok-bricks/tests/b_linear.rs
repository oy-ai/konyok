// SPDX-License-Identifier: Apache-2.0

//! B02 `linear`: reference `konyok_ops::host::matmul` (`x · wᵀ`) per group, plus the bias.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn linear_infer_accepts() {
    ok("linear", "out=6 | a T,8 | a T,6 | w 6,8; b? 6");
    ok("linear", "out=6 | a T,2,4 | a T,6 | w 6,8; b? 6");
    ok("linear", "out=6 groups=2 | a T,8 | a T,6 | w 6,4; b? 6");
    ok(
        "linear",
        "out=1 groups=1 | a T,3,2,5 | a T,1 | w 1,30; b? 1",
    );
}

#[test]
fn linear_infer_rejects() {
    for (a, i) in [
        ("", "a T,8"),
        ("out=0", "a T,8"),
        ("out=6 groups=3", "a T,8"),
        ("out=5 groups=2", "a T,8"),
        ("out=6 groups=0", "a T,8"),
        ("out=6 bias=true", "a T,8"),
        ("out=6", "ids T"),
        ("out=6", "a T"),
        ("out=6", "a 4,8"),
        ("out=6", "a T,T"),
        ("out=6", "a T,8; a T,8"),
    ] {
        no("linear", a, i);
    }
}

/// `x [t, i] · w [o, i/g]ᵀ` per group `g`, plus `b`.
fn want(x: &[f32], t: usize, w: &[f32], o: usize, g: usize, b: Option<&[f32]>) -> Vec<f32> {
    let i = x.len() / t;
    let (ig, og) = (i / g, o / g);
    let mut y = vec![0.0; t * o];
    for j in 0..g {
        let xs: Vec<f32> = (0..t)
            .flat_map(|r| x[r * i + j * ig..r * i + (j + 1) * ig].to_vec())
            .collect();
        let wt: Vec<f32> = (0..ig)
            .flat_map(|c| (0..og).map(move |r| w[(j * og + r) * ig + c]))
            .collect();
        let yj = konyok_ops::host::matmul(&xs, t, ig, &wt, og).unwrap();
        for r in 0..t {
            y[r * o + j * og..r * o + (j + 1) * og].copy_from_slice(&yj[r * og..(r + 1) * og]);
        }
    }
    if let Some(b) = b {
        for (k, v) in y.iter_mut().enumerate() {
            *v += b[k % o];
        }
    }
    y
}

#[test]
fn linear_eval_matches_reference() {
    let (t, i, o) = (5, 8, 6);
    let x = rnd(t * i, 2);
    for (g, w) in [
        (1, Wt::f32(&[6, 8], &rnd(48, 3))),
        (1, Wt::f16(&[6, 8], &rnd(48, 4))),
        (2, Wt::f32(&[6, 4], &rnd(24, 5))),
    ] {
        let attrs = format!("out={o} groups={g}");
        let out = run(
            "linear",
            &attrs,
            &[fv(&[t, i], x.clone())],
            &[Some(&w), None],
        );
        let (shape, y) = f32_of(&out[0]);
        assert_eq!(shape, [t, o]);
        close(y, &want(&x, t, &w.vals(), o, g, None), 1e-5);
        let b = Wt::f32(&[6], &rnd(6, 6));
        let out = run(
            "linear",
            &attrs,
            &[fv(&[t, 2, 4], x.clone())],
            &[Some(&w), Some(&b)],
        );
        close(
            f32_of(&out[0]).1,
            &want(&x, t, &w.vals(), o, g, Some(&b.vals())),
            1e-5,
        );
    }
}
