// SPDX-License-Identifier: Apache-2.0

//! 5E02 (konyok-m5m6 D3, brick B21) `adapt`: `pad` (zeros after the row), `slice` (the first
//! `to` values), `lanes` (expand = copy, collapse = the mean `((x0 + x1) + x2 + …) · (1/L)`).
//! Written by 5T1; accept `cargo test -p konyok-bricks --test b_adapt`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn adapt_infer_accepts() {
    for case in [
        "kind=pad to=12 | a T,8 | a T,12 | ",
        "kind=pad to=8 | a T,8 | a T,8 | ",
        "kind=pad to=12 | a T,4,8 | a T,4,12 | ",
        "kind=slice to=8 | a T,12 | a T,8 | ",
        "kind=slice to=1 | a T,12 | a T,1 | ",
        "kind=slice to=12 | a T,12 | a T,12 | ",
        "kind=slice to=6 | a T,2,12 | a T,2,6 | ",
        "kind=lanes to=4 | a T,8 | a T,4,8 | ",
        "kind=lanes to=2 | a T,8 | a T,2,8 | ",
        "kind=lanes to=16 | a T,8 | a T,16,8 | ",
        "kind=lanes to=1 | a T,4,8 | a T,8 | ",
        "kind=lanes to=1 | a T,3,5 | a T,5 | ",
    ] {
        ok("adapt", case);
    }
}

#[test]
fn adapt_infer_rejects() {
    for (a, i) in [
        ("kind=pad to=4", "a T,8"),
        ("kind=slice to=12", "a T,8"),
        ("kind=slice to=0", "a T,8"),
        ("kind=pad to=0", "a T,8"),
        ("kind=pad to=-1", "a T,8"),
        ("kind=pad to=1048577", "a T,8"),
        ("kind=lanes to=4", "a T,2,8"),
        ("kind=lanes to=1", "a T,8"),
        ("kind=lanes to=17", "a T,8"),
        ("kind=lanes to=0", "a T,4,8"),
        ("kind=lanes to=0", "a T,8"),
        ("kind=mean to=4", "a T,8"),
        ("kind=vocab to=4", "a T,8"),
        ("to=12", "a T,8"),
        ("kind=pad", "a T,8"),
        ("kind=pad to=12 x=1", "a T,8"),
        ("kind=pad to=1.5", "a T,8"),
        ("kind=4 to=12", "a T,8"),
        ("kind=pad to=12", "a T,8; a T,8"),
        ("kind=pad to=12", ""),
        ("kind=pad to=12", "ids T"),
        ("kind=pad to=12", "sel T,2"),
        ("kind=pad to=12", "a T"),
    ] {
        no("adapt", a, i);
    }
}

#[test]
fn adapt_pad_appends_zeros() {
    let x = rnd(24, 101);
    let out = run("adapt", "kind=pad to=12", &[fv(&[3, 8], x.clone())], &[]);
    let mut want = Vec::new();
    for r in x.chunks(8) {
        want.extend_from_slice(r);
        want.extend_from_slice(&[0.0; 4]);
    }
    assert_eq!(out, vec![fv(&[3, 12], want)]);
}

#[test]
fn adapt_pad_and_slice_act_on_each_lane() {
    let x = rnd(2 * 3 * 8, 102);
    let out = run("adapt", "kind=pad to=10", &[fv(&[2, 3, 8], x.clone())], &[]);
    let mut want = Vec::new();
    for r in x.chunks(8) {
        want.extend_from_slice(r);
        want.extend_from_slice(&[0.0; 2]);
    }
    assert_eq!(out, vec![fv(&[2, 3, 10], want.clone())]);
    let back = run("adapt", "kind=slice to=8", &[fv(&[2, 3, 10], want)], &[]);
    assert_eq!(back, vec![fv(&[2, 3, 8], x)]);
}

#[test]
fn adapt_slice_keeps_the_first_values() {
    let x = rnd(3 * 12, 103);
    let out = run("adapt", "kind=slice to=5", &[fv(&[3, 12], x.clone())], &[]);
    let want: Vec<f32> = x.chunks(12).flat_map(|r| r[..5].to_vec()).collect();
    assert_eq!(out, vec![fv(&[3, 5], want)]);
}

#[test]
fn adapt_lanes_expand_copies_the_row() {
    let x = rnd(3 * 8, 104);
    let out = run("adapt", "kind=lanes to=4", &[fv(&[3, 8], x.clone())], &[]);
    let want: Vec<f32> = x
        .chunks(8)
        .flat_map(|r| std::iter::repeat_n(r, 4).flatten().copied())
        .collect();
    assert_eq!(out, vec![fv(&[3, 4, 8], want)]);
}

/// The mean in lane order, multiplied by `1/L` (bit-exact; with L = 3 a division would differ).
fn lane_mean(x: &[f32], l: usize, w: usize) -> Vec<f32> {
    let inv = 1.0 / l as f32;
    x.chunks(l * w)
        .flat_map(|t| {
            (0..w).map(move |c| {
                let mut s = t[c];
                for k in 1..l {
                    s += t[k * w + c];
                }
                s * inv
            })
        })
        .collect()
}

#[test]
fn adapt_lanes_collapse_is_the_ordered_mean() {
    for (l, seed) in [(3usize, 105u64), (4, 106), (7, 107)] {
        let x: Vec<f32> = rnd(5 * l * 16, seed).iter().map(|v| v * 1e3).collect();
        let out = run(
            "adapt",
            "kind=lanes to=1",
            &[fv(&[5, l, 16], x.clone())],
            &[],
        );
        let want = lane_mean(&x, l, 16);
        let (shape, got) = f32_of(&out[0]);
        assert_eq!(shape, [5, 16], "L={l}");
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "L={l}: bit-exact lane mean"
        );
    }
}

#[test]
fn adapt_lanes_expand_then_collapse_is_the_identity_up_to_rounding() {
    let x = rnd(2 * 8, 108);
    let e = run("adapt", "kind=lanes to=4", &[fv(&[2, 8], x.clone())], &[]);
    let back = run("adapt", "kind=lanes to=1", &e, &[]);
    let (shape, got) = f32_of(&back[0]);
    assert_eq!(shape, [2, 8]);
    close(got, &x, 1e-6);
}

#[test]
fn adapt_eval_refuses_what_infer_refuses() {
    let x = fv(&[3, 8], rnd(24, 109));
    assert!(fails(
        "adapt",
        "kind=pad to=4",
        std::slice::from_ref(&x),
        &[]
    ));
    assert!(fails(
        "adapt",
        "kind=slice to=9",
        std::slice::from_ref(&x),
        &[]
    ));
    assert!(fails(
        "adapt",
        "kind=lanes to=1",
        std::slice::from_ref(&x),
        &[]
    ));
    assert!(fails(
        "adapt",
        "kind=nope to=8",
        std::slice::from_ref(&x),
        &[]
    ));
    assert!(fails("adapt", "kind=pad to=12", &[x.clone(), x], &[]));
    assert!(fails(
        "adapt",
        "kind=pad to=12",
        &[uv(&[3], vec![1, 2, 3])],
        &[]
    ));
}
