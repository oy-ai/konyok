// SPDX-License-Identifier: Apache-2.0

//! B07 `gate`: `x · fn(g)`, references `konyok_ops::reference::{sigmoid, silu}_one` (konyok-ops
//! `tensor.rs::{sigmoid_gate, rms_norm_gated}` without the norm).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_ops::reference as r;

#[test]
fn gate_infer_accepts() {
    ok("gate", "fn=sigmoid | a T,4,8; a T,4,8 | a T,4,8 | ");
    ok("gate", "fn=silu | a T,8; a T,8 | a T,8 | ");
    ok("gate", "fn=sigmoid | a T,2048; a T,1 | a T,2048 | ");
    ok("gate", "fn=silu | a T,4,8; a T,4,1 | a T,4,8 | ");
    ok("gate", "fn=sigmoid | a T,1; a T,1 | a T,1 | ");
}

#[test]
fn gate_infer_rejects() {
    for (a, i) in [
        ("", "a T,8; a T,8"),
        ("fn=gelu", "a T,8; a T,8"),
        ("fn=silu eps=1", "a T,8; a T,8"),
        ("fn=silu", "a T,8; a T,4"),
        ("fn=silu", "a T,8"),
        ("fn=silu", "a T,8; ids T"),
        ("fn=sigmoid", "a T,8; a T,2"),
        ("fn=sigmoid", "a T,4,8; a T,1"),
        ("fn=sigmoid", "a T,4,8; a T,1,8"),
        ("fn=sigmoid", "a T,4,8; a T,1,1"),
        ("fn=sigmoid", "a T,8; a T,8,1"),
        ("fn=sigmoid", "a T,1; a T,8"),
    ] {
        no("gate", a, i);
    }
}

#[test]
fn gate_eval_matches_reference() {
    let (x, g) = (rnd(24, 26), rnd(24, 27));
    type One = fn(f32) -> f32;
    let fns: [(&str, One); 2] = [("sigmoid", r::sigmoid_one), ("silu", r::silu_one)];
    for (f, one) in fns {
        let out = run(
            "gate",
            &format!("fn={f}"),
            &[fv(&[3, 8], x.clone()), fv(&[3, 8], g.clone())],
            &[],
        );
        let want: Vec<f32> = x.iter().zip(&g).map(|(&x, &g)| x * one(g)).collect();
        assert_eq!(out, vec![fv(&[3, 8], want)], "{f}");
    }
}

#[test]
fn gate_row_gate_broadcasts() {
    let (x, g) = (rnd(24, 28), rnd(3, 29));
    type One = fn(f32) -> f32;
    let fns: [(&str, One); 2] = [("sigmoid", r::sigmoid_one), ("silu", r::silu_one)];
    for (f, one) in fns {
        let out = run(
            "gate",
            &format!("fn={f}"),
            &[fv(&[3, 8], x.clone()), fv(&[3, 1], g.clone())],
            &[],
        );
        let want: Vec<f32> = x
            .iter()
            .enumerate()
            .map(|(i, &x)| x * one(g[i / 8]))
            .collect();
        assert_eq!(out, vec![fv(&[3, 8], want)], "{f}");
    }
    assert!(fails(
        "gate",
        "fn=sigmoid",
        &[fv(&[3, 8], x), fv(&[2, 1], vec![0.0; 2])],
        &[]
    ));
}
