// SPDX-License-Identifier: Apache-2.0

//! B07 `act`: references `konyok_ops::reference::{silu, gelu_erf, gelu_tanh, sigmoid, softplus}_one`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_ops::reference as r;

#[test]
fn act_infer_accepts() {
    ok("act", "fn=silu | a T,8 | a T,8 | ");
    ok("act", "fn=softplus | a T,2,3 | a T,2,3 | ");
}

#[test]
fn act_infer_rejects() {
    for (a, i) in [
        ("", "a T,8"),
        ("fn=tanh", "a T,8"),
        ("fn=1", "a T,8"),
        ("fn=silu clamp=7", "a T,8"),
        ("fn=silu", "ids T"),
        ("fn=silu", "a T,8; a T,8"),
    ] {
        no("act", a, i);
    }
}

#[test]
fn act_eval_matches_reference() {
    let x: Vec<f32> = rnd(24, 23).iter().map(|v| v * 6.0).collect();
    type One = fn(f32) -> f32;
    let fns: [(&str, One); 5] = [
        ("silu", r::silu_one),
        ("gelu", r::gelu_erf_one),
        ("gelu_tanh", r::gelu_tanh_one),
        ("sigmoid", r::sigmoid_one),
        ("softplus", r::softplus_one),
    ];
    for (f, one) in fns {
        let out = run("act", &format!("fn={f}"), &[fv(&[3, 8], x.clone())], &[]);
        assert_eq!(
            out,
            vec![fv(&[3, 8], x.iter().map(|&v| one(v)).collect())],
            "{f}"
        );
    }
}
