// SPDX-License-Identifier: Apache-2.0

//! B08 `softcap`: `cap · tanh(x / cap)` (gemma4 `lib.rs::logits`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn softcap_infer_accepts() {
    ok("softcap", "cap=30 | a T,8 | a T,8 | ");
    ok("softcap", "cap=0.5 | a T,2,4 | a T,2,4 | ");
}

#[test]
fn softcap_infer_rejects() {
    for (a, i) in [
        ("", "a T,8"),
        ("cap=0", "a T,8"),
        ("cap=-1", "a T,8"),
        ("cap=big", "a T,8"),
        ("cap=30 t=1", "a T,8"),
        ("cap=30", "ids T"),
        ("cap=30", "a T,8; a T,8"),
    ] {
        no("softcap", a, i);
    }
}

#[test]
fn softcap_eval_matches_reference() {
    let x: Vec<f32> = rnd(24, 35).iter().map(|v| v * 100.0).collect();
    let out = run("softcap", "cap=30", &[fv(&[3, 8], x.clone())], &[]);
    assert_eq!(
        out,
        vec![fv(
            &[3, 8],
            x.iter().map(|v| 30.0 * (v / 30.0).tanh()).collect()
        )]
    );
}
