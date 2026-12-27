// SPDX-License-Identifier: Apache-2.0

//! DB2 (BX-glu): attr `merged: true` takes one input `a[T,(K,)2W]` → `a[T,(K,)W]`; the first half
//! of each row is the activated one (`GluProj::Fused`, gemma4 `ffn_gate_up_exps`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn glu_merged_infer_accepts() {
    ok("glu", "fn=geglu_tanh merged=true | a T,16 | a T,8 | ");
    ok("glu", "fn=swiglu merged=true | a T,4,16 | a T,4,8 | ");
    ok("glu", "fn=geglu merged=false | a T,8; a T,8 | a T,8 | ");
}

#[test]
fn glu_merged_infer_rejects() {
    for (a, i) in [
        ("merged=true", "a T,16"),
        ("fn=swiglu merged=true", "a T,15"),
        ("fn=swiglu merged=true", "a T,8; a T,8"),
        ("fn=swiglu merged=true", "ids T"),
        ("fn=swiglu merged=1", "a T,16"),
        ("fn=swiglu merged=false", "a T,16"),
    ] {
        no("glu", a, i);
    }
}

#[test]
fn glu_merged_eval_splits_rows() {
    let w = 8;
    let x = rnd(3 * 2 * 2 * w, 71);
    let half = |lo: usize| -> Vec<f32> {
        x.chunks(2 * w)
            .flat_map(|r| r[lo..lo + w].to_vec())
            .collect()
    };
    let (g, u) = (half(0), half(w));
    for f in ["swiglu", "geglu", "geglu_tanh"] {
        let got = run(
            "glu",
            &format!("fn={f} merged=true"),
            &[fv(&[3, 2, 2 * w], x.clone())],
            &[],
        );
        let want = run(
            "glu",
            &format!("fn={f}"),
            &[fv(&[3, 2, w], g.clone()), fv(&[3, 2, w], u.clone())],
            &[],
        );
        assert_eq!(got, want, "{f}");
    }
}
