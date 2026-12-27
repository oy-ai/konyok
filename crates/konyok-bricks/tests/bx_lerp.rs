// SPDX-License-Identifier: Apache-2.0

//! DB2 (BX-lerp): attrs `mul`, `fn` as `scale`: `x + (f − x) · fn(s · mul)` along the last dim;
//! with `mul` or `fn` and no `s`, eval is refused.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn lerp_attrs_infer_accepts() {
    ok("lerp", "mul=0.5 fn=abs | a T,8; a T,8 | a T,8 | s? 8");
    ok("lerp", "fn=sq | a T,2,4; a T,2,4 | a T,2,4 | s? 4");
    ok("lerp", "mul=2 fn=id | a T,8; a T,8 | a T,8 | s? 8");
}

#[test]
fn lerp_attrs_infer_rejects() {
    for a in ["mul=x", "fn=exp", "fn=1"] {
        no("lerp", a, "a T,8; a T,8");
    }
}

#[test]
fn lerp_attrs_eval_matches_reference() {
    let (x, f) = (rnd(24, 91), rnd(24, 92));
    let s = Wt::f32(&[8], &rnd(8, 93));
    let sv = s.vals();
    let ins = [fv(&[3, 8], x.clone()), fv(&[3, 8], f.clone())];
    for (a, mul, fun) in [
        ("mul=0.5 fn=abs", 0.5, "abs"),
        ("fn=sq", 1.0, "sq"),
        ("mul=2 fn=id", 2.0, "id"),
    ] {
        let fold = |v: f32| match fun {
            "sq" => (v * mul) * (v * mul),
            "abs" => (v * mul).abs(),
            _ => v * mul,
        };
        let want: Vec<f32> = (0..24)
            .map(|i| x[i] + (f[i] - x[i]) * fold(sv[i % 8]))
            .collect();
        close(f32_of(&run("lerp", a, &ins, &[Some(&s)])[0]).1, &want, 1e-6);
        assert!(fails("lerp", a, &ins, &[None]), "{a} without s");
    }
}
