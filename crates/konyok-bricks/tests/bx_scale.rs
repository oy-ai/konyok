// SPDX-License-Identifier: Apache-2.0

//! DB2 (BX-scale): attrs `over` (1 or a product of trailing dims; weight `s?[over]`, default the
//! last dim), `mul` (a number, default 1), `fn` `id` | `sq` | `abs` (default `id`). Eval:
//! `x · fn(s · mul)` per element, `s` cycled over `over` values; no `s`: `x · fn(mul)`; the fold
//! `fn(s · mul)` is done in f32.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn scale_attrs_infer_accepts() {
    ok("scale", "over=1 | a T,8 | a T,8 | s? 1; b? 8");
    ok("scale", "over=8 | a T,4,8 | a T,4,8 | s? 8; b? 8");
    ok("scale", "over=32 | a T,4,8 | a T,4,8 | s? 32; b? 8");
    ok("scale", "mul=0.5 fn=sq | a T,8 | a T,8 | s? 8; b? 8");
    ok(
        "scale",
        "over=1 mul=-2 fn=abs | a T,2,4 | a T,2,4 | s? 1; b? 4",
    );
    ok("scale", "fn=id | a T,8 | a T,8 | s? 8; b? 8");
}

#[test]
fn scale_attrs_infer_rejects() {
    for a in [
        "over=0", "over=3", "over=4", "over=16", "over=64", "over=x", "mul=x", "fn=exp", "fn=1",
    ] {
        no("scale", a, "a T,4,8");
    }
}

fn fold(f: &str, v: f32) -> f32 {
    match f {
        "sq" => v * v,
        "abs" => v.abs(),
        _ => v,
    }
}

#[test]
fn scale_attrs_eval_matches_reference() {
    let x = rnd(96, 81);
    let ins = [fv(&[3, 4, 8], x.clone())];
    for (a, over, mul, f) in [
        ("over=32 mul=0.5 fn=sq", 32, 0.5, "sq"),
        ("over=1 mul=-2 fn=abs", 1, -2.0, "abs"),
        ("over=8 fn=sq", 8, 1.0, "sq"),
        ("mul=3", 8, 3.0, "id"),
    ] {
        let s = Wt::f32(&[over as u64], &rnd(over, 82));
        let sv = s.vals();
        let want: Vec<f32> = (0..96)
            .map(|i| x[i] * fold(f, sv[i % over] * mul))
            .collect();
        close(
            f32_of(&run("scale", a, &ins, &[Some(&s)])[0]).1,
            &want,
            1e-6,
        );
        let want: Vec<f32> = x.iter().map(|v| v * fold(f, mul)).collect();
        close(f32_of(&run("scale", a, &ins, &[None])[0]).1, &want, 1e-6);
    }
    let s = Wt::f32(&[8], &rnd(8, 83));
    assert!(fails("scale", "over=32", &ins, &[Some(&s)]));
}
