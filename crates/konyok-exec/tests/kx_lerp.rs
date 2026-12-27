// SPDX-License-Identifier: Apache-2.0

//! DB2 (KX-lerp): `lerp` (weight `s`, attr `t`, attrs `mul` / `fn` with `s`) = `Brick::eval`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

fn lerp(attrs: &[(&str, konyok_mdf::resolved::AttrVal)], s: bool) -> Case {
    let mut x = n("lerp", a(attrs), &[1, 2]);
    if s {
        x.w = vec![("s", vec![16], seeded(16, 4, 1.0))];
    }
    Case::new(vec![act(&[3, 2, 16], 1), act(&[3, 2, 16], 2)], vec![x])
}

#[test]
fn by_weight_or_t() {
    check(&lerp(&[], true), 1e-6);
    check(&lerp(&[("t", f(0.25))], false), 1e-6);
}

#[test]
fn mul_fn() {
    for fun in ["id", "sq", "abs"] {
        check(&lerp(&[("mul", f(0.5)), ("fn", w(fun))], true), 1e-6);
    }
}
