// SPDX-License-Identifier: Apache-2.0

//! DB2 (KX-ew): `scale` with `over`, `mul`, `fn` (with and without `s`) = `Brick::eval`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

fn scale(attrs: &[(&str, konyok_mdf::resolved::AttrVal)], s: Option<usize>) -> Case {
    let mut x = n("scale", a(attrs), &[1]);
    if let Some(over) = s {
        x.w = vec![("s", vec![over as u64], seeded(over, 4, 1.0))];
    }
    Case::new(vec![act(&[3, 4, 8], 3)], vec![x])
}

#[test]
fn scale_over() {
    check(&scale(&[("over", i(1))], Some(1)), 0.0);
    check(&scale(&[("over", i(32))], Some(32)), 0.0);
}

#[test]
fn scale_mul_fn() {
    for fun in ["id", "sq", "abs"] {
        check(&scale(&[("mul", f(-0.5)), ("fn", w(fun))], Some(8)), 1e-6);
        check(
            &scale(&[("over", i(1)), ("mul", f(3.0)), ("fn", w(fun))], Some(1)),
            1e-6,
        );
        check(&scale(&[("mul", f(3.0)), ("fn", w(fun))], None), 1e-6);
    }
}
