// SPDX-License-Identifier: Apache-2.0

//! K05: `add`, `scale`, `id` = `Brick::eval`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn add_rows() {
    check(
        &Case::new(
            vec![act(&[3, 32], 1), act(&[3, 32], 2)],
            vec![n("add", a(&[]), &[1, 2])],
        ),
        0.0,
    );
}

#[test]
fn id_copies() {
    check(
        &Case::new(vec![act(&[2, 3, 8], 1)], vec![n("id", a(&[]), &[1])]),
        0.0,
    );
}

#[test]
fn scale_by_weight() {
    let mut x = n("scale", a(&[]), &[1]);
    x.w = vec![("s", vec![16], seeded(16, 4, 1.0))];
    check(&Case::new(vec![act(&[3, 16], 3)], vec![x]), 0.0);
}

/// V14-02 (3v NV1): `scale` `y = (x·by − b)·fn(s·mul)`: `by` a number or `sqrt_width` (√ of the last
/// dim), weight `b[W]` (W the last dim), alone and with `s`, `mul`, `fn` (gemma4v's
/// `(h·√E − std_bias)·std_scale`).
#[test]
#[allow(clippy::type_complexity)]
fn scale_by_and_b() {
    let w8 = |slot: &'static str, n: u64, seed: u64| (slot, vec![n], seeded(n as usize, seed, 1.0));
    let cases: Vec<(
        Vec<(String, konyok_mdf::resolved::AttrVal)>,
        Vec<usize>,
        Vec<_>,
    )> = vec![
        (a(&[("by", f(2.5))]), vec![3, 16], vec![]),
        (a(&[("by", w("sqrt_width"))]), vec![3, 16], vec![]),
        (a(&[]), vec![3, 16], vec![w8("b", 16, 5)]),
        (
            a(&[("by", w("sqrt_width"))]),
            vec![3, 16],
            vec![w8("s", 16, 6), w8("b", 16, 7)],
        ),
        (
            a(&[("by", i(3)), ("mul", f(0.5)), ("fn", w("sq"))]),
            vec![2, 16],
            vec![w8("s", 16, 8), w8("b", 16, 9)],
        ),
        (
            a(&[("by", w("sqrt_width"))]),
            vec![2, 4, 8],
            vec![w8("b", 8, 10)],
        ),
    ];
    for (attrs, shape, ws) in cases {
        let mut x = n("scale", attrs, &[1]);
        x.w = ws;
        check(&Case::new(vec![act(&shape, 11)], vec![x]), 1e-6);
    }
}
