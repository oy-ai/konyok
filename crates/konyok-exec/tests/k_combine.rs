// SPDX-License-Identifier: Apache-2.0

//! K14: `combine` (weighted sum of the picks) = `Brick::eval`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

fn route(k: i64) -> N {
    n(
        "route",
        a(&[
            ("k", i(k)),
            ("fn", w("softmax")),
            (
                "renorm",
                konyok_mdf::resolved::AttrVal::Val(konyok_mdf::resolved::Val::Bool(true)),
            ),
        ]),
        &[1],
    )
}

/// `route(logits)` → `linear_id(x, sel)` (8 experts, 32 → 16); `x` is input 2.
fn bank(input: u32, sel: u32, i_: usize, o: usize, seed: u64) -> N {
    let mut x = n(
        "linear_id",
        a(&[("experts", i(8)), ("out", i(o as i64))]),
        &[input, sel],
    );
    x.w = vec![(
        "bank",
        vec![8, o as u64, i_ as u64],
        seeded(8 * o * i_, seed, 0.1),
    )];
    x
}

#[test]
fn weighted_sum() {
    check(
        &Case::new(
            vec![act(&[4, 8], 1), act(&[4, 32], 2)],
            vec![
                route(2),
                bank(2, 3, 32, 16, 3),
                n("combine", a(&[]), &[4, 3]),
            ],
        ),
        1e-5,
    );
}
