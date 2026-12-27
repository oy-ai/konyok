// SPDX-License-Identifier: Apache-2.0

//! K13: `linear_id` (expert matmuls) = `Brick::eval`.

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
fn rows_through_their_experts() {
    check(
        &Case::new(
            vec![act(&[4, 8], 1), act(&[4, 32], 2)],
            vec![route(2), bank(2, 3, 32, 16, 3)],
        ),
        1e-5,
    );
}

#[test]
fn picks_read_their_own_rows() {
    check(
        &Case::new(
            vec![act(&[3, 8], 1), act(&[3, 32], 2)],
            vec![route(2), bank(2, 3, 32, 16, 3), bank(4, 3, 16, 32, 4)],
        ),
        1e-5,
    );
}
