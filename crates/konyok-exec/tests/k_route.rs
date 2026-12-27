// SPDX-License-Identifier: Apache-2.0

//! K12: `route` (softmax top-k, renorm) = `Brick::eval`.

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

#[test]
fn top_two_of_eight() {
    check(&Case::new(vec![act(&[5, 8], 1)], vec![route(2)]), 1e-6);
}

#[test]
fn top_one() {
    check(&Case::new(vec![act(&[1, 8], 2)], vec![route(1)]), 1e-6);
}
