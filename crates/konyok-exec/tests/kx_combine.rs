// SPDX-License-Identifier: Apache-2.0

//! DB2 (KX-combine): `combine` with the per-expert weight `scale[experts]` = `Brick::eval`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

use konyok_mdf::resolved::{AttrVal, Val};

#[test]
fn scaled_sum() {
    let route = n(
        "route",
        a(&[
            ("k", i(2)),
            ("fn", w("softmax")),
            ("renorm", AttrVal::Val(Val::Bool(true))),
        ]),
        &[1],
    );
    let mut bank = n(
        "linear_id",
        a(&[("experts", i(8)), ("out", i(16))]),
        &[2, 3],
    );
    bank.w = vec![("bank", vec![8, 16, 32], seeded(8 * 16 * 32, 3, 0.1))];
    let mut comb = n("combine", a(&[("experts", i(8))]), &[4, 3]);
    comb.w = vec![("scale", vec![8], seeded(8, 5, 2.0))];
    check(
        &Case::new(
            vec![act(&[4, 8], 1), act(&[4, 32], 2)],
            vec![route, bank, comb],
        ),
        1e-5,
    );
}
