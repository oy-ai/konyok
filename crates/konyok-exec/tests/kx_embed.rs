// SPDX-License-Identifier: Apache-2.0

//! DB2 (KX-embed): `embed` with `scale` = `Embedding::forward(..).mul_scalar(scale as f32)`
//! (gemma4 `lib.rs:1297`), bit-equal to `Brick::eval`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn scaled_rows() {
    for s in [8.0, 0.125, 2.5] {
        let mut x = n(
            "embed",
            a(&[("vocab", i(8)), ("dim", i(64)), ("scale", f(s))]),
            &[1],
        );
        x.w = vec![("table", vec![8, 64], seeded(8 * 64, 3, 1.0))];
        check(&Case::new(vec![ids(&[3, 0, 7, 3])], vec![x]), 0.0);
    }
}
