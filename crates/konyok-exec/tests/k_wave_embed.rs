// SPDX-License-Identifier: Apache-2.0

//! `wave_embed`: the device kernel equals the host `Brick::eval`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn equals_the_host_function() {
    for at in [0.25, 1.0] {
        check(
            &Case::new(
                vec![act(&[5, 64], 1)],
                vec![n("wave_embed", a(&[("at", f(at)), ("dim", i(256))]), &[1])],
            ),
            1e-6,
        );
    }
}
