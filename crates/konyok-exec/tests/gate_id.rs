// SPDX-License-Identifier: Apache-2.0

//! `gate` with `fn = id` (`y = x * g`): the eager kernel against `Brick::eval`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

/// `fn = id` multiplies the activation by the gate elementwise, for same-shape inputs.
#[test]
fn equals_the_host_function() {
    for shape in [&[2usize, 4, 16][..], &[5, 64][..]] {
        check(
            &Case::new(
                vec![act(shape, 3), act(shape, 4)],
                vec![n("gate", a(&[("fn", w("id"))]), &[1, 2])],
            ),
            1e-6,
        );
    }
}

/// A gate of width 1 spreads over the row: one value multiplies the whole row.
#[test]
fn width_one_gate() {
    check(
        &Case::new(
            vec![act(&[5, 64], 1), act(&[5, 1], 2)],
            vec![n("gate", a(&[("fn", w("id"))]), &[1, 2])],
        ),
        1e-6,
    );
}
