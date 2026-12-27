// SPDX-License-Identifier: Apache-2.0

//! K06: `view` = `Brick::eval` (interleaved q / gate, plain heads).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

fn view(heads: i64, stride: i64, off: i64, width: i64) -> N {
    n(
        "view",
        a(&[
            ("heads", i(heads)),
            ("stride", i(stride)),
            ("off", i(off)),
            ("width", i(width)),
        ]),
        &[1],
    )
}

#[test]
fn interleaved_query_and_gate() {
    for off in [0, 16] {
        check(
            &Case::new(vec![act(&[3, 4 * 32], 1)], vec![view(4, 32, off, 16)]),
            0.0,
        );
    }
}

#[test]
fn plain_heads() {
    check(
        &Case::new(vec![act(&[2, 2 * 16], 2)], vec![view(2, 16, 0, 16)]),
        0.0,
    );
}
