// SPDX-License-Identifier: Apache-2.0

//! K10: `short_conv` = `Brick::eval` (window from the recurrent state).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

use konyok_mdf::resolved::StateTy;

const CH: usize = 128;

fn conv() -> N {
    let mut x = n("short_conv", a(&[("taps", i(4)), ("act", w("silu"))]), &[1]);
    x.w = vec![("k", vec![CH as u64, 4], seeded(CH * 4, 5, 0.5))];
    x.state = Some(0);
    x
}

fn gdn(input: u32) -> N {
    let mut x = n(
        "gdn",
        a(&[
            ("k_heads", i(2)),
            ("v_heads", i(4)),
            ("d", i(16)),
            ("eps", f(1e-6)),
        ]),
        &[input, 2, 3],
    );
    x.w = vec![
        ("dt", vec![4], seeded(4, 6, 0.5)),
        (
            "a",
            vec![4],
            seeded(4, 7, 0.5)
                .iter()
                .map(|v| -(v.abs() + 0.05))
                .collect(),
        ),
    ];
    x.state = Some(0);
    x
}

fn case(t: usize, with_gdn: bool) -> Case {
    let mut nodes = vec![conv()];
    if with_gdn {
        nodes.push(gdn(4));
    }
    let mut c = Case::new(
        vec![act(&[t, CH], 1), act(&[t, 4], 2), act(&[t, 4], 3)],
        nodes,
    );
    c.states = vec![StateTy::Recurrent {
        window: (3 * CH) as u64,
        cells: 4 * 16 * 16,
    }];
    c
}

#[test]
fn prefill_rows() {
    check(&case(5, false), 1e-5);
}

#[test]
fn one_row() {
    check(&case(1, false), 1e-5);
}
