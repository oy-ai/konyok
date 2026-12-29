// SPDX-License-Identifier: Apache-2.0

//! `gdp` after `short_conv` = `Brick::eval`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

use konyok_mdf::resolved::StateTy;

/// The channels of one token: 3 steps · 8 value heads · 8 value dims, then (3 + 1) · 2 key heads
/// · 16 key dims = 320; the conv before the kernel has 4 taps.
const CH: usize = 3 * 8 * 8 + 4 * 2 * 16;

fn conv() -> N {
    let mut x = n("short_conv", a(&[("taps", i(4)), ("act", w("silu"))]), &[1]);
    x.w = vec![("k", vec![CH as u64, 4], seeded(CH * 4, 5, 0.5))];
    x.state = Some(0);
    x
}

fn gdp(input: u32) -> N {
    let mut x = n(
        "gdp",
        a(&[
            ("k_heads", i(2)),
            ("v_heads", i(8)),
            ("k_dim", i(16)),
            ("v_dim", i(8)),
            ("steps", i(3)),
            ("eps", f(1e-6)),
        ]),
        &[input, 2, 3],
    );
    x.w = vec![
        ("dt", vec![8], seeded(8, 6, 0.5)),
        (
            "a",
            vec![8],
            seeded(8, 7, 0.5)
                .iter()
                .map(|value| -(value.abs() + 0.05))
                .collect(),
        ),
    ];
    x.state = Some(0);
    x
}

fn case(t: usize, with_gdp: bool) -> Case {
    let mut nodes = vec![conv()];
    if with_gdp {
        nodes.push(gdp(4));
    }
    let mut c = Case::new(
        vec![act(&[t, CH], 1), act(&[t, 8], 2), act(&[t, 24], 3)],
        nodes,
    );
    c.states = vec![StateTy::Recurrent {
        window: (3 * CH) as u64,
        cells: 8 * 8 * 16,
    }];
    c
}

#[test]
fn prefill_rows() {
    check(&case(6, true), 1e-4);
}

#[test]
fn one_row() {
    check(&case(1, true), 1e-4);
}

#[test]
fn long_prefill() {
    check(&case(40, true), 1e-4);
}
