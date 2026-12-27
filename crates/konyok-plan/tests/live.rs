// SPDX-License-Identifier: Apache-2.0

//! W2-01: `arena::live` on `common::ffn()`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_plan::arena::live;

#[test]
fn singles() {
    assert_eq!(
        live(&ffn(), &ffn_singles()),
        vec![
            (0, 0),
            (0, 6),
            (1, 3),
            (2, 4),
            (3, 4),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 7)
        ]
    );
}

#[test]
fn fused_inner_values_live_in_their_step() {
    let steps = vec![
        step(&K_EMBED, &[0]),
        step(&K_NORM, &[1]),
        step(&K_FFN, &[5, 4, 2, 3]),
        step(&K_ADD, &[6]),
        step(&K_NORM, &[7]),
    ];
    assert_eq!(
        live(&ffn(), &steps),
        vec![
            (0, 0),
            (0, 3),
            (1, 2),
            (2, 2),
            (2, 2),
            (2, 2),
            (2, 3),
            (3, 4),
            (4, 4)
        ]
    );
}

#[test]
fn graph_output_lives_to_the_end() {
    let mut g = ffn();
    g.logits = Some(3);
    assert_eq!(live(&g, &ffn_singles())[3], (2, 7));
}
