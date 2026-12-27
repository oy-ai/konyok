// SPDX-License-Identifier: Apache-2.0

//! W2-07: `tracecmp::within`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_ir::BufId::{Val, W};
use konyok_plan::tracecmp::within;

fn recorded() -> Vec<konyok_plan::tracecmp::Rec> {
    vec![
        recd("a", &[0, 1], &[], [1, 1, 1]),
        recd("b", &[1, 2], &[7], [2, 1, 1]),
        recd("c", &[2, 3], &[], [3, 1, 1]),
        recd("b", &[3, 4], &[7], [2, 1, 1]),
        recd("c", &[4, 1], &[], [3, 1, 1]),
        recd("b", &[1, 1], &[7], [2, 1, 1]),
        recd("c", &[2, 1], &[], [3, 1, 1]),
    ]
}

fn block() -> Vec<konyok_ir::Launch> {
    vec![
        launch(
            "b",
            &[(Val(1, 0), 0, false), (Val(2, 0), 0, true)],
            &[7],
            [2, 1, 1],
        ),
        launch(
            "c",
            &[(Val(2, 0), 0, false), (Val(3, 0), 0, true)],
            &[],
            [3, 1, 1],
        ),
    ]
}

#[test]
fn first_run_from() {
    let (b, r) = (block(), recorded());
    assert_eq!(within(&b, &r, 0), Some(1));
    assert_eq!(within(&b, &r, 2), Some(3));
    assert_eq!(within(&b, &r, 4), None);
}

#[test]
fn renaming_must_be_a_function_inside_the_run() {
    let (b, r) = (block(), recorded());
    assert_eq!(within(&b, &r[5..], 0), None);
}

#[test]
fn fields_must_match() {
    let mut b = block();
    b[0].params[0] = 8;
    assert_eq!(within(&b, &recorded(), 0), None);
    let w = [launch(
        "a",
        &[(W(0), 0, false), (Val(1, 0), 0, true)],
        &[],
        [1, 1, 1],
    )];
    assert_eq!(within(&w, &recorded(), 0), Some(0));
}
