// SPDX-License-Identifier: Apache-2.0

//! K15: `select_rows` keeps each sequence's last row = `Brick::eval`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

use konyok_ir::ty::SeqRows;

#[test]
fn last_row_of_each_sequence() {
    let mut c = Case::new(vec![act(&[5, 16], 1)], vec![n("select_rows", a(&[]), &[1])]);
    c.seqs = vec![
        SeqRows {
            rows: 0..3,
            pos0: 0,
            slot: 0,
            shift: 0,
        },
        SeqRows {
            rows: 3..5,
            pos0: 4,
            slot: 1,
            shift: 0,
        },
    ];
    check(&c, 0.0);
}

#[test]
fn one_sequence() {
    check(
        &Case::new(vec![act(&[4, 8], 2)], vec![n("select_rows", a(&[]), &[1])]),
        0.0,
    );
}
