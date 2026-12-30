// SPDX-License-Identifier: Apache-2.0

//! Brick `accept`: per sequence the rows to keep and the token after them, as plain greedy decode
//! would write them. Accept: `cargo test -p konyok-bricks --test it b_accept::`.

use crate::common;
use common::*;
use konyok_ir::ty::{HostVal, SeqRows};
use std::ops::Range;

/// The calls' tokens and choices, the sequences' rows one after the other.
fn accept(
    tokens: &[u32],
    chosen: &[u32],
    rows: &[Range<usize>],
) -> konyok_core::Result<Vec<HostVal>> {
    let sequences: Vec<SeqRows> = rows
        .iter()
        .enumerate()
        .map(|(slot, rows)| SeqRows {
            rows: rows.clone(),
            pos0: 0,
            slot,
            shift: 0,
        })
        .collect();
    let ins = [
        uv(&[tokens.len()], tokens.to_vec()),
        uv(&[chosen.len()], chosen.to_vec()),
    ];
    eval("accept", "", &ins, &[], None, &sequences)
}

#[test]
fn accept_infer_accepts() {
    ok("accept", " | ids T; ids T | ids T; ids T | ");
}

#[test]
fn accept_infer_rejects() {
    for (attrs, ins) in [
        ("k=1", "ids T; ids T"),
        ("", "ids T"),
        ("", "a T,8; ids T"),
        ("", "ids T; ids T; ids T"),
        ("", ""),
    ] {
        no("accept", attrs, ins);
    }
}

/// The token after 7 is 8, after 8 is 9, after 9 is 10: drafts are kept up to the first other one.
#[test]
fn the_drafts_before_the_first_wrong_one_are_kept() {
    for (tokens, chosen, kept, next) in [
        (vec![7], vec![8], 1, 8),
        (vec![7, 8, 9], vec![8, 9, 10], 3, 10),
        (vec![7, 8, 3], vec![8, 9, 10], 2, 9),
        (vec![7, 3, 9], vec![8, 9, 10], 1, 8),
    ] {
        let rows = 0..tokens.len();
        let want = vec![uv(&[1], vec![kept]), uv(&[1], vec![next])];
        assert_eq!(
            accept(&tokens, &chosen, &[rows]).unwrap(),
            want,
            "{tokens:?}"
        );
    }
}

#[test]
fn every_sequence_is_judged_by_its_own_rows() {
    let tokens = [7, 8, 5, 1, 2, 2];
    let chosen = [8, 9, 6, 2, 3, 4];
    let got = accept(&tokens, &chosen, &[0..2, 2..3, 3..6]).unwrap();
    assert_eq!(got, [uv(&[3], vec![2, 1, 2]), uv(&[3], vec![9, 6, 3])]);
}

#[test]
#[allow(
    clippy::single_range_in_vec_init,
    reason = "each refused call passes its rows as an array of one row range"
)]
fn rows_that_do_not_fit_are_refused() {
    assert!(accept(&[7, 8], &[8], &[0..2]).is_err());
    assert!(accept(&[7, 8], &[8, 9], &[0..3]).is_err());
    assert!(accept(&[7, 8], &[8, 9], &[1..1]).is_err());
}
