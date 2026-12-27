// SPDX-License-Identifier: Apache-2.0

//! B15 `select_rows`: the last row of every sequence, in sequence order.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn select_rows_infer_accepts() {
    ok("select_rows", " | a T,8 | a T,8 | ");
    ok("select_rows", " | a T,2,4 | a T,2,4 | ");
}

#[test]
fn select_rows_infer_rejects() {
    for (a, i) in [
        ("rows=all", "a T,8"),
        ("", "a T,8; a T,8"),
        ("", "ids T"),
        ("", ""),
    ] {
        no("select_rows", a, i);
    }
}

#[test]
fn select_rows_eval_matches_reference() {
    let x = rnd(6 * 8, 59);
    let out = eval(
        "select_rows",
        "",
        &[fv(&[6, 2, 4], x.clone())],
        &[],
        None,
        &seqs(&[(3, 0), (1, 5), (2, 0)]),
    )
    .unwrap();
    let want: Vec<f32> = [2, 3, 5]
        .iter()
        .flat_map(|&r| x[r * 8..(r + 1) * 8].to_vec())
        .collect();
    assert_eq!(out, vec![fv(&[3, 2, 4], want)]);
}
