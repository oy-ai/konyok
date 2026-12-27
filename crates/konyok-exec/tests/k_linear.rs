// SPDX-License-Identifier: Apache-2.0

//! K02: `linear` = `Brick::eval` within the matmul tolerance.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

fn lin(i: usize, o: usize, seed: u64) -> N {
    let mut x = n("linear", a(&[("out", i_(o))]), &[1]);
    x.w = vec![("w", vec![o as u64, i as u64], seeded(o * i, seed, 0.1))];
    x
}

fn i_(v: usize) -> konyok_mdf::resolved::AttrVal {
    i(v as i64)
}

#[test]
fn prefill_rows() {
    check(
        &Case::new(vec![act(&[5, 64], 1)], vec![lin(64, 32, 2)]),
        1e-5,
    );
}

#[test]
fn one_row() {
    check(
        &Case::new(vec![act(&[1, 128], 4)], vec![lin(128, 8, 5)]),
        1e-5,
    );
}

#[test]
fn heads_flatten() {
    check(
        &Case::new(vec![act(&[3, 2, 32], 6)], vec![lin(64, 16, 7)]),
        1e-5,
    );
}

/// V12-08: a bound `b` slot is the linear's bias (`Loader::linear_b`).
#[test]
fn bias() {
    let mut l = lin(64, 32, 8);
    l.w.push(("b", vec![32], seeded(32, 9, 0.5)));
    check(&Case::new(vec![act(&[5, 64], 10)], vec![l]), 1e-5);
}

/// V12-08 with V12-03: the weight and the bias are `split` axis 0 row views of larger file
/// tensors (a fused qkv as three linears: here the middle part).
#[test]
fn split_weight_and_bias() {
    use konyok_mdf::schema::{Adapter, ExprText};
    let split = |sizes: &[u64]| {
        vec![Adapter::Split {
            axis: 0,
            sizes: sizes.iter().map(|s| ExprText(s.to_string())).collect(),
            take: 1,
        }]
    };
    let (i, o) = (64usize, 16usize);
    let mut l = n("linear", a(&[("out", i_(o))]), &[1]);
    l.w = vec![
        (
            "w",
            vec![3 * o as u64, i as u64],
            seeded(3 * o * i, 11, 0.1),
        ),
        ("b", vec![3 * o as u64], seeded(3 * o, 12, 0.5)),
    ];
    l.via = vec![
        ("w", split(&[o as u64, o as u64, o as u64])),
        ("b", split(&[o as u64, o as u64, o as u64])),
    ];
    check(&Case::new(vec![act(&[4, 64], 13)], vec![l]), 1e-5);
}
