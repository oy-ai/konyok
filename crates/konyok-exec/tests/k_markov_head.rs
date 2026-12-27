// SPDX-License-Identifier: Apache-2.0

//! `k_markov_head` (O opset-1 amendment): the host kernel of `markov_head` = `Brick::eval`, over one
//! and over two draft blocks, with and without the bonus slot.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

use konyok_ir::ty::SeqRows;

#[test]
fn chains_like_the_brick() {
    let (v, r) = (32usize, 8usize);
    for (bonus, two) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut node = n(
            "markov_head",
            a(&[
                ("rank", i(r as i64)),
                (
                    "bonus",
                    konyok_mdf::resolved::AttrVal::Val(konyok_mdf::resolved::Val::Bool(bonus)),
                ),
            ]),
            &[1, 2],
        );
        node.w = vec![
            ("w1", vec![v as u64, r as u64], seeded(v * r, 11, 1.0)),
            ("w2", vec![v as u64, r as u64], seeded(v * r, 12, 1.0)),
        ];
        let mut c = Case::new(
            vec![act(&[6, v], 13), ids(&[3, 7, 7, 30, 7, 7])],
            vec![node],
        );
        if two {
            c.seqs = vec![
                SeqRows {
                    rows: 0..3,
                    pos0: 5,
                    slot: 0,
                    shift: 0,
                },
                SeqRows {
                    rows: 3..6,
                    pos0: 9,
                    slot: 0,
                    shift: 0,
                },
            ];
        }
        check(&c, 1e-5);
    }
}
