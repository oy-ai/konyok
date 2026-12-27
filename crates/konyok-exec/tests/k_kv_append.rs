// SPDX-License-Identifier: Apache-2.0

//! K08: `kv_append` fills the cache `attend` (K09) reads = `Brick::eval` of the pair.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

use konyok_ir::ty::SeqRows;
use konyok_mdf::resolved::StateTy;

/// `kv_append(k, v)` then `attend(q)` over 2 kv heads of 16, 4 query heads.
fn case(t: usize) -> Case {
    let mut ap = n("kv_append", a(&[]), &[2, 3]);
    ap.state = Some(0);
    let mut at = n("attend", a(&[("mask", w("causal"))]), &[1]);
    at.state = Some(0);
    let mut c = Case::new(
        vec![
            act(&[t, 4, 16], 1),
            act(&[t, 2, 16], 2),
            act(&[t, 2, 16], 3),
        ],
        vec![ap, at],
    );
    c.states = vec![StateTy::Kv {
        heads: 2,
        dim: 16,
        round: None,
    }];
    c
}

#[test]
fn prefill_then_attend() {
    check(&case(5), 1e-5);
}

#[test]
fn two_sequences_two_caches() {
    let mut c = case(4);
    c.seqs = vec![
        SeqRows {
            rows: 0..3,
            pos0: 0,
            slot: 0,
            shift: 0,
        },
        SeqRows {
            rows: 3..4,
            pos0: 0,
            slot: 1,
            shift: 0,
        },
    ];
    check(&c, 1e-5);
}
