// SPDX-License-Identifier: Apache-2.0

//! E04: the rows whose logits are returned.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_exec::eager::head::out_rows;
use konyok_graph::{ForwardBatch, SeqChunk};
use konyok_ir::ty::SeqRows;

fn chunk(n: usize, all: bool) -> SeqChunk {
    SeqChunk {
        tokens: vec![1; n],
        pos0: 0,
        all_logits: all,
        adapter: None,
        media: Vec::new(),
    }
}

fn seqs(ns: &[usize]) -> Vec<SeqRows> {
    let mut r0 = 0;
    ns.iter()
        .enumerate()
        .map(|(i, &n)| {
            r0 += n;
            SeqRows {
                rows: r0 - n..r0,
                pos0: 0,
                slot: i,
                shift: 0,
            }
        })
        .collect()
}

#[test]
fn last_rows_and_all_rows() {
    let b = ForwardBatch {
        seqs: vec![chunk(3, false), chunk(2, true), chunk(1, false)],
    };
    let o = out_rows(&seqs(&[3, 2, 1]), &b).unwrap();
    assert_eq!(o.idx, vec![2, 3, 4, 5]);
    assert_eq!(o.per_seq, vec![0..1, 1..3, 3..4]);
    assert!(o.adapters.is_empty());
}

#[test]
#[allow(
    clippy::single_range_in_vec_init,
    reason = "per_seq is a Vec of row ranges"
)]
fn one_decode_token() {
    let b = ForwardBatch {
        seqs: vec![chunk(1, false)],
    };
    let o = out_rows(&seqs(&[1]), &b).unwrap();
    assert_eq!((o.idx, o.per_seq), (vec![0], vec![0..1]));
}
