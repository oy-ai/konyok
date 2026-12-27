// SPDX-License-Identifier: Apache-2.0

//! E03: the rows of a batch, and its refusals.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_cache::contiguous::ContiguousSequenceCache;
use konyok_core::ErrorKind;
use konyok_exec::eager::batch::rows;
use konyok_graph::{CacheLayout, ForwardBatch, SeqChunk, SequenceCache};
use konyok_ir::ty::SeqRows;

fn chunk(tokens: &[u32], pos0: usize) -> SeqChunk {
    SeqChunk {
        tokens: tokens.to_vec(),
        pos0,
        all_logits: false,
        adapter: None,
        media: Vec::new(),
    }
}

fn cache(n_past: usize) -> ContiguousSequenceCache {
    let mut c = ContiguousSequenceCache::new(&CacheLayout::sequential(vec![]), 64);
    c.advance(n_past).unwrap();
    c
}

fn run(
    b: &ForwardBatch,
    cs: &mut [ContiguousSequenceCache],
    chained: bool,
) -> konyok_core::Result<(Vec<SeqRows>, Vec<u32>)> {
    let refs: Vec<&mut dyn SequenceCache> =
        cs.iter_mut().map(|c| c as &mut dyn SequenceCache).collect();
    rows(b, &refs, chained, false)
}

#[test]
fn sequences_back_to_back() {
    let b = ForwardBatch {
        seqs: vec![chunk(&[1, 2, 3], 0), chunk(&[9], 5)],
    };
    let (s, t) = run(&b, &mut [cache(0), cache(5)], false).unwrap();
    assert_eq!(t, vec![1, 2, 3, 9]);
    assert_eq!(
        s,
        vec![
            SeqRows {
                rows: 0..3,
                pos0: 0,
                slot: 0,
                shift: 0,
            },
            SeqRows {
                rows: 3..4,
                pos0: 5,
                slot: 1,
                shift: 0,
            },
        ]
    );
}

#[test]
fn a_verify_chain_is_one_cache() {
    let b = ForwardBatch {
        seqs: vec![chunk(&[4], 7), chunk(&[5], 8), chunk(&[6], 9)],
    };
    let (s, t) = run(&b, &mut [cache(7)], true).unwrap();
    assert_eq!(t, vec![4, 5, 6]);
    assert!(s.iter().all(|r| r.slot == 0));
    assert_eq!(s.iter().map(|r| r.pos0).collect::<Vec<_>>(), vec![7, 8, 9]);
}

#[test]
fn bad_batches_are_refused() {
    let bad = |b: ForwardBatch, cs: &mut [ContiguousSequenceCache], chained: bool| {
        assert_eq!(
            run(&b, cs, chained).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    };
    bad(ForwardBatch { seqs: vec![] }, &mut [], false);
    bad(
        ForwardBatch {
            seqs: vec![chunk(&[1], 0)],
        },
        &mut [cache(0), cache(0)],
        false,
    );
    bad(
        ForwardBatch {
            seqs: vec![chunk(&[], 0)],
        },
        &mut [cache(0)],
        false,
    );
    bad(
        ForwardBatch {
            seqs: vec![chunk(&[1], 3)],
        },
        &mut [cache(2)],
        false,
    );
    bad(
        ForwardBatch {
            seqs: vec![chunk(&[1, 2], 0)],
        },
        &mut [cache(0)],
        true,
    );
    bad(
        ForwardBatch {
            seqs: vec![chunk(&[1], 0)],
        },
        &mut [cache(0), cache(0)],
        true,
    );
    bad(
        ForwardBatch {
            seqs: vec![chunk(&[1], 0), chunk(&[2], 0)],
        },
        &mut [cache(0)],
        true,
    );
}

use konyok_exec::eager::batch::shift;
use konyok_graph::MediaSpan;
use std::sync::Arc;

fn image(at: usize, n: usize, grid: [u32; 2]) -> MediaSpan {
    MediaSpan {
        at,
        media: Arc::new(konyok_media::Media {
            key: at as u64,
            n_tokens: n,
            pre: konyok_media::Pre {
                entries: Vec::new(),
                tiles: [1, 1],
                overview: None,
            },
            lead: Vec::new(),
            tail: Vec::new(),
            pad: 0,
            grid,
        }),
    }
}

#[test]
fn shift_counts_finished_images() {
    let s = [image(2, 12, [3, 4]), image(20, 4, [2, 2])];
    assert_eq!(shift(&s, 2, true), 0, "before the image");
    assert_eq!(shift(&s, 13, true), 0, "inside it");
    assert_eq!(shift(&s, 14, true), 8, "right after it");
    assert_eq!(shift(&s, 24, true), 8 + 2, "after both");
    assert_eq!(shift(&s, 24, false), 0, "sequential positions");
}

#[test]
fn rows_fill_the_shift() {
    let mut c = chunk(&[7, 8], 14);
    c.media = vec![image(2, 12, [3, 4])];
    let b = ForwardBatch {
        seqs: vec![c, chunk(&[1], 3)],
    };
    let mut cs = [cache(14), cache(3)];
    let refs: Vec<&mut dyn SequenceCache> =
        cs.iter_mut().map(|c| c as &mut dyn SequenceCache).collect();
    let (s, _) = rows(&b, &refs, false, true).unwrap();
    assert_eq!((s[0].pos0, s[0].shift), (14, 8));
    assert_eq!((s[1].pos0, s[1].shift), (3, 0));
    let (s, _) = rows(&b, &refs, false, false).unwrap();
    assert_eq!(s[0].shift, 0);
}
