// SPDX-License-Identifier: Apache-2.0

//! B19a `index`: attrs and types (the scoring is in b_index_topk, the S variants in b_index_{keys,pool}).
//! Host idx value: u32 [T, 1+K]: the count, then the picked rows ascending, padded with u32::MAX.
//! Candidate blocks (N07 re-spec): the source node exports `picks` idx[T,cand_blocks]; a user node reads them as `cand`.
//! Cross-layer rows (N07 re-spec): an optional last input `rows` ids[1] names the kv_compress state the node reads.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn index_infer_accepts() {
    ok(
        "index",
        "heads=2 dim=4 top_k=3 ratio=2 | a T,6; a T,10 | idx T,3 | q 8,6; proj 2,10 | rows",
    );
    ok(
        "index",
        "heads=2 dim=4 top_k=3 | a T,6; a T,10 | idx T,3 | q 8,6; proj 2,10 | rows",
    );
    ok(
        "index",
        "heads=2 dim=4 top_k=3 row_w=10 off=6 n_rot=2 theta=10000 cand_bs=4 cand_blocks=2 | a T,6; a T,10 | idx T,3; idx T,2 | q 8,6; proj 2,10 | rows",
    );
    ok(
        "index",
        "heads=2 dim=4 top_k=3 | a T,6; a T,10; ids 1 | idx T,3 | q 8,6; proj 2,10 | rows",
    );
    ok(
        "index",
        "heads=2 dim=4 top_k=3 cand_bs=4 cand_blocks=2 | a T,6; a T,10; idx T,2; ids 1 | idx T,3 | q 8,6; proj 2,10 | rows",
    );
    ok(
        "index",
        "heads=2 dim=4 top_k=3 n_rot=2 yarn=16,32,1,4096 | a T,6; a T,10 | idx T,3 | q 8,6; proj 2,10 | rows",
    );
    ok(
        "index",
        "heads=2 dim=4 top_k=3 row_w=10 off=6 sel=true | a T,6; a T,10; ids 1 | idx T,3; a T,3,6 | q 8,6; proj 2,10 | rows",
    );
    ok(
        "index",
        "heads=2 dim=4 top_k=3 row_w=10 off=6 cand_bs=4 cand_blocks=2 sel=true | a T,6; a T,10 | idx T,3; idx T,2; a T,3,6 | q 8,6; proj 2,10 | rows",
    );
    ok(
        "index",
        "heads=2 dim=4 top_k=3 cand_bs=4 cand_blocks=2 | a T,6; a T,10; idx T,2 | idx T,3 | q 8,6; proj 2,10 | rows",
    );
}

#[test]
fn index_infer_rejects() {
    let ins = "a T,6; a T,10";
    for (a, i) in [
        ("heads=2 dim=4", ins),
        ("heads=0 dim=4 top_k=3", ins),
        ("heads=2 dim=4 top_k=0", ins),
        ("heads=2 dim=4 top_k=3 ratio=0", ins),
        ("heads=2 dim=4 top_k=3 row_w=4 off=2", ins),
        ("heads=2 dim=4 top_k=3 n_rot=3", ins),
        ("heads=2 dim=4 top_k=3 n_rot=6", ins),
        ("heads=2 dim=4 top_k=3 cand_bs=4", ins),
        ("heads=2 dim=4 top_k=3 cand_blocks=2", ins),
        ("heads=2 dim=4 top_k=3 pool=2", ins),
        ("heads=2 dim=4 top_k=3 keys=own", ins),
        ("heads=2 dim=4 top_k=3 keys=other", ins),
        ("heads=2 dim=4 top_k=3 bogus=1", ins),
        ("heads=2 dim=4 top_k=3", "a T,6"),
        ("heads=2 dim=4 top_k=3", "a T,6; a T,10; a T,4"),
        ("heads=2 dim=4 top_k=3", "a T,2,3; a T,10"),
        ("heads=2 dim=4 top_k=3", "ids T; a T,10"),
        ("heads=2 dim=4 top_k=3", "a T,6; a T,10; ids 2"),
        (
            "heads=2 dim=4 top_k=3 cand_bs=4 cand_blocks=2",
            "a T,6; a T,10; ids 1; idx T,2",
        ),
        (
            "keys=own heads=2 dim=4 top_k=3",
            "a T,6; a T,10; a T,4; ids 1",
        ),
        ("heads=2 dim=4 top_k=3 yarn=16,32,1,4096", "a T,6; a T,10"),
        (
            "keys=own heads=2 dim=4 top_k=3 n_rot=2 yarn=16,32,1,4096",
            "a T,6; a T,10; a T,4",
        ),
        (
            "keys=own heads=2 dim=4 top_k=3 sel=true",
            "a T,6; a T,10; a T,4",
        ),
        (
            "keys=own pool=1 heads=2 dim=4 top_k=3 sel=true",
            "a T,10; a T,4",
        ),
        ("heads=2 dim=4 top_k=3 sel=true", "a T,6; a T,10"),
        (
            "heads=2 dim=4 top_k=3 row_w=10 off=6 sel=1",
            "a T,6; a T,10",
        ),
        ("heads=2 dim=4 top_k=3", "a T,6; a T,10; idx T,2"),
        (
            "heads=2 dim=4 top_k=3 cand_bs=4 cand_blocks=2",
            "a T,6; a T,10; idx T,3",
        ),
        (
            "heads=2 dim=4 top_k=3 cand_bs=4 cand_blocks=2",
            "a T,6; a T,10; a T,2",
        ),
        (
            "keys=own heads=2 dim=4 top_k=3 cand_bs=4 cand_blocks=2",
            "a T,6; a T,10; a T,4",
        ),
    ] {
        no("index", a, i);
    }
}
