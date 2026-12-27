// SPDX-License-Identifier: Apache-2.0

//! B19d `index` pool (qwen4exp QSA, N07 re-spec): inputs (x a[T,E], raw index keys k a[T,dim]), weights
//! q[heads*dim, E], qn[dim], kn[dim] (no proj); per position the raw key goes to the `Rows` state; pool j = mean of
//! `pool` raw keys, RMSNorm·kn, NeoX RoPE of the first n_rot dims at position j·pool; q = RMSNorm(q.x)·qn per head,
//! roped at the row's position; score_j = Σ_h relu(q_h·pk_j)/sqrt(dim) over the (pos+1)/pool visible pools; the
//! top_k/pool highest pools are kept (all when fewer; ties: lower pool first). Host idx value u32 [T, 1+top_k/pool].
//! No host reference (q metal/msl.rs): `fixtures/bricks/index_pool.bin`, written from the MSL text (docs/m3-golden-provenance.md).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn index_pool_infer() {
    ok(
        "index",
        "keys=own pool=2 heads=2 dim=4 top_k=4 | a T,10; a T,4 | idx T,2 | q 8,10; qn 4; kn 4 | rows",
    );
    ok(
        "index",
        "keys=own pool=4 heads=2 dim=4 top_k=9 n_rot=2 theta=10000 eps=1e-5 | a T,10; a T,4 | idx T,2 | q 8,10; qn 4; kn 4 | rows",
    );
    for (a, i) in [
        (
            "keys=own pool=2 heads=2 dim=4 top_k=4",
            "a T,6; a T,10; a T,4",
        ),
        ("keys=own pool=2 heads=2 dim=4 top_k=4", "a T,10"),
        ("keys=own pool=2 heads=2 dim=4 top_k=4", "a T,10; a T,5"),
        ("keys=own pool=2 heads=2 dim=4 top_k=4", "a T,10; ids T"),
        ("keys=own pool=0 heads=2 dim=4 top_k=4", "a T,10; a T,4"),
        ("keys=own pool=8 heads=2 dim=4 top_k=4", "a T,10; a T,4"),
        (
            "keys=own pool=2 heads=2 dim=4 top_k=4 eps=0",
            "a T,10; a T,4",
        ),
        ("keys=rows pool=2 heads=2 dim=4 top_k=4", "a T,10; a T,4"),
        (
            "keys=own heads=2 dim=4 top_k=4 eps=1e-6",
            "a T,6; a T,10; a T,4",
        ),
        (
            "keys=own pool=2 heads=2 dim=4 top_k=4 cand_bs=2 cand_blocks=1",
            "a T,10; a T,4",
        ),
    ] {
        no("index", a, i);
    }
}

#[test]
fn index_pool_shape() {
    let (x, k) = (rnd(5 * 10, 81), rnd(5 * 4, 82));
    let ws = [
        Wt::f32(&[8, 10], &rnd(80, 83)),
        Wt::f32(&[4], &rnd(4, 84)),
        Wt::f32(&[4], &rnd(4, 85)),
    ];
    let mut st = HostState {
        per_seq: vec![vec![]],
    };
    let out = eval(
        "index",
        "keys=own pool=2 heads=2 dim=4 top_k=4",
        &[fv(&[5, 10], x), fv(&[5, 4], k)],
        &[Some(&ws[0]), Some(&ws[1]), Some(&ws[2])],
        Some(&mut st),
        &seqs(&[(5, 0)]),
    )
    .unwrap();
    assert_eq!(u32_of(&out[0]).0, [5, 3]);
}

/// The records of a golden: `f`/`u` tag, u32 count, the values (little endian).
fn records(bytes: &[u8]) -> Vec<(u8, Vec<u32>)> {
    let (mut at, mut out) = (0, Vec::new());
    while at < bytes.len() {
        let n = u32::from_le_bytes(bytes[at + 1..at + 5].try_into().unwrap()) as usize;
        let v = bytes[at + 5..at + 5 + 4 * n]
            .chunks(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        out.push((bytes[at], v));
        at += 5 + 4 * n;
    }
    out
}

fn f(r: &(u8, Vec<u32>)) -> Vec<f32> {
    assert_eq!(r.0, b'f');
    r.1.iter().map(|b| f32::from_bits(*b)).collect()
}

/// `fixtures/bricks/index_pool.bin`: the qwen4exp QSA MSL (q_idx_store, q_idx_pool, q_idx_q, q_idx_score,
/// q_topk_keep) and its host sequence modelled line by line (docs/m3-golden-provenance.md); one sequence,
/// calls (p0 0, 5 rows: no selection yet) and (p0 5, 6 rows: top 2 of up to 5 pools).
#[test]
fn index_pool_matches_golden() {
    let g = records(
        &std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/bricks/index_pool.bin"
        ))
        .unwrap(),
    );
    let (h, d, kt, e) = (2usize, 8usize, 2usize, 10usize);
    let ws = [
        Wt::f32(&[(h * d) as u64, e as u64], &f(&g[0])),
        Wt::f32(&[d as u64], &f(&g[1])),
        Wt::f32(&[d as u64], &f(&g[2])),
    ];
    let mut st = HostState {
        per_seq: vec![vec![]],
    };
    for (c, (p0, t)) in [(0usize, 5usize), (5, 6)].into_iter().enumerate() {
        let r = &g[3 + 3 * c..6 + 3 * c];
        let out = eval(
            "index",
            "keys=own pool=2 heads=2 dim=8 top_k=4 n_rot=4 theta=10000 eps=1e-6",
            &[fv(&[t, e], f(&r[0])), fv(&[t, d], f(&r[1]))],
            &[Some(&ws[0]), Some(&ws[1]), Some(&ws[2])],
            Some(&mut st),
            &seqs(&[(t, p0)]),
        )
        .unwrap();
        assert_eq!(r[2].0, b'u');
        assert_eq!(u32_of(&out[0]), (&[t, 1 + kt][..], &r[2].1[..]), "call {c}");
    }
    close(&st.per_seq[0], &f(&g[9]), 1e-6);
}
