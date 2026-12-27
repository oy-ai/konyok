// SPDX-License-Identifier: Apache-2.0

//! B19c `index` keys=own (hy4): no host reference (hy4 indexer keys (hy msl.rs): the brick appends the keys of k a[T,dim] to its state), so the values are a golden:
//! `fixtures/bricks/index_keys.bin` (written from the hy MSL text, docs/m3-golden-provenance.md).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn index_keys_infer() {
    ok(
        "index",
        "keys=own heads=2 dim=4 top_k=3 | a T,6; a T,10; a T,4 | idx T,3 | q 8,6; proj 2,10 | rows",
    );
    for (a, i) in [
        ("heads=2 dim=4 top_k=3 keys=own", "a T,6; a T,10"),
        ("keys=own heads=2 dim=4 top_k=3", "a T,6; a T,10"),
        ("keys=own heads=2 dim=4 top_k=3", "a T,6; a T,10; a T,5"),
        (
            "heads=2 dim=4 top_k=3 keys=own pool=0",
            "a T,6; a T,10; a T,4",
        ),
        ("heads=2 dim=4 top_k=3 keys=rows", "a T,6; a T,10; a T,4"),
    ] {
        no("index", a, i);
    }
}

#[test]
fn index_keys_shape() {
    let (qr, x, k) = (rnd(5 * 6, 80), rnd(5 * 10, 81), rnd(5 * 4, 82));
    let ws = [
        Wt::f32(&[8, 6], &rnd(48, 83)),
        Wt::f32(&[2, 10], &rnd(20, 84)),
    ];
    let mut st = HostState {
        per_seq: vec![vec![]],
    };
    let out = eval(
        "index",
        "keys=own heads=2 dim=4 top_k=3",
        &[fv(&[5, 6], qr), fv(&[5, 10], x), fv(&[5, 4], k)],
        &[Some(&ws[0]), Some(&ws[1])],
        Some(&mut st),
        &seqs(&[(5, 0)]),
    )
    .unwrap();
    assert_eq!(u32_of(&out[0]).0, [5, 4]);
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

/// `fixtures/bricks/index_keys.bin`: the hy4 MSL (hy_idx_k, hy_idx_score, hy_topk) modelled line by
/// line on the host (docs/m3-golden-provenance.md); two calls (p0 0, 5 rows; p0 5, 3 rows) of one sequence.
#[test]
fn index_keys_matches_golden() {
    let g = records(
        &std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/bricks/index_keys.bin"
        ))
        .unwrap(),
    );
    let (h, d, k, rq, e) = (2usize, 8usize, 3usize, 6usize, 10usize);
    let ws = [
        Wt::f32(&[(h * d) as u64, rq as u64], &f(&g[0])),
        Wt::f32(&[h as u64, e as u64], &f(&g[1])),
    ];
    let mut st = HostState {
        per_seq: vec![vec![]],
    };
    for (c, (p0, t)) in [(0usize, 5usize), (5, 3)].into_iter().enumerate() {
        let r = &g[2 + 4 * c..6 + 4 * c];
        let out = eval(
            "index",
            "keys=own heads=2 dim=8 top_k=3 n_rot=4 theta=10000",
            &[
                fv(&[t, rq], f(&r[0])),
                fv(&[t, e], f(&r[1])),
                fv(&[t, d], f(&r[2])),
            ],
            &[Some(&ws[0]), Some(&ws[1])],
            Some(&mut st),
            &seqs(&[(t, p0)]),
        )
        .unwrap();
        assert_eq!(r[3].0, b'u');
        assert_eq!(u32_of(&out[0]), (&[t, 1 + k][..], &r[3].1[..]), "call {c}");
    }
    close(&st.per_seq[0], &f(&g[10]), 2e-3);
}
