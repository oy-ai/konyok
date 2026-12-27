// SPDX-License-Identifier: Apache-2.0

//! B20d `ngram_gate` kind conv (qwen4exp `ple_gate` + `ple_conv`, q:metal/msl.rs 897-980): no host reference, so the
//! values are a golden, `fixtures/bricks/ngram_gate_conv.bin`, written from the MSL math by a script outside the repo
//! (provenance: docs/m3-golden-provenance.md). e = key[L*E] then value[E] per row; weights nk, nq, nc [L*E] and
//! conv[L*E,taps]; the conv history is the `Recurrent` state, `(taps - 1) * dil * L * E` values ([H][ch], oldest first).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn ngram_gate_conv_infer() {
    ok(
        "ngram_gate",
        "kind=conv taps=4 | a T,2,8; a T,24 | a T,2,8 | nk 16; nq 16; nc 16; conv 16,4 | rec",
    );
    ok(
        "ngram_gate",
        "kind=conv taps=3 dil=2 eps=1e-5 | a T,1,8; a T,16 | a T,1,8 | nk 8; nq 8; nc 8; conv 8,3 | rec",
    );
    for (a, i) in [
        ("kind=conv", "a T,2,8; a T,24"),
        ("kind=conv taps=0", "a T,2,8; a T,24"),
        ("kind=conv taps=4 dil=0", "a T,2,8; a T,24"),
        ("kind=conv taps=4", "a T,2,8; a T,16"),
        ("kind=conv taps=4", "a T,8; a T,16"),
        ("kind=conv taps=4", "a T,2,8"),
        ("kind=conv taps=4 eps=0", "a T,2,8; a T,24"),
        ("dil=2", "a T,2,8; a T,24"),
    ] {
        no("ngram_gate", a, i);
    }
}

const A: &str = "kind=conv taps=3 dil=2 eps=1e-5";
const T: usize = 5;
const L: usize = 2;
const E: usize = 8;
const K: usize = 3;
/// (K - 1) * dil
const H: usize = 4;
const CH: usize = L * E;

/// The golden: `b"HHG1"`, u32 count, then count f32 (layout in the order read below).
fn golden() -> Vec<f32> {
    let p = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/bricks/ngram_gate_conv.bin"
    );
    let b = std::fs::read(p).unwrap();
    assert_eq!(&b[..4], b"HHG1");
    let n = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
    assert_eq!(b.len(), 8 + 4 * n);
    b[8..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

#[test]
fn ngram_gate_conv_matches_golden() {
    let g = golden();
    let mut at = 0;
    let mut take = |n: usize| {
        at += n;
        g[at - n..at].to_vec()
    };
    let (x, e) = (take(T * CH), take(T * (L + 1) * E));
    let ws = [
        Wt::f32(&[CH as u64], &take(CH)),
        Wt::f32(&[CH as u64], &take(CH)),
        Wt::f32(&[CH as u64], &take(CH)),
        Wt::f32(&[CH as u64, K as u64], &take(CH * K)),
    ];
    let mut st = HostState {
        per_seq: vec![take(H * CH), take(H * CH)],
    };
    let (want_x, want_h0, want_h1) = (take(T * CH), take(H * CH), take(H * CH));
    assert_eq!(at, g.len());
    let w: Vec<Option<&Wt>> = ws.iter().map(Some).collect();
    let ins = [fv(&[T, L, E], x.clone()), fv(&[T, (L + 1) * E], e.clone())];
    let out = eval(
        "ngram_gate",
        A,
        &ins,
        &w,
        Some(&mut st),
        &seqs(&[(3, 7), (2, 0)]),
    )
    .unwrap();
    let (shape, y) = f32_of(&out[0]);
    assert_eq!(shape, [T, L, E]);
    close(y, &want_x, 1e-4);
    close(&st.per_seq[0], &want_h0, 1e-4);
    close(&st.per_seq[1], &want_h1, 1e-4);
    assert!(eval("ngram_gate", A, &ins, &w, None, &seqs(&[(5, 0)])).is_err());
    let mut short = HostState {
        per_seq: vec![vec![0.0; H * CH - 1]],
    };
    assert!(
        eval(
            "ngram_gate",
            A,
            &ins,
            &w,
            Some(&mut short),
            &seqs(&[(5, 0)])
        )
        .is_err()
    );
}
