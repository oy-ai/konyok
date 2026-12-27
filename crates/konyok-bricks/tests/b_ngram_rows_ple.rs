// SPDX-License-Identifier: Apache-2.0

//! B20b `ngram_rows` hash=ple against qwen4exp `ple.rs::rows_of`: `primes` are the per-head vocab sizes; a missing
//! predecessor or an EOS in the window reads as EOS for itself and everything before it.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

const ATTRS: &str = "hash=ple n=3 heads=2 primes=11,13,17,19 mult=1000003,998244353,12345 offs=0,11,24,41 rows=60 dim=4 eos=1";

#[test]
fn ngram_rows_ple_infer() {
    ok(
        "ngram_rows",
        "hash=ple n=3 heads=2 primes=11,13,17,19 mult=3,5,7 offs=0,11,24,41 rows=60 dim=4 eos=1 | ids T | a T,16 | table 60,4 | rows",
    );
    for (a, i) in [
        (
            "hash=ple n=3 heads=2 primes=11,13,17,19 mult=3,5,7 offs=0,11,24,41 rows=60 dim=4",
            "ids T",
        ),
        (
            "hash=ple n=3 heads=2 primes=11,13,17,19 mult=3,5,7 offs=0,11,24,41 rows=60 dim=4 eos=1 pad=0",
            "ids T",
        ),
        (
            "hash=ple n=3 heads=2 primes=11,13,17,19 mult=3,5,7 offs=0,11,24,41 rows=60 dim=4 eos=1 vocab=8",
            "ids T",
        ),
        (
            "hash=ple n=3 heads=2 primes=11,13,17,19 mult=3,5,7 offs=0,11,24,41 rows=60 dim=4 eos=-1",
            "ids T",
        ),
    ] {
        no("ngram_rows", a, i);
    }
}

#[test]
fn ngram_rows_ple_matches_reference() {
    let toks: Vec<u32> = vec![5, 2, 7, 1, 3, 4];
    let table = rnd(60 * 4, 91);
    let (primes, mult, offs, eos) = (
        [11u64, 13, 17, 19],
        [1_000_003u64, 998_244_353, 12_345],
        [0u64, 11, 24, 41],
        1i64,
    );
    let mut want = Vec::new();
    for p in 0..toks.len() {
        let mut ctx = [0i64; 3];
        ctx[0] = i64::from(toks[p]);
        let mut cut = false;
        for s in 1..3 {
            let t = if cut || p < s {
                -1
            } else {
                i64::from(toks[p - s])
            };
            cut = cut || t < 0 || t == eos;
            ctx[s] = if cut { eos } else { t };
        }
        for n in 2..=3usize {
            let mut mixed = (ctx[0] as u64).wrapping_mul(mult[0]);
            for j in 1..n {
                mixed ^= (ctx[j] as u64).wrapping_mul(mult[j]);
            }
            for g in 0..2 {
                let h = (n - 2) * 2 + g;
                let r = (mixed % primes[h] + offs[h]) as usize;
                want.extend_from_slice(&table[r * 4..(r + 1) * 4]);
            }
        }
    }
    let tw = Wt::f32(&[60, 4], &table);
    let mut st = HostState {
        per_seq: vec![vec![]],
    };
    let out = eval(
        "ngram_rows",
        ATTRS,
        &[uv(&[6], toks)],
        &[Some(&tw)],
        Some(&mut st),
        &seqs(&[(6, 0)]),
    )
    .unwrap();
    assert_eq!(f32_of(&out[0]), (&[6, 16][..], &want[..]));
}
