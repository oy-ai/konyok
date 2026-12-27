// SPDX-License-Identifier: Apache-2.0

//! `markov_head` (O opset-1 amendment, DSpark / dflash): the Markov bias of a draft block, chained
//! per sequence: `logits_i += W2 · W1[prev_i]`, `prev_0` = the block's first token (the committed
//! last token), `prev_{i+1} = argmax logits_i` (lowest id on ties). Outputs (logits, drafts, feat =
//! W1[prev_i]). Oracle: ds:metal/dspark.rs:17-19, 502-510 at 4c1df10; llama.cpp fork
//! src/models/dflash.cpp:383-460 (`build_dspark_markov_head`, `bonus` = not sample_from_anchor).
//! The confidence head is separate nodes: sigmoid(linear(concat(h, feat))) (conf_proj optional).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn markov_head_infer_accepts() {
    ok(
        "markov_head",
        "rank=4 | a T,16; ids T | a T,16; ids T; a T,4 | w1 16,4; w2 16,4",
    );
    ok(
        "markov_head",
        "rank=8 bonus=true | a T,32; ids T | a T,32; ids T; a T,8 | w1 32,8; w2 32,8",
    );
}

#[test]
fn markov_head_infer_rejects() {
    for (a, i) in [
        ("", "a T,16; ids T"),
        ("rank=0", "a T,16; ids T"),
        ("rank=4 bonus=1", "a T,16; ids T"),
        ("rank=4 bogus=1", "a T,16; ids T"),
        ("rank=4", "a T,16"),
        ("rank=4", "a T,4,4; ids T"),
        ("rank=4", "ids T; a T,16"),
        ("rank=4", "a T,16; ids T; ids T"),
    ] {
        no("markov_head", a, i);
    }
}

/// The chain over each sequence of `rows` (first row = prev_0), as (logits, drafts, feat).
#[allow(
    clippy::too_many_arguments,
    reason = "the oracle mirrors the brick's inputs, weights and attrs one to one"
)]
fn oracle(
    lg: &[f32],
    ids: &[u32],
    w1: &[f32],
    w2: &[f32],
    v: usize,
    r: usize,
    sq: &[(usize, usize)],
    bonus: bool,
) -> (Vec<f32>, Vec<u32>, Vec<f32>) {
    let (mut out, mut dr, mut ft) = (
        lg.to_vec(),
        vec![0u32; ids.len()],
        vec![0f32; ids.len() * r],
    );
    let mut at = 0;
    for &(n, _) in sq {
        let mut prev = ids[at] as usize;
        for t in at..at + n {
            let e = &w1[prev * r..(prev + 1) * r];
            ft[t * r..(t + 1) * r].copy_from_slice(e);
            let row = &mut out[t * v..(t + 1) * v];
            let skip = bonus && t == at;
            if !skip {
                for (o, w) in row.iter_mut().zip(w2.chunks(r)) {
                    *o += w.iter().zip(e).map(|(a, b)| a * b).sum::<f32>();
                }
            }
            let best = (0..v).fold(0, |b, j| if row[j] > row[b] { j } else { b });
            dr[t] = best as u32;
            if !skip {
                prev = best;
            }
        }
        at += n;
    }
    (out, dr, ft)
}

#[test]
fn markov_head_chains_per_sequence() {
    let (v, r) = (16, 4);
    let (w1, w2) = (rnd(v * r, 3), rnd(v * r, 4));
    let lg = rnd(7 * v, 5);
    let ids = vec![9, 2, 2, 2, 5, 2, 2];
    let sq = [(4, 10), (3, 20)];
    for bonus in [false, true] {
        let attrs = format!("rank={r} bonus={bonus}");
        let (ww1, ww2) = (Wt::f32(&[16, 4], &w1), Wt::f32(&[16, 4], &w2));
        let got = eval(
            "markov_head",
            &attrs,
            &[fv(&[7, v], lg.clone()), uv(&[7], ids.clone())],
            &[Some(&ww1), Some(&ww2)],
            None,
            &seqs(&sq),
        )
        .unwrap();
        let (ol, od, of) = oracle(&lg, &ids, &w1, &w2, v, r, &sq, bonus);
        close(f32_of(&got[0]).1, &ol, 1e-6);
        assert_eq!(u32_of(&got[1]).1, &od[..]);
        assert_eq!(f32_of(&got[2]), (&[7, r][..], &of[..]));
        let h = fv(&[7, 8], rnd(56, 6));
        let cat = run("concat", "", &[h.clone(), got[2].clone()], &[]);
        let (cw, cb) = (rnd(12, 7), rnd(1, 8));
        let z = run(
            "linear",
            "out=1",
            &cat,
            &[Some(&Wt::f32(&[1, 12], &cw)), Some(&Wt::f32(&[1], &cb))],
        );
        let conf = run("act", "fn=sigmoid", &z, &[]);
        let hv = f32_of(&h).1;
        let want: Vec<f32> = (0..7)
            .map(|t| {
                let d: f32 = (0..8).map(|j| cw[j] * hv[t * 8 + j]).sum::<f32>()
                    + (0..r).map(|j| cw[8 + j] * of[t * r + j]).sum::<f32>();
                1.0 / (1.0 + (-(d + cb[0])).exp())
            })
            .collect();
        close(f32_of(&conf[0]).1, &want, 1e-5);
    }
    assert!(fails(
        "markov_head",
        "rank=4",
        &[fv(&[7, v], lg), uv(&[7], vec![99; 7])],
        &[Some(&Wt::f32(&[16, 4], &w1)), Some(&Wt::f32(&[16, 4], &w2))]
    ));
}
