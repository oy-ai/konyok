// SPDX-License-Identifier: Apache-2.0

//! B20c `ngram_gate` against deepseek41 `engram` (model.rs): per stream, gate = sigmoid(sign * sqrt(max(|s|, 1e-6))) with
//! s = sum(rms(x) * rms(key) * g) / sqrt(E); x += value * gate, the value being the last row of `e`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn ngram_gate_infer_accepts() {
    ok("ngram_gate", "eps=1e-6 | a T,4,8; a T,40 | a T,4,8 | g 4,8");
    ok("ngram_gate", " | a T,4,8; a T,40 | a T,4,8 | g 4,8");
}

#[test]
fn ngram_gate_infer_rejects() {
    for (a, i) in [
        ("eps=0", "a T,4,8; a T,40"),
        ("", "a T,4,8; a T,32"),
        ("", "a T,4,8"),
        ("", "a T,8; a T,16"),
        ("", "a T,4,8; ids T"),
        ("taps=4", "a T,4,8; a T,40"),
        ("kind=other", "a T,4,8; a T,40"),
        ("bogus=1", "a T,4,8; a T,40"),
    ] {
        no("ngram_gate", a, i);
    }
}

#[test]
fn ngram_gate_matches_reference() {
    let (t, l, e) = (3, 4, 8);
    let (x, ev, g) = (
        rnd(t * l * e, 100),
        rnd(t * (l + 1) * e, 101),
        rnd(l * e, 102),
    );
    let rms = |v: &[f32]| -> Vec<f32> {
        let inv = 1.0 / (v.iter().map(|a| a * a).sum::<f32>() / v.len() as f32 + 1e-6).sqrt();
        v.iter().map(|a| a * inv).collect()
    };
    let mut want = x.clone();
    for r in 0..t {
        let kv = &ev[r * (l + 1) * e..(r + 1) * (l + 1) * e];
        for h in 0..l {
            let (xn, kn) = (
                rms(&x[(r * l + h) * e..(r * l + h + 1) * e]),
                rms(&kv[h * e..(h + 1) * e]),
            );
            let s: f64 = (0..e)
                .map(|i| f64::from(xn[i] * kn[i] * g[h * e + i]))
                .sum();
            let dotv = s as f32 / (e as f32).sqrt();
            let gate = 1.0 / (1.0 + (-(dotv.abs().max(1e-6).sqrt() * dotv.signum())).exp());
            for i in 0..e {
                want[(r * l + h) * e + i] += kv[l * e + i] * gate;
            }
        }
    }
    let got = run(
        "ngram_gate",
        "eps=1e-6",
        &[fv(&[t, l, e], x), fv(&[t, (l + 1) * e], ev)],
        &[Some(&Wt::f32(&[4, 8], &g))],
    );
    close(f32_of(&got[0]).1, &want, 1e-4);
}

/// Media rows (CFIX2 follow-up): the old engine skipped Engram at image rows (embedding rows, token -1), so `x` passes
/// unchanged there; the other rows are the plain gate. Without a media row the output is byte-identical to the two-input form.
#[test]
fn ngram_gate_media_rows_pass_unchanged() {
    ok(
        "ngram_gate",
        "media_token=7 | a T,4,8; a T,40; ids T | a T,4,8 | g 4,8",
    );
    for (a, i) in [
        ("", "a T,4,8; a T,40; ids T"),
        ("media_token=7", "a T,4,8; a T,40"),
        ("media_token=7", "a T,4,8; a T,40; a T,40"),
        ("media_token=7", "a T,4,8; a T,40; ids T,2"),
        ("media_token=7", "a T,4,8; ids T; a T,40"),
        ("media_token=-1", "a T,4,8; a T,40; ids T"),
        ("kind=conv taps=4 media_token=7", "a T,4,8; a T,40; ids T"),
    ] {
        no("ngram_gate", a, i);
    }
    let (t, l, e) = (5, 4, 8);
    let (x, ev, g) = (
        rnd(t * l * e, 100),
        rnd(t * (l + 1) * e, 101),
        rnd(l * e, 102),
    );
    let gw = Wt::f32(&[4, 8], &g);
    let plain = |x: &[f32], ev: &[f32]| {
        f32_of(
            &run(
                "ngram_gate",
                "eps=1e-6",
                &[
                    fv(&[t, l, e], x.to_vec()),
                    fv(&[t, (l + 1) * e], ev.to_vec()),
                ],
                &[Some(&gw)],
            )[0],
        )
        .1
        .to_vec()
    };
    let gated = |ids: Vec<u32>| {
        f32_of(
            &run(
                "ngram_gate",
                "eps=1e-6 media_token=7",
                &[
                    fv(&[t, l, e], x.clone()),
                    fv(&[t, (l + 1) * e], ev.clone()),
                    uv(&[t], ids),
                ],
                &[Some(&gw)],
            )[0],
        )
        .1
        .to_vec()
    };
    let want = plain(&x, &ev);
    assert_eq!(gated(vec![1, 2, 3, 4, 5]), want);
    let got = gated(vec![1, 7, 7, 4, 7]);
    let row = l * e;
    for r in 0..t {
        let media = [1, 2, 4].contains(&r);
        let (g, w, x0) = (
            &got[r * row..(r + 1) * row],
            &want[r * row..(r + 1) * row],
            &x[r * row..(r + 1) * row],
        );
        assert_eq!(g, if media { x0 } else { w }, "row {r}");
    }
}
