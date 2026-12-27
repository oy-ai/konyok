// SPDX-License-Identifier: Apache-2.0

//! B17d `hc_mix` kind lowrank (qwen4exp): no host reference, so the values are a golden. N07 re-spec (O): the
//! weights and the math are the q MSL's (`q_hc_pre`, `q_hc_pre_dn`, `q_hc_upmix`): norm[L*E], down[r, L*E],
//! up[L*E, r], inject[L, L*E]; mix = [gate (L*E) | post (L)]. B17d writes `fixtures/bricks/hc_mix_lowrank.bin`
//! from that MSL reference math (docs/m3-golden-provenance.md); the golden test also checks `hc_collapse` and
//! `hc_post` kind=lowrank on the golden mix.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn lowrank_shape_and_range() {
    let (t, l, e, r) = (3, 4, 8, 2);
    let w = [
        Wt::f32(&[32], &rnd(32, 29)),
        Wt::f32(&[r, 32], &rnd(r as usize * 32, 30)),
        Wt::f32(&[32, r], &rnd(32 * r as usize, 31)),
        Wt::f32(&[4, 32], &rnd(4 * 32, 32)),
    ];
    let out = run(
        "hc_mix",
        "kind=lowrank rank=2",
        &[fv(&[t, l, e], rnd(t * l * e, 33))],
        &[Some(&w[0]), Some(&w[1]), Some(&w[2]), Some(&w[3])],
    );
    let (shape, g) = f32_of(&out[0]);
    assert_eq!(shape, [t, l * e + l]);
    for row in g.chunks(l * e + l) {
        assert!(row[..l * e].iter().all(|v| *v > 0.0 && *v < 1.0));
        assert!(row[l * e..].iter().all(|v| *v > 0.0 && *v < 2.0));
    }
}

/// `fixtures/bricks/hc_mix_lowrank.bin` (format: docs/m3-golden-provenance.md).
fn golden() -> (Vec<usize>, f32, Vec<Vec<f32>>) {
    let p = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/bricks/hc_mix_lowrank.bin"
    );
    let b = std::fs::read(p).unwrap();
    assert_eq!(&b[..4], b"HCLR");
    let u = |i: usize| u32::from_le_bytes(b[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize;
    assert_eq!(u(0), 1);
    let (t, l, e, r) = (u(1), u(2), u(3), u(4));
    let eps = f32::from_le_bytes(b[24..28].try_into().unwrap());
    let (d, mut at) = (l * e, 28);
    let lens = [
        t * d,
        d,
        r * d,
        d * r,
        l * d,
        t * e,
        t * (d + l),
        t * e,
        t * d,
    ];
    let arrays = lens
        .iter()
        .map(|&n| {
            let v = b[at..at + 4 * n]
                .chunks(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            at += 4 * n;
            v
        })
        .collect();
    assert_eq!(at, b.len());
    (vec![t, l, e, r], eps, arrays)
}

fn max_err(got: &[f32], want: &[f32]) -> f32 {
    close(got, want, 1e-4);
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0, f32::max)
}

#[test]
fn lowrank_matches_golden() {
    let (dims, eps, a) = golden();
    let (t, l, e, r) = (dims[0], dims[1], dims[2], dims[3]);
    let d = (l * e) as u64;
    let (r64, l64) = (r as u64, l as u64);
    let w = [
        Wt::f32(&[d], &a[1]),
        Wt::f32(&[r64, d], &a[2]),
        Wt::f32(&[d, r64], &a[3]),
        Wt::f32(&[l64, d], &a[4]),
    ];
    let x = fv(&[t, l, e], a[0].clone());
    let out = run(
        "hc_mix",
        &format!("kind=lowrank rank={r} norm_eps={eps:e}"),
        std::slice::from_ref(&x),
        &[Some(&w[0]), Some(&w[1]), Some(&w[2]), Some(&w[3])],
    );
    let mix = f32_of(&out[0]).1.to_vec();
    let em = max_err(&mix, &a[6]);
    let m = l * e + l;
    let gold_mix = fv(&[t, m], a[6].clone());
    let cur = run(
        "hc_collapse",
        &format!("kind=lowrank norm_eps={eps:e}"),
        &[x.clone(), gold_mix.clone()],
        &[Some(&w[0])],
    );
    let ec = max_err(f32_of(&cur[0]).1, &a[7]);
    let post = run(
        "hc_post",
        "kind=lowrank",
        &[x.clone(), fv(&[t, e], a[5].clone()), gold_mix],
        &[],
    );
    let ep = max_err(f32_of(&post[0]).1, &a[8]);
    println!("max |err| vs golden: mix {em:e}, collapse {ec:e}, post {ep:e}");
    let out = run(
        "hc_mix",
        &format!("kind=lowrank rank={r} norm_eps={eps:e} post=false"),
        std::slice::from_ref(&x),
        &[Some(&w[0]), Some(&w[1]), Some(&w[2])],
    );
    let (shape, gate) = f32_of(&out[0]);
    assert_eq!(shape, [t, l * e]);
    let gold_gate: Vec<f32> = a[6]
        .chunks(m)
        .flat_map(|row| row[..l * e].to_vec())
        .collect();
    let eg = max_err(gate, &gold_gate);
    let cur = run(
        "hc_collapse",
        &format!("kind=lowrank norm_eps={eps:e}"),
        &[x, fv(&[t, l * e], gold_gate)],
        &[Some(&w[0])],
    );
    let ehc = max_err(f32_of(&cur[0]).1, &a[7]);
    println!("max |err| vs golden, head (post=false): gate {eg:e}, collapse {ehc:e}");
}
