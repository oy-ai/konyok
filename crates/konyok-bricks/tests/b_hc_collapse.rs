// SPDX-License-Identifier: Apache-2.0

//! B17e `hc_collapse`: the pre-weighted sum of the streams (ds `hc_pre`), or one lane (layer 0).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn hc_collapse_infer_accepts() {
    ok("hc_collapse", " | a T,4,8; a T,24 | a T,8 | ");
    ok("hc_collapse", " | a T,4,8; a T,8 | a T,8 | ");
    ok("hc_collapse", "lane=0 | a T,4,8 | a T,8 | ");
    ok("hc_collapse", "lane=3 | a T,4,8 | a T,8 | ");
    ok(
        "hc_collapse",
        "kind=lowrank | a T,4,8; a T,36 | a T,8 | norm 32",
    );
    ok("hc_collapse", "lane=0 | a T,4,8; a T,24 | a T,8 | ");
    ok("hc_collapse", "lane=1 | a T,4,8; a T,8 | a T,8 | ");
    ok(
        "hc_collapse",
        "kind=lowrank | a T,4,8; a T,32 | a T,8 | norm 32",
    );
    ok(
        "hc_collapse",
        "kind=lowrank norm_eps=1e-5 | a T,4,8; a T,36 | a T,8 | norm 32",
    );
}

#[test]
fn hc_collapse_infer_rejects() {
    for (a, i) in [
        ("lane=4", "a T,4,8"),
        ("lane=-1", "a T,4,8"),
        ("lane=0", "a T,4,8; a T,10"),
        ("lane=0", "a T,4,8; a T,4,8"),
        ("kind=lowrank", "a T,4,8; a T,31"),
        ("", "a T,4,8"),
        ("", "a T,4,8; a T,10"),
        ("", "a T,4,8; a T,3,8"),
        ("", "a T,8; a T,24"),
        ("", "a T,4,8; ids T"),
        ("bogus=1", "a T,4,8; a T,24"),
        ("kind=lowrank", "a T,4,8; a T,24"),
        ("kind=lowrank lane=0", "a T,4,8"),
        ("kind=lowrank norm_eps=0", "a T,4,8; a T,36"),
        ("kind=indep", "a T,4,8; a T,8"),
        ("norm_eps=1e-6", "a T,4,8; a T,24"),
        ("", "a T,4,8; a T,36"),
    ] {
        no("hc_collapse", a, i);
    }
}

#[test]
fn hc_collapse_eval_matches_reference() {
    let (t, l, e) = (3, 4, 8);
    let (x, mix) = (rnd(t * l * e, 40), rnd(t * 24, 41));
    let mut want = vec![0f32; t * e];
    for r in 0..t {
        for h in 0..l {
            for i in 0..e {
                want[r * e + i] += mix[r * 24 + h] * x[(r * l + h) * e + i];
            }
        }
    }
    let got = run(
        "hc_collapse",
        "",
        &[fv(&[t, l, e], x.clone()), fv(&[t, 24], mix)],
        &[],
    );
    close(f32_of(&got[0]).1, &want, 1e-5);
    let lane: Vec<f32> = (0..t)
        .flat_map(|r| x[(r * l + 2) * e..(r * l + 3) * e].to_vec())
        .collect();
    let got = run("hc_collapse", "lane=2", &[fv(&[t, l, e], x.clone())], &[]);
    assert_eq!(f32_of(&got[0]), (&[t, e][..], &lane[..]));
    let got = run(
        "hc_collapse",
        "lane=2",
        &[fv(&[t, l, e], x), fv(&[t, 24], rnd(t * 24, 45))],
        &[],
    );
    assert_eq!(f32_of(&got[0]), (&[t, e][..], &lane[..]));
}

#[test]
fn hc_collapse_lowrank_matches_reference() {
    let (t, l, e) = (3, 4, 8);
    let (x, mix, norm) = (rnd(t * l * e, 42), rnd(t * 36, 43), rnd(l * e, 44));
    let mut want = vec![0f32; t * e];
    for r in 0..t {
        for s in 0..l {
            let xs = &x[(r * l + s) * e..(r * l + s + 1) * e];
            let inv = 1.0 / (xs.iter().map(|v| v * v).sum::<f32>() / e as f32 + 1e-6).sqrt();
            for i in 0..e {
                want[r * e + i] +=
                    xs[i] * inv * norm[s * e + i] * mix[r * 36 + s * e + i] / l as f32;
            }
        }
    }
    let got = run(
        "hc_collapse",
        "kind=lowrank",
        &[fv(&[t, l, e], x), fv(&[t, 36], mix)],
        &[Some(&Wt::f32(&[32], &norm))],
    );
    close(f32_of(&got[0]).1, &want, 1e-5);
}
