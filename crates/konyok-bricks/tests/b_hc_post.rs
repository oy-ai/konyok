// SPDX-License-Identifier: Apache-2.0

//! B17f `hc_post`: the new streams from the block output (ds `hc_post`: post and comb; hy4: post only).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn hc_post_infer_accepts() {
    ok("hc_post", " | a T,4,8; a T,8; a T,24 | a T,4,8 | ");
    ok("hc_post", " | a T,4,8; a T,8; a T,8 | a T,4,8 | ");
    ok(
        "hc_post",
        "kind=lowrank | a T,4,8; a T,8; a T,36 | a T,4,8 | ",
    );
}

#[test]
fn hc_post_infer_rejects() {
    for (a, i) in [
        ("", "a T,4,8; a T,9; a T,24"),
        ("", "a T,4,8; a T,8; a T,10"),
        ("", "a T,4,8; a T,8"),
        ("", "a T,4,8; a T,4,8; a T,24"),
        ("", "a T,4,8; ids T; a T,24"),
        ("", "a T,8; a T,8; a T,24"),
        ("kind=indep", "a T,4,8; a T,8; a T,8"),
        ("kind=lowrank", "a T,4,8; a T,8; a T,8"),
        ("kind=lowrank", "a T,4,8; a T,8; a T,32"),
        ("", "a T,4,8; a T,8; a T,36"),
    ] {
        no("hc_post", a, i);
    }
}

#[test]
fn hc_post_eval_matches_reference() {
    let (t, l, e) = (3, 4, 8);
    let (x, y) = (rnd(t * l * e, 50), rnd(t * e, 51));
    for (m, indep) in [(24, false), (8, true)] {
        let mix = rnd(t * m, 52);
        let mut want = vec![0f32; t * l * e];
        for r in 0..t {
            let (post, comb) = (
                &mix[r * m + l..r * m + 2 * l],
                &mix[r * m + 2 * l..(r + 1) * m],
            );
            for d in 0..l {
                for i in 0..e {
                    let mut v = post[d] * y[r * e + i];
                    if indep {
                        v += x[(r * l + d) * e + i];
                    } else {
                        for s in 0..l {
                            v += comb[d + l * s] * x[(r * l + s) * e + i];
                        }
                    }
                    want[(r * l + d) * e + i] = v;
                }
            }
        }
        let got = run(
            "hc_post",
            "",
            &[
                fv(&[t, l, e], x.clone()),
                fv(&[t, e], y.clone()),
                fv(&[t, m], mix),
            ],
            &[],
        );
        close(f32_of(&got[0]).1, &want, 1e-5);
    }
}

#[test]
fn hc_post_lowrank_matches_reference() {
    let (t, l, e) = (3, 4, 8);
    let (x, y, mix) = (rnd(t * l * e, 53), rnd(t * e, 54), rnd(t * 36, 55));
    let want: Vec<f32> = (0..t * l * e)
        .map(|k| {
            let (r, d, i) = (k / (l * e), k / e % l, k % e);
            x[k] + y[r * e + i] * mix[r * 36 + 32 + d]
        })
        .collect();
    let got = run(
        "hc_post",
        "kind=lowrank",
        &[fv(&[t, l, e], x), fv(&[t, e], y), fv(&[t, 36], mix)],
        &[],
    );
    close(f32_of(&got[0]).1, &want, 1e-5);
}
