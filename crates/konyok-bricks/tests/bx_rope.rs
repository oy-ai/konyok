// SPDX-License-Identifier: Apache-2.0

//! DB2 (BX-rope): attr `freqs: true` adds the required weight `freqs[n_rot/2]`; the angle of pair
//! `i` at position `p` is `p · theta^(−2i/n_rot) / freqs[i]`, in f64, then cos / sin in f32
//! (gemma4 `lib.rs::Rope::rows`). `freqs: false` is today's rope.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn rope_freqs_infer_accepts() {
    ok("rope", "freqs=true | a T,4,8 | a T,4,8 | freqs 4");
    ok(
        "rope",
        "freqs=true kind=normal n_rot=4 theta=1e6 | a T,2,8 | a T,2,8 | freqs 2",
    );
    ok("rope", "freqs=false | a T,4,8 | a T,4,8 | ");
}

#[test]
fn rope_freqs_infer_rejects() {
    for a in ["freqs=1", "freqs=x", "freqs=0.5"] {
        no("rope", a, "a T,4,8");
    }
}

/// Every head of `x [T,H,D]` rotated (`normal`: pairs `(2i, 2i+1)`, else `(i, i + n_rot/2)`).
fn want(
    x: &[f32],
    pos: &[usize],
    hd: (usize, usize),
    rot: (usize, bool, f64),
    ff: &[f32],
) -> Vec<f32> {
    let ((h, d), (n_rot, normal, theta)) = (hd, rot);
    let half = n_rot / 2;
    let mut y = x.to_vec();
    for (r, head) in y.chunks_mut(d).enumerate() {
        for (i, &fi) in ff.iter().enumerate() {
            let inv = theta.powf(-2.0 * i as f64 / n_rot as f64);
            let ang = pos[r / h] as f64 * inv / f64::from(fi);
            let (c, s) = (ang.cos() as f32, ang.sin() as f32);
            let (a, b) = if normal {
                (2 * i, 2 * i + 1)
            } else {
                (i, i + half)
            };
            let (x0, x1) = (head[a], head[b]);
            head[a] = x0 * c - x1 * s;
            head[b] = x0 * s + x1 * c;
        }
    }
    y
}

#[test]
fn rope_freqs_eval_matches_reference() {
    let (t, h, d) = (5, 2, 8);
    let x = rnd(t * h * d, 61);
    let s = seqs(&[(3, 7), (2, 0)]);
    let pos = [7, 8, 9, 0, 1];
    for (a, rot) in [
        ("freqs=true", (8, false, 1e4)),
        ("freqs=true kind=normal n_rot=4 theta=1e6", (4, true, 1e6)),
    ] {
        let ff: Vec<f32> = (0..rot.0 / 2).map(|i| 1.0 + 0.75 * i as f32).collect();
        let fw = Wt::f32(&[ff.len() as u64], &ff);
        let ins = [fv(&[t, h, d], x.clone())];
        let out = eval("rope", a, &ins, &[Some(&fw)], None, &s).unwrap();
        let (shape, y) = f32_of(&out[0]);
        assert_eq!(shape, [t, h, d]);
        close(y, &want(&x, &pos, (h, d), rot, &ff), 1e-5);
        assert!(eval("rope", a, &ins, &[None], None, &s).is_err());
    }
}
