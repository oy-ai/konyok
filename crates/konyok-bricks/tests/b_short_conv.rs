// SPDX-License-Identifier: Apache-2.0

//! B13 `short_conv`: reference `konyok_gdn::reference::short_conv` per sequence over the window in the
//! first `(taps−1)·C` values of the `Recurrent` state, then `act`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_gdn::reference::short_conv;

#[test]
fn short_conv_infer_accepts() {
    ok("short_conv", "taps=4 | a T,8 | a T,8 | k 8,4 | rec");
    ok(
        "short_conv",
        "taps=2 act=silu | a T,3 | a T,3 | k 3,2 | rec",
    );
    ok(
        "short_conv",
        "taps=4 act=none | a T,8 | a T,8 | k 8,4 | rec",
    );
}

#[test]
fn short_conv_infer_rejects() {
    for (a, i) in [
        ("", "a T,8"),
        ("taps=1", "a T,8"),
        ("taps=65", "a T,8"),
        ("taps=4 act=gelu", "a T,8"),
        ("taps=4 bias=true", "a T,8"),
        ("taps=4", "a T,2,4"),
        ("taps=4", "ids T"),
        ("taps=4", "a T,8; a T,8"),
    ] {
        no("short_conv", a, i);
    }
}

#[test]
fn short_conv_eval_matches_reference() {
    let (c, taps, cells) = (8, 4, 5);
    let win = (taps - 1) * c;
    let x = rnd(5 * c, 48);
    let k = Wt::f32(&[8, 4], &rnd(c * taps, 49));
    let (w0, w1, tail) = (vec![0.0; win], rnd(win, 50), rnd(cells, 51));
    let s = seqs(&[(3, 0), (2, 9)]);
    for act in ["none", "silu"] {
        let mut st = HostState {
            per_seq: vec![
                [w0.clone(), tail.clone()].concat(),
                [w1.clone(), tail.clone()].concat(),
            ],
        };
        let out = eval(
            "short_conv",
            &format!("taps=4 act={act}"),
            &[fv(&[5, c], x.clone())],
            &[Some(&k)],
            Some(&mut st),
            &s,
        )
        .unwrap();
        let (y0, n0) = short_conv(1, 3, c, taps, &x[..3 * c], &w0, &k.vals()).unwrap();
        let (y1, n1) = short_conv(1, 2, c, taps, &x[3 * c..], &w1, &k.vals()).unwrap();
        let mut y = [y0, y1].concat();
        if act == "silu" {
            konyok_ops::reference::silu(&mut y);
        }
        assert_eq!(out, vec![fv(&[5, c], y)], "{act}");
        assert_eq!(
            st.per_seq,
            vec![[n0, tail.clone()].concat(), [n1, tail.clone()].concat()],
            "{act}"
        );
    }
}
