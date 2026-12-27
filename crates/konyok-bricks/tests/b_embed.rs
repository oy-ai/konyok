// SPDX-License-Identifier: Apache-2.0

//! B01 `embed`: reference `konyok_ops::reference::embedding`, times `scale`, per lane.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn embed_infer_accepts() {
    ok("embed", "vocab=50 dim=8 | ids T | a T,8 | table 50,8");
    ok(
        "embed",
        "vocab=50 dim=8 lanes=4 scale=2.5 | ids T | a T,4,8 | table 50,8",
    );
    ok(
        "embed",
        "vocab=7 dim=3 lanes=1 scale=1 | ids T | a T,3 | table 7,3",
    );
}

#[test]
fn embed_infer_rejects() {
    for (a, i) in [
        ("dim=8", "ids T"),
        ("vocab=50", "ids T"),
        ("vocab=0 dim=8", "ids T"),
        ("vocab=50 dim=0", "ids T"),
        ("vocab=50 dim=8 lanes=0", "ids T"),
        ("vocab=50 dim=8 scale=big", "ids T"),
        ("vocab=50 dim=8 foo=1", "ids T"),
        ("vocab=50 dim=8", "a T,8"),
        ("vocab=50 dim=8", "ids T; ids T"),
        ("vocab=50 dim=8", ""),
    ] {
        no("embed", a, i);
    }
}

#[test]
fn embed_eval_matches_reference() {
    let t = rnd(50 * 8, 1);
    let ids = vec![3u32, 0, 49, 7, 3];
    let mut want = vec![0.0; ids.len() * 8];
    konyok_ops::reference::embedding(&t, 8, &ids, &mut want).unwrap();
    for wt in [Wt::f32(&[50, 8], &t), Wt::f16(&[50, 8], &t)] {
        let mut want = vec![0.0; ids.len() * 8];
        konyok_ops::reference::embedding(&wt.vals(), 8, &ids, &mut want).unwrap();
        let out = run(
            "embed",
            "vocab=50 dim=8",
            &[uv(&[5], ids.clone())],
            &[Some(&wt)],
        );
        assert_eq!(out, vec![fv(&[5, 8], want)]);
    }
    let wt = Wt::f32(&[50, 8], &t);
    let out = run(
        "embed",
        "vocab=50 dim=8 lanes=2 scale=0.5",
        &[uv(&[5], ids.clone())],
        &[Some(&wt)],
    );
    let lanes: Vec<f32> = want
        .chunks(8)
        .flat_map(|r| [r, r].concat())
        .map(|v| v * 0.5)
        .collect();
    assert_eq!(out, vec![fv(&[5, 2, 8], lanes)]);
    assert!(fails(
        "embed",
        "vocab=50 dim=8",
        &[uv(&[1], vec![50])],
        &[Some(&wt)]
    ));
}
