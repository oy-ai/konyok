// SPDX-License-Identifier: Apache-2.0

//! DB2 (BX-attend): attr `window` N ≥ 1 = `mask: window:N` (`MaskSpec { causal, sliding_window:
//! Some(N) }`), so the window can be an hparam; with `mask: none` or `mask: window:N` it is refused.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn attend_window_infer_accepts() {
    ok("attend", "window=8 | a T,4,8 | a T,4,8 | sinks? 4 | kv");
    ok(
        "attend",
        "mask=causal window=1 scale=0.5 | a T,2,16 | a T,2,16 | sinks? 2 | kv",
    );
}

#[test]
fn attend_window_infer_rejects() {
    for a in [
        "window=0",
        "window=-3",
        "window=1.5",
        "window=x",
        "window=true",
        "mask=none window=4",
        "mask=window:4 window=4",
    ] {
        no("attend", a, "a T,4,8");
    }
}

#[test]
fn attend_window_eval_is_the_sliding_mask() {
    let (h, hk, d) = (4, 2, 8);
    let row = hk * d;
    let s = seqs(&[(3, 0), (3, 4)]);
    let kv = |n: usize, seed| {
        let (k, v) = (rnd(n * row, seed), rnd(n * row, seed + 1));
        (0..n)
            .flat_map(|p| [&k[p * row..][..row], &v[p * row..][..row]].concat())
            .collect::<Vec<f32>>()
    };
    let mut st = HostState {
        per_seq: vec![kv(3, 51), kv(7, 53)],
    };
    let q = [fv(&[6, h, d], rnd(6 * h * d, 50))];
    let mut go = |a: &str| eval("attend", a, &q, &[None], Some(&mut st), &s);
    for (a, want) in [
        ("window=2", "mask=window:2"),
        (
            "mask=causal window=3 scale=0.25",
            "mask=window:3 scale=0.25",
        ),
    ] {
        assert_eq!(go(a).unwrap(), go(want).unwrap(), "{a}");
    }
    assert_ne!(go("window=2").unwrap(), go("").unwrap());
    assert!(go("mask=none window=2").is_err());
}
