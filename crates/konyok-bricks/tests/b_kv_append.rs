// SPDX-License-Identifier: Apache-2.0

//! B11 `kv_append`: the host `Kv` layout of `konyok_bricks` (per position: the key row, then the
//! value row), cut back to `pos0` first (a rewind), then the call's rows appended.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn kv_append_infer_accepts() {
    ok("kv_append", " | a T,2,4; a T,2,4 |  |  | kv");
    ok("kv_append", " | a T,2,4 |  |  | kv");
    ok("kv_append", "ver=true | a T,2,4; a T,2,4 | ids 1 |  | kv");
    ok("kv_append", "ver=false | a T,2,4 |  |  | kv");
}

#[test]
fn kv_append_infer_rejects() {
    for (a, i) in [
        ("share_kv=true", "a T,2,4; a T,2,4"),
        ("ver=1", "a T,2,4; a T,2,4"),
        ("", "a T,2,4; a T,2,3"),
        ("", "a T,8; a T,8"),
        ("", "a T,2,4; a T,2,4; a T,2,4"),
        ("", "ids T"),
        ("", ""),
    ] {
        no("kv_append", a, i);
    }
}

#[test]
fn kv_append_eval_matches_reference() {
    let (hk, d) = (2, 4);
    let row = hk * d;
    let (k, v) = (rnd(5 * row, 40), rnd(5 * row, 41));
    let old = rnd(3 * 2 * row, 42);
    let mut st = HostState {
        per_seq: vec![vec![], old.clone()],
    };
    let s = seqs(&[(3, 0), (2, 2)]);
    let out = eval(
        "kv_append",
        "",
        &[fv(&[5, hk, d], k.clone()), fv(&[5, hk, d], v.clone())],
        &[],
        Some(&mut st),
        &s,
    )
    .unwrap();
    assert!(out.is_empty());
    let kv =
        |r: usize, v: &[f32]| [&k[r * row..(r + 1) * row], &v[r * row..(r + 1) * row]].concat();
    let want0: Vec<f32> = (0..3).flat_map(|r| kv(r, &v)).collect();
    let want1: Vec<f32> = [old[..2 * 2 * row].to_vec(), kv(3, &v), kv(4, &v)].concat();
    assert_eq!(st.per_seq, vec![want0, want1]);
    let mut st = HostState {
        per_seq: vec![vec![]],
    };
    eval(
        "kv_append",
        "",
        &[fv(&[2, hk, d], k[..2 * row].to_vec())],
        &[],
        Some(&mut st),
        &seqs(&[(2, 0)]),
    )
    .unwrap();
    assert_eq!(
        st.per_seq[0],
        (0..2).flat_map(|r| kv(r, &k)).collect::<Vec<_>>()
    );
    let mut st = HostState {
        per_seq: vec![vec![]],
    };
    assert!(
        eval(
            "kv_append",
            "",
            &[fv(&[1, hk, d], k[..row].to_vec())],
            &[],
            Some(&mut st),
            &seqs(&[(1, 5)])
        )
        .is_err()
    );
    assert!(
        eval(
            "kv_append",
            "",
            &[fv(&[1, hk, d], k[..row].to_vec())],
            &[],
            None,
            &seqs(&[(1, 0)])
        )
        .is_err()
    );
}

/// M4-C0b: with `ver: true` the version is the rows held after the append, summed over the
/// call's sequences; the state is the same as without it.
#[test]
fn kv_append_eval_version() {
    let (hk, d) = (2, 4);
    let row = hk * d;
    let (k, v) = (rnd(5 * row, 50), rnd(5 * row, 51));
    let old = rnd(3 * 2 * row, 52);
    let s = seqs(&[(3, 0), (2, 2)]);
    let ins = [fv(&[5, hk, d], k), fv(&[5, hk, d], v)];
    let mut a = HostState {
        per_seq: vec![vec![], old.clone()],
    };
    let mut b = HostState {
        per_seq: vec![vec![], old],
    };
    let out = eval("kv_append", "ver=true", &ins, &[], Some(&mut a), &s).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(u32_of(&out[0]), (&[1usize][..], &[3u32 + 4][..]));
    assert!(
        eval("kv_append", "", &ins, &[], Some(&mut b), &s)
            .unwrap()
            .is_empty()
    );
    assert_eq!(a.per_seq, b.per_seq);
}
