// SPDX-License-Identifier: Apache-2.0

//! B20a `ngram_rows` hash=engram against deepseek41 `engram_ids` (model.rs) plus the row gather: token map (blocked
//! tokens read as the pad), rolling xor of `token * mult`, `% prime + off` per column; the token history is the
//! `Rows` state (ids as f32).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

const ATTRS: &str = "n=3 heads=2 primes=11,13,17,19 mult=1000003,998244353,12345 offs=0,11,24,41 rows=60 dim=4 vocab=8 pad=0";

#[test]
fn ngram_rows_infer_accepts() {
    ok(
        "ngram_rows",
        "n=3 heads=2 primes=11,13,17,19 mult=3,5,7 offs=0,11,24,41 rows=60 dim=4 | ids T | a T,16 | table 60,4 | rows",
    );
    ok(
        "ngram_rows",
        "n=3 heads=2 primes=11,13,17,19 mult=1000003,998244353,12345 offs=0,11,24,41 rows=60 dim=4 vocab=8 pad=0 | ids T | a T,16 | table 60,4; map? 8 | rows",
    );
    ok(
        "ngram_rows",
        "n=2 heads=2 primes=7,9 mult=3,5 offs=0,7 rows=16 dim=2 pad=3 | ids T | a T,4 | table 16,2 | rows",
    );
}

#[test]
fn ngram_rows_infer_rejects() {
    let base = "n=3 heads=2 primes=11,13,17,19 mult=3,5,7 offs=0,11,24,41 rows=60 dim=4";
    for (a, i) in [
        ("n=1 heads=2 primes=11 mult=3 offs=0 rows=60 dim=4", "ids T"),
        (
            "n=3 heads=2 primes=11,13,17 mult=3,5,7 offs=0,11,24,41 rows=60 dim=4",
            "ids T",
        ),
        (
            "n=3 heads=2 primes=11,13,17,19 mult=3,5 offs=0,11,24,41 rows=60 dim=4",
            "ids T",
        ),
        (
            "n=3 heads=2 primes=11,13,17,19 mult=3,5,7 offs=0,11,24 rows=60 dim=4",
            "ids T",
        ),
        (
            "n=3 heads=0 primes= mult=3,5,7 offs= rows=60 dim=4",
            "ids T",
        ),
        (
            "n=3 heads=2 primes=11,13,17,19 mult=3,5,7 offs=0,11,24,41 dim=4",
            "ids T",
        ),
        (
            "n=3 heads=2 primes=11,13,17,19 mult=3,5,7 offs=0,11,24,41 rows=60",
            "ids T",
        ),
        (
            "n=3 heads=2 primes=11,13,17,19 mult=3,5,7 offs=0,11,24,41 rows=60 dim=4 hash=ple",
            "ids T",
        ),
        (
            "n=3 heads=2 primes=11,13,17,19 mult=3,5,7 offs=0,11,24,41 rows=60 dim=4 hash=other",
            "ids T",
        ),
        (
            "n=3 heads=2 primes=11,13,17,19 mult=3,5,7 offs=0,11,24,41 rows=60 dim=4 eos=1",
            "ids T",
        ),
        (base, "a T,4"),
        (base, "ids T; ids T"),
        (base, ""),
    ] {
        no("ngram_rows", a, i);
    }
}

fn oracle(toks: &[u32], map: &[f32], table: &[f32]) -> Vec<f32> {
    let (n, heads, d) = (3usize, 2usize, 4usize);
    let (primes, mult, offs) = (
        [11u64, 13, 17, 19],
        [1_000_003u64, 998_244_353, 12_345],
        [0u64, 11, 24, 41],
    );
    let cid = |t: u32| map.get(t as usize).map_or(-1, |&m| m as i64);
    let pad = map[0] as u64;
    let mut out = Vec::new();
    for pos in 0..toks.len() {
        let (mut t, mut blocked) = (vec![0u64; n], false);
        for s in 0..n {
            let c = if pos < s { -1 } else { cid(toks[pos - s]) };
            blocked |= c < 0;
            t[s] = if blocked { pad } else { c as u64 };
        }
        let mut rolling = t[0].wrapping_mul(mult[0]);
        for o in 1..n {
            rolling ^= t[o].wrapping_mul(mult[o]);
            for hh in 0..heads {
                let col = (o - 1) * heads + hh;
                let r = (rolling % primes[col] + offs[col]) as usize;
                out.extend_from_slice(&table[r * d..(r + 1) * d]);
            }
        }
    }
    out
}

#[test]
fn ngram_rows_matches_reference() {
    let toks: Vec<u32> = vec![5, 2, 7, 3, 1, 4];
    let map = [7.0, 1.0, 2.0, -1.0, 4.0, 5.0, 6.0, 3.0];
    let table = rnd(60 * 4, 90);
    let (tw, mw) = (Wt::f32(&[60, 4], &table), Wt::f32(&[8], &map));
    let w = [Some(&tw), Some(&mw)];
    let want = oracle(&toks, &map, &table);
    let mut st = HostState {
        per_seq: vec![vec![]],
    };
    let out = eval(
        "ngram_rows",
        ATTRS,
        &[uv(&[6], toks.clone())],
        &w,
        Some(&mut st),
        &seqs(&[(6, 0)]),
    )
    .unwrap();
    assert_eq!(f32_of(&out[0]), (&[6, 16][..], &want[..]));
    assert_eq!(
        st.per_seq[0],
        toks.iter().map(|&t| t as f32).collect::<Vec<_>>()
    );
    let mut st = HostState {
        per_seq: vec![vec![]],
    };
    eval(
        "ngram_rows",
        ATTRS,
        &[uv(&[4], toks[..4].to_vec())],
        &w,
        Some(&mut st),
        &seqs(&[(4, 0)]),
    )
    .unwrap();
    let out = eval(
        "ngram_rows",
        ATTRS,
        &[uv(&[2], toks[4..].to_vec())],
        &w,
        Some(&mut st),
        &seqs(&[(2, 4)]),
    )
    .unwrap();
    assert_eq!(f32_of(&out[0]), (&[2, 16][..], &want[4 * 16..]));
    let mut st = HostState {
        per_seq: vec![vec![]],
    };
    assert!(
        eval(
            "ngram_rows",
            ATTRS,
            &[uv(&[1], vec![1])],
            &w,
            Some(&mut st),
            &seqs(&[(1, 3)])
        )
        .is_err()
    );
    assert!(
        eval(
            "ngram_rows",
            ATTRS,
            &[uv(&[1], vec![1])],
            &w,
            None,
            &seqs(&[(1, 0)])
        )
        .is_err()
    );
}

/// The token map as attr `map` (deepseek41 keeps it in metadata, `engram.token_map`): the same
/// rows as the `map` weight; refused with `vocab` and for ple.
#[test]
fn ngram_rows_map_attr() {
    let base =
        "n=3 heads=2 primes=11,13,17,19 mult=1000003,998244353,12345 offs=0,11,24,41 rows=60 dim=4";
    let attrs = format!("{base} pad=0 map=7,1,2,-1,4,5,6,3");
    ok(
        "ngram_rows",
        &format!("{attrs} | ids T | a T,16 | table 60,4 | rows"),
    );
    no("ngram_rows", &format!("{attrs} vocab=8"), "ids T");
    no(
        "ngram_rows",
        &format!("{base} map=1,2 hash=ple eos=1"),
        "ids T",
    );
    no("ngram_rows", &format!("{base} map=1,-2"), "ids T");
    let toks: Vec<u32> = vec![5, 2, 7, 3, 1, 4];
    let map = [7.0, 1.0, 2.0, -1.0, 4.0, 5.0, 6.0, 3.0];
    let table = rnd(60 * 4, 90);
    let tw = Wt::f32(&[60, 4], &table);
    let mut st = HostState {
        per_seq: vec![vec![]],
    };
    let out = eval(
        "ngram_rows",
        &attrs,
        &[uv(&[6], toks.clone())],
        &[Some(&tw)],
        Some(&mut st),
        &seqs(&[(6, 0)]),
    )
    .unwrap();
    assert_eq!(
        f32_of(&out[0]),
        (&[6, 16][..], &oracle(&toks, &map, &table)[..])
    );
}

/// Port of the old engine's `engram_ids` + row gather (ds:model.rs 376-416 / 427-428 at 4c1df10) over `i32` tokens:
/// an image block ran as embedding rows with token -1 (`Engine::forward_embd`), so those positions are dead history
/// and have no rows of their own (`None`).
fn engine(toks: &[i32], map: &[f32], table: &[f32]) -> Vec<Option<Vec<f32>>> {
    let (n, heads, d) = (3usize, 2usize, 4usize);
    let (primes, mult, offs) = (
        [11u64, 13, 17, 19],
        [1_000_003u64, 998_244_353, 12_345],
        [0u64, 11, 24, 41],
    );
    let cid = |t: i32| {
        if t < 0 || t as usize >= map.len() {
            -1
        } else {
            map[t as usize] as i64
        }
    };
    let pad = map[0] as u64;
    (0..toks.len())
        .map(|pos| {
            if toks[pos] < 0 {
                return None;
            }
            let (mut t, mut blocked) = (vec![0u64; n], false);
            for s in 0..n {
                let c = if pos < s { -1 } else { cid(toks[pos - s]) };
                blocked |= c < 0;
                t[s] = if blocked { pad } else { c as u64 };
            }
            let mut rolling = t[0].wrapping_mul(mult[0]);
            let mut out = Vec::new();
            for o in 1..n {
                rolling ^= t[o].wrapping_mul(mult[o]);
                for hh in 0..heads {
                    let col = (o - 1) * heads + hh;
                    let r = (rolling % primes[col] + offs[col]) as usize;
                    out.extend_from_slice(&table[r * d..(r + 1) * d]);
                }
            }
            Some(out)
        })
        .collect()
}

/// Media rows (CFIX2 follow-up): with `media_token` the placeholder rows are dead history (as the engine's token -1) and
/// have no rows; every other row equals the engine's. The placeholder is mapped to a live row (like deepseek41's
/// 129264 -> 99076), so a brick that hashed it would differ. Text-only input is byte-identical to no `media_token`.
#[test]
fn ngram_rows_media_rows_are_dead_history() {
    const MEDIA: u32 = 6;
    let map = [7.0, 1.0, 2.0, -1.0, 4.0, 5.0, 6.0, 3.0];
    let table = rnd(60 * 4, 90);
    let tw = Wt::f32(&[60, 4], &table);
    let attrs = format!("{ATTRS} media_token={MEDIA}");
    let mw = Wt::f32(&[8], &map);
    let w = [Some(&tw), Some(&mw)];
    let go = |attrs: &str, toks: &[u32], split: &[usize]| -> Vec<f32> {
        let mut st = HostState {
            per_seq: vec![vec![]],
        };
        let (mut out, mut at) = (Vec::new(), 0);
        for &len in split {
            let o = eval(
                "ngram_rows",
                attrs,
                &[uv(&[len], toks[at..at + len].to_vec())],
                &w,
                Some(&mut st),
                &seqs(&[(len, at)]),
            )
            .unwrap();
            out.extend_from_slice(f32_of(&o[0]).1);
            at += len;
        }
        assert_eq!(
            st.per_seq[0],
            toks.iter().map(|&t| t as f32).collect::<Vec<_>>()
        );
        out
    };
    let toks: Vec<u32> = vec![5, 2, MEDIA, MEDIA, MEDIA, MEDIA, 1, 4, 7, 3];
    let eng_toks: Vec<i32> = toks
        .iter()
        .map(|&t| if t == MEDIA { -1 } else { t as i32 })
        .collect();
    let want: Vec<f32> = engine(&eng_toks, &map, &table)
        .into_iter()
        .flat_map(|r| r.unwrap_or(vec![0.0; 16]))
        .collect();
    for split in [&[10][..], &[4, 3, 3], &[1; 10]] {
        assert_eq!(go(&attrs, &toks, split), want, "split {split:?}");
    }
    assert_ne!(go(ATTRS, &toks, &[10]), want);
    let text: Vec<u32> = vec![5, 2, 7, 3, 1, 4, 0, 7];
    assert_eq!(go(&attrs, &text, &[8]), go(ATTRS, &text, &[8]));
}

#[test]
fn ngram_rows_media_token_attr() {
    let base = "n=3 heads=2 primes=11,13,17,19 mult=3,5,7 offs=0,11,24,41 rows=60 dim=4";
    ok(
        "ngram_rows",
        &format!("{base} media_token=129264 | ids T | a T,16 | table 60,4 | rows"),
    );
    no("ngram_rows", &format!("{base} media_token=-1"), "ids T");
    no(
        "ngram_rows",
        &format!("{base} media_token=4294967296"),
        "ids T",
    );
    no(
        "ngram_rows",
        &format!("{base} hash=ple eos=1 media_token=5"),
        "ids T",
    );
}
