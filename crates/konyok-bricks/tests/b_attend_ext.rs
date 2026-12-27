// SPDX-License-Identifier: Apache-2.0

//! B12x `attend` M3 modelling: `mask` is causal | none (a sliding window is M2b's `window` attr), `idx` restricts a query
//! row to the key rows it picked (host idx value u32 [T, 1+K]: count, rows ascending, u32::MAX padding), `sinks` is the
//! optional weight, and an optional trailing version input `ids[1]` (from `kv_append`) is accepted and ignored by the host.
//! Oracle: plain softmax attention over the host `Kv` state.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

const MAX: u32 = u32::MAX;

#[test]
fn attend_ext_infer_accepts() {
    ok("attend", "mask=none | a T,4,8 | a T,4,8 | sinks? 4 | kv");
    ok("attend", " | a T,4,8; idx T,3 | a T,4,8 | sinks? 4 | kv");
    ok("attend", " | a T,4,8; ids 1 | a T,4,8 | sinks? 4 | kv");
    ok(
        "attend",
        "mask=none | a T,4,8; idx T,3; ids 1 | a T,4,8 | sinks? 4 | kv",
    );
}

#[test]
fn attend_ext_infer_rejects() {
    for (a, i) in [
        ("block=2", "a T,4,8"),
        ("", "a T,4,8; a T,3"),
        ("", "a T,4,8; ids T"),
        ("", "a T,4,8; ids 2"),
        ("", "a T,4,8; ids 1; idx T,3"),
        ("", "a T,4,8; idx T,3; idx T,3"),
        ("", "idx T,3"),
        ("scale=0", "a T,4,8; idx T,3"),
    ] {
        no("attend", a, i);
    }
}

#[test]
fn attend_ext_matches_reference() {
    let (h, hk, d, rows, pos0) = (4usize, 2usize, 4usize, 3usize, 2usize);
    let n = pos0 + rows;
    let (q, kv, sinks) = (
        rnd(rows * h * d, 130),
        rnd(n * 2 * hk * d, 131),
        rnd(h, 132),
    );
    let idx = [2, 0, 3, 1, 1, MAX, 2, 2, 4];
    let sw = Wt::f32(&[4], &sinks);
    for (attrs, picks, with_sinks) in [
        ("mask=none", false, true),
        ("", true, false),
        ("mask=none", true, true),
    ] {
        let mut want = vec![0f32; rows * h * d];
        for i in 0..rows {
            let p = pos0 + i;
            let picked =
                |j: usize| idx[i * 3 + 1..i * 3 + 1 + idx[i * 3] as usize].contains(&(j as u32));
            for hh in 0..h {
                let kh = hh / (h / hk);
                let q = &q[(i * h + hh) * d..(i * h + hh + 1) * d];
                let keys: Vec<usize> = (0..n)
                    .filter(|&j| (attrs == "mask=none" || j <= p) && (!picks || picked(j)))
                    .collect();
                let at = |j: usize, v: usize| &kv[j * 2 * hk * d + v * hk * d + kh * d..][..d];
                let sc: Vec<f32> = keys
                    .iter()
                    .map(|&j| {
                        q.iter().zip(at(j, 0)).map(|(a, b)| a * b).sum::<f32>() / (d as f32).sqrt()
                    })
                    .collect();
                let sink = if with_sinks {
                    sinks[hh]
                } else {
                    f32::NEG_INFINITY
                };
                let mx = sc.iter().copied().fold(sink, f32::max);
                let z: f32 = sc.iter().map(|s| (s - mx).exp()).sum::<f32>() + (sink - mx).exp();
                for (s, &j) in sc.iter().zip(&keys) {
                    for c in 0..d {
                        want[(i * h + hh) * d + c] += (s - mx).exp() / z * at(j, 1)[c];
                    }
                }
            }
        }
        let mut ins = vec![fv(&[rows, h, d], q.clone())];
        if picks {
            ins.push(uv(&[rows, 3], idx.to_vec()));
        }
        let mut st = HostState {
            per_seq: vec![kv.clone()],
        };
        let w = [with_sinks.then_some(&sw)];
        let got = eval(
            "attend",
            attrs,
            &ins,
            &w,
            Some(&mut st),
            &seqs(&[(rows, pos0)]),
        )
        .unwrap();
        close(f32_of(&got[0]).1, &want, 1e-5);
    }
}

/// B12x idx granularity (`block`, default 1): an idx row lists blocks of `block` key positions (index rows: 1; candidate
/// picks: `cand_bs`; QSA pools: `pool`). As q_attn (q:metal/msl.rs, `sel` / `kpool`): of the keys a row sees (`nk`), a key
/// in a complete block (`j < nk / block * block`) is used only if its block is listed; a count of 0 restricts nothing
/// (ds's empty cand_sel row).
#[test]
fn attend_ext_block_infer() {
    ok(
        "attend",
        "block=4 | a T,4,8; idx T,2 | a T,4,8 | sinks? 4 | kv",
    );
    ok(
        "attend",
        "window=8 block=2 | a T,4,8; idx T,3; ids 1 | a T,4,8 | sinks? 4 | kv",
    );
    for (a, i) in [
        ("block=0", "a T,4,8; idx T,3"),
        ("block=x", "a T,4,8; idx T,3"),
        ("", "a T,4,8; idx T,3; ids 1; ids 1"),
        ("", "a T,4,8; idx 3"),
    ] {
        no("attend", a, i);
    }
}

#[test]
fn attend_ext_blocks_match_q() {
    let (h, hk, d, rows, pos0, block) = (2usize, 1usize, 4usize, 3usize, 6usize, 2usize);
    let n = pos0 + rows;
    let (q, kv, sinks) = (
        rnd(rows * h * d, 140),
        rnd(n * 2 * hk * d, 141),
        rnd(h, 142),
    );
    let idx = [1, 1, MAX, 2, 0, 3, 0, MAX, MAX];
    let sw = Wt::f32(&[2], &sinks);
    let s = seqs(&[(rows, pos0)]);
    let run1 = |attrs: &str, idx: Option<Vec<u32>>, with_sinks: bool| {
        let mut ins = vec![fv(&[rows, h, d], q.clone())];
        ins.extend(idx.map(|v| uv(&[rows, 3], v)));
        ins.push(uv(&[1], vec![7]));
        let mut st = HostState {
            per_seq: vec![kv.clone()],
        };
        let w = [with_sinks.then_some(&sw)];
        f32_of(&eval("attend", attrs, &ins, &w, Some(&mut st), &s).unwrap()[0])
            .1
            .to_vec()
    };
    for with_sinks in [false, true] {
        let mut want = vec![0f32; rows * h * d];
        for i in 0..rows {
            let nk = pos0 + i + 1;
            let (cnt, list) = (
                idx[i * 3] as usize,
                &idx[i * 3 + 1..i * 3 + 1 + idx[i * 3] as usize],
            );
            let full = nk / block * block;
            let keys: Vec<usize> = (0..nk)
                .filter(|&j| cnt == 0 || j >= full || list.contains(&((j / block) as u32)))
                .collect();
            for hh in 0..h {
                let q = &q[(i * h + hh) * d..(i * h + hh + 1) * d];
                let at = |j: usize, v: usize| &kv[j * 2 * hk * d + v * hk * d..][..d];
                let sc: Vec<f32> = keys
                    .iter()
                    .map(|&j| {
                        q.iter().zip(at(j, 0)).map(|(a, b)| a * b).sum::<f32>() / (d as f32).sqrt()
                    })
                    .collect();
                let sink = if with_sinks {
                    sinks[hh]
                } else {
                    f32::NEG_INFINITY
                };
                let mx = sc.iter().copied().fold(sink, f32::max);
                let z: f32 = sc.iter().map(|s| (s - mx).exp()).sum::<f32>() + (sink - mx).exp();
                for (s, &j) in sc.iter().zip(&keys) {
                    for c in 0..d {
                        want[(i * h + hh) * d + c] += (s - mx).exp() / z * at(j, 1)[c];
                    }
                }
            }
        }
        close(
            &run1("block=2", Some(idx.to_vec()), with_sinks),
            &want,
            1e-5,
        );
    }
    let all = vec![1, 0, MAX, 2, 0, 1, 2, 0, 1];
    for with_sinks in [false, true] {
        close(
            &run1("block=4", Some(all.clone()), with_sinks),
            &run1("", None, with_sinks),
            1e-5,
        );
    }
}

/// N07 re-spec (attend rows, docs/m3-seams.md "compressed rows (ds)"): with `rows a[T,K,D]` (the selected compressed
/// rows, aligned with `idx`) the idx lists row numbers; keys = the own `Kv` keys of the mask plus each listed row `b`
/// with `b < (p + 1) / ratio`, a row being key and value; one softmax with the sink. `round=f16`: q rounded to f16.
#[test]
fn attend_ext_rows_infer() {
    ok(
        "attend",
        "window=3 ratio=2 round=f16 | a T,2,4; idx T,2; a T,2,4 | a T,2,4 | sinks? 2 | kv",
    );
    ok(
        "attend",
        " | a T,2,4; idx T,2; a T,2,4; ids 1 | a T,2,4 | sinks? 2 | kv",
    );
    for (a, i) in [
        ("ratio=2", "a T,2,4"),
        ("round=f16", "a T,2,4; idx T,2"),
        ("ratio=0", "a T,2,4; idx T,2; a T,2,4"),
        ("round=bf16", "a T,2,4; idx T,2; a T,2,4"),
        ("block=2", "a T,2,4; idx T,2; a T,2,4"),
        ("", "a T,2,4; idx T,2; a T,3,4"),
        ("", "a T,2,4; idx T,2; a T,2,8"),
        ("", "a T,2,4; a T,2,4"),
    ] {
        no("attend", a, i);
    }
}

#[test]
fn attend_ext_rows_match_ds() {
    let (nh, hd, nt, p0, n_swa, ratio) = (2usize, 4usize, 3usize, 5usize, 3usize, 2usize);
    let n = p0 + nt;
    let (q, raw, crows, sinks) = (
        rnd(nt * nh * hd, 150),
        rnd(n * hd, 151),
        rnd(4 * hd, 152),
        rnd(nh, 153),
    );
    let idx = [2, 0, 2, 2, 1, 3, 0, MAX, MAX];
    let sel: Vec<Vec<usize>> = vec![vec![0, 2], vec![1, 3], vec![]];
    let (sel_r, crows_r) = (&sel, &crows);
    let gathered: Vec<f32> = (0..nt)
        .flat_map(|t| {
            (0..2).flat_map(move |s| match sel_r[t].get(s) {
                Some(&b) => crows_r[b * hd..(b + 1) * hd].to_vec(),
                None => vec![0.0; hd],
            })
        })
        .collect();
    let row_w = hd;
    let (l_sinks, rows, dot) = (&sinks, &crows, |a: &[f32], b: &[f32]| {
        a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>()
    });
    let sw = Wt::f32(&[2], &sinks);
    let kv: Vec<f32> = (0..n)
        .flat_map(|p| [&raw[p * hd..][..hd], &raw[p * hd..][..hd]].concat())
        .collect();
    for (attrs, f16) in [
        ("window=3 ratio=2", false),
        ("window=3 ratio=2 round=f16", true),
    ] {
        let round_f16 = |v: f32| {
            if f16 {
                half::f16::from_f32(v).to_f32()
            } else {
                v
            }
        };
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0f32; nt * nh * hd];
        out.chunks_mut(hd).enumerate().for_each(|(i, o)| {
            let (t, hh) = (i / nh, i % nh);
            let pos = p0 + t;
            let qv: Vec<f32> = q[(t * nh + hh) * hd..(t * nh + hh + 1) * hd]
                .iter()
                .map(|v| round_f16(*v))
                .collect();
            let lo = (pos + 1).saturating_sub(n_swa);
            let mut keys: Vec<&[f32]> = (lo..=pos).map(|p| &raw[p * hd..(p + 1) * hd]).collect();
            let n_vis = (pos + 1) / ratio;
            for &j in &sel[t] {
                if j < n_vis {
                    keys.push(&rows[j * row_w..j * row_w + hd]);
                }
            }
            let sc: Vec<f32> = keys.iter().map(|k| dot(&qv, k) * scale).collect();
            let sink = l_sinks[hh];
            let mx = sc.iter().copied().fold(sink, f32::max);
            let mut sum = (sink - mx).exp();
            let mut acc = vec![0f32; hd];
            for (k, s) in keys.iter().zip(&sc) {
                let w = (s - mx).exp();
                sum += w;
                for (a, v) in acc.iter_mut().zip(k.iter()) {
                    *a += w * v;
                }
            }
            for (o, a) in o.iter_mut().zip(&acc) {
                *o = a / sum;
            }
        });
        let mut st = HostState {
            per_seq: vec![kv.clone()],
        };
        let ins = [
            fv(&[nt, nh, hd], q.clone()),
            uv(&[nt, 3], idx.to_vec()),
            fv(&[nt, 2, hd], gathered.clone()),
            uv(&[1], vec![4]),
        ];
        let got = eval(
            "attend",
            attrs,
            &ins,
            &[Some(&sw)],
            Some(&mut st),
            &seqs(&[(nt, p0)]),
        )
        .unwrap();
        close(f32_of(&got[0]).1, &out, 1e-5);
    }
}

/// N07 re-spec (dflash, the DSpark drafter): `mask=block:N` = non-causal blocks of N query rows, counted from the
/// sequence's first row in the call; every row of a block sees the keys up to the block's last position `pend`
/// (`pos0 + min((b+1)·N, rows) − 1`), and `window=W` counts back from `pend` (`pend − W < j ≤ pend`; DSpark passes
/// W = n_swa + B). As ds_attn with `info[16] = B` (ds:metal/msl.rs:294–297 at 4c1df10), the call at
/// ds:metal/dspark.rs:444–448.
#[test]
fn attend_ext_block_mask_infer() {
    ok("attend", "mask=block:4 | a T,4,8 | a T,4,8 | sinks? 4 | kv");
    ok(
        "attend",
        "mask=block:16 window=144 scale=0.5 | a T,4,8; ids 1 | a T,4,8 | sinks? 4 | kv",
    );
    for (a, i) in [
        ("mask=block:0", "a T,4,8"),
        ("mask=block:x", "a T,4,8"),
        ("mask=block", "a T,4,8"),
        ("mask=block:4 window=0", "a T,4,8"),
        ("mask=block:4", "a T,4,8; idx T,3"),
        ("mask=block:4 block=2", "a T,4,8; idx T,3"),
    ] {
        no("attend", a, i);
    }
}

#[test]
fn attend_ext_block_mask_matches_ds() {
    let (h, hk, d) = (4usize, 2usize, 8usize);
    let row = hk * d;
    let cases = [(4usize, 6usize), (5, 0)];
    let s = seqs(&cases);
    let q = rnd(9 * h * d, 160);
    let kv: Vec<Vec<f32>> = cases
        .iter()
        .enumerate()
        .map(|(c, &(r, p0))| rnd((p0 + r) * 2 * row, 161 + c as u64))
        .collect();
    let sinks = rnd(h, 165);
    let sw = Wt::f32(&[4], &sinks);
    for (attrs, nb, win, with_sinks) in [
        ("mask=block:4 window=7", [4, 4], [7, 7], true),
        ("mask=block:2", [2, 2], [usize::MAX; 2], false),
    ] {
        let scale = 1.0 / (d as f32).sqrt();
        let mut want = vec![0f32; 9 * h * d];
        let mut r0 = 0;
        for (c, &(rows, p0)) in cases.iter().enumerate() {
            let nb = if c == 0 { nb[0] } else { nb[1] };
            for t in 0..rows {
                let pend = p0 + ((t / nb + 1) * nb).min(rows) - 1;
                let lo = (pend + 1).saturating_sub(win[c]);
                for hh in 0..h {
                    let kh = hh / (h / hk);
                    let qv = &q[((r0 + t) * h + hh) * d..][..d];
                    let at = |j: usize, v: usize| &kv[c][j * 2 * row + v * row + kh * d..][..d];
                    let sc: Vec<f32> = (lo..=pend)
                        .map(|j| qv.iter().zip(at(j, 0)).map(|(a, b)| a * b).sum::<f32>() * scale)
                        .collect();
                    let sink = if with_sinks {
                        sinks[hh]
                    } else {
                        f32::NEG_INFINITY
                    };
                    let m = sc.iter().copied().fold(sink, f32::max);
                    let l: f32 = sc.iter().map(|x| (x - m).exp()).sum::<f32>() + (sink - m).exp();
                    for (x, j) in sc.iter().zip(lo..=pend) {
                        for i in 0..d {
                            want[((r0 + t) * h + hh) * d + i] += (x - m).exp() / l * at(j, 1)[i];
                        }
                    }
                }
            }
            r0 += rows;
        }
        let mut st = HostState {
            per_seq: kv.clone(),
        };
        let w = [with_sinks.then_some(&sw)];
        let got = eval(
            "attend",
            attrs,
            &[fv(&[9, h, d], q.clone())],
            &w,
            Some(&mut st),
            &s,
        )
        .unwrap();
        close(f32_of(&got[0]).1, &want, 1e-5);
    }
}

/// N07 re-spec (dflash): `window_from_block=true` (only with `mask=block:N` and `window`): the window of a block is
/// `window + its rows in this call`, as ds:metal/dspark.rs:444 (`nswa = n_swa + b`, b = the draft's rows, ≤ the
/// trained block), so a short draft keeps n_swa context keys.
#[test]
fn attend_ext_window_from_block_infer() {
    ok(
        "attend",
        "mask=block:16 window=128 window_from_block=true | a T,4,8 | a T,4,8 | sinks? 4 | kv",
    );
    ok(
        "attend",
        "mask=block:16 window=128 window_from_block=false | a T,4,8 | a T,4,8 | sinks? 4 | kv",
    );
    for (a, i) in [
        ("window_from_block=true", "a T,4,8"),
        ("window_from_block=false", "a T,4,8"),
        ("window=4 window_from_block=true", "a T,4,8"),
        ("mask=none window_from_block=true", "a T,4,8"),
        ("mask=block:4 window_from_block=true", "a T,4,8"),
        ("mask=block:4 window=3 window_from_block=1", "a T,4,8"),
    ] {
        no("attend", a, i);
    }
}

#[test]
fn attend_ext_window_from_block_matches_dspark() {
    let (h, hk, d, n_swa) = (2usize, 1usize, 8usize, 4usize);
    let row = hk * d;
    let sinks = rnd(h, 175);
    let sw = Wt::f32(&[2], &sinks);
    for (blk, cases) in [(16usize, vec![(5usize, 9usize), (3, 2)]), (4, vec![(4, 7)])] {
        let s = seqs(&cases);
        let nt: usize = cases.iter().map(|c| c.0).sum();
        let q = rnd(nt * h * d, 170 + blk as u64);
        let kv: Vec<Vec<f32>> = cases
            .iter()
            .enumerate()
            .map(|(c, &(r, p0))| rnd((p0 + r) * 2 * row, 171 + c as u64))
            .collect();
        let scale = 1.0 / (d as f32).sqrt();
        let mut want = vec![0f32; nt * h * d];
        let mut r0 = 0;
        for (c, &(b, p0)) in cases.iter().enumerate() {
            let nswa = n_swa + b;
            let pend = p0 + b - 1;
            let lo = (pend + 1).saturating_sub(nswa);
            for t in 0..b {
                for hh in 0..h {
                    let qv = &q[((r0 + t) * h + hh) * d..][..d];
                    let at = |j: usize, v: usize| &kv[c][j * 2 * row + v * row..][..d];
                    let sc: Vec<f32> = (lo..=pend)
                        .map(|j| qv.iter().zip(at(j, 0)).map(|(a, b)| a * b).sum::<f32>() * scale)
                        .collect();
                    let m = sc.iter().copied().fold(sinks[hh], f32::max);
                    let l: f32 =
                        sc.iter().map(|x| (x - m).exp()).sum::<f32>() + (sinks[hh] - m).exp();
                    for (x, j) in sc.iter().zip(lo..=pend) {
                        for i in 0..d {
                            want[((r0 + t) * h + hh) * d + i] += (x - m).exp() / l * at(j, 1)[i];
                        }
                    }
                }
            }
            r0 += b;
        }
        let run1 = |attrs: String| {
            let mut st = HostState {
                per_seq: kv.clone(),
            };
            let ins = [fv(&[nt, h, d], q.clone())];
            f32_of(&eval("attend", &attrs, &ins, &[Some(&sw)], Some(&mut st), &s).unwrap()[0])
                .1
                .to_vec()
        };
        let got = run1(format!(
            "mask=block:{blk} window={n_swa} window_from_block=true"
        ));
        close(&got, &want, 1e-5);
        let plain = run1(format!("mask=block:{blk} window={n_swa}"));
        if blk == 16 {
            assert!(got.iter().zip(&plain).any(|(a, b)| (a - b).abs() > 1e-4));
        } else {
            close(
                &got,
                &run1(format!("mask=block:{blk} window={}", n_swa + blk)),
                1e-6,
            );
        }
    }
}
