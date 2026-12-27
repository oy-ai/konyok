// SPDX-License-Identifier: Apache-2.0

//! B12 `attend`: reference `konyok_attn::reference::attention_host` over the keys and values of the
//! host `Kv` state (written by `kv_append`), per sequence, GQA by `H / Hk`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_attn::reference::attention_host;
use konyok_attn::{AttnShape, MaskSpec};

#[test]
fn attend_infer_accepts() {
    ok("attend", " | a T,4,8 | a T,4,8 | sinks? 4 | kv");
    ok(
        "attend",
        "mask=causal scale=0.125 | a T,4,8 | a T,4,8 | sinks? 4 | kv",
    );
    ok("attend", "mask=none | a T,2,16 | a T,2,16 | sinks? 2 | kv");
    ok(
        "attend",
        "mask=window:4096 | a T,4,8 | a T,4,8 | sinks? 4 | kv",
    );
}

#[test]
fn attend_infer_rejects() {
    for (a, i) in [
        ("mask=full", "a T,4,8"),
        ("mask=window:0", "a T,4,8"),
        ("mask=window:x", "a T,4,8"),
        ("scale=0", "a T,4,8"),
        ("scale=-1", "a T,4,8"),
        ("softcap=30", "a T,4,8"),
        ("", "a T,32"),
        ("", "ids T"),
        ("", ""),
    ] {
        no("attend", a, i);
    }
}

/// `x [rows, heads, d]` → `[heads, rows, d]`.
fn heads_major(x: &[f32], heads: usize, d: usize) -> Vec<f32> {
    let rows = x.len() / (heads * d);
    (0..heads)
        .flat_map(|h| (0..rows).map(move |r| (r, h)))
        .flat_map(|(r, h)| x[(r * heads + h) * d..][..d].to_vec())
        .collect()
}

#[test]
fn attend_eval_matches_reference() {
    let (h, hk, d) = (4, 2, 8);
    let row = hk * d;
    let s = seqs(&[(3, 0), (2, 4)]);
    let q = rnd(5 * h * d, 43);
    let (k0, v0, k1, v1) = (
        rnd(3 * row, 44),
        rnd(3 * row, 45),
        rnd(6 * row, 46),
        rnd(6 * row, 47),
    );
    let pack = |k: &[f32], v: &[f32]| -> Vec<f32> {
        (0..k.len() / row)
            .flat_map(|p| [&k[p * row..][..row], &v[p * row..][..row]].concat())
            .collect()
    };
    let mut st = HostState {
        per_seq: vec![pack(&k0, &v0), pack(&k1, &v1)],
    };
    for (a, mask, scale) in [
        ("", MaskSpec::causal(), 1.0 / (d as f32).sqrt()),
        ("mask=none scale=0.5", MaskSpec::bidirectional(), 0.5),
        (
            "mask=window:2",
            MaskSpec {
                sliding_window: Some(2),
                ..MaskSpec::causal()
            },
            1.0 / (d as f32).sqrt(),
        ),
    ] {
        let out = eval(
            "attend",
            a,
            &[fv(&[5, h, d], q.clone())],
            &[None],
            Some(&mut st),
            &s,
        )
        .unwrap();
        let mut want = vec![];
        for (rows, pos0, k, v) in [(0..3, 0, &k0, &v0), (3..5, 4, &k1, &v1)] {
            let n = k.len() / row;
            let shape = AttnShape {
                batch: 1,
                n_head: h,
                n_head_kv: hk,
                seq_q: rows.len(),
                seq_k: n,
                head_dim: d,
                q_offset: pos0,
            };
            let qs = heads_major(&q[rows.start * h * d..rows.end * h * d], h, d);
            let o = attention_host(
                &shape,
                scale,
                &mask,
                &qs,
                &heads_major(k, hk, d),
                &heads_major(v, hk, d),
            )
            .unwrap();
            want.extend(
                (0..rows.len())
                    .flat_map(|r| (0..h).map(move |hh| (r, hh)))
                    .flat_map(|(r, hh)| o[(hh * (o.len() / (h * d)) + r) * d..][..d].to_vec()),
            );
        }
        let (shape, y) = f32_of(&out[0]);
        assert_eq!(shape, [5, h, d]);
        close(y, &want, 1e-5);
    }
    assert!(eval("attend", "", &[fv(&[5, h, d], q)], &[None], None, &s).is_err());
}

/// V14-05: `span: true` takes a last input `lim ids[T]` (inject's third output); causal / window
/// masks only.
#[test]
fn attend_span_infer() {
    ok(
        "attend",
        "span=true | a T,4,8; ids T | a T,4,8 | sinks? 4 | kv",
    );
    ok(
        "attend",
        "span=true window=512 | a T,4,8; ids 1; ids T | a T,4,8 | sinks? 4 | kv",
    );
    ok("attend", "span=false | a T,4,8 | a T,4,8 | sinks? 4 | kv");
    for (a, i) in [
        ("span=true", "a T,4,8"),
        ("span=true", "a T,4,8; ids 1"),
        ("span=true mask=none", "a T,4,8; ids T"),
        ("span=true mask=block:4", "a T,4,8; ids T"),
        ("span=true", "a T,4,8; idx T,3; ids T"),
        ("span=1", "a T,4,8; ids T"),
        ("", "a T,4,8; ids T"),
    ] {
        no("attend", a, i);
    }
}

/// V14-07: with `lim` a row sees the keys below `lim[i]` (an image row: the whole image, llama.cpp
/// decodes a gemma4v image chunk non-causally: hh fork 1f6ad5da `tools/mtmd/mtmd.cpp:2107–2119`,
/// `src/llama-kv-cache.cpp:1846–1850`), the window still counted back from its own position
/// (`:1862–1866`); lim = p + 1 everywhere is the causal attention, bit for bit.
#[test]
fn attend_span_sees_the_whole_image() {
    let (h, hk, d) = (2, 1, 8);
    let row = hk * d;
    let s = seqs(&[(6, 3)]);
    let q = rnd(6 * h * d, 48);
    let (k, v) = (rnd(9 * row, 49), rnd(9 * row, 50));
    let kv: Vec<f32> = (0..9)
        .flat_map(|p| [&k[p * row..][..row], &v[p * row..][..row]].concat())
        .collect();
    let mut st = HostState { per_seq: vec![kv] };
    let sinks = Wt::f32(&[2], &[0.3, -0.7]);
    let lim = uv(&[6], vec![4, 8, 8, 8, 8, 9]);
    let causal = uv(&[6], (4..10).collect());
    for (a, win) in [("span=true", usize::MAX), ("span=true window=3", 3)] {
        for sk in [None, Some(&sinks)] {
            let out = eval(
                "attend",
                a,
                &[fv(&[6, h, d], q.clone()), lim.clone()],
                &[sk],
                Some(&mut st),
                &s,
            )
            .unwrap();
            let (_, y) = f32_of(&out[0]);
            let lims = [4usize, 8, 8, 8, 8, 9];
            for i in 0..6 {
                let p: usize = 3 + i;
                let lo = (p + 1).saturating_sub(win);
                for hh in 0..h {
                    let qr = &q[(i * h + hh) * d..][..d];
                    let sc: Vec<f64> = (lo..lims[i])
                        .map(|j| {
                            qr.iter()
                                .zip(&k[j * d..][..d])
                                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                                .sum::<f64>()
                                / (d as f64).sqrt()
                        })
                        .collect();
                    let sink = sk.map_or(f64::NEG_INFINITY, |w| f64::from(w.vals()[hh]));
                    let m = sc.iter().copied().fold(sink, f64::max);
                    let mut z = (sink - m).exp();
                    let mut acc = vec![0f64; d];
                    for (x, j) in sc.iter().zip(lo..lims[i]) {
                        let wgt = (x - m).exp();
                        z += wgt;
                        for (o, vv) in acc.iter_mut().zip(&v[j * d..][..d]) {
                            *o += wgt * f64::from(*vv);
                        }
                    }
                    let want: Vec<f32> = acc.iter().map(|a| (a / z) as f32).collect();
                    close(&y[(i * h + hh) * d..][..d], &want, 1e-5);
                }
            }
            let plain = a.replace("span=true", "");
            let c = eval(
                "attend",
                a,
                &[fv(&[6, h, d], q.clone()), causal.clone()],
                &[sk],
                Some(&mut st),
                &s,
            )
            .unwrap();
            let p = eval(
                "attend",
                &plain,
                &[fv(&[6, h, d], q.clone())],
                &[sk],
                Some(&mut st),
                &s,
            )
            .unwrap();
            assert_eq!(c, p, "{a}");
        }
    }
    for bad in [
        vec![3, 8, 8, 8, 8, 9],
        vec![4, 8, 8, 8, 8, 10],
        vec![4, 8, 7, 8, 8, 9],
    ] {
        let r = eval(
            "attend",
            "span=true",
            &[fv(&[6, h, d], q.clone()), uv(&[6], bad)],
            &[None],
            Some(&mut st),
            &s,
        );
        assert!(r.is_err());
    }
}
