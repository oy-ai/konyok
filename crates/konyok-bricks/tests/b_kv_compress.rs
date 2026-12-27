// SPDX-License-Identifier: Apache-2.0

//! B18 `kv_compress`: softmax-pooled compressed rows (deepseek41 model.rs, compressor) in the `Rows` state:
//! completed rows first, then the pending positions (kv, score).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn kv_compress_infer_accepts() {
    ok(
        "kv_compress",
        "ratio=4 dim=6 eps=1e-6 | a T,16 | ids 1 | w 6,16; gate 6,16; g 6 | rows",
    );
    ok(
        "kv_compress",
        "ratio=1 dim=6 | a T,16 | ids 1 | w 6,16; g 6 | rows",
    );
    ok(
        "kv_compress",
        "ratio=4 dim=6 idx_dim=4 n_rot=2 theta=160000 yarn=16,32,1,4096 round=f16 | a T,16 | ids 1 | w 6,16; gate 6,16; g 6; idx_k 4,6; idx_k_norm 4 | rows",
    );
    ok(
        "kv_compress",
        "ratio=1 dim=6 n_rot=4 | a T,16 | ids 1 | w 6,16; g 6 | rows",
    );
}

#[test]
fn kv_compress_infer_rejects() {
    for (a, i) in [
        ("dim=6", "a T,16"),
        ("ratio=4", "a T,16"),
        ("ratio=0 dim=6", "a T,16"),
        ("ratio=4 dim=0", "a T,16"),
        ("ratio=4 dim=6 eps=0", "a T,16"),
        ("ratio=4 dim=6 bogus=1", "a T,16"),
        ("ratio=4 dim=6", "a T,2,8"),
        ("ratio=4 dim=6", "ids T"),
        ("ratio=4 dim=6", "a T,16; a T,16"),
        ("ratio=4 dim=6 n_rot=3", "a T,16"),
        ("ratio=4 dim=6 n_rot=8", "a T,16"),
        ("ratio=4 dim=6 idx_dim=2 n_rot=4", "a T,16"),
        ("ratio=4 dim=6 idx_dim=0", "a T,16"),
        ("ratio=4 dim=6 yarn=16,32,1,4096", "a T,16"),
        ("ratio=4 dim=6 n_rot=2 yarn=16,1,32,4096", "a T,16"),
        ("ratio=4 dim=6 round=bf16", "a T,16"),
    ] {
        no("kv_compress", a, i);
    }
}

#[allow(clippy::too_many_arguments)]
fn oracle(
    x: &[f32],
    t: usize,
    e: usize,
    ratio: usize,
    dim: usize,
    w: &[f32],
    gate: &[f32],
    g: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mat = |m: &[f32], r: usize| -> Vec<f32> {
        (0..dim)
            .map(|d| {
                m[d * e..(d + 1) * e]
                    .iter()
                    .zip(&x[r * e..(r + 1) * e])
                    .map(|(a, b)| a * b)
                    .sum()
            })
            .collect()
    };
    let mut rows = Vec::new();
    for b in 0..t / ratio {
        let (kv, sc): (Vec<_>, Vec<_>) = (b * ratio..(b + 1) * ratio)
            .map(|r| (mat(w, r), mat(gate, r)))
            .unzip();
        let mut row: Vec<f32> = (0..dim)
            .map(|d| {
                let mx = sc.iter().map(|s| s[d]).fold(f32::NEG_INFINITY, f32::max);
                let z: f32 = sc.iter().map(|s| (s[d] - mx).exp()).sum();
                (0..ratio)
                    .map(|j| kv[j][d] * (sc[j][d] - mx).exp() / z)
                    .sum()
            })
            .collect();
        let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / dim as f32 + eps).sqrt();
        row.iter_mut().zip(g).for_each(|(v, g)| *v *= inv * g);
        rows.extend(row);
    }
    rows
}

#[test]
fn kv_compress_eval_matches_reference() {
    let (e, ratio, dim) = (5usize, 4usize, 3usize);
    let x = rnd(9 * e, 60);
    let (w, gate, g) = (rnd(dim * e, 61), rnd(dim * e, 62), rnd(dim, 63));
    let ws = [
        Wt::f32(&[3, 5], &w),
        Wt::f32(&[3, 5], &gate),
        Wt::f32(&[3], &g),
    ];
    let ws: Vec<Option<&Wt>> = ws.iter().map(Some).collect();
    let attrs = "ratio=4 dim=3 eps=1e-6";
    let want = oracle(&x, 8, e, ratio, dim, &w, &gate, &g, 1e-6);
    let mut st = HostState {
        per_seq: vec![vec![]],
    };
    let out = eval(
        "kv_compress",
        attrs,
        &[fv(&[8, e], x[..8 * e].to_vec())],
        &ws,
        Some(&mut st),
        &seqs(&[(8, 0)]),
    )
    .unwrap();
    assert_eq!(u32_of(&out[0]).0, [1]);
    close(&st.per_seq[0][..2 * dim], &want, 1e-5);
    let mut st = HostState {
        per_seq: vec![vec![]],
    };
    eval(
        "kv_compress",
        attrs,
        &[fv(&[3, e], x[..3 * e].to_vec())],
        &ws,
        Some(&mut st),
        &seqs(&[(3, 0)]),
    )
    .unwrap();
    assert_eq!(st.per_seq[0].len(), 3 * 2 * dim);
    eval(
        "kv_compress",
        attrs,
        &[fv(&[5, e], x[3 * e..8 * e].to_vec())],
        &ws,
        Some(&mut st),
        &seqs(&[(5, 3)]),
    )
    .unwrap();
    close(&st.per_seq[0][..2 * dim], &want, 1e-5);
    eval(
        "kv_compress",
        attrs,
        &[fv(&[1, e], x[8 * e..9 * e].to_vec())],
        &ws,
        Some(&mut st),
        &seqs(&[(1, 4)]),
    )
    .unwrap();
    assert_eq!(st.per_seq[0].len(), dim + 2 * dim);
    close(&st.per_seq[0][..dim], &want[..dim], 1e-5);
    assert!(
        eval(
            "kv_compress",
            attrs,
            &[fv(&[1, e], x[..e].to_vec())],
            &ws,
            None,
            &seqs(&[(1, 0)])
        )
        .is_err()
    );
}

/// ds:model.rs 593–630: the indexer key of each normed row (rms_norm(idx_k . row) * idx_k_norm), then the row and the
/// key roped (ds NORMAL mode, last n_rot dims, theta) at the block's first position, both rounded to f16.
#[test]
fn kv_compress_indexer_key_rows() {
    let (e, ratio, dim, idim, nrot) = (5usize, 2usize, 6usize, 4usize, 2usize);
    let x = rnd(4 * e, 70);
    let (w, gate, g) = (rnd(dim * e, 71), rnd(dim * e, 72), rnd(dim, 73));
    let (wk, kn) = (rnd(idim * dim, 74), rnd(idim, 75));
    let plain = oracle(&x, 4, e, ratio, dim, &w, &gate, &g, 1e-6);
    let rope = |v: &mut [f32], p: usize| {
        let off = v.len() - nrot;
        let mut th = p as f32;
        for i in 0..nrot / 2 {
            let (c, s) = (th.cos(), th.sin());
            let (a, b) = (v[off + 2 * i], v[off + 2 * i + 1]);
            v[off + 2 * i] = a * c - b * s;
            v[off + 2 * i + 1] = a * s + b * c;
            th *= 10000f32.powf(-2.0 / nrot as f32);
        }
    };
    let f16 = |v: f32| half::f16::from_f32(v).to_f32();
    let mut want = Vec::new();
    for (b, row) in plain.chunks(dim).enumerate() {
        let mut k: Vec<f32> = (0..idim)
            .map(|i| (0..dim).map(|d| wk[i * dim + d] * row[d]).sum())
            .collect();
        let inv = 1.0 / (k.iter().map(|v| v * v).sum::<f32>() / idim as f32 + 1e-6).sqrt();
        k.iter_mut().zip(&kn).for_each(|(v, g)| *v *= inv * g);
        let mut r = row.to_vec();
        rope(&mut r, b * ratio);
        rope(&mut k, b * ratio);
        want.extend(r.into_iter().chain(k).map(f16));
    }
    let ws = [
        Wt::f32(&[6, 5], &w),
        Wt::f32(&[6, 5], &gate),
        Wt::f32(&[6], &g),
        Wt::f32(&[4, 6], &wk),
        Wt::f32(&[4], &kn),
    ];
    let ws: Vec<Option<&Wt>> = ws.iter().map(Some).collect();
    let mut st = HostState {
        per_seq: vec![vec![]],
    };
    let out = eval(
        "kv_compress",
        "ratio=2 dim=6 idx_dim=4 n_rot=2 round=f16",
        &[fv(&[4, e], x)],
        &ws,
        Some(&mut st),
        &seqs(&[(4, 0)]),
    )
    .unwrap();
    assert_eq!(u32_of(&out[0]).1, [2]);
    close(&st.per_seq[0], &want, 2e-3);
}
