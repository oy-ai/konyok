// SPDX-License-Identifier: Apache-2.0

//! B04 `route`: the oracle is qwen35 `moe.rs::route_host` (softmax, top-k by probability, lower
//! id first on ties, optional renorm, then `scale`), generalised by `fn` and a selection `bias`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_ops::reference::{sigmoid_one, softplus_one};

#[test]
fn route_infer_accepts() {
    ok("route", "k=2 | a T,8 | sel T,2 | bias? 8");
    ok(
        "route",
        "k=8 fn=sigmoid renorm=true scale=2.5 | a T,8 | sel T,8 | bias? 8",
    );
    ok(
        "route",
        "k=1 fn=sqrt_softplus renorm=false scale=1 | a T,3 | sel T,1 | bias? 3",
    );
    ok(
        "route",
        "k=6 fn=sqrt_softplus media_token=128815 | a T,8; ids T | sel T,6 | bias? 8; bias_media? 8",
    );
}

#[test]
fn route_infer_rejects() {
    for (a, i) in [
        ("", "a T,8"),
        ("k=0", "a T,8"),
        ("k=9", "a T,8"),
        ("k=2 fn=relu", "a T,8"),
        ("k=2 renorm=1", "a T,8"),
        ("k=2 scale=x", "a T,8"),
        ("k=2 top=2", "a T,8"),
        ("k=2", "a T,2,4"),
        ("k=2", "ids T"),
        ("k=2", "a T,8; a T,8"),
        ("k=2", "a T,8; ids T"),
        ("k=2 media_token=5", "a T,8"),
        ("k=2 media_token=5", "a T,8; a T,8"),
        ("k=2 media_token=5", "a T,8; idx T,2"),
        ("k=2 media_token=-1", "a T,8; ids T"),
        ("k=2 media_token=x", "a T,8; ids T"),
        ("k=2 media_token=5", "a T,8; ids T; ids T"),
    ] {
        no("route", a, i);
    }
}

/// route_host, plus `fn` and `bias`.
fn oracle(
    logits: &[f32],
    e: usize,
    k: usize,
    f: &str,
    bias: Option<&[f32]>,
    norm: bool,
    scale: f32,
) -> (Vec<u32>, Vec<f32>) {
    let (mut ids, mut wts) = (vec![], vec![]);
    for row in logits.chunks(e) {
        let p: Vec<f32> = match f {
            "softmax" => {
                let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let p: Vec<f32> = row.iter().map(|&v| (v - m).exp()).collect();
                let inv = 1.0 / p.iter().sum::<f32>();
                p.iter().map(|v| v * inv).collect()
            }
            "sigmoid" => row.iter().map(|&v| sigmoid_one(v)).collect(),
            _ => row.iter().map(|&v| softplus_one(v).sqrt()).collect(),
        };
        let c: Vec<f32> = (0..e).map(|i| p[i] + bias.map_or(0.0, |b| b[i])).collect();
        let mut idx: Vec<usize> = (0..e).collect();
        idx.sort_by(|&a, &b| c[b].total_cmp(&c[a]).then(a.cmp(&b)));
        let sel = &idx[..k];
        let sum: f32 = sel.iter().map(|&i| p[i]).sum();
        for &i in sel {
            ids.push(i as u32);
            wts.push(if norm { p[i] / sum } else { p[i] } * scale);
        }
    }
    (ids, wts)
}

#[test]
fn route_eval_matches_reference() {
    let (t, e) = (4, 8);
    let mut x = rnd(t * e, 11);
    x[3] = x[5];
    let bias = Wt::f32(&[8], &rnd(8, 12));
    for (a, k, f, b, norm, scale) in [
        ("k=2", 2, "softmax", None, false, 1.0),
        ("k=3 renorm=true scale=2.5", 3, "softmax", None, true, 2.5),
        (
            "k=2 fn=sigmoid renorm=true",
            2,
            "sigmoid",
            Some(&bias),
            true,
            1.0,
        ),
        ("k=4 fn=sqrt_softplus", 4, "sqrt_softplus", None, false, 1.0),
    ] {
        let out = run("route", a, &[fv(&[t, e], x.clone())], &[b]);
        let (ids, w) = oracle(&x, e, k, f, b.map(|b| b.vals()).as_deref(), norm, scale);
        let HostVal::Sel {
            k: got_k,
            ids: got_ids,
            w: got_w,
        } = &out[0]
        else {
            panic!("{a}: {out:?}")
        };
        assert_eq!((*got_k, got_ids), (k, &ids), "{a}");
        close(got_w, &w, 1e-6);
    }
}

/// Image rows (token == media_token) choose with `bias_media`, the others with `bias`; the weights
/// stay the unbiased `p` (llama.cpp deepseek4 `is_media` → `ffn_exp_probs_b_vl`).
#[test]
fn route_media_rows_use_bias_media() {
    let (t, e, tok) = (4, 8, 77u32);
    let x = rnd(t * e, 13);
    let toks = vec![1, tok, 3, tok];
    let (bias, vl) = (
        rnd(8, 14),
        rnd(8, 15).iter().map(|v| 4.0 * v).collect::<Vec<f32>>(),
    );
    let (bw, vw) = (Wt::f32(&[8], &bias), Wt::f32(&[8], &vl));
    let a = format!("k=3 fn=sqrt_softplus renorm=true scale=1.5 media_token={tok}");
    let sel = |out: &[HostVal]| match &out[0] {
        HostVal::Sel { ids, w, .. } => (ids.clone(), w.clone()),
        o => panic!("{o:?}"),
    };
    let ins = [fv(&[t, e], x.clone()), uv(&[t], toks.clone())];
    let (ids, w) = sel(&run("route", &a, &ins, &[Some(&bw), Some(&vw)]));
    let (mut want_i, mut want_w) = (vec![], vec![]);
    for (r, &tk) in toks.iter().enumerate() {
        let b = if tk == tok { &vl } else { &bias };
        let row = &x[r * e..(r + 1) * e];
        let (i, w) = oracle(row, e, 3, "sqrt_softplus", Some(b), true, 1.5);
        want_i.extend(i);
        want_w.extend(w);
    }
    assert_eq!(ids, want_i);
    close(&w, &want_w, 1e-6);
    let plain = oracle(&x, e, 3, "sqrt_softplus", Some(&bias), true, 1.5).0;
    assert_ne!(ids, plain, "bias_media changes an image row's pick");
    let (ids, _) = sel(&run("route", &a, &ins, &[Some(&bw), None]));
    assert_eq!(ids, plain);
    let bad = [fv(&[t, e], x), uv(&[3], vec![1, 2, 3])];
    assert!(fails("route", &a, &bad, &[Some(&bw), Some(&vw)]));
}
