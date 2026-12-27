// SPDX-License-Identifier: Apache-2.0

//! Task B04-route (T-B, H): brick `route`; accept `cargo test -p konyok-bricks --test b_route`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! a[T,N] → sel[T,k], or (a[T,N], tokens ids[T]) → sel[T,k]. Attrs: `k` 1..=N (required); `fn`
//! softmax | sigmoid | sqrt_softplus (default softmax); `renorm` bool (default false); `scale` a
//! number (default 1); `media_token` 0..=u32::MAX (the image placeholder id; required with the
//! tokens input, refused without it). Weights: `bias?[N]`; with the tokens input also
//! `bias_media?[N]`. Eval per row: `p = fn(row)` (softmax: subtract the max, `exp`, f32 sum,
//! multiply by `1/sum`; sigmoid: `konyok_ops::reference::sigmoid_one`; sqrt_softplus:
//! `softplus_one(x).sqrt()`); the row's bias is `bias_media` when its token is `media_token` and
//! `bias_media` is bound, else `bias`; choose the k largest of `p + bias` (lower id first on ties),
//! in that order; weight = `p[i]`, divided by the f32 sum of the chosen `p` when `renorm`, then
//! times `scale`. Output `HostVal::Sel`.
//! Media rows: DeepSeek V4 vision routes image rows with `exp_probs_b_vl` in place of
//! `exp_probs_b` (llama.cpp `src/models/deepseek4.cpp` build: `is_media` → `ffn_exp_probs_b_vl`
//! when present; the bias only steers the choice, as `exp_probs_b`). Image rows are the rows of a
//! placeholder run that `inject` replaces, so they are told by their token. Not ported at 4c1df10
//! (ds:hparams.rs:370 only declares the tensor; docs/deepseek41.md "not ported yet").
//! Reference: qwen35 `moe.rs::route_host` (softmax), konyok-quant `cube/moe.rs::route`.

use crate::attr::prelude::*;
use konyok_ops::reference::{sigmoid_one, softplus_one};

use crate::attr::{bad, f32s, flag, int, kinds, need, num, only, row, ty, u32s, weight, word};

#[derive(Debug)]
pub struct Route;

impl Plugin for Route {
    fn id(&self) -> &'static str {
        "route"
    }
}

/// `(k, fn, renorm, scale)` of the attrs.
fn attrs(a: &Attrs) -> Result<(usize, &'static str, bool, f32)> {
    only(a, &["k", "fn", "renorm", "scale", "media_token"])?;
    let k = need(int(a, "k", 1, i64::from(u32::MAX))?, "k")? as usize;
    let f = word(a, "fn", &["softmax", "sigmoid", "sqrt_softplus"])?.unwrap_or("softmax");
    let norm = flag(a, "renorm")?.unwrap_or(false);
    let scale = num(a, "scale")?.unwrap_or(1.0) as f32;
    Ok((k, f, norm, scale))
}

/// The `media_token` attr: required with the tokens input (`with`), refused without it.
fn media(a: &Attrs, with: bool) -> Result<Option<u32>> {
    let id = int(a, "media_token", 0, i64::from(u32::MAX))?.map(|v| v as u32);
    match (with, id) {
        (true, None) => Err(bad("route: a tokens input wants attr `media_token`")),
        (false, Some(_)) => Err(bad("route: attr `media_token` wants a tokens input")),
        _ => Ok(id),
    }
}

impl Brick for Route {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        let media = media(a, ins.len() == 2)?.is_some();
        if media {
            kinds("route", ins, &[VKind::Act, VKind::Ids])?;
            if ins[1].dims.as_slice() != [Dim::T] {
                return Err(bad(format!("route: tokens {:?}, want ids[T]", ins[1])));
            }
        } else {
            kinds("route", ins, &[VKind::Act])?;
        }
        let (k, _, _, _) = attrs(a)?;
        let n = match row(&ins[0])?.as_slice() {
            [n] => *n as usize,
            _ => return Err(bad(format!("route: input {:?}, want [T, N]", ins[0]))),
        };
        if k > n {
            return Err(bad(format!("route: k {k} > N {n}")));
        }
        let mut weights = vec![WTy {
            slot: "bias",
            shape: vec![n as u64],
            optional: true,
        }];
        if media {
            weights.push(WTy {
                slot: "bias_media",
                shape: vec![n as u64],
                optional: true,
            });
        }
        Ok(Sig {
            outs: vec![ty(VKind::Sel, &[k as u32])],
            weights,
            state: None,
        })
    }

    fn eval(
        &self,
        a: &Attrs,
        ins: &[HostVal],
        w: &[Option<HostW<'_>>],
        st: Option<&mut HostState>,
        seqs: &[SeqRows],
    ) -> Result<Vec<HostVal>> {
        let _ = (st, seqs);
        let (k, f, norm, scale) = attrs(a)?;
        let tok = media(a, ins.len() == 2)?;
        let (xin, toks) = match ins {
            [x] => (x, None),
            [x, t] => (x, Some(u32s(t)?)),
            _ => return Err(bad("route: want (logits) or (logits, tokens)")),
        };
        let (shape, x) = f32s(xin)?;
        let [t, n] = *shape else {
            return Err(bad(format!("route: input {shape:?}, want [T, N]")));
        };
        if n == 0 || k > n || x.len() != t * n {
            return Err(bad(format!("route: k {k} does not fit input {shape:?}")));
        }
        let bias_of = |slot: usize| match w.get(slot).and_then(Option::as_ref) {
            Some(b) if b.shape == [n as u64] => weight(b).map(Some),
            Some(b) => Err(bad(format!("route: bias shape {:?}, want [{n}]", b.shape))),
            None => Ok(None),
        };
        let bias = bias_of(0)?;
        let bias_media = if toks.is_some() { bias_of(1)? } else { None };
        let mut is_media = vec![false; t];
        if let Some((ts, tv)) = toks {
            if ts != [t] || tv.len() != t {
                return Err(bad(format!("route: tokens {ts:?}, want [{t}]")));
            }
            if let (Some(id), Some(_)) = (tok, &bias_media) {
                is_media = tv.iter().map(|&v| v == id).collect();
            }
        }
        let (mut ids, mut wts) = (Vec::with_capacity(t * k), Vec::with_capacity(t * k));
        for (ri, r) in x.chunks(n).enumerate() {
            let bias = if is_media[ri] { &bias_media } else { &bias };
            let p: Vec<f32> = match f {
                "softmax" => {
                    let m = r.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let e: Vec<f32> = r.iter().map(|&v| (v - m).exp()).collect();
                    let inv = 1.0 / e.iter().sum::<f32>();
                    e.iter().map(|v| v * inv).collect()
                }
                "sigmoid" => r.iter().map(|&v| sigmoid_one(v)).collect(),
                _ => r.iter().map(|&v| softplus_one(v).sqrt()).collect(),
            };
            let c: Vec<f32> = (0..n)
                .map(|i| p[i] + bias.as_ref().map_or(0.0, |b| b[i]))
                .collect();
            let mut idx: Vec<usize> = (0..n).collect();
            idx.sort_by(|&x, &y| c[y].total_cmp(&c[x]).then(x.cmp(&y)));
            let sel = &idx[..k];
            let sum: f32 = sel.iter().map(|&i| p[i]).sum();
            for &i in sel {
                ids.push(i as u32);
                wts.push(if norm { p[i] / sum } else { p[i] } * scale);
            }
        }
        Ok(vec![HostVal::Sel { k, ids, w: wts }])
    }
}

konyok_core::register!(BrickRegistry, Route);
