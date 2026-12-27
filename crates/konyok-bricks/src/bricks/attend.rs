// SPDX-License-Identifier: Apache-2.0

//! Task B12-attend (T-B, H): brick `attend`; accept `cargo test -p konyok-bricks --test b_attend`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! q a[T,H,D] → a[T,H,D]; state `Kv`. Attrs: `mask` causal | none | window:N, N ≥ 1 (default
//! causal); `scale` > 0 (default `1/sqrt(D)`); `window` N ≥ 1 = `mask: window:N` with `mask`
//! causal or absent (refused with `mask: none` or `mask: window:N`). Weights: `sinks?[H]` (when
//! present, each head's sink logit joins the softmax denominator). M3 (B12x): inputs `q (, idx[T,K]) (, version ids[1])`; the
//! version is accepted and ignored on the host. `idx` (u32 [T, 1+K]: count, block ids, u32::MAX padding) lists
//! blocks of `block` key positions (attr, 1..=2^20, default 1, only with idx: index rows 1, candidate picks
//! `cand_bs`, QSA pools `pool`): of the keys row i sees (`lo..hi` of the mask), a key in a complete block
//! (`j < hi / block · block`) is used only if its block is listed (q:metal/msl.rs `q_attn` sel / kpool); count 0 =
//! no restriction (ds's empty cand_sel row).
//! Rows (N07 re-spec, docs/m3-seams.md "compressed rows (ds)"): a third input `rows a[T,K,D]` (index keys=rows `sel`:
//! the picked compressed rows, aligned with idx) makes idx a list of row numbers: keys = the own keys of the mask
//! (unrestricted) plus slot `s` < count of `rows[t]` when `idx[t][1+s] < (p+1) / ratio`, a row being key and value,
//! one softmax over the union with the sink (ds:model.rs 648–694). Attrs `ratio` 1..=1024 (default 1) and `round`
//! f16 | none (q rounded to f16 for the scores, ds `round_f16`), only with rows; `block` is refused with rows.
//! Block mask (N07 re-spec, dflash): `mask: block:N`, N ≥ 1, combinable with `window` (not with idx): query rows form
//! non-causal blocks of N counted from the sequence's first row in the call; each row of a block sees the keys up to
//! the block's last position `pend = pos0 + min((b+1)·N, rows) − 1`, the window counting back from `pend`
//! (`pend − W < j ≤ pend`); sinks as usual. ds:metal/msl.rs:294–297 `ds_attn` with `info[16] = B` (4c1df10).
//! `window_from_block` (bool, default false; only with a block mask, `window` required when true): a block's window is
//! `window + its rows in this call` (ds:metal/dspark.rs:444, `nswa = n_swa + b`).
//! Span bound (V14-05): attr `span` (bool, default false); true takes a LAST input `lim ids[T]`
//! (`inject`'s third output with its `span` attr; the attr keeps eval unambiguous beside the
//! version `ids[1]` and idx inputs):
//! row i's keys stop before cache row `lim[i]` instead of p + 1 (the window still counts back from
//! p); lim is p + 1 or the end of a run of rows sharing it (`MaskSpec::until` spans, built per
//! sequence; any other shape is an error). With `mask` causal / window only (no idx, rows, block
//! mask, `mask: none`). Eval with lim: V14-07.
//! Eval per sequence: n = pos0 + rows keys, `Hk = per_seq[slot].len() / (n · 2·D)` (must divide
//! exactly and divide H); query row i sits at position pos0 + i; keys allowed: causal `j ≤ p`,
//! window:N `p − N < j ≤ p`, none: all. Reference: `konyok_attn::reference::attention_host` (head-major
//! layout; `MaskSpec::causal()`, sliding window N, `bidirectional()`), konyok-attn
//! `AttentionKernel::forward_paged`.

use crate::attr::{bad, f32s, flag, int, kinds, num, only, row, text, ty, u32s, weight, word};
use konyok_attn::reference::attention_host;
use konyok_attn::{AttnShape, MaskSpec};
use crate::attr::prelude::*;

#[derive(Debug)]
pub struct Attend;

impl Plugin for Attend {
    fn id(&self) -> &'static str {
        "attend"
    }
}

/// `mask: block:N` (N ≥ 1): `Some(N)`; any other mask: `None`.
fn block_mask(a: &Attrs) -> Result<Option<usize>> {
    match text(a, "mask")?.and_then(|s| s.strip_prefix("block:")) {
        None => Ok(None),
        Some(n) => match n.parse::<usize>() {
            Ok(n) if n >= 1 => Ok(Some(n)),
            _ => Err(bad(format!(
                "attr `mask` = block:{n}: want block:N, N >= 1"
            ))),
        },
    }
}

/// The `mask`, `window` and `scale` attrs (`scale` stays optional: its default needs D).
fn parse(a: &Attrs) -> Result<(MaskSpec, Option<f64>)> {
    only(
        a,
        &[
            "mask",
            "scale",
            "window",
            "block",
            "ratio",
            "round",
            "window_from_block",
            "span",
        ],
    )?;
    let window = int(a, "window", 1, i64::MAX)?.map(|n| n as usize);
    if let Some(wfb) = flag(a, "window_from_block")?
        && (block_mask(a)?.is_none() || (wfb && window.is_none()))
    {
        return Err(bad(
            "attr `window_from_block` needs `mask: block:N` (and `window` when true)",
        ));
    }
    if block_mask(a)?.is_some() {
        let scale = num(a, "scale")?;
        if scale.is_some_and(|s| s <= 0.0) {
            return Err(bad("attr `scale` must be > 0"));
        }
        return Ok((
            MaskSpec {
                sliding_window: window,
                ..MaskSpec::causal()
            },
            scale,
        ));
    }
    let mask = match (text(a, "mask")?, window) {
        (None | Some("causal"), w) => MaskSpec {
            sliding_window: w,
            ..MaskSpec::causal()
        },
        (Some("none"), None) => MaskSpec::bidirectional(),
        (Some(s), None) => match s
            .strip_prefix("window:")
            .and_then(|n| n.parse::<usize>().ok())
        {
            Some(n) if n >= 1 => MaskSpec {
                sliding_window: Some(n),
                ..MaskSpec::causal()
            },
            _ => {
                return Err(bad(format!(
                    "attr `mask` = {s}: want causal, none or window:N"
                )));
            }
        },
        (Some(s), Some(_)) => {
            return Err(bad(format!(
                "attr `window` needs `mask` causal or absent, not {s}"
            )));
        }
    };
    let scale = num(a, "scale")?;
    if scale.is_some_and(|s| s <= 0.0) {
        return Err(bad("attr `scale` must be > 0"));
    }
    Ok((mask, scale))
}

/// The rows' bounds `lim` (row i at position pos0 + i) as non-causal spans `[s, e)`: a row's
/// bound is p + 1, or the end e of a run of rows p..e that all share it; at most `n` (the keys).
fn spans(lim: &[u32], pos0: usize, n: usize) -> Result<Vec<(usize, usize)>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < lim.len() {
        let (p, e) = (pos0 + i, lim[i] as usize);
        if e < p + 1 || e > n {
            return Err(bad(format!(
                "attend: lim {e} for the row at {p} ({n} keys)"
            )));
        }
        if e == p + 1 {
            i += 1;
            continue;
        }
        let len = e - p;
        if i + len > lim.len() || lim[i..i + len].iter().any(|&x| x as usize != e) {
            return Err(bad(format!(
                "attend: lim {e} at {p} is not a span of rows ending at {e}"
            )));
        }
        out.push((p, e));
        i += len;
    }
    Ok(out)
}

impl Brick for Attend {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        parse(a)?;
        let Some((first, mut rest)) = ins.split_first() else {
            return Err(bad("attend: no input"));
        };
        kinds("attend", std::slice::from_ref(first), &[VKind::Act])?;
        let has_idx = rest.first().is_some_and(|t| t.kind == VKind::Idx);
        if has_idx && block_mask(a)?.is_some() {
            return Err(bad("attend: `mask: block:N` takes no idx input"));
        }
        let mut has_rows = false;
        if has_idx {
            let kw = row(&rest[0])?;
            rest = &rest[1..];
            if let Some(rt) = rest.first().filter(|t| t.kind == VKind::Act) {
                let (qd, rd) = (row(first)?, row(rt)?);
                if kw.len() != 1 || rd.len() != 2 || rd[0] != kw[0] || qd.last() != rd.last() {
                    return Err(bad(format!(
                        "attend: rows {rt:?}: want a[T,K,D] with idx[T,K] and q's D"
                    )));
                }
                has_rows = true;
                rest = &rest[1..];
            }
        }
        if flag(a, "span")? == Some(true) {
            match rest.split_last() {
                Some((t, r)) if t.kind == VKind::Ids && t.dims[..] == [Dim::T] => rest = r,
                _ => return Err(bad("attend: `span: true` takes a last input lim ids[T]")),
            }
            let none = text(a, "mask")? == Some("none");
            if has_idx || block_mask(a)?.is_some() || none {
                return Err(bad(
                    "attend: `lim` takes mask causal / window, no idx, no block mask",
                ));
            }
        }
        match rest {
            [] => {}
            [v] if v.kind == VKind::Ids && v.dims[..] == [Dim::C(1)] => {}
            _ => {
                return Err(bad(
                    "attend: inputs q (, idx[T,K] (, rows a[T,K,D])) (, version ids[1]) (, lim ids[T])",
                ));
            }
        }
        if int(a, "block", 1, 1 << 20)?.is_some() && (!has_idx || has_rows) {
            return Err(bad("attend: attr `block` needs the idx input and no rows"));
        }
        if !has_rows && (a.get("ratio").is_some() || a.get("round").is_some()) {
            return Err(bad("attend: attrs `ratio`, `round` need the rows input"));
        }
        int(a, "ratio", 1, 1024)?;
        word(a, "round", &["f16", "none"])?;
        let dims = row(&ins[0])?;
        if dims.len() != 2 {
            return Err(bad(format!("attend: input {:?}, want a[T,H,D]", ins[0])));
        }
        Ok(Sig {
            outs: vec![ty(VKind::Act, &dims)],
            weights: vec![WTy {
                slot: "sinks",
                shape: vec![u64::from(dims[0])],
                optional: true,
            }],
            state: Some(StateKind::Kv),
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
        let (mask, scale) = parse(a)?;
        let blk = block_mask(a)?;
        let input = ins.first().ok_or_else(|| bad("attend: no input"))?;
        let lim = match (flag(a, "span")? == Some(true), ins.last()) {
            (false, _) => None,
            (true, Some(l)) if ins.len() > 1 => Some(u32s(l)?.1),
            _ => return Err(bad("attend: `span: true` wants a last input lim")),
        };
        if lim.is_some() && blk.is_some() {
            return Err(bad("attend: `span` takes no block mask"));
        }
        let block = int(a, "block", 1, 1 << 20)?.unwrap_or(1) as usize;
        let idx = match ins.get(1).map(u32s) {
            Some(Ok((&[it, iw], iv))) if iw >= 1 => Some((it, iw, iv)),
            _ => None,
        };
        let crows = match ins.get(2).map(f32s) {
            Some(Ok((&[rt, rk, rd], rv))) => Some((rt, rk, rd, rv)),
            _ => None,
        };
        let ratio = int(a, "ratio", 1, 1024)?.unwrap_or(1) as usize;
        let f16 = word(a, "round", &["f16", "none"])? == Some("f16");
        let (shape, q) = f32s(input)?;
        let &[t, h, d] = shape else {
            return Err(bad(format!("attend: input shape {shape:?}, want [T,H,D]")));
        };
        let sinks = match w.first() {
            Some(Some(s)) => {
                let v = weight(s)?;
                if v.len() != h {
                    return Err(bad(format!("attend: sinks {} values, want H={h}", v.len())));
                }
                Some(v)
            }
            _ => None,
        };
        let st = st.ok_or_else(|| bad("attend: needs the Kv state"))?;
        let scale = scale.unwrap_or(1.0 / (d as f64).sqrt()) as f32;
        let mut out = vec![0f32; t * h * d];
        for s in seqs {
            let (rs, r) = (s.rows.start, s.rows.len());
            if r == 0 {
                continue;
            }
            let n = s.pos0 + r;
            let mask = match lim {
                None => mask.clone(),
                Some(l) => {
                    if l.len() != t {
                        return Err(bad(format!("attend: lim has {} rows, q {t}", l.len())));
                    }
                    MaskSpec {
                        until: spans(&l[rs..rs + r], s.pos0, n)?,
                        ..mask.clone()
                    }
                }
            };
            let kv = st
                .per_seq
                .get(s.slot)
                .ok_or_else(|| bad(format!("attend: no state for slot {}", s.slot)))?;
            let per = n * 2 * d;
            let hk = if per > 0 && kv.len() % per == 0 {
                kv.len() / per
            } else {
                0
            };
            if hk == 0 || h % hk != 0 {
                return Err(bad(format!(
                    "attend: slot {} holds {} values for {n} positions: Hk·2·D per position, Hk | H = {h}",
                    s.slot,
                    kv.len()
                )));
            }
            let row = hk * d;
            let (mut k, mut v) = (
                Vec::with_capacity(hk * n * d),
                Vec::with_capacity(hk * n * d),
            );
            for g in 0..hk {
                for p in 0..n {
                    let b = p * 2 * row + g * d;
                    k.extend_from_slice(&kv[b..b + d]);
                    v.extend_from_slice(&kv[b + row..b + row + d]);
                }
            }
            let mut qh = Vec::with_capacity(h * r * d);
            for hh in 0..h {
                for i in rs..rs + r {
                    qh.extend_from_slice(&q[(i * h + hh) * d..][..d]);
                }
            }
            if let Some(nb) = blk {
                if idx.is_some() {
                    return Err(bad("attend: `mask: block:N` takes no idx input"));
                }
                let win = mask.sliding_window.unwrap_or(usize::MAX);
                let wfb = flag(a, "window_from_block")? == Some(true);
                let group = h / hk;
                for i in 0..r {
                    let bend = ((i / nb + 1) * nb).min(r);
                    let pend = s.pos0 + bend - 1;
                    let win = if wfb {
                        win.saturating_add(bend - i / nb * nb)
                    } else {
                        win
                    };
                    let lo = (pend + 1).saturating_sub(win);
                    for hh in 0..h {
                        let qr = &qh[(hh * r + i) * d..][..d];
                        let base = (hh / group) * n;
                        let sc: Vec<f64> = (lo..=pend)
                            .map(|j| {
                                let kr = &k[(base + j) * d..][..d];
                                qr.iter()
                                    .zip(kr)
                                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                                    .sum::<f64>()
                                    * f64::from(scale)
                            })
                            .collect();
                        let sink = sinks
                            .as_ref()
                            .map_or(f64::NEG_INFINITY, |sk| f64::from(sk[hh]));
                        let m = sc.iter().copied().fold(sink, f64::max);
                        let mut z = (sink - m).exp();
                        let mut acc = vec![0f64; d];
                        for (&x, j) in sc.iter().zip(lo..=pend) {
                            let wgt = (x - m).exp();
                            z += wgt;
                            for (o, vv) in acc.iter_mut().zip(&v[(base + j) * d..][..d]) {
                                *o += wgt * f64::from(*vv);
                            }
                        }
                        let dst = ((rs + i) * h + hh) * d;
                        for (o, a) in out[dst..dst + d].iter_mut().zip(&acc) {
                            *o = (a / z) as f32;
                        }
                    }
                }
                continue;
            }
            if let Some((it, iw, iv)) = idx {
                if it != t {
                    return Err(bad(format!("attend: idx has {it} rows, q {t}")));
                }
                let group = h / hk;
                for i in 0..r {
                    let ir = &iv[(rs + i) * iw..][..iw];
                    let cnt = ir[0] as usize;
                    let list = ir
                        .get(1..1 + cnt)
                        .ok_or_else(|| bad("attend: idx count exceeds its width"))?;
                    let (lo, hi) = mask.key_range(0, s.pos0 + i, n);
                    let full = hi / block * block;
                    let own: Vec<usize> = (lo..hi)
                        .filter(|&j| {
                            crows.is_some()
                                || cnt == 0
                                || j >= full
                                || list.contains(&((j / block) as u32))
                        })
                        .collect();
                    let mut picked: Vec<&[f32]> = Vec::new();
                    if let Some((rt, rk, rd, rv)) = crows {
                        if rt != t || rk != iw - 1 || rd != d {
                            return Err(bad(format!(
                                "attend: rows [{rt},{rk},{rd}], want [{t},{},{d}]",
                                iw - 1
                            )));
                        }
                        let n_vis = (s.pos0 + i + 1) / ratio;
                        for (sl, &b) in list.iter().enumerate() {
                            if (b as usize) < n_vis {
                                picked.push(&rv[((rs + i) * rk + sl) * d..][..d]);
                            }
                        }
                    }
                    for hh in 0..h {
                        let base = (hh / group) * n;
                        let keys: Vec<(&[f32], &[f32])> = own
                            .iter()
                            .map(|&j| (&k[(base + j) * d..][..d], &v[(base + j) * d..][..d]))
                            .chain(picked.iter().map(|&p| (p, p)))
                            .collect();
                        let qr: Vec<f32> = qh[(hh * r + i) * d..][..d]
                            .iter()
                            .map(|&x| {
                                if f16 {
                                    konyok_quant::act::round_f16(&[x])[0].to_f32()
                                } else {
                                    x
                                }
                            })
                            .collect();
                        let sc: Vec<f64> = keys
                            .iter()
                            .map(|(kr, _)| {
                                qr.iter()
                                    .zip(*kr)
                                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                                    .sum::<f64>()
                                    * f64::from(scale)
                            })
                            .collect();
                        let sink = sinks
                            .as_ref()
                            .map_or(f64::NEG_INFINITY, |sk| f64::from(sk[hh]));
                        let m = sc.iter().copied().fold(sink, f64::max);
                        let mut z = (sink - m).exp();
                        let mut acc = vec![0f64; d];
                        for (&x, (_, vr)) in sc.iter().zip(&keys) {
                            let wgt = (x - m).exp();
                            z += wgt;
                            for (o, vv) in acc.iter_mut().zip(*vr) {
                                *o += wgt * f64::from(*vv);
                            }
                        }
                        let dst = ((rs + i) * h + hh) * d;
                        for (o, a) in out[dst..dst + d].iter_mut().zip(&acc) {
                            *o = if z > 0.0 { (a / z) as f32 } else { 0.0 };
                        }
                    }
                }
                continue;
            }
            let shape = AttnShape {
                batch: 1,
                n_head: h,
                n_head_kv: hk,
                seq_q: r,
                seq_k: n,
                head_dim: d,
                q_offset: s.pos0,
            };
            let mut o = attention_host(&shape, scale, &mask, &qh, &k, &v)?;
            if let Some(sk) = &sinks {
                let group = h / hk;
                for (hh, &sink) in sk.iter().enumerate() {
                    for i in 0..r {
                        let p = s.pos0 + i;
                        let (lo, hi) = mask.key_range(0, p, n);
                        if lo >= hi {
                            continue;
                        }
                        let qr = &qh[(hh * r + i) * d..][..d];
                        let base = (hh / group) * n;
                        let scores: Vec<f64> = (lo..hi)
                            .map(|j| {
                                let kr = &k[(base + j) * d..][..d];
                                let dot: f64 = qr
                                    .iter()
                                    .zip(kr)
                                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                                    .sum();
                                dot * f64::from(scale)
                            })
                            .collect();
                        let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let lse = m + scores.iter().map(|x| (x - m).exp()).sum::<f64>().ln();
                        let f = 1.0 / (1.0 + (f64::from(sink) - lse).exp());
                        for x in &mut o[(hh * r + i) * d..][..d] {
                            *x *= f as f32;
                        }
                    }
                }
            }
            for hh in 0..h {
                for i in 0..r {
                    let dst = ((rs + i) * h + hh) * d;
                    out[dst..dst + d].copy_from_slice(&o[(hh * r + i) * d..][..d]);
                }
            }
        }
        Ok(vec![HostVal::F32 {
            shape: vec![t, h, d],
            data: out,
        }])
    }
}

konyok_core::register!(BrickRegistry, Attend);
