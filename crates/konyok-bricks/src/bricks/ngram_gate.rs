// SPDX-License-Identifier: Apache-2.0

//! Task B20c-ngram_gate (T-B, H): brick `ngram_gate`; accept `cargo test -p konyok-bricks --test b_ngram_gate`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! (x a[T,L,E], e a[T,(L+1)*E] (, ids ids[T])) -> a[T,L,E]. Attrs: `eps` > 0 (default 1e-6), `kind` engram | conv (default engram),
//! `media_token` 0..=u32::MAX (engram; given iff the ids input is: a row whose id is the image placeholder is a media row and
//! its `x` passes unchanged, as the old engine skipped Engram at embedding rows; pairs with `ngram_rows`' `media_token`).
//! engram: weight `g[L,E]`. conv (eval in `ngram_gate_conv`, B20d; q `ple_gate` + `ple_conv`): `taps` 1..=64 (required),
//! `dil` 1..=64 (default 1; q's `ple_ngram`); e = key[L*E] then value[E] per row; weights `nk`, `nq`, `nc` [L*E] and
//! `conv[L*E,taps]`; state `Recurrent`, its first `(taps-1)*dil*L*E` values = the conv history. `taps`, `dil` refused for engram.

use crate::attr::prelude::*;

use crate::attr::{bad, f32s, int, kinds, num, only, row, ty, u32s, weight, word};

#[derive(Debug)]
pub struct NgramGate;

impl Plugin for NgramGate {
    fn id(&self) -> &'static str {
        "ngram_gate"
    }
}

/// `(conv, eps, taps)` from the attrs; `taps` is required for conv, `taps` and `dil` are refused for engram.
fn params(a: &Attrs) -> Result<(bool, f32, Option<i64>)> {
    only(a, &["eps", "kind", "taps", "dil", "media_token"])?;
    let conv = word(a, "kind", &["engram", "conv"])? == Some("conv");
    let eps = num(a, "eps")?.unwrap_or(1e-6);
    if eps <= 0.0 {
        return Err(bad("ngram_gate: `eps` must be > 0"));
    }
    let taps = int(a, "taps", 1, 64)?;
    let dil = int(a, "dil", 1, 64)?;
    if conv != taps.is_some() || (!conv && dil.is_some()) {
        return Err(bad(
            "ngram_gate: `taps` is required for kind=conv, `taps` and `dil` are refused otherwise",
        ));
    }
    Ok((conv, eps as f32, taps))
}

/// The `media_token` attr: required with the ids input (`with`), refused without it and for kind=conv.
fn media(a: &Attrs, conv: bool, with: bool) -> Result<Option<u32>> {
    let id = int(a, "media_token", 0, i64::from(u32::MAX))?.map(|v| v as u32);
    match (with, id) {
        (true, None) => Err(bad("ngram_gate: an ids input wants attr `media_token`")),
        (false, Some(_)) => Err(bad("ngram_gate: attr `media_token` wants an ids input")),
        (_, Some(_)) if conv => Err(bad("ngram_gate: `media_token` is an engram attr")),
        _ => Ok(id),
    }
}

/// ds:model.rs `rms_norm` with no weight.
fn rms_norm(x: &mut [f32], eps: f32) {
    let mut s = 0f64;
    for v in x.iter() {
        s += f64::from(*v * *v);
    }
    let mean = (s / x.len() as f64) as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    for v in x.iter_mut() {
        *v *= scale;
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl Brick for NgramGate {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        let (conv, _, taps) = params(a)?;
        if media(a, conv, ins.len() == 3)?.is_some() {
            kinds("ngram_gate", ins, &[VKind::Act, VKind::Act, VKind::Ids])?;
            if ins[2].dims.as_slice() != [Dim::T] {
                return Err(bad(format!("ngram_gate: ids {:?}, want ids[T]", ins[2])));
            }
        } else {
            kinds("ngram_gate", ins, &[VKind::Act, VKind::Act])?;
        }
        let (x, e) = (row(&ins[0])?, row(&ins[1])?);
        let w = |slot, shape: Vec<u64>| WTy {
            slot,
            shape,
            optional: false,
        };
        match (conv, x.as_slice(), e.as_slice()) {
            (false, &[l, d], &[k]) if u64::from(k) == (u64::from(l) + 1) * u64::from(d) => {
                Ok(Sig {
                    outs: vec![ty(VKind::Act, &x)],
                    weights: vec![w("g", vec![u64::from(l), u64::from(d)])],
                    state: None,
                })
            }
            (true, &[l, d], &[k]) if u64::from(k) == (u64::from(l) + 1) * u64::from(d) => {
                let ch = u64::from(l) * u64::from(d);
                Ok(Sig {
                    outs: vec![ty(VKind::Act, &x)],
                    weights: vec![
                        w("nk", vec![ch]),
                        w("nq", vec![ch]),
                        w("nc", vec![ch]),
                        w("conv", vec![ch, taps.unwrap_or(1) as u64]),
                    ],
                    state: Some(StateKind::Recurrent),
                })
            }
            _ => Err(bad(format!(
                "ngram_gate: inputs {x:?}, {e:?}: want x[T,L,E], e[T,(L+1)*E]"
            ))),
        }
    }

    #[allow(clippy::needless_range_loop)]
    fn eval(
        &self,
        a: &Attrs,
        ins: &[HostVal],
        w: &[Option<HostW<'_>>],
        st: Option<&mut HostState>,
        seqs: &[SeqRows],
    ) -> Result<Vec<HostVal>> {
        let (conv, eps, _) = params(a)?;
        if conv {
            return super::ngram_gate_conv::eval(a, ins, w, st, seqs);
        }
        let (x, kv, ids) = match ins {
            [x, kv] => (x, kv, None),
            [x, kv, ids] => (x, kv, Some(ids)),
            _ => return Err(bad("ngram_gate: want inputs x, e (, ids)")),
        };
        let media = media(a, false, ids.is_some())?;
        let ((shape, x), (_, kv)) = (f32s(x)?, f32s(kv)?);
        let [nt, hc, n] = *shape else {
            return Err(bad("ngram_gate: want x[T,L,E]"));
        };
        let Some(Some(gw)) = w.first() else {
            return Err(bad("ngram_gate: weight `g` missing"));
        };
        let engram_gate = weight(gw)?;
        if kv.len() != nt * (hc + 1) * n || engram_gate.len() != hc * n {
            return Err(bad("ngram_gate: e or g does not match x"));
        }
        let is_media: Vec<bool> = match (ids, media) {
            (Some(ids), Some(m)) => {
                let (_, ids) = u32s(ids)?;
                if ids.len() != nt {
                    return Err(bad("ngram_gate: ids do not match x"));
                }
                ids.iter().map(|&t| t == m).collect()
            }
            _ => vec![false; nt],
        };
        let mut x = x.to_vec();
        let inv = 1.0 / (n as f32).sqrt();
        for t in (0..nt).filter(|&t| !is_media[t]) {
            let kvt = &kv[t * (hc + 1) * n..(t + 1) * (hc + 1) * n];
            let value = &kvt[hc * n..(hc + 1) * n];
            for h in 0..hc {
                let xs = &mut x[(t * hc + h) * n..(t * hc + h + 1) * n];
                let mut xn = xs.to_vec();
                rms_norm(&mut xn, eps);
                let mut kn = kvt[h * n..(h + 1) * n].to_vec();
                rms_norm(&mut kn, eps);
                let mut s = 0f64;
                for i in 0..n {
                    s += f64::from(xn[i] * kn[i] * engram_gate[h * n + i]);
                }
                let dotv = s as f32 * inv;
                let mag = dotv.abs().max(1e-6).sqrt();
                let sign = if dotv < 0.0 { -1.0 } else { 1.0 };
                let gate = sigmoid(mag * sign);
                for (xv, vv) in xs.iter_mut().zip(value) {
                    *xv += vv * gate;
                }
            }
        }
        Ok(vec![HostVal::F32 {
            shape: shape.to_vec(),
            data: x,
        }])
    }
}

konyok_core::register!(BrickRegistry, NgramGate);
