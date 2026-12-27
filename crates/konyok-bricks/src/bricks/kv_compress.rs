// SPDX-License-Identifier: Apache-2.0

//! Task B18-kv_compress (T-B, H): brick `kv_compress`; accept `cargo test -p konyok-bricks --test b_kv_compress`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! a[T,E] -> version ids[1]; state `Rows`. Attrs: `ratio` 1..=1024, `dim` 1..=65536 (required), `eps` > 0 (default 1e-6).
//! Weights `w[dim,E]`, `gate[dim,E]` (ratio > 1 only), `g[dim]`. The version value may stay unbound. Eval: per position the rows
//! `w.x` and `gate.x`; a block of `ratio` positions completes a row = rms_norm(sum_j softmax_j(score[j]) * kv[j]) * g (softmax per
//! channel). State vector: the completed rows (`pos0/ratio` of them, `dim` each), then the pending positions (kv, score).
//! Reference: ds:model.rs:570–632 (the compressor of the KV-source layers; the indexer keys and the rope of the
//! row are other nodes). The version value is the number of completed rows held, summed over the call's sequences.
//! N07 re-spec (all optional, absent = the rows above): `idx_dim` appends the indexer key to each row (weights
//! `idx_k[idx_dim,dim]`, `idx_k_norm[idx_dim]`): k = rms_norm(idx_k . row) * idx_k_norm of the normed row, so a row is
//! `dim + idx_dim` wide (`index` reads it with row_w = dim + idx_dim, off = dim); `n_rot` (even, <= dim, <= idx_dim),
//! `theta`, `yarn`: the last n_rot dims of the row and of the key roped at the block's first position (ds rope, NORMAL
//! mode, by the `rope` brick); `round` f16 | none: rows rounded to f16 (ds `round_f16`).

use crate::attr;
use crate::bricks::index::ds_rope;
use crate::attr::prelude::*;

const ATTRS: &[&str] = &[
    "ratio", "dim", "eps", "idx_dim", "n_rot", "theta", "yarn", "round",
];

#[derive(Debug)]
pub struct KvCompress;

impl Plugin for KvCompress {
    fn id(&self) -> &'static str {
        "kv_compress"
    }
}

/// `(ratio, dim, eps)`.
fn params(a: &Attrs) -> Result<(usize, usize, f32)> {
    attr::only(a, ATTRS)?;
    let ratio = attr::need(attr::int(a, "ratio", 1, 1024)?, "ratio")? as usize;
    let dim = attr::need(attr::int(a, "dim", 1, 65536)?, "dim")? as usize;
    let eps = attr::num(a, "eps")?.unwrap_or(1e-6);
    if eps <= 0.0 {
        return Err(attr::bad(format!("attr `eps` = {eps}: want a number > 0")));
    }
    Ok((ratio, dim, eps as f32))
}

/// The indexer-key and rope extension (N07 re-spec; all absent = the plain compressed rows).
struct Ext {
    /// Width of the indexer key appended to each row (0 = none).
    idx_dim: usize,
    n_rot: usize,
    theta: f32,
    /// Rows rounded to f16 (`round=f16`, ds `round_f16`).
    f16: bool,
}

fn ext(a: &Attrs, dim: usize) -> Result<Ext> {
    let idx_dim = attr::int(a, "idx_dim", 1, 65536)?.unwrap_or(0) as usize;
    let n_rot = attr::int(a, "n_rot", 0, 65536)?.unwrap_or(0) as usize;
    if !n_rot.is_multiple_of(2) || n_rot > dim || (idx_dim > 0 && n_rot > idx_dim) {
        return Err(attr::bad(format!(
            "kv_compress: n_rot {n_rot}: want even, <= dim and <= idx_dim"
        )));
    }
    let theta = attr::num(a, "theta")?.unwrap_or(10000.0);
    if theta <= 0.0 {
        return Err(attr::bad(format!("kv_compress: theta {theta}: want > 0")));
    }
    if n_rot == 0 && (a.get("yarn").is_some() || a.get("theta").is_some()) {
        return Err(attr::bad("kv_compress: `theta` / `yarn` need n_rot > 0"));
    }
    if n_rot > 0 {
        let mut at: Vec<(String, AttrVal)> = vec![
            ("kind".into(), AttrVal::Lit("normal".into())),
            ("n_rot".into(), AttrVal::Val(Val::Int(n_rot as i64))),
        ];
        at.extend(a.get("yarn").map(|y| ("yarn".to_string(), y.clone())));
        BrickRegistry::require("rope")?
            .infer(&Attrs(at), &[attr::ty(VKind::Act, &[1, dim as u32])])?;
    }
    let f16 = attr::word(a, "round", &["f16", "none"])? == Some("f16");
    Ok(Ext {
        idx_dim,
        n_rot,
        theta: theta as f32,
        f16,
    })
}

/// `m[dim, e] . x[e]`.
fn matvec(m: &[f32], x: &[f32], dim: usize) -> Vec<f32> {
    let e = x.len();
    (0..dim)
        .map(|d| {
            m[d * e..(d + 1) * e]
                .iter()
                .zip(x)
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect()
}

/// Cut the state of one sequence back to `pos0` positions (a rewind), or refuse a gap.
fn rewind(v: &mut Vec<f32>, pos0: usize, ratio: usize, rw: usize, dim: usize) -> Result<()> {
    let (nrows, npend) = (pos0 / ratio, pos0 % ratio);
    let keep = nrows * rw + 2 * npend * dim;
    let held = v.len();
    let ok = if held == keep {
        true
    } else if npend == 0 {
        held > keep && held >= nrows * rw
    } else {
        held > keep
            && (held - nrows * rw).is_multiple_of(2 * dim)
            && (held - nrows * rw) / (2 * dim) < ratio
    };
    if !ok {
        return Err(attr::bad(format!(
            "kv_compress: state of {held} values does not reach position {pos0}"
        )));
    }
    v.truncate(keep);
    Ok(())
}

impl Brick for KvCompress {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        let (ratio, dim, _) = params(a)?;
        let x = ext(a, dim)?;
        attr::kinds("kv_compress", ins, &[VKind::Act])?;
        let r = attr::row(&ins[0])?;
        if r.len() != 1 {
            return Err(attr::bad(format!(
                "kv_compress: input {:?}: want a[T,E]",
                ins[0]
            )));
        }
        let (e, dim) = (u64::from(r[0]), dim as u64);
        let wt = |slot, shape: Vec<u64>| WTy {
            slot,
            shape,
            optional: false,
        };
        let mut weights = vec![wt("w", vec![dim, e])];
        if ratio > 1 {
            weights.push(wt("gate", vec![dim, e]));
        }
        weights.push(wt("g", vec![dim]));
        if x.idx_dim > 0 {
            weights.push(wt("idx_k", vec![x.idx_dim as u64, dim]));
            weights.push(wt("idx_k_norm", vec![x.idx_dim as u64]));
        }
        Ok(Sig {
            outs: vec![VTy::new(VKind::Ids, &[Dim::C(1)])],
            weights,
            state: Some(StateKind::rows(RowsPlace::Device, Some(ratio as u32))),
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
        let (ratio, dim, eps) = params(a)?;
        let xt = ext(a, dim)?;
        let (idim, rw) = (xt.idx_dim, dim + xt.idx_dim);
        let st = st.ok_or_else(|| attr::bad("kv_compress: needs its `Rows` state"))?;
        let (shape, x) = attr::f32s(
            ins.first()
                .ok_or_else(|| attr::bad("kv_compress: no input"))?,
        )?;
        let e = match shape {
            [_, e] => *e,
            _ => {
                return Err(attr::bad(format!(
                    "kv_compress: input shape {shape:?}: want [T, E]"
                )));
            }
        };
        let slot = |i: usize, name: &str, n: usize| -> Result<Vec<f32>> {
            let v = match w.get(i) {
                Some(Some(h)) => attr::weight(h)?,
                _ => return Err(attr::bad(format!("kv_compress: weight `{name}` missing"))),
            };
            if v.len() != n {
                return Err(attr::bad(format!(
                    "kv_compress: weight `{name}` has {} values, want {n}",
                    v.len()
                )));
            }
            Ok(v)
        };
        let wkv = slot(0, "w", dim * e)?;
        let (gate, g) = if ratio > 1 {
            (Some(slot(1, "gate", dim * e)?), slot(2, "g", dim)?)
        } else {
            (None, slot(1, "g", dim)?)
        };
        let ng = if ratio > 1 { 3 } else { 2 };
        let ik = if idim > 0 {
            Some((
                slot(ng, "idx_k", idim * dim)?,
                slot(ng + 1, "idx_k_norm", idim)?,
            ))
        } else {
            None
        };
        let mut held = 0u32;
        for s in seqs {
            let v = st
                .per_seq
                .get_mut(s.slot)
                .ok_or_else(|| attr::bad(format!("kv_compress: no state for slot {}", s.slot)))?;
            rewind(v, s.pos0, ratio, rw, dim)?;
            for (i, r) in s.rows.clone().enumerate() {
                let xr = x
                    .get(r * e..(r + 1) * e)
                    .ok_or_else(|| attr::bad(format!("kv_compress: row {r} out of the input")))?;
                v.extend(matvec(&wkv, xr, dim));
                match &gate {
                    Some(gw) => v.extend(matvec(gw, xr, dim)),
                    None => v.extend(std::iter::repeat_n(0.0, dim)),
                }
                let pos = s.pos0 + i;
                if (pos + 1) % ratio != 0 {
                    continue;
                }
                let p0 = v.len() - ratio * 2 * dim;
                let pend = v.split_off(p0);
                let at = |j: usize, d: usize, sc: usize| pend[j * 2 * dim + sc * dim + d];
                let mut comp: Vec<f32> = (0..dim)
                    .map(|d| {
                        let mx = (0..ratio)
                            .map(|j| at(j, d, 1))
                            .fold(f32::NEG_INFINITY, f32::max);
                        let ex: Vec<f32> = (0..ratio).map(|j| (at(j, d, 1) - mx).exp()).collect();
                        let sum: f32 = ex.iter().sum();
                        (0..ratio).map(|j| at(j, d, 0) * (ex[j] / sum)).sum()
                    })
                    .collect();
                let inv = 1.0 / (comp.iter().map(|c| c * c).sum::<f32>() / dim as f32 + eps).sqrt();
                comp.iter_mut().zip(&g).for_each(|(c, g)| *c *= inv * g);
                let s0 = pos + 1 - ratio;
                if let Some((wk, kn)) = &ik {
                    let mut k = matvec(wk, &comp, idim);
                    let inv =
                        1.0 / (k.iter().map(|c| c * c).sum::<f32>() / idim as f32 + eps).sqrt();
                    k.iter_mut().zip(kn).for_each(|(c, g)| *c *= inv * g);
                    if xt.n_rot > 0 {
                        ds_rope(&mut k, idim, xt.n_rot, xt.theta, a.get("yarn"), s0)?;
                    }
                    if xt.n_rot > 0 {
                        ds_rope(&mut comp, dim, xt.n_rot, xt.theta, a.get("yarn"), s0)?;
                    }
                    comp.extend(k);
                } else if xt.n_rot > 0 {
                    ds_rope(&mut comp, dim, xt.n_rot, xt.theta, a.get("yarn"), s0)?;
                }
                if xt.f16 {
                    comp = konyok_quant::act::round_f16(&comp)
                        .iter()
                        .map(|h| h.to_f32())
                        .collect();
                }
                let at_row = (pos / ratio) * rw;
                v.splice(at_row..at_row, comp);
            }
            let rows = (s.pos0 + s.rows.len()) / ratio;
            held = held.saturating_add(u32::try_from(rows).unwrap_or(u32::MAX));
        }
        Ok(vec![HostVal::U32 {
            shape: vec![1],
            data: vec![held],
        }])
    }
}

konyok_core::register!(BrickRegistry, KvCompress);
