// SPDX-License-Identifier: Apache-2.0

//! Task V12-06 (H, 3v): `k_rope_pos`, the `rope` node with a `pos` input (konyok-m3v.md §5.1; contract
//! NV4). NV4 puts the stub in this new file instead of `k/rope.rs` (that file is written by M2b KX-rope first;
//!); V12-06 implements it here and moves no code out of `k/rope.rs`.
//!
//! Positions = the rows of input 1 (`Dyn::Ids`, 4 per row) instead of `text_pos(pos0 + j)` (`k/rope.rs`'s
//! text path); `off`: narrow, rotate, cat; `grid` through konyok-attn `RopeKind::Grid` (V12-01). Replace the
//! `not_yet` bodies so that the pos cases of `cargo test -p konyok-exec --test k_rope` pass.
//! Attrs as the brick (`bricks/rope.rs`): kind neox | normal | multi (contiguous) | imrope
//! (interleaved) | grid, n_rot (default D), theta (default 10000), sections, off; `inverse`,
//! `yarn`, `freqs` (text-position paths) are `Unsupported` here.

use crate::eager::prelude::*;
use konyok_attn::rope::{FreqConvention, RopeKind, RopeParams, RopePos};

eager_kernels! {
    K_ROPE_POS = "k_rope_pos", single("rope", 2), 0, false, None;
}

fn guard(_k: &K, _m: &Match, _cx: &SelectCx<'_>) -> bool {
    true
}

/// A number attr (`None` when absent).
fn num(a: &Attrs, k: &str) -> Option<f64> {
    match a.get(k) {
        Some(AttrVal::Val(Val::Int(v))) => Some(*v as f64),
        Some(AttrVal::Val(Val::Float(v))) => Some(*v),
        _ => None,
    }
}

/// `(params, off)` of a rope node over heads of width `d`, as the brick reads them (bricks/rope.rs
/// `params`, `ext`): `multi` contiguous, `imrope` interleaved, `grid` = `RopeKind::Grid`; `inverse`,
/// `yarn` and `freqs` are text-position attrs this kernel does not take.
fn params(a: &Attrs, d: usize) -> Result<(RopeParams, usize)> {
    for k in ["inverse", "yarn", "freqs"] {
        if !matches!(a.get(k), None | Some(AttrVal::Val(Val::Bool(false)))) {
            return Err(Error::Unsupported(format!("k_rope_pos: attr {k}")));
        }
    }
    let n_rot = num(a, "n_rot").map_or(d, |v| v as usize);
    let theta = num(a, "theta").unwrap_or(10_000.0) as f32;
    let off = num(a, "off").map_or(0, |v| v as usize);
    let sections = || -> Result<[u32; 4]> {
        let Some(AttrVal::Val(Val::List(vs))) = a.get("sections") else {
            return Err(Error::Format("rope: attr `sections` missing".into()));
        };
        let mut s = [0u32; 4];
        for (o, v) in s.iter_mut().zip(vs) {
            *o = v.as_f64().map_or(0, |x| x as u32);
        }
        Ok(s)
    };
    let kind = match a.get("kind") {
        None => RopeKind::Neox,
        Some(AttrVal::Lit(k)) => match k.as_str() {
            "neox" => RopeKind::Neox,
            "normal" => RopeKind::Normal,
            "multi" => RopeKind::Multi {
                sections: sections()?,
                interleaved: false,
            },
            "imrope" => RopeKind::Multi {
                sections: sections()?,
                interleaved: true,
            },
            "grid" => RopeKind::Grid {
                sections: sections()?,
            },
            k => return Err(Error::Unsupported(format!("rope kind {k:?}"))),
        },
        Some(v) => return Err(Error::Format(format!("rope: attr kind {v:?}"))),
    };
    if off + n_rot > d {
        return Err(Error::Format(format!(
            "rope: off {off} + n_rot {n_rot} > {d}"
        )));
    }
    Ok((
        RopeParams {
            kind,
            n_rot,
            theta,
            freq_scale: 1.0,
        },
        off,
    ))
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = (k, m, ld);
    Ok(Prep(Box::new(())))
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = (k, p);
    let mut pa = parts(cx)?;
    let g = pa.g;
    let n = node(g, m.root)?;
    let Dyn::A3(x) = pa.input(n, 0)?.clone() else {
        return Err(Error::Internal("rope: input is not [T, H, D]".into()));
    };
    let [t, h, d] = x.dims();
    let (rp, off) = params(&n.attrs, d)?;
    let Dyn::Ids(pv) = pa.input(n, 1)?.clone() else {
        return Err(Error::Internal("rope: positions are not host ids".into()));
    };
    if pv.len() != 4 * t {
        return Err(Error::Format(format!(
            "rope: {} position values for {t} rows",
            pv.len()
        )));
    }
    let pos: Vec<RopePos> = pv
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| c.map(i64::from))
        .collect();
    let mut outs = Vec::new();
    for s in pa.pass.seqs {
        let len = s.rows.len();
        let xs = x
            .clone()
            .narrow(0, s.rows.start, len)
            .swap_dims(0, 1)
            .reshape([1, h, len, d]);
        let rot = xs.clone().narrow(3, off, rp.n_rot);
        let ps = &pos[s.rows.clone()];
        let ry = if matches!(rp.kind, RopeKind::Normal) {
            crate::eager::lightops::rope_tensor(
                &rp,
                FreqConvention::for_profile(pa.pass.ops.profile),
                rot,
                ps,
            )?
        } else {
            pa.pass.ops.rope(&rp, rot, ps)?
        };
        let mut parts = Vec::with_capacity(3);
        if off > 0 {
            parts.push(xs.clone().narrow(3, 0, off));
        }
        parts.push(ry);
        if off + rp.n_rot < d {
            parts.push(xs.narrow(3, off + rp.n_rot, d - off - rp.n_rot));
        }
        let ys = Tensor::cat(parts, 3);
        outs.push(ys.reshape([h, len, d]).swap_dims(0, 1));
    }
    if outs.iter().map(|o| o.dims()[0]).sum::<usize>() != t {
        return Err(Error::Internal("rope: rows outside every sequence".into()));
    }
    pa.output(n, 0, Dyn::A3(Tensor::cat(outs, 0)))?;
    Ok(Ran::Done)
}
