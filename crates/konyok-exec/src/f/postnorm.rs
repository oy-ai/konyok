// SPDX-License-Identifier: Apache-2.0

//! Task GM5 (H), konyok-m2b §5 (line numbers at `4c1df10`): gemma4 `stack` `g4:lib.rs:1149–1152` (`norm(o) + x`, tap `attn_out`),
//! `1166–1172` (`norm(f) + a`, `mul_scalar(out_scale)`, tap `l_out`); prepare ← `814–817`, `835`,
//! `838`; on `seams::PostnormParts`. `f_postnorm_add` taps under its `add` node's id when that is
//! `attn_out`.
//!
//! Move the cited lines unchanged behind `prepare` and `run`, as the M2a lifts (template T-F).

use crate::eager::cx::{bound, float, int, loader, node, parts, weight};
use crate::eager::vals::Dyn;
use crate::f::shared::{input_width, prepared};
use crate::seams;
use konyok_core::{Error, Result};
use konyok_graph::RmsNorm;
use konyok_ir::kernel::{LoadCx, Prep, Ran, RunCx};
use konyok_ir::{Match, SelectCx};

eager_kernels! {
    F_POSTNORM_ADD = "f_postnorm_add", seams::P_POSTNORM_ADD, 12, true, None;
    F_POSTNORM_OUT = "f_postnorm_out", seams::P_POSTNORM_OUT, 12, true, None;
}

/// Guard: `norm` is `rms_norm` with a weight; `f_postnorm_out`: `scale.over == 1`.
fn guard(k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let norm_ok = bound(m, "norm")
        .and_then(|id| node(cx.g, id))
        .is_ok_and(|n| weight(n, "g").is_ok_and(|w| w.is_some()));
    let over_ok = k.id != "f_postnorm_out"
        || node(cx.g, m.root).is_ok_and(|n| int(&n.attrs, "over").is_ok_and(|o| o == 1));
    norm_ok && over_ok
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let root = node(g, m.root)?;
    let nm = node(g, bound(m, "norm")?)?;
    let w = input_width(g, nm)?;
    let eps = float(&nm.attrs, "eps")? as f32;
    let wi =
        weight(nm, "g")?.ok_or_else(|| Error::Internal(format!("{}: no norm weight", nm.name)))?;
    let l = loader(ld)?;
    let norm = RmsNorm::new(l.vec1(wi, w)?, f64::from(eps))?;
    let (out_scale, tap) = if k.id == "f_postnorm_out" {
        let s = weight(root, "s")?.map(|si| l.dense(si, 1)).transpose()?;
        (s.map(|v| v[0]), "l_out")
    } else if root.name == "attn_out" {
        (None, "attn_out")
    } else {
        (None, "")
    };
    Ok(Prep(Box::new(seams::PostnormParts {
        norm,
        out_scale,
        tap,
    })))
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let pp: &seams::PostnormParts = prepared(p, "f_postnorm")?;
    let mut pa = parts(cx)?;
    let root = node(pa.g, m.root)?;
    let add = node(pa.g, bound(m, "add")?)?;
    let nm = node(pa.g, bound(m, "norm")?)?;
    let x = pa.input(add, 0)?.a2()?;
    let o = pa.input(nm, 0)?.a2()?;
    let mut y = pp.norm.forward(o)? + x;
    if let Some(s) = pp.out_scale {
        y = y.mul_scalar(s);
    }
    if !pp.tap.is_empty() {
        pa.tap(pp.tap, root.layer, &y)?;
    }
    pa.output(root, 0, Dyn::A2(y))?;
    Ok(Ran::Done)
}
