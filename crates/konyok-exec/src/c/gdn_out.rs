// SPDX-License-Identifier: Apache-2.0

//! Task M4-R09 (H, T-R;  §2 T-R, §3.2): Cube rule `c_gdn_out`, pattern
//! `cube::rules::P_GDN_OUT` (rank, numerics, back end: the `RULES` row of `gdn_out`).
//! Launches: `ops.rms_norm_gated` (L08); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): `ops:1981–2004`.
//! Recipe: `guard` = any class, and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`).

use crate::cube::rules::accepts_f32 as accepts;
use crate::cube::rules::prelude::*;
use crate::cube::rules::P_GDN_OUT;
use konyok_ir::ty::{Dim, Node};

cube_rule! {
    RULE = "gdn_out", P_GDN_OUT, rules::R_PAIR, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

/// The row's launcher (L08): `ops.rms_norm_gated`, bufs `[x, w, z, out]`, args `[rows, n, eps bits]`
/// (the header of `crates/konyok-ops/src/dev/rms_norm_gated.rs`). `rows` is this call's rows
/// (`t · Gv`: one row per token and value head), `n` the group width (`over`, the head dim).
const LAUNCH: &str = "ops.rms_norm_gated";

/// The group width: the attr `over`, else the row's last dim (as the twin's `k_rms_norm`).
fn over(g: &konyok_ir::Graph, n: &Node) -> Result<usize> {
    if n.attrs.get("over").is_some() {
        return Ok(int(&n.attrs, "over")? as usize);
    }
    last(g, n)
}

/// The last dim of `n`'s output (the row's width, `Gv · over` for the GDN norm).
fn last(g: &konyok_ir::Graph, n: &Node) -> Result<usize> {
    match n
        .outs
        .first()
        .and_then(|&v| g.vals.get(v as usize))
        .and_then(|v| v.ty.dims.last())
    {
        Some(Dim::C(c)) => Ok(*c as usize),
        _ => Err(Error::Internal(format!("{}: no constant last dim", n.name))),
    }
}

/// `(row factor, group width)` of the match's `rms_norm`: the number of rows of a call is the
/// step's tokens times the factor (`Gv` = `width / over`).
fn shape(g: &konyok_ir::Graph, norm_n: &Node) -> Result<(usize, usize)> {
    let n = over(g, norm_n)?;
    let width = last(g, norm_n)?;
    if n == 0 || !width.is_multiple_of(n) {
        return Err(Error::Internal(format!(
            "gdn_out: {}: width {width} is not a multiple of over {n}",
            norm_n.name
        )));
    }
    Ok((width / n, n))
}

/// The value bound as `b`.
fn val(m: &Match, b: &str) -> Result<ValId> {
    m.vals
        .iter()
        .find(|(n, _)| *n == b)
        .map(|(_, v)| *v)
        .ok_or_else(|| Error::Internal(format!("gdn_out: no binding {b}")))
}

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let Some(caps) = cx.caps else { return false };
    let Ok(norm_n) = bound(m, "norm").and_then(|id| node(cx.g, id)) else {
        return false;
    };
    let Ok((_nv, n)) = shape(cx.g, norm_n) else {
        return false;
    };
    let Ok(root) = node(cx.g, m.root) else {
        return false;
    };
    matches!(text(&root.attrs, "fn"), Ok("silu"))
        && weight(norm_n, "g").is_ok_and(|w| w.is_some())
        && LaunchRegistry::get(LAUNCH)
            .is_some_and(|l| l.describe(&[1, n as u32, 0], caps).is_some())
}

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let norm_n = node(g, bound(m, "norm")?)?;
    let (nv, n) = shape(g, norm_n)?;
    let eps = match norm_n.attrs.get("eps") {
        Some(_) => float(&norm_n.attrs, "eps")? as f32,
        None => 1e-6,
    };
    let wi = weight(norm_n, "g")?
        .ok_or_else(|| Error::Internal(format!("gdn_out: {} has no weight g", norm_n.name)))?;
    let root = node(g, m.root)?;
    let out = *root
        .outs
        .first()
        .ok_or_else(|| Error::Internal(format!("gdn_out: {} has no output", root.name)))?;
    let (o, z) = (val(m, "o")?, val(m, "z")?);
    let c = ld
        .x
        .downcast_mut::<CubeLoader>()
        .ok_or_else(|| Error::Internal("gdn_out: the load context is not a CubeLoader".into()))?;
    let w = c.dense(wi, DType::F32)?;
    let args = vec![nv as u32, n as u32, eps.to_bits()];
    let tuned = {
        let launcher = LaunchRegistry::get(LAUNCH)
            .ok_or_else(|| Error::Internal(format!("gdn_out: no launcher {LAUNCH}")))?;
        launcher.tune(&[1, n as u32, eps.to_bits()], &mut *c.tuner)?
    };
    Ok(rules::RulePrep {
        bufs: vec![
            ("o", BufId::Val(o, 0)),
            ("w.norm", w),
            ("z", BufId::Val(z, 0)),
            ("gate", BufId::Val(out, 0)),
        ],
        args: vec![(LAUNCH, args)],
        tuned: vec![(LAUNCH, tuned)],
    }
    .into_prep())
}

fn emit(_k: &K, _m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let r = rules::RulePrep::of(p)?;
    let fixed = r.args_of(LAUNCH);
    let [nv, n, eps] = <[u32; 3]>::try_from(fixed)
        .map_err(|_| Error::Internal("gdn_out: no load-time args".into()))?;
    let mut a = vec![(e.step().nt as u32) * nv, n, eps];
    a.extend_from_slice(r.tuned_of(LAUNCH));
    let bufs = [r.buf("o")?, r.buf("w.norm")?, r.buf("z")?, r.buf("gate")?];
    rules::launch(e, LAUNCH, &a, &bufs, 1 << 3)
}
