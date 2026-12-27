// SPDX-License-Identifier: Apache-2.0

//! Task M4-R01 (H, T-R;  §2 T-R, §3.2): Cube rule `c_rms_norm`, pattern
//! `cube::rules::P_RMS_NORM` (rank, numerics, back end: the `RULES` row of `rms_norm`).
//! Launches: `ops.rms_norm` (L01); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): `konyok-ops/src/cube.rs` `rms_norm_into`.
//! Recipe: `guard` = any class; `describe` Some, and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`).

use crate::cube::rules::accepts_f32 as accepts;
use crate::cube::rules::prelude::*;
use crate::cube::rules::P_RMS_NORM;
use crate::seams;
use konyok_ir::ty::{Dim, Graph, Node};

cube_rule! {
    RULE = "rms_norm", P_RMS_NORM, rules::R_PAIR + rules::R_INCUMBENT + 1, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

/// The row's launcher (L01): bufs `[x, w, out]`, args `[rows, n, eps]` — `rows` (this call's rows
/// times the value's constant row factor) is the step-dependent arg and `emit` puts it first.
const LAUNCH: &str = "ops.rms_norm";

/// The pseudo-launcher key of the row factor fixed at load: `rows = factor × e.step().nt`
/// (`n` is the group width, so a `[t, c…]` value of `Π c` values per row has `Π c / n` groups).
const ROWS: &str = "c_rms_norm.rows";

/// The group width (`n`) and the per-call row factor of `n`'s input: `a[T, C…]` with `n` the attr
/// `over` else the last dim, and the factor `Π C / n` (1 for the usual `a[T, n]`).
fn shape(g: &Graph, n: &Node) -> Option<(usize, usize)> {
    let x = *n.ins.first()?;
    let ty = &g.vals.get(x as usize)?.ty;
    let (first, rest) = ty.dims.split_first()?;
    if *first != Dim::T || rest.is_empty() {
        return None;
    }
    let mut total = 1usize;
    for d in rest {
        match d {
            Dim::C(c) => total = total.checked_mul(*c as usize)?,
            Dim::T => return None,
        }
    }
    let width = if n.attrs.get("over").is_some() {
        int(&n.attrs, "over").ok()? as usize
    } else {
        match rest.last()? {
            Dim::C(c) => *c as usize,
            Dim::T => return None,
        }
    };
    if width == 0 || !total.is_multiple_of(width) {
        return None;
    }
    Some((width, total / width))
}

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    if cx.caps.is_none() {
        return false;
    }
    let g = cx.g;
    let Ok(norm_n) = node(g, m.root) else {
        return false;
    };
    let Some((n, _)) = shape(g, norm_n) else {
        return false;
    };
    if !weight(norm_n, "g").is_ok_and(|w| w.is_some()) {
        return false;
    }
    let Some(&x) = norm_n.ins.first() else {
        return false;
    };
    let r03 = cx.caps.is_some_and(|c| c.msl)
        && matches!(cx.class.t, TBucket::One)
        && n.is_multiple_of(4)
        && norm_n
            .outs
            .first()
            .is_some_and(|&out| seams::lead_of(g, out).is_some());
    let selected = g
        .vals
        .get(x as usize)
        .and_then(|v| v.src)
        .is_some_and(|id| node(g, id).is_ok_and(|p| p.op == "select_rows"));
    !r03 && !selected
}

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let norm_n = node(g, m.root)?;
    let a = &norm_n.attrs;
    let eps = a.get("eps").map_or(Ok(1e-6), |_| float(a, "eps"))? as f32;
    let (n, factor) = shape(g, norm_n).ok_or_else(|| {
        Error::Internal(format!(
            "rms_norm: {} is not a norm over a[T, C…]",
            norm_n.name
        ))
    })?;
    let wi = weight(norm_n, "g")?
        .ok_or_else(|| Error::Internal(format!("rms_norm: {} has no weight g", norm_n.name)))?;
    let x = *norm_n
        .ins
        .first()
        .ok_or_else(|| Error::Internal(format!("rms_norm: {} has no input", norm_n.name)))?;
    let out = *norm_n
        .outs
        .first()
        .ok_or_else(|| Error::Internal(format!("rms_norm: {} has no output", norm_n.name)))?;
    let c = ld
        .x
        .downcast_mut::<CubeLoader>()
        .ok_or_else(|| Error::Internal("rms_norm: the load context is not a CubeLoader".into()))?;
    let w = c.dense(wi, DType::F32)?;
    let args = vec![n as u32, eps.to_bits()];
    let tuned = {
        let launcher = LaunchRegistry::get(LAUNCH)
            .ok_or_else(|| Error::Internal(format!("rms_norm: no launcher {LAUNCH}")))?;
        launcher.tune(&args, &mut *c.tuner)?
    };
    let prep = rules::RulePrep {
        bufs: vec![
            ("x", BufId::Val(x, 0)),
            ("w.g", w),
            ("norm", BufId::Val(out, 0)),
        ],
        args: vec![(LAUNCH, args), (ROWS, vec![factor as u32])],
        tuned: vec![(LAUNCH, tuned)],
    };
    Ok(prep.into_prep())
}

fn emit(_k: &K, _m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let r = rules::RulePrep::of(p)?;
    let load = r.args_of(LAUNCH);
    let (Some(&n), Some(&eps)) = (load.first(), load.get(1)) else {
        return Err(Error::Internal("rms_norm: no load-time args".into()));
    };
    let factor = r.args_of(ROWS).first().copied().unwrap_or(1) as usize;
    let rows = e
        .step()
        .nt
        .checked_mul(factor)
        .and_then(|r| u32::try_from(r).ok())
        .ok_or_else(|| Error::Internal("rms_norm: rows overflow u32".into()))?;
    let mut a: Vec<u32> = vec![rows, n, eps];
    a.extend_from_slice(r.tuned_of(LAUNCH));
    let bufs = [r.buf("x")?, r.buf("w.g")?, r.buf("norm")?];
    rules::launch(e, LAUNCH, &a, &bufs, 1 << 2)
}
