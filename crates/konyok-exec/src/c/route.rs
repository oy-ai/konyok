// SPDX-License-Identifier: Apache-2.0

//! Task M4-R34 (H, T-R;  §2 T-R, §3.2): Cube rule `c_route`, pattern
//! `cube::rules::P_ROUTE` (rank, numerics, back end: the `RULES` row of `route`).
//! Launches: `q.moe_route` (L39); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): `q:moe.rs:167–267`.
//! Recipe: `guard` = Metal, and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`). Every stub of this task is replaced below.

use crate::cube::rules::accepts_f32 as accepts;
use crate::cube::rules::prelude::*;
use crate::cube::rules::P_ROUTE;
use konyok_quant::cube::moe::{MAX_EXPERTS, MAX_USED};

cube_rule! {
    RULE = "route", P_ROUTE, rules::R_SINGLE + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

/// The row's launcher (L39): bufs `[logits, ids, weights]`, args `[tokens, e, k, norm_w, scale]`.
/// `tokens` (the first arg) is step-dependent, so `RulePrep::args` keeps the rest and `emit`
/// prepends this call's rows.
const LAUNCH: &str = "q.moe_route";

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let Some(caps) = cx.caps else { return false };
    if !caps.msl || !matches!(cx.class.t, TBucket::One) {
        return false;
    }
    let g = cx.g;
    let Ok(root) = node(g, m.root) else {
        return false;
    };
    if !crate::k::route::is_plain_softmax(root) {
        return false;
    }
    let Ok(k) = int(&root.attrs, "k") else {
        return false;
    };
    let Ok(k) = usize::try_from(k) else {
        return false;
    };
    let Some((_, x)) = m.vals.iter().find(|(n, _)| *n == "x") else {
        return false;
    };
    let Some(Dim::C(e)) = g.vals[*x as usize].ty.dims.last() else {
        return false;
    };
    let e = *e as usize;
    k > 0 && k <= MAX_USED.min(e) && e <= MAX_EXPERTS
}

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let root = node(g, m.root)?;
    let k = usize::try_from(int(&root.attrs, "k")?)
        .map_err(|_| Error::Internal("route: k does not fit usize".into()))?;
    let norm_w = matches!(
        root.attrs.get("renorm"),
        Some(AttrVal::Val(Val::Bool(true)))
    );
    let scale = if root.attrs.get("scale").is_some() {
        float(&root.attrs, "scale")? as f32
    } else {
        0.0
    };
    let x = m
        .vals
        .iter()
        .find(|(n, _)| *n == "x")
        .map(|(_, v)| *v)
        .ok_or_else(|| Error::Internal("route: no `x` binding".into()))?;
    let e = match g.vals[x as usize].ty.dims.last() {
        Some(Dim::C(e)) => *e as usize,
        _ => return Err(Error::Internal(format!("route: value {x} is not [T, N]"))),
    };
    let sel = *root
        .outs
        .first()
        .ok_or_else(|| Error::Internal(format!("route: node {} has no output", root.name)))?;
    let args: Vec<u32> = vec![e as u32, k as u32, norm_w as u32, scale.to_bits()];
    let c =
        ld.x.downcast_mut::<CubeLoader>()
            .ok_or_else(|| Error::Internal("route: the load context is not a CubeLoader".into()))?;
    let tuned = {
        let launcher = LaunchRegistry::get(LAUNCH)
            .ok_or_else(|| Error::Internal(format!("route: no launcher {LAUNCH}")))?;
        launcher.tune(&args, &mut *c.tuner)?
    };
    let prep = rules::RulePrep {
        bufs: vec![
            ("x", BufId::Val(x, 0)),
            ("sel", BufId::Val(sel, 0)),
            ("w.sel", BufId::Val(sel, 1)),
        ],
        args: vec![(LAUNCH, args)],
        tuned: vec![(LAUNCH, tuned)],
    };
    Ok(prep.into_prep())
}

fn emit(_k: &K, _m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let r = rules::RulePrep::of(p)?;
    let mut a = vec![e.step().nt as u32];
    a.extend_from_slice(r.args_of(LAUNCH));
    a.extend_from_slice(r.tuned_of(LAUNCH));
    let bufs = [r.buf("x")?, r.buf("sel")?, r.buf("w.sel")?];
    rules::launch(e, LAUNCH, &a, &bufs, (1 << 1) | (1 << 2))
}
