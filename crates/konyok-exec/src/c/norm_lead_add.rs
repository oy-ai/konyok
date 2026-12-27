// SPDX-License-Identifier: Apache-2.0

//! Task M4-R03 (H, T-R;  §2 T-R, §3.2): Cube rule `c_norm_lead_add`, pattern
//! `cube::rules::P_NORM_LEAD_ADD` (rank, numerics, back end: the `RULES` row of `norm_lead_add`).
//! Launches: `q.add_rms_norm` (L37); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): F01.
//! Recipe: `guard` = `caps.msl`; no transform follows the norm, and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`). Every stub of this task is replaced below.

use crate::cube::rules::accepts_f32 as accepts;
use crate::cube::rules::prelude::*;
use crate::cube::rules::P_NORM_LEAD_ADD;
use crate::seams;
use konyok_ir::ty::{Dim, Graph, Node};

cube_rule! {
    RULE = "norm_lead_add", P_NORM_LEAD_ADD, rules::R_PAIR + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

/// The row's launcher (L37): bufs `[a, b, w, s, y]` where `has_b`, `[a, w, y]` where not
/// (`add_rms_norm_into`'s `ins` then `outs`; `b` = `a` and `s` = `y` when `!has_b`, the two unread
/// / unwritten), args `[n, has_b, eps bits, rows]` — `rows` (this call's rows) is the
/// step-dependent arg and `emit` appends it after the load-time args; the outputs are the
/// trailing bufs, written in place.
const LAUNCH: &str = "q.add_rms_norm";

/// The group width: the attr `over`, else the input's last dim (as the twin's `k_rms_norm`).
fn over(g: &Graph, n: &Node) -> Result<usize> {
    if n.attrs.get("over").is_some() {
        return Ok(int(&n.attrs, "over")? as usize);
    }
    match n
        .ins
        .first()
        .and_then(|&v| g.vals.get(v as usize))
        .and_then(|v| v.ty.dims.last())
    {
        Some(Dim::C(c)) => Ok(*c as usize),
        _ => Err(Error::Internal(format!("{}: no constant last dim", n.name))),
    }
}

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let Some(caps) = cx.caps else { return false };
    if !caps.msl || !matches!(cx.class.t, TBucket::One) {
        return false;
    }
    let g = cx.g;
    let Ok(norm_n) = node(g, m.root) else {
        return false;
    };
    let Some(&out) = norm_n.outs.first() else {
        return false;
    };
    seams::lead_of(g, out).is_some()
        && weight(norm_n, "g").is_ok_and(|w| w.is_some())
        && over(g, norm_n).is_ok_and(|n| n > 0 && n.is_multiple_of(4))
}

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let norm_n = node(g, m.root)?;
    let a = &norm_n.attrs;
    let eps = a.get("eps").map_or(Ok(1e-6), |_| float(a, "eps"))? as f32;
    let n = over(g, norm_n)?;
    let wi = weight(norm_n, "g")?.ok_or_else(|| {
        Error::Internal(format!("norm_lead_add: {} has no weight g", norm_n.name))
    })?;
    let out = *norm_n
        .outs
        .first()
        .ok_or_else(|| Error::Internal(format!("norm_lead_add: {} has no output", norm_n.name)))?;
    let add = m.nodes.iter().find(|n| n.bind == "add").map(|n| n.id);
    let c = ld.x.downcast_mut::<CubeLoader>().ok_or_else(|| {
        Error::Internal("norm_lead_add: the load context is not a CubeLoader".into())
    })?;
    let w = c.dense(wi, DType::F32)?;
    let bufs: Vec<(&'static str, BufId)> = match add {
        Some(id) => {
            let add_n = node(g, id)?;
            let pick = |k: &str| {
                m.vals
                    .iter()
                    .find(|(name, _)| *name == k)
                    .map(|(_, v)| *v)
                    .ok_or_else(|| Error::Internal(format!("norm_lead_add: no `{k}` binding")))
            };
            let (a, b) = (pick("a")?, pick("b")?);
            let sum = *add_n
                .outs
                .first()
                .ok_or_else(|| Error::Internal("norm_lead_add: the add has no output".into()))?;
            vec![
                ("a", BufId::Val(a, 0)),
                ("b", BufId::Val(b, 0)),
                ("w.norm", w),
                ("add", BufId::Val(sum, 0)),
                ("norm", BufId::Val(out, 0)),
            ]
        }
        None => {
            let a = *norm_n
                .ins
                .first()
                .ok_or_else(|| Error::Internal("norm_lead_add: no input".into()))?;
            vec![
                ("a", BufId::Val(a, 0)),
                ("w.norm", w),
                ("norm", BufId::Val(out, 0)),
            ]
        }
    };
    let args: Vec<u32> = vec![n as u32, u32::from(add.is_some()), eps.to_bits()];
    let tuned = {
        let launcher = LaunchRegistry::get(LAUNCH)
            .ok_or_else(|| Error::Internal(format!("norm_lead_add: no launcher {LAUNCH}")))?;
        launcher.tune(&args, &mut *c.tuner)?
    };
    let prep = rules::RulePrep {
        bufs,
        args: vec![(LAUNCH, args)],
        tuned: vec![(LAUNCH, tuned)],
    };
    Ok(prep.into_prep())
}

fn emit(_k: &K, _m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let r = rules::RulePrep::of(p)?;
    let mut a: Vec<u32> = r.args_of(LAUNCH).to_vec();
    a.push(e.step().nt as u32);
    a.extend_from_slice(r.tuned_of(LAUNCH));
    if r.bufs.iter().any(|(role, _)| *role == "b") {
        let bufs = [
            r.buf("a")?,
            r.buf("b")?,
            r.buf("w.norm")?,
            r.buf("add")?,
            r.buf("norm")?,
        ];
        rules::launch(e, LAUNCH, &a, &bufs, (1 << 3) | (1 << 4))
    } else {
        let bufs = [r.buf("a")?, r.buf("w.norm")?, r.buf("norm")?];
        rules::launch(e, LAUNCH, &a, &bufs, 1 << 2)
    }
}
