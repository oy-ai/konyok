// SPDX-License-Identifier: Apache-2.0

//! Task M4-R54 (H, T-R;  §2 T-R, §3.2): Cube rule `c_gdn_step`, pattern
//! `cube::rules::P_GDN_DEV` (rank, numerics, back end: the `RULES` row of `gdn_step`).
//! Launches: from M4-J0's Vulkan fixtures (L49–L78; konyok-m4 §3.2 R44–R62); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): J0 fixtures.
//! Recipe: `guard` = Vulkan (`caps`); class from the fixture, and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`).

use crate::cube::rules::accepts_f32 as accepts;
use crate::cube::rules::prelude::*;
use crate::cube::rules::P_GDN_DEV;

cube_rule! {
    RULE = "gdn_step", P_GDN_DEV, rules::R_PAIR + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

/// The row's launcher (L65, `crates/konyok-gdn/src/dev/step.rs`, `gdn:1330–1439`): bufs
/// `[q, k, v, g, beta, dt_bias, a, state, out, state_out]`, args `[b, t, hk, hv, d, raw, serial]`
/// (the `step_into` order, as the Metal GDN-step fixture records it); the id is
/// confirmed from J0's Linux x86_64 + Vulkan (AMD) fixtures by C4c.
const STEP: &str = "gdn.step";

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    if rules::EMIT_IS_STUB {
        return false;
    }
    let Some(caps) = cx.caps else { return false };
    if matches!(caps.kind, DeviceKind::Cpu) {
        return false;
    }
    if cx.class.t != TBucket::One {
        return false;
    }
    let g = cx.g;
    node(g, m.root).is_ok_and(|nd| {
        nd.op == "gdn"
            && weight(nd, "dt").is_ok_and(|w| w.is_some())
            && weight(nd, "a").is_ok_and(|w| w.is_some())
    })
}

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let root = node(g, m.root)?;
    let w_dt = weight(root, "dt")?
        .ok_or_else(|| Error::Internal(format!("gdn_step: node {} has no dt weight", root.name)))?;
    let w_a = weight(root, "a")?
        .ok_or_else(|| Error::Internal(format!("gdn_step: node {} has no a weight", root.name)))?;
    let val = |b: &str| {
        m.vals
            .iter()
            .find(|(n, _)| *n == b)
            .map(|(_, v)| *v)
            .ok_or_else(|| Error::Internal(format!("gdn_step: no binding {b}")))
    };
    let (al, be) = (val("al")?, val("be")?);
    let out = *root
        .outs
        .first()
        .ok_or_else(|| Error::Internal(format!("gdn_step: node {} has no output", root.name)))?;
    let c = ld
        .x
        .downcast_mut::<CubeLoader>()
        .ok_or_else(|| Error::Internal("gdn_step: the load context is not a CubeLoader".into()))?;
    let prep = rules::RulePrep {
        bufs: vec![
            ("w.dt", c.words(w_dt)?),
            ("w.a", c.words(w_a)?),
            ("al", BufId::Val(al, 0)),
            ("be", BufId::Val(be, 0)),
            ("gdn", BufId::Val(out, 0)),
        ],
        args: vec![(STEP, Vec::new())],
        tuned: vec![(STEP, Vec::new())],
    };
    Ok(prep.into_prep())
}

fn emit(_k: &K, _m: &Match, p: &Prep, _e: &mut dyn Encoder) -> Result<()> {
    let _ = rules::RulePrep::of(p)?;
    Ok(())
}
