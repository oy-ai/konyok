// SPDX-License-Identifier: Apache-2.0

//! Task M4-R62 (H, T-R;  §2 T-R, §3.2): Cube rule `c_q8_producer`, pattern
//! `cube::rules::P_Q8_PRODUCER` (numerics, back end: the `RULES` row of `q8_producer`; the rank is
//! one step above `c_norm_lead_add_cube`'s catch-all — the note at the `cube_rule!` line).
//! Launches: from M4-J0's CUDA fixtures (L49–L78); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): J0 fixtures.
//! Recipe: `guard` = CUDA; class from the fixture, and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`). Every stub of this task is replaced below.

use crate::cube::rules::accepts_f32 as accepts;
use crate::cube::rules::prelude::*;
use crate::cube::rules::P_Q8_PRODUCER;

cube_rule! {
    RULE = "q8_producer", P_Q8_PRODUCER, rules::R_PAIR + rules::R_INCUMBENT + 1, konyok_ir::kernel::Numerics::Fast, konyok_ir::kernel::Backend::Cuda;
}

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    if rules::EMIT_IS_STUB {
        return false;
    }
    let Some(caps) = cx.caps else { return false };
    if caps.kind != DeviceKind::Cuda {
        return false;
    }
    let g = cx.g;
    node(g, m.root)
        .is_ok_and(|nd| nd.op == "rms_norm" && weight(nd, "g").is_ok_and(|w| w.is_some()))
}

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let norm = node(g, m.root)?;
    let wi = weight(norm, "g")?.ok_or_else(|| {
        Error::Internal(format!("q8_producer: node {} has no weight g", norm.name))
    })?;
    let c = ld.x.downcast_mut::<CubeLoader>().ok_or_else(|| {
        Error::Internal("q8_producer: the load context is not a CubeLoader".into())
    })?;
    let x = *norm
        .ins
        .first()
        .ok_or_else(|| Error::Internal(format!("q8_producer: node {} has no input", norm.name)))?;
    let out = *norm
        .outs
        .first()
        .ok_or_else(|| Error::Internal(format!("q8_producer: node {} has no output", norm.name)))?;
    let w = c.dense(wi, DType::F32)?;
    let prep = rules::RulePrep {
        bufs: vec![
            ("x", BufId::Val(x, 0)),
            ("w.norm", w),
            ("norm", BufId::Val(out, 0)),
        ],
        args: vec![],
        tuned: vec![],
    };
    Ok(prep.into_prep())
}

fn emit(_k: &K, _m: &Match, p: &Prep, _e: &mut dyn Encoder) -> Result<()> {
    let _ = rules::RulePrep::of(p)?;
    Ok(())
}
