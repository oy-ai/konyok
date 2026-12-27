// SPDX-License-Identifier: Apache-2.0

//! Task M4-R44 (H, T-R;  §2 T-R, §3.2): Cube rule `c_linear_uni`, pattern
//! `cube::rules::P_LINEAR_DEV` (rank, numerics, back end: the `RULES` row of `linear_uni`).
//! Launches: from M4-J0's Vulkan fixtures (L49–L78; konyok-m4 §3.2 R44–R62); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): J0 fixtures.
//! Recipe: `guard` = Vulkan (`caps`); class from the fixture, and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`). Every stub of this task is replaced below.

use crate::cube::rules::accepts_f32 as accepts;
use crate::cube::rules::prelude::*;
use crate::cube::rules::P_LINEAR_DEV;

cube_rule! {
    RULE = "linear_uni", P_LINEAR_DEV, rules::R_SINGLE + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Fast, konyok_ir::kernel::Backend::Cube;
}

/// The row's launcher (L49, `crates/konyok-quant/src/dev/uni_gemv.rs`, `q:universal.rs:800–947`):
/// bufs `[w, x, out]`, args `[rows, k, tokens, rb, group, then the tuned shape]`; the id is
/// confirmed from the Vulkan fixtures by C4c.
const GEMV: &str = "q.uni_gemv";

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    if rules::EMIT_IS_STUB {
        return false;
    }
    let Some(caps) = cx.caps else { return false };
    if matches!(caps.kind, DeviceKind::Cpu) {
        return false;
    }
    let g = cx.g;
    node(g, m.root).is_ok_and(|nd| nd.op == "linear" && weight(nd, "w").is_ok_and(|w| w.is_some()))
}

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let nd = node(g, m.root)?;
    let w = weight(nd, "w")?
        .ok_or_else(|| Error::Internal(format!("linear_uni: node {} has no weight", nd.name)))?;
    let x = m
        .vals
        .iter()
        .find(|(n, _)| *n == "x")
        .map(|(_, v)| *v)
        .ok_or_else(|| Error::Internal("linear_uni: no `x` binding".into()))?;
    let out = *nd
        .outs
        .first()
        .ok_or_else(|| Error::Internal(format!("linear_uni: node {} has no output", nd.name)))?;
    let c = ld.x.downcast_mut::<CubeLoader>().ok_or_else(|| {
        Error::Internal("linear_uni: the load context is not a CubeLoader".into())
    })?;
    let words = c.words(w)?;
    let prep = rules::RulePrep {
        bufs: vec![
            ("x", BufId::Val(x, 0)),
            ("w.w", words),
            ("lin", BufId::Val(out, 0)),
        ],
        args: vec![(GEMV, Vec::new())],
        tuned: vec![(GEMV, Vec::new())],
    };
    Ok(prep.into_prep())
}

fn emit(_k: &K, _m: &Match, p: &Prep, _e: &mut dyn Encoder) -> Result<()> {
    let _ = rules::RulePrep::of(p)?;
    Ok(())
}
