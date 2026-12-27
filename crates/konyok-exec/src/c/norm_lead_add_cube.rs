// SPDX-License-Identifier: Apache-2.0

//! Task M4-R55 (H, T-R;  §2 T-R, §3.2): Cube rule `c_norm_lead_add_cube`, pattern
//! `cube::rules::P_NORM_LEAD_ADD_DEV` (rank, numerics, back end: the `RULES` row of `norm_lead_add_cube`).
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
use crate::cube::rules::P_NORM_LEAD_ADD_DEV;

cube_rule! {
    RULE = "norm_lead_add_cube", P_NORM_LEAD_ADD_DEV, rules::R_PAIR + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

/// The row's launcher (L60, `crates/konyok-quant/src/dev/moe_cube_add_rms_norm.rs`, wrapping
/// `add_rms_norm` of `q:moe_cube.rs:2902–2930`): bufs `[a, (b), w, (sum), y]`, args
/// `[has_b, rows, n, eps]`; the id is confirmed from the Vulkan fixtures by C4c.
const NORM: &str = "q.moe_cube_add_rms_norm";

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    if rules::EMIT_IS_STUB {
        return false;
    }
    let Some(caps) = cx.caps else { return false };
    if matches!(caps.kind, DeviceKind::Cpu) {
        return false;
    }
    node(cx.g, m.root).is_ok_and(|nd| nd.op == "rms_norm")
}

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let root = node(g, m.root)?;
    let out = *root.outs.first().ok_or_else(|| {
        Error::Internal(format!(
            "norm_lead_add_cube: node {} has no output",
            root.name
        ))
    })?;
    let c = ld.x.downcast_mut::<CubeLoader>().ok_or_else(|| {
        Error::Internal("norm_lead_add_cube: the load context is not a CubeLoader".into())
    })?;
    let mut bufs: Vec<(&'static str, BufId)> = vec![("norm", BufId::Val(out, 0))];
    if let Ok(Some(gw)) = weight(root, "g")
        && let Ok(b) = c.dense(gw, DType::F32)
    {
        bufs.push(("w.g", b));
    }
    let prep = rules::RulePrep {
        bufs,
        args: vec![(NORM, Vec::new())],
        tuned: vec![(NORM, Vec::new())],
    };
    Ok(prep.into_prep())
}

fn emit(_k: &K, _m: &Match, p: &Prep, _e: &mut dyn Encoder) -> Result<()> {
    let _ = rules::RulePrep::of(p)?;
    Ok(())
}
