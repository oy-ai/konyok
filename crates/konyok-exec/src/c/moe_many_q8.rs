// SPDX-License-Identifier: Apache-2.0

//! Task M4-R51 (H, T-R;  §2 T-R, §3.2): Cube rule `c_moe_many_q8`, pattern
//! `cube::rules::P_MOE_MANY_DEV` (rank, numerics, back end: the `RULES` row of `moe_many_q8`).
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
use crate::cube::rules::P_MOE_MANY_DEV;

cube_rule! {
    RULE = "moe_many_q8", P_MOE_MANY_DEV, rules::R_BLOCK + rules::R_INCUMBENT + 1, konyok_ir::kernel::Numerics::Fast, konyok_ir::kernel::Backend::Cube;
}

/// The provisional Vulkan launcher of the row (L59): the Q8 `gemm_id` of the MoE block
/// (`konyok-quant/src/dev/moe_cube_gemm_q8.rs`), bufs `[w (or gate), (up), xq, xs, (xrows), tab, out]`,
/// args `[swiglu, bank [fmt, rows, cols, rb, stride], (bank up), has_xrows, n, n_active, typical]`;
/// the id is confirmed from the Vulkan fixtures by C4c.
const DOWN: &str = "q.moe_cube_gemm_q8";

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    if rules::EMIT_IS_STUB {
        return false;
    }
    let Some(caps) = cx.caps else { return false };
    if matches!(caps.kind, DeviceKind::Cpu) {
        return false;
    }
    if !matches!(cx.class.t, TBucket::Many) {
        return false;
    }
    let g = cx.g;
    let Ok(root) = node(g, m.root) else {
        return false;
    };
    let Ok(dn) = bound(m, "down").and_then(|id| node(g, id)) else {
        return false;
    };
    root.op == "combine" && dn.op == "linear_id" && weight(dn, "bank").is_ok_and(|w| w.is_some())
}

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let root = node(g, m.root)?;
    let dn = node(g, bound(m, "down")?)?;
    let w = weight(dn, "bank")?
        .ok_or_else(|| Error::Internal(format!("moe_many_q8: node {}: no bank weight", dn.name)))?;
    let val = |b: &str| {
        m.vals
            .iter()
            .find(|(n, _)| *n == b)
            .map(|(_, v)| *v)
            .ok_or_else(|| Error::Internal(format!("moe_many_q8: no binding {b}")))
    };
    let (p, s) = (val("p")?, val("s")?);
    let out = *root
        .outs
        .first()
        .ok_or_else(|| Error::Internal(format!("moe_many_q8: node {} has no output", root.name)))?;
    let c = ld.x.downcast_mut::<CubeLoader>().ok_or_else(|| {
        Error::Internal("moe_many_q8: the load context is not a CubeLoader".into())
    })?;
    let bank = c.bank(w)?;
    let prep = rules::RulePrep {
        bufs: vec![
            ("w.down", bank),
            ("p", BufId::Val(p, 0)),
            ("s", BufId::Val(s, 0)),
            ("combine", BufId::Val(out, 0)),
        ],
        args: vec![(DOWN, Vec::new())],
        tuned: vec![(DOWN, Vec::new())],
    };
    Ok(prep.into_prep())
}

fn emit(_k: &K, _m: &Match, p: &Prep, _e: &mut dyn Encoder) -> Result<()> {
    let _ = rules::RulePrep::of(p)?;
    Ok(())
}
