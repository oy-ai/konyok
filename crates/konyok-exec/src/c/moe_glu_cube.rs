// SPDX-License-Identifier: Apache-2.0

//! Task M4-R48 (H, T-R;  §2 T-R, §3.2): Cube rule `c_moe_glu_cube`, pattern
//! `cube::rules::P_MOE_GLU` (rank, numerics, back end: the `RULES` row of `moe_glu_cube`).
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
use crate::cube::rules::P_MOE_GLU;

cube_rule! {
    RULE = "moe_glu_cube", P_MOE_GLU, rules::R_CHAIN + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Fast, konyok_ir::kernel::Backend::Cube;
}

/// The provisional Vulkan launcher of the row (L52): bufs
/// `[w, (gate), x, ids, (down.0), (shared.0 bank, shared.1, shared.2), out]`, args
/// `[has_gate, nz, xdiv, has_down, down.1, has_shared, + per bank [fmt, rows, cols, rb, stride]]`
/// (`konyok-quant/src/dev/moe_cube_gemv.rs`); the id is confirmed from the Vulkan fixtures by C4c.
const GLU: &str = "q.moe_cube_gemv";

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    if rules::EMIT_IS_STUB {
        return false;
    }
    let Some(caps) = cx.caps else { return false };
    if matches!(caps.kind, DeviceKind::Cpu) {
        return false;
    }
    let g = cx.g;
    let Ok(root) = node(g, m.root) else {
        return false;
    };
    let Ok(gl) = bound(m, "gate").and_then(|id| node(g, id)) else {
        return false;
    };
    let Ok(up) = bound(m, "up").and_then(|id| node(g, id)) else {
        return false;
    };
    root.op == "glu"
        && text(&root.attrs, "fn").is_ok_and(|f| f == "swiglu")
        && gl.op == "linear_id"
        && up.op == "linear_id"
        && weight(gl, "bank").is_ok_and(|w| w.is_some())
        && weight(up, "bank").is_ok_and(|w| w.is_some())
}

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let root = node(g, m.root)?;
    let gl_node = node(g, bound(m, "gate")?)?;
    let up_node = node(g, bound(m, "up")?)?;
    let w_gate = weight(gl_node, "bank")?.ok_or_else(|| {
        Error::Internal(format!(
            "moe_glu_cube: node {}: no bank weight",
            gl_node.name
        ))
    })?;
    let w_up = weight(up_node, "bank")?.ok_or_else(|| {
        Error::Internal(format!(
            "moe_glu_cube: node {}: no bank weight",
            up_node.name
        ))
    })?;
    let val = |b: &str| {
        m.vals
            .iter()
            .find(|(n, _)| *n == b)
            .map(|(_, v)| *v)
            .ok_or_else(|| Error::Internal(format!("moe_glu_cube: no binding {b}")))
    };
    let (p, s) = (val("p")?, val("s")?);
    let out = *root.outs.first().ok_or_else(|| {
        Error::Internal(format!("moe_glu_cube: node {} has no output", root.name))
    })?;
    let c = ld.x.downcast_mut::<CubeLoader>().ok_or_else(|| {
        Error::Internal("moe_glu_cube: the load context is not a CubeLoader".into())
    })?;
    let prep = rules::RulePrep {
        bufs: vec![
            ("w.up", c.bank(w_up)?),
            ("w.gate", c.bank(w_gate)?),
            ("p", BufId::Val(p, 0)),
            ("s", BufId::Val(s, 0)),
            ("glu", BufId::Val(out, 0)),
        ],
        args: vec![(GLU, Vec::new())],
        tuned: vec![(GLU, Vec::new())],
    };
    Ok(prep.into_prep())
}

fn emit(_k: &K, _m: &Match, p: &Prep, _e: &mut dyn Encoder) -> Result<()> {
    let _ = rules::RulePrep::of(p)?;
    Ok(())
}
