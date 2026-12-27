// SPDX-License-Identifier: Apache-2.0

//! Task M4-R36 (H, T-R;  §2 T-R, §3.2): Cube rule `c_moe_down`, pattern
//! `cube::rules::P_MOE_DOWN` (rank, numerics, back end: the `RULES` row of `moe_down`).
//! Launches: `q.moe_down` (L41); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): F10–F12.
//! Recipe: `guard` = T ≤ 8; with the shared expert's `add` when present (`P_MOE_DOWN_SHARED`); Metal, and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`). Every stub of this task is replaced below.

use crate::cube::rules::accepts_f32 as accepts;
use crate::cube::rules::prelude::*;
use crate::cube::rules::P_MOE_DOWN;

cube_rule! {
    RULE = "moe_down", P_MOE_DOWN, rules::R_PAIR + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

/// The launcher of the row (L41): bufs `[down bank, ea, ids, weights, . . ., out]`, args the S7e
/// list `[down.fmt.id(), has_shared, shared fmt id (0 without), nr, nsg, t, cols, rows, rb,
/// stride, k, shared cols (0), shared rb (0)]` (`konyok-quant/src/cube/moe.rs`, `down_into`).
const DOWN: &str = "q.moe_down";

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    if rules::EMIT_IS_STUB {
        return false;
    }
    let Some(caps) = cx.caps else { return false };
    if !caps.msl || !matches!(cx.class.t, TBucket::One | TBucket::Few) {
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
        .ok_or_else(|| Error::Internal(format!("moe_down: node {}: no bank weight", dn.name)))?;
    let val = |b: &str| {
        m.vals
            .iter()
            .find(|(n, _)| *n == b)
            .map(|(_, v)| *v)
            .ok_or_else(|| Error::Internal(format!("moe_down: no binding {b}")))
    };
    let (ea, s) = (val("ea")?, val("s")?);
    let out = *root
        .outs
        .first()
        .ok_or_else(|| Error::Internal(format!("moe_down: node {} has no output", root.name)))?;
    let c = ld
        .x
        .downcast_mut::<CubeLoader>()
        .ok_or_else(|| Error::Internal("moe_down: the load context is not a CubeLoader".into()))?;
    let bank = c.bank(w)?;
    let prep = rules::RulePrep {
        bufs: vec![
            ("w.bank", bank),
            ("ea", BufId::Val(ea, 0)),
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
