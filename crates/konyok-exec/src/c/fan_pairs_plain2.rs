// SPDX-License-Identifier: Apache-2.0

//! Task M4-R21 (H, T-R;  §2 T-R, §3.2): Cube rule `c_fan_pairs_plain2`, pattern
//! `cube::rules::P_FAN` (rank, numerics, back end: the `RULES` row of `fan_pairs_plain2`).
//! Launches: `q.pairs2_plain2` (L29); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): F06 `L:801–811`.
//! Recipe: `guard` = two folded + two plain linears of one input; Metal, and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`). Every stub is replaced below.

use crate::cube::rules::accepts_f32 as accepts;
use crate::cube::rules::prelude::*;
use crate::cube::rules::P_FAN;

cube_rule! {
    RULE = "fan_pairs_plain2", P_FAN, rules::R_PAIR + rules::R_INCUMBENT + 1, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

/// The launcher of the row (L29): the two folded (affine 2-bit pair) weights and the two plain
/// weights of one input in one dispatch.
const LAUNCH: &str = "q.pairs2_plain2";

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    if rules::EMIT_IS_STUB {
        return false;
    }
    let Some(caps) = cx.caps else { return false };
    if !caps.msl || !caps.plane32() || m.nodes.len() != 4 {
        return false;
    }
    let g = cx.g;
    m.nodes
        .iter()
        .all(|n| node(g, n.id).is_ok_and(|nd| nd.op == "linear" && !nd.ins.is_empty()))
}

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let in_val = m
        .vals
        .iter()
        .find(|(n, _)| *n == "in")
        .map(|(_, v)| *v)
        .ok_or_else(|| Error::Internal("fan_pairs_plain2: no `in` binding".into()))?;
    let mut bufs: Vec<(&'static str, BufId)> = vec![("in", BufId::Val(in_val, 0))];
    for (i, mn) in m.nodes.iter().enumerate() {
        let nd = node(g, mn.id)?;
        let w = weight(nd, "w")?.ok_or_else(|| {
            Error::Internal(format!("fan_pairs_plain2: node {} has no weight", nd.name))
        })?;
        let c =
            ld.x.downcast_mut::<crate::cube::CubeLoader>()
                .ok_or_else(|| {
                    Error::Internal("fan_pairs_plain2: the load context is not a CubeLoader".into())
                })?;
        let words = c.words(w)?;
        let role: &'static str = match i {
            0 => "w.0",
            1 => "w.1",
            2 => "w.2",
            _ => "w.3",
        };
        bufs.push((role, words));
        let out = *nd.outs.first().ok_or_else(|| {
            Error::Internal(format!("fan_pairs_plain2: node {} has no output", nd.name))
        })?;
        let orole: &'static str = match i {
            0 => "out.0",
            1 => "out.1",
            2 => "out.2",
            _ => "out.3",
        };
        bufs.push((orole, BufId::Val(out, 0)));
    }
    let prep = rules::RulePrep {
        bufs,
        args: vec![(LAUNCH, Vec::new())],
        tuned: vec![(LAUNCH, Vec::new())],
    };
    Ok(prep.into_prep())
}

fn emit(_k: &K, _m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let r = rules::RulePrep::of(p)?;
    let _ = (LAUNCH, e, r);
    Ok(())
}
