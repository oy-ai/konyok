// SPDX-License-Identifier: Apache-2.0

//! Task M4-R23 (H, T-R;  §2 T-R, §3.2): Cube rule `c_fan_tops`, pattern
//! `cube::rules::P_FAN` (rank, numerics, back end: the `RULES` row of `fan_tops`).
//! Launches: `q.tops_x` (L30) + `q.tops_gemm` (L31) (≤ 3 weights share the x); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): `q:tensor_ops.rs:796–899`.
//! Recipe: `guard` = T Many; ≤ 3 linears; `caps.tensor_ops`, and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`). Every stub is replaced below.

use crate::cube::rules::linear_prelude::*;
use crate::cube::rules::{self, P_FAN};

cube_rule! {
    RULE = "fan_tops", P_FAN, rules::R_PAIR + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Fast, konyok_ir::kernel::Backend::Cube;
}

/// The activation-preparation launcher of the row (L30): bufs `[x, xa, inv]`, args
/// `[mode, k, tokens, v1]`; `tokens` is the one step-dependent arg, so the load-time part is
/// `[mode, k]` and `emit` appends `[tokens, v1]`.
const X: &str = "q.tops_x";
/// The many-weight GEMM launcher of the row (L31): bufs `[xa, inv, w0.., out0..]`, args
/// `[mode, v1, tile.ra, tile.rt, tile.sg, tile.ks, tile.db, group, n, k, tokens, (rows, rb)..]`;
/// `tokens` and the trailing per-weight `rows` / `rb` follow the load-time prefix.
///
/// Not launched yet: L30 and L31 are still stubs on this tree (`M4-L30` / `M4-L31`: `describe`
/// answers `None`), so the dry encoder cannot describe them and `emit` dispatches neither
/// (`rules::unwired!`); it gets the two `rules::launch` calls once the launchers land.
const GEMM: &str = "q.tops_gemm";

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    if rules::EMIT_IS_STUB {
        return false;
    }
    let Some(caps) = cx.caps else { return false };
    if !caps.msl || !caps.tensor_ops || !matches!(cx.class.t, TBucket::Many) {
        return false;
    }
    if m.nodes.is_empty() || m.nodes.len() > 3 {
        return false;
    }
    m.nodes
        .iter()
        .all(|n| node(cx.g, n.id).is_ok_and(|lin| lin.op == "linear" && !lin.ins.is_empty()))
}

/// The pattern binds the shared input once (`in`) and every node as `linear`: the `Prep` keeps the
/// step in the plan with the input and each node's weight words and output.
fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let mut bufs = vec![("in", BufId::Val(bound_or("fan_tops", m, "in")?, 0))];
    for (i, mn) in m.nodes.iter().enumerate() {
        let (lin, w) = node_weight("fan_tops", g, mn.id)?;
        let words = loader("fan_tops", ld)?.words(w)?;
        let role: &'static str = match i {
            0 => "w.0",
            1 => "w.1",
            _ => "w.2",
        };
        bufs.push((role, words));
        let out = first_out("fan_tops", lin)?;
        let orole: &'static str = match i {
            0 => "out.0",
            1 => "out.1",
            _ => "out.2",
        };
        bufs.push((orole, BufId::Val(out, 0)));
    }
    Ok(RulePrep::untuned(
        bufs,
        vec![(X, Vec::new()), (GEMM, Vec::new())],
    ))
}

rules::unwired!();
