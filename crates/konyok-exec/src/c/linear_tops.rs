// SPDX-License-Identifier: Apache-2.0

//! Task M4-R22 (H, T-R;  §2 T-R, §3.2): Cube rule `c_linear_tops`, pattern
//! `cube::rules::P_LINEAR` (rank, numerics, back end: the `RULES` row of `linear_tops`).
//! Launches: `q.tops_x` (L30) + `q.tops_gemm` (L31); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): `q:tensor_ops.rs:677–899`.
//! Recipe: `guard` = T Many; affine 2-bit; `caps.tensor_ops`; `accepts` F16 when `describe` says half, and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`). Every stub of this task is replaced below.

use crate::cube::rules::linear_prelude::*;
use crate::cube::rules::{self, P_LINEAR};

cube_rule! {
    RULE = "linear_tops", P_LINEAR, rules::R_SINGLE + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Fast, konyok_ir::kernel::Backend::Cube;
}

/// The activation-preparation launcher of the row (L30): bufs `[x, xa, inv]`, args
/// `[mode, k, tokens, v1]`; `tokens` is the one step-dependent arg, so the load-time part is
/// `[mode, k]` and `emit` appends `[tokens, v1]`.
const X: &str = "q.tops_x";
/// The GEMM launcher of the row (L31): bufs `[xa, inv, w0.., out0..]`, args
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
    let g = cx.g;
    node(g, m.root).is_ok_and(|nd| {
        nd.op == "linear" && !nd.ins.is_empty() && weight(nd, "w").is_ok_and(|w| w.is_some())
    })
}

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let (lin, w) = node_weight("linear_tops", ld.g, m.root)?;
    let x = bound_or("linear_tops", m, "x")?;
    let out = first_out("linear_tops", lin)?;
    let words = loader("linear_tops", ld)?.words(w)?;
    let bufs = vec![
        ("x", BufId::Val(x, 0)),
        ("w.w", words),
        ("lin", BufId::Val(out, 0)),
    ];
    Ok(RulePrep::untuned(
        bufs,
        vec![(X, Vec::new()), (GEMM, Vec::new())],
    ))
}

rules::unwired!();
