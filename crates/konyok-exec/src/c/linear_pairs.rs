// SPDX-License-Identifier: Apache-2.0

//! Task M4-R17 (H, T-R;  §2 T-R, §3.2): Cube rule `c_linear_pairs`, pattern
//! `cube::rules::P_LINEAR` (rank, numerics, back end: the `RULES` row of `linear_pairs`).
//! Launches: `q.pairs` (L25); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): `q:mod.rs:1658–1728`.
//! Recipe: `guard` = T One; affine 2-bit weight; `caps.plane32()` and Metal, and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`). Every stub of this task is replaced below.

use crate::cube::rules::linear_prelude::*;
use crate::cube::rules::{self, P_LINEAR};

cube_rule! {
    RULE = "linear_pairs", P_LINEAR, rules::R_SINGLE + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

/// The row's launcher (L25): bufs `[w, x, out]` (`pairs_into`'s `ins` then `outs`), args
/// `[rows, k, row_words, tokens, rpw, ksplit, planes, depth]` — the scope line of `pairs_into`
/// (`konyok-quant/src/cube/mod.rs`), copied element for element by the L25 header; `tokens` is the
/// one step-dependent arg.
///
/// Not launched yet: L25 is still a stub on this tree (its `describe` answers `None`) and the
/// M4-J0 rows record no `q.pairs` dispatch from this rule, so `emit` dispatches none
/// (`rules::unwired!`); it gets the `rules::launch` call once L25 lands.
const LAUNCH: &str = "q.pairs";

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    if rules::EMIT_IS_STUB {
        return false;
    }
    let Some(caps) = cx.caps else { return false };
    if !caps.msl || !caps.plane32() || cx.class.t != TBucket::One {
        return false;
    }
    weighted_linear(cx.g, m.root)
}

/// The row's weight condition: the affine 2-bit format of the pair GEMV, Prism PQ2_0's
/// `Affine2Bit { group: 128 }` (the 34-byte blocks `pairs_into` reads); any other format is
/// another rule's (plain / k-quant / Q8 linear).
fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let (lin, w) = node_weight("linear_pairs", ld.g, m.root)?;
    let c = loader("linear_pairs", ld)?;
    let (ty, fmt) = weight_format("linear_pairs", c, w)?;
    if !matches!(
        fmt.codec(),
        konyok_quant::BlockCodec::Affine2Bit { group: 128 }
    ) {
        return Err(Error::Internal(format!(
            "linear_pairs: weight {w} ({:?}) is not the 2-bit affine format of the pair GEMV",
            ty.ggml
        )));
    }
    linear_words("linear_pairs", m, lin, c, w, vec![(LAUNCH, Vec::new())])
}

rules::unwired!();
