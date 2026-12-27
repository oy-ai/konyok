// SPDX-License-Identifier: Apache-2.0

//! Task M4-R39 (H, T-R;  §2 T-R, §3.2): Cube rule `c_glu_norm`, pattern
//! `cube::rules::P_GLU_NORM` (rank, numerics, back end: the `RULES` row of `glu_norm`).
//! Launches: `ops.glu_norm` (L12); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): dory `lib.rs:956–1000`.
//! Recipe: `guard` = dory (`l2_norm.mode` add), and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`). Replace every `not_yet("M4-R39")`.

use crate::cube::rules::accepts_f32 as accepts;
use crate::cube::rules::not_ready as guard;
use crate::cube::rules::prelude::*;
use crate::cube::rules::P_GLU_NORM;

cube_rule! {
    RULE = "glu_norm", P_GLU_NORM, rules::R_CHAIN, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

fn prepare(_k: &K, _m: &Match, _ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = rules::RulePrep::default;
    Err(Error::not_yet("M4-R39"))
}

fn emit(_k: &K, _m: &Match, p: &Prep, _e: &mut dyn Encoder) -> Result<()> {
    let _ = rules::RulePrep::of(p)?;
    Err(Error::not_yet("M4-R39"))
}
