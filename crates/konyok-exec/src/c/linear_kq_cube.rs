// SPDX-License-Identifier: Apache-2.0

//! Task M4-R28 (H, T-R;  §2 T-R, §3.2): Cube rule `c_linear_kq_cube`, pattern
//! `cube::rules::P_LINEAR` (rank, numerics, back end: the `RULES` row of `linear_kq_cube`).
//! Launches: `q.gemv_kq_cube` (L38); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): `q:kq_gemv_cube.rs:834–921, 990–1086`.
//! Recipe: `guard` = T One; Q8_0 / Q4_K / Q5_K / Q6_K; knobs through `tune`, and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`). Replace every `not_yet("M4-R28")`.

use crate::cube::rules::accepts_f32 as accepts;
use crate::cube::rules::not_ready as guard;
use crate::cube::rules::prelude::*;
use crate::cube::rules::P_LINEAR;

cube_rule! {
    RULE = "linear_kq_cube", P_LINEAR, rules::R_SINGLE + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

fn prepare(_k: &K, _m: &Match, _ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = rules::RulePrep::default;
    Err(Error::not_yet("M4-R28"))
}

fn emit(_k: &K, _m: &Match, p: &Prep, _e: &mut dyn Encoder) -> Result<()> {
    let _ = rules::RulePrep::of(p)?;
    Err(Error::not_yet("M4-R28"))
}
