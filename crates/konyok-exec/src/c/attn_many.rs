// SPDX-License-Identifier: Apache-2.0

//! Task M4-R12 (H, T-R;  §2 T-R, §3.2): Cube rule `c_attn_many`, pattern
//! `cube::rules::P_ATTN` (rank, numerics, back end: the `RULES` row of `attn_many`).
//! Launches: `attn.norm_rope2_kv` (L14), `ops.kv_store` (L10), then `attn.fa_tile` (L21) or `attn.fa_mma` (L20) + `attn.flash_combine` (L17), else `attn.flash_vec` (L16) + L17, picked by `describe`; each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): F03–F05 `L:335–600`.
//! Recipe: `guard` = T Many, and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`). Replace every `not_yet("M4-R12")`.

use crate::cube::rules::accepts_f32 as accepts;
use crate::cube::rules::not_ready as guard;
use crate::cube::rules::prelude::*;
use crate::cube::rules::P_ATTN;

cube_rule! {
    RULE = "attn_many", P_ATTN, rules::R_BLOCK, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

fn prepare(_k: &K, _m: &Match, _ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = rules::RulePrep::default;
    Err(Error::not_yet("M4-R12"))
}

fn emit(_k: &K, _m: &Match, p: &Prep, _e: &mut dyn Encoder) -> Result<()> {
    let _ = rules::RulePrep::of(p)?;
    Err(Error::not_yet("M4-R12"))
}
