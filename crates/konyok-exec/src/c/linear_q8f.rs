// SPDX-License-Identifier: Apache-2.0

//! Task M4-R56 (H, T-R;  §2 T-R, §3.2): Cube rule `c_linear_q8f`, pattern
//! `cube::rules::P_LINEAR_DEV` (rank, numerics, back end: the `RULES` row of `linear_q8f`).
//! Launches: `q.q8f_x` (L68), `q.q8f_gemv` (L69); from M4-J0's CUDA fixtures (L49–L78); each
//! launcher's args are the `//! Args` line of its `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs`
//! header.
//! Twin (the eager code whose launches this rule reproduces): J0 fixtures (`cube/q8f.rs`'s
//! fast-mode decode GEMV: the activations quantised once to Q8_1, then `qgemv_q8f` per weight).
//! Recipe: `guard` = CUDA; class from the fixture, and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`). Every stub of this task is replaced below.

use crate::cube::rules::linear_prelude::*;
use crate::cube::rules::{self, P_LINEAR_DEV};
use konyok_backend::DeviceKind;

cube_rule! {
    RULE = "linear_q8f", P_LINEAR_DEV, rules::R_SINGLE + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Fast, konyok_ir::kernel::Backend::Cuda;
}

/// The row's launchers (L68/L69, `konyok-quant/src/dev/{q8f_x,q8f_gemv}.rs`, the fast-mode decode
/// GEMV of `cube/q8f.rs`): bufs `[x, xq, xd, xs]` / `[w, xq, xd, xs, out]`, args `[tokens, k]` /
/// `[rows, rb, group, tokens, k]` (the `//! Args` lines of the headers). J0's CUDA fixtures record
/// no launch of either — their 2-bit affine nodes went through the rows / gemm_q8 path — so
/// `emit` dispatches none yet (M4-C4c re-checks the row after J0). Once the fixtures record
/// them, `emit` launches both with args `args_of` + `tuned_of` + the step's tokens / rows over
/// bufs `[x, xq, xd, xs]` then `[w.lin, xq, xd, xs, lin]`.
const Q8F_X: &str = "q.q8f_x";
const Q8F_GEMV: &str = "q.q8f_gemv";

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    if rules::EMIT_IS_STUB {
        return false;
    }
    let Some(caps) = cx.caps else { return false };
    if caps.kind != DeviceKind::Cuda || !caps.plane32() {
        return false;
    }
    weighted_linear(cx.g, m.root)
}

/// The row's weight condition: the Q8f GEMV reads 2-bit affine weights (Prism PQ2_0's
/// `Affine2Bit`, `q8f_applies`), but J0's CUDA fixtures recorded exactly those nodes on the rows /
/// gemm_q8 path (`q.q8_xt` + `q.rows`, `q.q8_x` + `q.gemm_q8`), so they are refused as not
/// implemented: the dry harness switches the rule off and retiles, and the rows / gemm_q8 rules
/// take them back. Any other format keeps the step without a dispatch until C4c names its
/// launchers.
fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let launchers = [Q8F_X, Q8F_GEMV];
    linear_unrecorded("linear_q8f", "the Q8f launchers have", m, ld, &launchers)
}

rules::unwired!();
