// SPDX-License-Identifier: Apache-2.0

//! Task M4-R60 (H, T-R;  §2 T-R, §3.2): Cube rule `c_linear_mmq`, pattern
//! `cube::rules::P_LINEAR_DEV` (rank, numerics, back end: the `RULES` row of `linear_mmq`).
//! Launches: from M4-J0's CUDA fixtures (L49–L78); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): J0 fixtures.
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
    RULE = "linear_mmq", P_LINEAR_DEV, rules::R_SINGLE + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Fast, konyok_ir::kernel::Backend::Cuda;
}

/// The row's launcher (L75, `crates/konyok-quant/src/dev/gemm_mma.rs`, the `use_tensor_cores` branch
/// of `q:mod.rs:1910–2080` over `q:mmq.rs`): the int8 tensor-core GEMM `qgemm_q8_mma`. bufs
/// `[w, xq4, xd, out]`, args `[rows, k, tokens, row_words, mt, nt, wr, wt]` (the `//! Args` line
/// of the header) — `tokens` the one step-dependent arg. J0's CUDA fixtures record no launch of
/// it (their prefill Q8 GEMM ran the `q.gemm_q8` branch and `q:mmq.rs` is newer than the
/// recording), so `emit` dispatches none yet (M4-C4c re-checks the row after J0). Once the
/// fixtures record it, `emit` launches it with args `args_of` + `tuned_of` + the step's rows /
/// tokens over bufs `[w.lin, xq4, xd, lin]` (`out` the trailing buf).
const GEMM: &str = "q.gemm_mma";

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    if rules::EMIT_IS_STUB {
        return false;
    }
    let Some(caps) = cx.caps else { return false };
    if caps.kind != DeviceKind::Cuda || !caps.mma_i8 {
        return false;
    }
    weighted_linear(cx.g, m.root)
}

/// The row's weight condition: the mmq GEMM reads the Q8_1 codes over the packed weight words of
/// the `use_tensor_cores` branch. J0's CUDA fixtures recorded the 2-bit affine nodes (Prism PQ2_0's
/// `Affine2Bit`) on the rows / gemm_q8 path (`q.q8_xt` + `q.rows`, `q.q8_x` + `q.gemm_q8`), so
/// they are refused as not implemented: the dry harness switches the rule off and retiles, and
/// the rows / gemm_q8 rules take them back. Any other format keeps the step without a dispatch
/// until C4c names its launchers.
fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    linear_unrecorded("linear_mmq", "the mmq GEMM has", m, ld, &[GEMM])
}

rules::unwired!();
