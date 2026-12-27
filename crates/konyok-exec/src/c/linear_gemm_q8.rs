// SPDX-License-Identifier: Apache-2.0

//! Task M4-R59 (H, T-R;  §2 T-R, §3.2): Cube rule `c_linear_gemm_q8`, pattern
//! `cube::rules::P_LINEAR_DEV` (rank, numerics, back end: the `RULES` row of `linear_gemm_q8`).
//! Launches: from M4-J0's CUDA fixtures (L49–L78); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): J0 fixtures.
//! Recipe: `guard` = CUDA; class from the fixture, and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`).

use crate::cube::rules::linear_prelude::*;
use crate::cube::rules::{self, P_LINEAR_DEV};
use konyok_backend::DeviceKind;

cube_rule! {
    RULE = "linear_gemm_q8", P_LINEAR_DEV, rules::R_SINGLE + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Fast, konyok_ir::kernel::Backend::Cuda;
}

/// The row's launcher (L74, `crates/konyok-quant/src/dev/gemm_q8.rs`, `q:mod.rs:1910–2080`):
/// bufs `[w, xq, xd, out]`, args `[rows, k, tokens, rb, group]` (`tokens` the one step-dependent
/// arg); the id is confirmed from J0's cuda:0 fixtures by C4c.
///
/// Not launched yet: beyond the step's `tokens` it needs the packed row bytes `rb`, the
/// `Launcher::tune` knobs and the x-side Q8 codes (`xq`, `xd`) as scratch buffers, and J0's
/// cuda:0 records are name-only dispatches the dry trace cannot confirm, so `emit` dispatches
/// none (`rules::unwired!`). Once C4c confirms the args, `emit` launches it with args `args_of` +
/// `tuned_of` + the step's rows over bufs `[w.lin, xq, xd, lin]` (`out` the trailing buf).
const GEMM: &str = "q.gemm_q8";

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    if rules::EMIT_IS_STUB {
        return false;
    }
    let Some(caps) = cx.caps else { return false };
    if !matches!(caps.kind, DeviceKind::Cuda) || !matches!(cx.class.t, TBucket::Many) {
        return false;
    }
    let g = cx.g;
    node(g, m.root).is_ok_and(|nd| {
        nd.op == "linear" && nd.layer.is_some() && weight(nd, "w").is_ok_and(|w| w.is_some())
    })
}

/// The row's weight condition: the formats `q.gemm_q8` runs, the Q8_0 family
/// (`SymInt8 { group: 32 }`) and the 2-bit formats (`Affine2Bit`, group > 32): J0's cuda:0
/// fixtures carry the PQ2_0 group-128 weights (`rb` = (k / group)·(2 + group / 4) bytes per row).
/// Any other format is another rule's (plain / k-quant linear).
fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let (lin, w) = node_weight("linear_gemm_q8", ld.g, m.root)?;
    let c = loader("linear_gemm_q8", ld)?;
    let (ty, fmt) = weight_format("linear_gemm_q8", c, w)?;
    let q8 = match fmt.codec() {
        konyok_quant::BlockCodec::SymInt8 { group: 32 } => true,
        konyok_quant::BlockCodec::Affine2Bit { group } => group > 32,
        _ => false,
    };
    if !q8 {
        return Err(Error::Internal(format!(
            "linear_gemm_q8: weight {w} ({:?}) is not a Q8-GEMM format (Q8_0 or 2-bit)",
            ty.ggml
        )));
    }
    linear_words("linear_gemm_q8", m, lin, c, w, vec![(GEMM, Vec::new())])
}

rules::unwired!();
