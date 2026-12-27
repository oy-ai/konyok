// SPDX-License-Identifier: Apache-2.0

//! Task M4-R24 (H, T-R;  §2 T-R, §3.2): Cube rule `c_linear_plain_msl`, pattern
//! `cube::rules::P_LINEAR` (rank, numerics, back end: the `RULES` row of `linear_plain_msl`).
//! Launches: `q.plain_gemm` (L32); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): `q:tensor_ops.rs:927–1018`.
//! Recipe: `guard` = plain f32/f16/bf16 weight; Metal, and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`). Every stub of this task is replaced below.

use crate::cube::rules::accepts_f32 as accepts;
use crate::cube::rules::linear_prelude::*;
use crate::cube::rules::{self, P_LINEAR};
use konyok_ir::Dim;

cube_rule! {
    RULE = "linear_plain_msl", P_LINEAR, rules::R_SINGLE + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

/// The row's launcher (L32), the hand-MSL plain-weight prefill GEMM: bufs `[w, x, out]`; args
/// `[many, elem, tpt, k, tokens, n weights, rows..]` (the `//! Args` line of `dev/plain_gemm.rs`),
/// `tokens` being the step's and the rest load-time.
const LAUNCH: &str = "q.plain_gemm";

/// The launcher's own applicability bound (`konyok_quant::cube::kernels`, copied from `plain.rs`):
/// the GEMM branch needs `tokens > GEMV_MAX_TOKENS`; shorter calls are the plain GEMV's.
const GEMV_MAX_TOKENS: u32 = konyok_quant::cube::kernels::GEMV_MAX_TOKENS as u32;

/// `KONYOK_PLAIN_TPT` as the twin reads it (`tensor_ops::plain_tokens_per_thread`): only 1, 2, 4 or 8
/// count, anything else is 1.
fn tokens_per_thread() -> u32 {
    konyok_quant::knobs::gemm::get()
        .plain_tpt
        .filter(|t| [1, 2, 4, 8].contains(t))
        .unwrap_or(1)
}

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    if !cx.caps.is_some_and(|caps| caps.msl) || !matches!(cx.class.t, TBucket::Many) {
        return false;
    }
    weighted_linear(cx.g, m.root)
}

/// The row's weight condition: a plain format (F32 / F16 / BF16), the hand-MSL GEMM's `elem`
/// 0 / 1 / 2; any other format is another rule's (pair / k-quant / Q8 linear). `k` = the input's
/// last dim and `rows` = the output's (the twin's MSL branch also wants `k % 8 == 0`,
/// `plain_gemm_into`); the load-time args of L32 leave out the step's `tokens`, which `emit`
/// splices in.
fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let (lin, w) = node_weight("linear_plain_msl", g, m.root)?;
    let c = loader("linear_plain_msl", ld)?;
    let (ty, fmt) = weight_format("linear_plain_msl", c, w)?;
    let ggml = ty.ggml;
    let elem: u32 = match fmt.codec() {
        konyok_quant::BlockCodec::Plain(konyok_core::DType::F32) => 0,
        konyok_quant::BlockCodec::Plain(konyok_core::DType::F16) => 1,
        konyok_quant::BlockCodec::Plain(konyok_core::DType::BF16) => 2,
        _ => {
            return Err(Error::Internal(format!(
                "linear_plain_msl: weight {w} ({ggml:?}) is not plain f32/f16/bf16"
            )));
        }
    };
    let x = bound_or("linear_plain_msl", m, "x")?;
    let out = first_out("linear_plain_msl", lin)?;
    let dim = |v: ValId, what: &str| -> Result<u32> {
        match g.vals[v as usize].ty.dims.last() {
            Some(Dim::C(i)) => Ok(*i),
            _ => Err(Error::Internal(format!(
                "linear_plain_msl: {what} value {v} is not [T, C]"
            ))),
        }
    };
    let k = dim(x, "input")?;
    let rows = dim(out, "output")?;
    if k == 0 || rows == 0 || !k.is_multiple_of(8) {
        return Err(Error::Internal(format!(
            "linear_plain_msl: node {}: {rows} x {k} is not the plain GEMM's shape",
            lin.name
        )));
    }
    let words = c.words(w)?;
    Ok(RulePrep::untuned(
        linear_bufs(x, words, out),
        vec![(LAUNCH, vec![0, elem, tokens_per_thread(), k, 1, rows])],
    ))
}

/// Launches `q.plain_gemm` (L32) at the GEMM step sizes: the step's `tokens` spliced into the
/// load-time args before the weight count.
fn emit(_k: &K, _m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let r = rules::RulePrep::of(p)?;
    let tokens = e.step().nt as u32;
    if tokens <= GEMV_MAX_TOKENS {
        return Ok(());
    }
    let a = r.step_args(LAUNCH, 4, tokens);
    let bufs = [r.buf("w.lin")?, r.buf("x")?, r.buf("lin")?];
    rules::launch(e, LAUNCH, &a, &bufs, 1 << 2)
}
