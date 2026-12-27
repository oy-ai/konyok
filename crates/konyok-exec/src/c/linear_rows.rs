// SPDX-License-Identifier: Apache-2.0

//! Task M4-R58 (H, T-R;  §2 T-R, §3.2): Cube rule `c_linear_rows`, pattern
//! `cube::rules::P_LINEAR_DEV` (rank, numerics, back end: the `RULES` row of `linear_rows`).
//! Launches: `q.rows` (L71); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): J0 fixtures.
//! Recipe: `guard` = CUDA; class from the fixture, and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`). Every stub of this task is replaced below.

use crate::cube::rules::accepts_f32 as accepts;
use crate::cube::rules::linear_prelude::*;
use crate::cube::rules::{self, P_LINEAR_DEV};
use konyok_backend::DeviceKind;

cube_rule! {
    RULE = "linear_rows", P_LINEAR_DEV, rules::R_SINGLE + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cuda;
}

/// The row's launcher (L71, `konyok-quant/src/dev/rows.rs`): the rows GEMV of `CubeQMatmul::launch`
/// on Q8_1 activations over 2-bit weights. bufs `[w, xq, xd, xs, out]`, args `[rows, k, tokens,
/// rb, group, mode]` (the `//! Args` line of the header) — `tokens` the one step-dependent arg,
/// `rb` the weight's `row_bytes`, `group` the codec's, `mode` the branch's `MODE_Q8`.
const LAUNCH: &str = "q.rows";

/// The launcher's own GEMV bound (`konyok_quant::cube::kernels`, copied from `rows.rs`): beyond it no
/// GEMV kernel runs at all (the prefill class is the GEMM's).
const GEMV_MAX_TOKENS: u32 = konyok_quant::cube::kernels::GEMV_MAX_TOKENS as u32;

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let Some(caps) = cx.caps else { return false };
    if caps.kind != DeviceKind::Cuda || !(caps.plane32() || caps.units() == 1) {
        return false;
    }
    if !matches!(cx.class.t, TBucket::One | TBucket::Few) {
        return false;
    }
    weighted_linear(cx.g, m.root)
}

/// The row's weight condition: a 2-bit affine format (Prism PQ2_0's `Affine2Bit { group }`, the
/// 34-byte blocks `qgemv_rows` reads: "the rows launches are 2-bit"); any other format is another
/// rule's (plain / k-quant / Q8 linear).
fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let (lin, w) = node_weight("linear_rows", ld.g, m.root)?;
    let c = loader("linear_rows", ld)?;
    let (ty, fmt) = weight_format("linear_rows", c, w)?;
    let ggml = ty.ggml;
    let group = match fmt.codec() {
        konyok_quant::BlockCodec::Affine2Bit { group } => group,
        _ => {
            return Err(Error::Internal(format!(
                "linear_rows: weight {w} ({ggml:?}) is not the 2-bit affine format of the rows GEMV"
            )));
        }
    };
    let x = bound_or("linear_rows", m, "x")?;
    let out = first_out("linear_rows", lin)?;
    let [shape_rows, shape_k] = ty.shape.as_slice() else {
        return Err(Error::Internal(format!(
            "linear_rows: weight {w} {:?} is not a [rows, k] matrix",
            ty.shape
        )));
    };
    let (rows, k) = (*shape_rows as u32, *shape_k as u32);
    if k == 0 || rows == 0 {
        return Err(Error::Internal(format!(
            "linear_rows: node {}: {rows} x {k} is not the rows GEMV's shape",
            lin.name
        )));
    }
    let rb = konyok_quant::row_bytes(fmt, k as usize)
        .map_err(|e| Error::Internal(format!("linear_rows: weight {w}: {e}")))?;
    let words = c.words(w)?;
    let args: Vec<u32> = vec![
        rows,
        k,
        rb as u32,
        group as u32,
        konyok_quant::cube::kernels::MODE_Q8,
    ];
    Ok(RulePrep::untuned(
        linear_bufs(x, words, out),
        vec![(LAUNCH, args)],
    ))
}

/// Launches `q.rows` at the GEMV step sizes: the step's `tokens` spliced into the load-time args
/// and the input named for the Q8 scratch buffers.
fn emit(_k: &K, _m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let r = rules::RulePrep::of(p)?;
    let tokens = e.step().nt as u32;
    if tokens > GEMV_MAX_TOKENS {
        return Ok(());
    }
    let a = r.step_args(LAUNCH, 2, tokens);
    let bufs = [
        r.buf("w.lin")?,
        r.buf("x")?,
        r.buf("x")?,
        r.buf("x")?,
        r.buf("lin")?,
    ];
    rules::launch(e, LAUNCH, &a, &bufs, 1 << 4)
}
