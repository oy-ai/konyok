// SPDX-License-Identifier: Apache-2.0

//! Task M4-R18 (H, T-R;  §2 T-R, §3.2): Cube rule `c_linear_pairs_tok`, pattern
//! `cube::rules::P_LINEAR` (rank, numerics, back end: the `RULES` row of `linear_pairs_tok`).
//! Launches: `q.pairs_tok` (L27); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): `q:mod.rs:1315–1406`.
//! Recipe: `guard` = T Few; affine 2-bit; `caps.plane32()` and Metal, and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`). Every stub is replaced below.

use crate::cube::rules::linear_prelude::*;
use crate::cube::rules::{self, P_LINEAR};

cube_rule! {
    RULE = "linear_pairs_tok", P_LINEAR, rules::R_SINGLE + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

/// The launcher of the row (L27): the pair-token GEMV `q.pairs_tok` over the affine 2-bit weight of
/// the matched `linear` (the scope line of `pairs_tok_into`, `konyok-quant/src/cube/mod.rs`).
///
/// Not launched yet: L27 is still a stub on this tree (`M4-L27`: its `describe` answers `None`),
/// so `emit` dispatches none (`rules::unwired!`). Once it lands, `emit` launches it with args
/// `RulePrep::args_of` + the step's tokens + `tuned_of` over bufs
/// `[w0, w1, w2, x, xs, sx, out0, out1, out2]`.
const LAUNCH: &str = "q.pairs_tok";

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    if rules::EMIT_IS_STUB {
        return false;
    }
    let Some(caps) = cx.caps else { return false };
    if !caps.plane32() || !caps.msl || !matches!(cx.class.t, TBucket::One | TBucket::Few) {
        return false;
    }
    let g = cx.g;
    let Ok(lin) = node(g, m.root) else {
        return false;
    };
    lin.op == "linear" && weight(lin, "w").is_ok_and(|w| w.is_some())
}

/// The row's weight condition: the pair GEMV's weight is affine 2-bit (Q2_0 / PQ2_0), the file's
/// ggml type resolving to the `Affine2Bit` block codec; anything else takes another path.
fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let (lin, w) = node_weight("linear_pairs_tok", ld.g, m.root)?;
    let c = loader("linear_pairs_tok", ld)?;
    let (ty, fmt) = weight_format("linear_pairs_tok", c, w)?;
    if !matches!(fmt.codec(), konyok_quant::BlockCodec::Affine2Bit { .. }) {
        return Err(Error::Internal(format!(
            "linear_pairs_tok: weight {w} ({:?}) is not affine 2-bit",
            ty.ggml
        )));
    }
    let words = c.words(w)?;
    let xin = *lin.ins.first().ok_or_else(|| {
        Error::Internal(format!("linear_pairs_tok: node {} has no input", lin.name))
    })?;
    let out = first_out("linear_pairs_tok", lin)?;
    let bufs = vec![
        ("w", words),
        ("xin", BufId::Val(xin, 0)),
        ("out", BufId::Val(out, 0)),
    ];
    Ok(RulePrep::untuned(bufs, vec![(LAUNCH, Vec::new())]))
}

rules::unwired!();
