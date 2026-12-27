// SPDX-License-Identifier: Apache-2.0

//! Task M4-R61 (H, T-R;  §2 T-R, §3.2): Cube rule `c_linear_skinny`, pattern
//! `cube::rules::P_LINEAR_DEV` (the `RULES` row of `linear_skinny`: numerics `Fast`, back end
//! `Cuda`; the rank carries the row's `R_SINGLE + R_INCUMBENT` plus one — see `cube_rule!`).
//! Launcher (L76, `crates/konyok-quant/src/dev/skinny.rs`, the few-row GEMM of `cube/skinny.rs`):
//! bufs `[w, x, out]`, args `[elem, rows, k]` (the `//! Args` line of its header; `tokens` — the
//! grid's first dim — is not in the list, the O note on M4-S8f). J0's CUDA fixtures record no
//! launch of it (`KONYOK_SKINNY` was off at the recording: the plain prefill GEMMs ran
//! `q.plain_gemm_cube`), so `emit` dispatches none yet; M4-C4c re-checks the row after J0.
//! Recipe: `guard` = CUDA on 32-lane planes, T Many (the skinny GEMM is `qmatmul_plain_cube`'s
//! CubeK twin, above `GEMV_MAX_TOKENS` tokens), on a single `linear` reading one input and
//! carrying a weight whose static `[rows, k]` shape the launcher's `describe` answers `Some` for
//! (`0 < rows <= MAX_ROWS`, `k` even — the shape facts the node's types carry; the env knob and
//! the launch shape are not `SelectCx` facts); `prepare` = the weight through `CubeLoader`
//! (`words`) into a `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for
//! weights), the load-time args and `Launcher::tune` knobs as empty slots until C4c; `emit` =
//! none yet (above); `accepts` = `[F32]`; `run` = `Ran::Declined` (`cube_rule!`). Every stub of
//! this task is replaced below.

use crate::cube::rules::accepts_f32 as accepts;
use crate::cube::rules::prelude::*;
use crate::cube::rules::P_LINEAR_DEV;

cube_rule! {
    RULE = "linear_skinny", P_LINEAR_DEV, rules::R_SINGLE + rules::R_INCUMBENT + 1, konyok_ir::kernel::Numerics::Fast, konyok_ir::kernel::Backend::Cuda;
}

/// The row's launcher (`q.skinny`, L76): the few-row plain GEMM of `cube/skinny.rs`, bufs
/// `[w, x, out]`, args `[elem, rows, k]`.
const SKINNY: &str = "q.skinny";

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    if rules::EMIT_IS_STUB {
        return false;
    }
    let Some(caps) = cx.caps else { return false };
    if caps.kind != DeviceKind::Cuda || !caps.plane32() {
        return false;
    }
    if !matches!(cx.class.t, TBucket::Many) {
        return false;
    }
    let g = cx.g;
    node(g, m.root).is_ok_and(|nd| {
        nd.op == "linear"
            && weight(nd, "w").is_ok_and(|w| w.is_some())
            && nd.sig.weights.iter().any(|s| {
                s.slot == "w"
                    && s.shape.len() == 2
                    && s.shape[0] > 0
                    && s.shape[0] <= konyok_quant::cube::skinny::MAX_ROWS as u64
                    && s.shape[1].is_multiple_of(2)
            })
    })
}

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let nd = node(g, m.root)?;
    let w = weight(nd, "w")?
        .ok_or_else(|| Error::Internal(format!("linear_skinny: node {} has no weight", nd.name)))?;
    let c =
        ld.x.downcast_mut::<crate::cube::CubeLoader>()
            .ok_or_else(|| {
                Error::Internal("linear_skinny: the load context is not a CubeLoader".into())
            })?;
    let x = m
        .vals
        .iter()
        .find(|(n, _)| *n == "x")
        .map(|(_, v)| *v)
        .ok_or_else(|| Error::Internal("linear_skinny: no `x` binding".into()))?;
    let out = *nd
        .outs
        .first()
        .ok_or_else(|| Error::Internal(format!("linear_skinny: node {} has no output", nd.name)))?;
    let words = c.words(w)?;
    let prep = rules::RulePrep {
        bufs: vec![
            ("x", BufId::Val(x, 0)),
            ("w.lin", words),
            ("lin", BufId::Val(out, 0)),
        ],
        args: vec![(SKINNY, Vec::new())],
        tuned: vec![(SKINNY, Vec::new())],
    };
    Ok(prep.into_prep())
}

fn emit(_k: &K, _m: &Match, p: &Prep, _e: &mut dyn Encoder) -> Result<()> {
    let _ = rules::RulePrep::of(p)?;
    Ok(())
}
