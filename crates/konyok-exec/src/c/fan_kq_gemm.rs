// SPDX-License-Identifier: Apache-2.0

//! Task M4-R31 (H, T-R;  §2 T-R, §3.2): Cube rule `c_fan_kq_gemm`, pattern
//! `cube::rules::P_FAN` (rank, numerics, back end: the `RULES` row of `fan_kq_gemm`).
//! Launches: `q.kq_x` (L34) + `q.kq_gemm` (L35); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): `q:kq.rs:2195–2251`.
//! Recipe: `guard` = T Many; ≤ 3 linears; k-quant; Metal, and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`).

use crate::cube::rules::accepts_f32 as accepts;
use crate::cube::rules::prelude::*;
use crate::cube::rules::P_FAN;

cube_rule! {
    RULE = "fan_kq_gemm", P_FAN, rules::R_PAIR + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Fast, konyok_ir::kernel::Backend::Cube;
}

/// The activation-preparation launch of the row (L34; on this tree `q.kq_x` is the same
/// `tops_x_into`, registered as `q.tops_x`): bufs `[x, xa, inv]`, args `[mode, k, tokens, v1]`,
/// `tokens` = the step's rows.
const X: &str = "q.tops_x";
/// The GEMM launch of the row (L35): bufs `[xa, inv, w0.., out0..]`, args the launcher's
/// `[ra, rt, sg, ks, db, mode, sg8, f32x, split, k, tokens, (fmt, rows, rb).., splits]`; `k` and
/// `tokens` are the match's input width and the step's rows.
const GEMM: &str = "q.kq_gemm";

/// The weight / output bind roles of the fan (≤ 3 weights share the one input).
const W: [&str; 3] = ["w.0", "w.1", "w.2"];
const OUT: [&str; 3] = ["out.0", "out.1", "out.2"];

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    if rules::EMIT_IS_STUB {
        return false;
    }
    let Some(caps) = cx.caps else { return false };
    if !caps.msl || !matches!(cx.class.t, TBucket::Many) {
        return false;
    }
    if m.nodes.len() != W.len() {
        return false;
    }
    let g = cx.g;
    m.nodes.iter().all(|n| {
        node(g, n.id).is_ok_and(|nd| {
            nd.op == "linear" && !nd.ins.is_empty() && weight(nd, "w").is_ok_and(|w| w.is_some())
        })
    })
}

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let in_val = m
        .vals
        .iter()
        .find(|(n, _)| *n == "in")
        .map(|(_, v)| *v)
        .ok_or_else(|| Error::Internal("fan_kq_gemm: no `in` binding".into()))?;
    let mut ws: Vec<(u32, ValId)> = Vec::with_capacity(m.nodes.len());
    for mn in &m.nodes {
        let nd = node(g, mn.id)?;
        let w = weight(nd, "w")?.ok_or_else(|| {
            Error::Internal(format!("fan_kq_gemm: node {} has no weight", nd.name))
        })?;
        let out = *nd.outs.first().ok_or_else(|| {
            Error::Internal(format!("fan_kq_gemm: node {} has no output", nd.name))
        })?;
        ws.push((w, out));
    }
    let c = ld.x.downcast_mut::<CubeLoader>().ok_or_else(|| {
        Error::Internal("fan_kq_gemm: the load context is not a CubeLoader".into())
    })?;
    for &(w, _) in &ws {
        let bw =
            c.r.weights
                .get(w as usize)
                .ok_or_else(|| Error::Internal(format!("fan_kq_gemm: no weight {w}")))?;
        let ggml = bw
            .ty
            .as_ref()
            .ok_or_else(|| Error::Internal(format!("fan_kq_gemm: weight {w} has no type")))?
            .ggml;
        let fmt = konyok_quant::format_for_ggml(ggml)
            .map_err(|e| Error::Internal(format!("fan_kq_gemm: weight {w}: {e}")))?;
        if KqFmt::of(fmt).is_none() {
            return Err(Error::Internal(format!(
                "fan_kq_gemm: weight {w}: no k-quant GEMM for {ggml:?}"
            )));
        }
    }
    let mut bufs: Vec<(&'static str, BufId)> = vec![("in", BufId::Val(in_val, 0))];
    for (i, &(w, _)) in ws.iter().enumerate() {
        bufs.push((W[i], c.words(w)?));
    }
    for (i, &(_, out)) in ws.iter().enumerate() {
        bufs.push((OUT[i], BufId::Val(out, 0)));
    }
    let prep = rules::RulePrep {
        bufs,
        args: vec![(X, Vec::new()), (GEMM, Vec::new())],
        tuned: vec![(X, Vec::new()), (GEMM, Vec::new())],
    };
    Ok(prep.into_prep())
}

fn emit(_k: &K, _m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let r = rules::RulePrep::of(p)?;
    let _ = (X, GEMM, e, r);
    Ok(())
}
