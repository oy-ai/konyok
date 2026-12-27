// SPDX-License-Identifier: Apache-2.0

//! Task M4-R25 (H, T-R;  §2 T-R, §3.2): Cube rule `c_fan_plain_msl`, pattern
//! `cube::rules::P_FAN` (rank, numerics, back end: the `RULES` row of `fan_plain_msl`).
//! Launches: `q.plain_gemm` (L32); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): `q:tensor_ops.rs:1214–1370`.
//! Recipe: `guard` = plain weights of one input; Metal, and every launcher's `describe(a, caps)` is `Some` for the match's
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
    RULE = "fan_plain_msl", P_FAN, rules::R_PAIR + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

/// The launcher of the row (L32): `q.plain_gemm`, whose many branch takes
/// `[many = 1, elem, tpt, k, tokens, n weights, rows..]` over bufs `[w.., x, out..]` (the
/// `//! Args` line of `crates/konyok-quant/src/dev/plain_gemm.rs`). `tokens` is the one
/// step-dependent arg (index [`TOKENS`]); `k` and `rows` come from the graph's shapes.
const LAUNCH: &str = "q.plain_gemm";
/// The `many` flag of `q.plain_gemm`: several plain weights of one input in one launch.
const MANY: u32 = 1;
/// The many branch's tokens per simdgroup: `plain_gemm_many_into` fixes it at 1 (`S6h`), and its
/// `describe` refuses any other value.
const TPT: u32 = 1;
/// Index of `tokens` in the launcher's args (the only step-dependent one).
const TOKENS: usize = 4;
/// Index of the weight count in the launcher's args.
const NW: usize = 5;
/// The plain MSL GEMM's token floor (`GEMV_MAX_TOKENS`): up to 8 tokens the eager twin takes the
/// GEMV, not this launch, so the rule emits nothing there.
const GEMV_MAX_TOKENS: usize = 8;
/// The weight / output bind roles of the fan (the launcher's bufs put the weights first and the
/// outputs last, with the shared input between them).
const W: [&str; 4] = ["w.0", "w.1", "w.2", "w.3"];
const OUT: [&str; 4] = ["out.0", "out.1", "out.2", "out.3"];

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let Some(caps) = cx.caps else { return false };
    if !caps.msl || !matches!(cx.class.t, TBucket::Many) {
        return false;
    }
    if !(2..=W.len()).contains(&m.nodes.len()) {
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
        .ok_or_else(|| Error::Internal("fan_plain_msl: no `in` binding".into()))?;
    let k = match g.vals[in_val as usize].ty.dims.last() {
        Some(Dim::C(i)) if *i > 0 => *i as usize,
        _ => {
            return Err(Error::Internal(format!(
                "fan_plain_msl: input value {in_val} is not [T, C] with C > 0"
            )));
        }
    };
    let k_u = u32::try_from(k)
        .map_err(|_| Error::Internal(format!("fan_plain_msl: k {k} does not fit u32")))?;
    let c = ld.x.downcast_mut::<CubeLoader>().ok_or_else(|| {
        Error::Internal("fan_plain_msl: the load context is not a CubeLoader".into())
    })?;
    let mut bufs: Vec<(&'static str, BufId)> = Vec::with_capacity(W.len() + 1 + OUT.len());
    let mut outs: Vec<(&'static str, BufId)> = Vec::with_capacity(OUT.len());
    let mut rows: Vec<u32> = Vec::with_capacity(W.len());
    let mut elem: Option<u32> = None;
    for mn in &m.nodes {
        let nd = node(g, mn.id)?;
        let w = weight(nd, "w")?.ok_or_else(|| {
            Error::Internal(format!("fan_plain_msl: node {} has no weight", nd.name))
        })?;
        let ggml = {
            let bw =
                c.r.weights
                    .get(w as usize)
                    .ok_or_else(|| Error::Internal(format!("fan_plain_msl: no weight {w}")))?;
            bw.ty
                .as_ref()
                .ok_or_else(|| Error::Internal(format!("fan_plain_msl: weight {w} has no type")))?
                .ggml
        };
        let fmt = konyok_quant::format_for_ggml(ggml)
            .map_err(|e| Error::Internal(format!("fan_plain_msl: weight {w}: {e}")))?;
        let Some(e) = konyok_quant::cube::plain::elem_of(fmt) else {
            continue;
        };
        if elem.is_some_and(|old| old != e) {
            return Err(Error::Internal(format!(
                "fan_plain_msl: weight {w}: element type {e} differs from the fan's {elem:?}"
            )));
        }
        elem = Some(e);
        let out = *nd.outs.first().ok_or_else(|| {
            Error::Internal(format!("fan_plain_msl: node {} has no output", nd.name))
        })?;
        let r = match g.vals[out as usize].ty.dims.last() {
            Some(Dim::C(r)) if *r > 0 => *r,
            _ => {
                return Err(Error::Internal(format!(
                    "fan_plain_msl: node {} output {out} is not [T, C] with C > 0",
                    nd.name
                )));
            }
        };
        let i = rows.len();
        if i == W.len() {
            return Err(Error::Internal(format!(
                "fan_plain_msl: more than {} plain weights in one fan",
                W.len()
            )));
        }
        bufs.push((W[i], c.words(w)?));
        outs.push((OUT[i], BufId::Val(out, 0)));
        rows.push(r as u32);
    }
    bufs.push(("in", BufId::Val(in_val, 0)));
    bufs.extend(outs);
    let elem = elem.unwrap_or(0);
    let mut args: Vec<u32> = vec![MANY, elem, TPT, k_u, 0, rows.len() as u32];
    args.extend_from_slice(&rows);
    let prep = rules::RulePrep {
        bufs,
        args: vec![(LAUNCH, args)],
        tuned: vec![(LAUNCH, Vec::new())],
    };
    Ok(prep.into_prep())
}

fn emit(_k: &K, _m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let r = rules::RulePrep::of(p)?;
    let a0 = r.args_of(LAUNCH);
    let nw = a0.get(NW).copied().unwrap_or(0) as usize;
    let t = e.step().nt;
    if nw < 2 || nw > W.len() || t <= GEMV_MAX_TOKENS {
        return Ok(());
    }
    let t_u = u32::try_from(t)
        .map_err(|_| Error::Internal(format!("fan_plain_msl: {t} rows do not fit u32")))?;
    let mut a = a0.to_vec();
    a[TOKENS] = t_u;
    a.extend_from_slice(r.tuned_of(LAUNCH));
    let mut bufs: Vec<BufId> = Vec::with_capacity(2 * nw + 1);
    for &role in &W[..nw] {
        bufs.push(r.buf(role)?);
    }
    bufs.push(r.buf("in")?);
    for &role in &OUT[..nw] {
        bufs.push(r.buf(role)?);
    }
    let writes: u32 = ((1u32 << nw) - 1) << (1 + nw);
    rules::launch(e, LAUNCH, &a, &bufs, writes)
}
