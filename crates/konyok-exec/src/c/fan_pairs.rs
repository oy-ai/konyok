// SPDX-License-Identifier: Apache-2.0

//! Task M4-R19 (H, T-R;  §2 T-R, §3.2): Cube rule `c_fan_pairs`, pattern
//! `cube::rules::P_FAN` (rank, numerics, back end: the `RULES` row of `fan_pairs`).
//! Launches: `q.pairs_multi` (L26); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): `q:mod.rs:1493–1560`.
//! Recipe: `guard` = ≤ 3 linears of one input; affine 2-bit; Metal, and every launcher's `describe(a, caps)` is `Some` for the match's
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
    RULE = "fan_pairs", P_FAN, rules::R_PAIR + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

/// The pair launcher of the row (L26): bufs `[w0, w1, w2, x, out0, out1, out2]` (`w2 = w1` and
/// `out2` the one-value placeholder when the fan has two weights); args
/// `[rows0, rows1, rows2, cubes0, cubes1, k, row_words, tokens, rpw, ksplit, planes, depth]`.
const LAUNCH: &str = "q.pairs_multi";

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    if rules::EMIT_IS_STUB {
        return false;
    }
    let Some(caps) = cx.caps else { return false };
    if !caps.msl || !caps.plane32() || m.nodes.is_empty() || m.nodes.len() > 3 {
        return false;
    }
    if matches!(cx.class.t, TBucket::Many) {
        return false;
    }
    let g = cx.g;
    m.nodes.iter().all(|n| {
        node(g, n.id)
            .is_ok_and(|nd| nd.op == "linear" && weight(nd, "w").is_ok_and(|w| w.is_some()))
    })
}

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let in_val = m
        .vals
        .iter()
        .find(|(n, _)| *n == "in")
        .map(|(_, v)| *v)
        .ok_or_else(|| Error::Internal("fan_pairs: no `in` binding".into()))?;
    let mut wids: Vec<u32> = Vec::with_capacity(m.nodes.len());
    let mut outs: Vec<ValId> = Vec::with_capacity(m.nodes.len());
    for mn in &m.nodes {
        let nd = node(g, mn.id)?;
        let w = weight(nd, "w")?
            .ok_or_else(|| Error::Internal(format!("fan_pairs: node {} has no weight", nd.name)))?;
        wids.push(w);
        outs.push(*nd.outs.first().ok_or_else(|| {
            Error::Internal(format!("fan_pairs: node {} has no output", nd.name))
        })?);
    }
    let c = ld
        .x
        .downcast_mut::<crate::cube::CubeLoader>()
        .ok_or_else(|| Error::Internal("fan_pairs: the load context is not a CubeLoader".into()))?;
    let role = |i: usize| -> &'static str {
        match i {
            0 => "w.0",
            1 => "w.1",
            _ => "w.2",
        }
    };
    let orole = |i: usize| -> &'static str {
        match i {
            0 => "out.0",
            1 => "out.1",
            _ => "out.2",
        }
    };
    let mut bufs: Vec<(&'static str, BufId)> = vec![("in", BufId::Val(in_val, 0))];
    for (i, &w) in wids.iter().enumerate() {
        bufs.push((role(i), c.words(w)?));
    }
    for (i, &o) in outs.iter().enumerate() {
        bufs.push((orole(i), BufId::Val(o, 0)));
    }
    let prep = rules::RulePrep {
        bufs,
        args: vec![(LAUNCH, Vec::new())],
        tuned: vec![(LAUNCH, Vec::new())],
    };
    Ok(prep.into_prep())
}

fn emit(_k: &K, _m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let r = rules::RulePrep::of(p)?;
    let _ = (LAUNCH, e, r);
    Ok(())
}
