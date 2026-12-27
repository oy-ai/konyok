// SPDX-License-Identifier: Apache-2.0

//! Task M4-R46 (H, T-R;  §2 T-R, §3.2): Cube rule `c_fan_q8_multi`, pattern
//! `cube::rules::P_FAN_DEV` (rank, numerics, back end: the `RULES` row of `fan_q8_multi`).
//! Launches: from M4-J0's Vulkan fixtures (L49–L78; konyok-m4 §3.2 R44–R62); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): J0 fixtures.
//! Recipe: `guard` = Vulkan (`caps`); class from the fixture, and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`).

use crate::cube::rules::accepts_f32 as accepts;
use crate::cube::rules::prelude::*;
use crate::cube::rules::P_FAN_DEV;

cube_rule! {
    RULE = "fan_q8_multi", P_FAN_DEV, rules::R_PAIR + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Fast, konyok_ir::kernel::Backend::Cube;
}

/// The row's launcher (L51, `crates/konyok-quant/src/dev/plane_q8_multi.rs`, `q:mod.rs:1413–1488`):
/// bufs `[w0 (, w1 (, w2)), x, outs in weight order (one out when swiglu)]`; args
/// `[n weights (2–3), swiglu, tokens, cols, rows of each weight]`; the id is confirmed from J0's
/// the Vulkan fixtures by C4c.
const LAUNCH: &str = "q.plane_q8_multi";

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    if rules::EMIT_IS_STUB {
        return false;
    }
    let Some(caps) = cx.caps else { return false };
    if matches!(caps.kind, DeviceKind::Cpu) {
        return false;
    }
    if !(2..=3).contains(&m.nodes.len()) {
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
        .ok_or_else(|| Error::Internal("fan_q8_multi: no `in` binding".into()))?;
    let c = ld.x.downcast_mut::<CubeLoader>().ok_or_else(|| {
        Error::Internal("fan_q8_multi: the load context is not a CubeLoader".into())
    })?;
    let mut bufs: Vec<(&'static str, BufId)> = vec![("in", BufId::Val(in_val, 0))];
    for (i, mn) in m.nodes.iter().enumerate() {
        let nd = node(g, mn.id)?;
        let w = weight(nd, "w")?.ok_or_else(|| {
            Error::Internal(format!("fan_q8_multi: node {} has no weight", nd.name))
        })?;
        let wrole: &'static str = match i {
            0 => "w.0",
            1 => "w.1",
            _ => "w.2",
        };
        let orole: &'static str = match i {
            0 => "out.0",
            1 => "out.1",
            _ => "out.2",
        };
        bufs.push((wrole, c.words(w)?));
        let o = *nd.outs.first().ok_or_else(|| {
            Error::Internal(format!("fan_q8_multi: node {} has no output", nd.name))
        })?;
        bufs.push((orole, BufId::Val(o, 0)));
    }
    let prep = rules::RulePrep {
        bufs,
        args: vec![(LAUNCH, Vec::new())],
        tuned: vec![(LAUNCH, Vec::new())],
    };
    Ok(prep.into_prep())
}

fn emit(_k: &K, _m: &Match, p: &Prep, _e: &mut dyn Encoder) -> Result<()> {
    let _ = rules::RulePrep::of(p)?;
    Ok(())
}
