// SPDX-License-Identifier: Apache-2.0

//! Task M4-R52 (H, T-R;  §2 T-R, §3.2): Cube rule `c_attend_flash_mma`, pattern
//! `cube::rules::P_ATTEND_DEV` (rank, numerics, back end: the `RULES` row of `attend_flash_mma`).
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
use crate::cube::rules::not_ready as guard;
use crate::cube::rules::prelude::*;
use crate::cube::rules::P_ATTEND_DEV;

cube_rule! {
    RULE = "attend_flash_mma", P_ATTEND_DEV, rules::R_SINGLE + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Fast, konyok_ir::kernel::Backend::Cube;
}

/// The provisional Vulkan launcher of the row (L63): bufs `[q, k_pool, v_pool, table, ranges,
/// out]`, args `[scale, dims[0..9]]` (`konyok-attn/src/dev/flash_mma.rs`); the id is confirmed from
/// the Vulkan fixtures by C4c.
const FLASH: &str = "attn.flash_mma";

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let root = node(g, m.root)?;
    let val = |b: &str| {
        m.vals
            .iter()
            .find(|(n, _)| *n == b)
            .map(|(_, v)| *v)
            .ok_or_else(|| Error::Internal(format!("attend_flash_mma: no binding {b}")))
    };
    let (q, ver) = (val("q")?, val("ver")?);
    let out = *root.outs.first().ok_or_else(|| {
        Error::Internal(format!(
            "attend_flash_mma: node {} has no output",
            root.name
        ))
    })?;
    let mut bufs = vec![
        ("q", BufId::Val(q, 0)),
        ("ver", BufId::Val(ver, 0)),
        ("out", BufId::Val(out, 0)),
    ];
    if let Some(st) = root.state {
        bufs.push(("st.kv", BufId::State(st, 0)));
    }
    Ok(rules::RulePrep {
        bufs,
        args: vec![(FLASH, Vec::new())],
        tuned: vec![(FLASH, Vec::new())],
    }
    .into_prep())
}

/// Not launched yet: `attn.flash_mma` describes itself on `wgpu<spirv>` only, and its `launch`
/// waits for the `flash_mma_into` wrapper.
fn emit(_k: &K, _m: &Match, p: &Prep, _e: &mut dyn Encoder) -> Result<()> {
    let _ = rules::RulePrep::of(p)?;
    Err(Error::not_yet("M4-R52"))
}
