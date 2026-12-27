// SPDX-License-Identifier: Apache-2.0

//! Task M4-R05 (H, T-R;  §2 T-R, §3.2): Cube rule `c_glu`, pattern
//! `cube::rules::P_GLU` (rank, numerics, back end: the `RULES` row of `glu`).
//! Launches: `ops.swiglu` (L04); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): `ops:1943–1959`.
//! Recipe: `guard` = `glu.fn` = silu, and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`).

use crate::cube::rules::accepts_f32 as accepts;
use crate::cube::rules::prelude::*;
use crate::cube::rules::P_GLU;

cube_rule! {
    RULE = "glu", P_GLU, rules::R_SINGLE, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

/// L04 `ops.swiglu` (header of `crates/konyok-ops/src/dev/swiglu.rs`): args `[len (elements of g),
/// n]`, bufs `[g, u, out]`; both args scale with the step's rows (`len = n = rows · width`).
const LAUNCH: &str = "ops.swiglu";

/// The value bound as `b`.
fn val(m: &Match, b: &str) -> Result<ValId> {
    m.vals
        .iter()
        .find(|(n, _)| *n == b)
        .map(|(_, v)| *v)
        .ok_or_else(|| Error::Internal(format!("glu: no binding {b}")))
}

/// The per-row width `C` of a `[T, C]` value.
fn width(g: &konyok_ir::Graph, v: ValId) -> Option<u32> {
    match g.vals[v as usize].ty.dims.as_slice() {
        [Dim::T, Dim::C(c)] if *c > 0 => Some(*c),
        _ => None,
    }
}

/// The `glu` node's `fn` is the swiglu the `ops.swiglu` launcher computes (`silu(g) · u`), with
/// no `merged` bank and no clamp (`ops:1943–1959`: `swiglu_fused` takes the two halves apart).
fn swiglu(n: &konyok_ir::ty::Node) -> bool {
    text(&n.attrs, "fn").is_ok_and(|f| f == "swiglu")
        && n.attrs.get("merged").is_none()
        && match n.attrs.get("clamp") {
            None => true,
            Some(_) => float(&n.attrs, "clamp").is_ok_and(|c| c <= 1e-6),
        }
}

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let Some(caps) = cx.caps else { return false };
    let Ok(root) = node(cx.g, m.root) else {
        return false;
    };
    if !swiglu(root) {
        return false;
    }
    let Some(out) = root.outs.first().copied() else {
        return false;
    };
    let Some(h) = width(cx.g, out) else {
        return false;
    };
    LaunchRegistry::get(LAUNCH).is_some_and(|l| l.describe(&[h, h], caps).is_some())
}

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let root = node(g, m.root)?;
    if !swiglu(root) {
        return Err(Error::Internal(format!(
            "glu: node {} is not a silu `glu` the swiglu launcher takes",
            root.name
        )));
    }
    let out = root
        .outs
        .first()
        .copied()
        .ok_or_else(|| Error::Internal(format!("glu: node {} has no output", root.name)))?;
    let h = width(g, out).ok_or_else(|| {
        Error::Internal(format!(
            "glu: node {} output is not [T, C] with C > 0",
            root.name
        ))
    })?;
    let (gv, uv) = (val(m, "g")?, val(m, "u")?);
    let c =
        ld.x.downcast_mut::<CubeLoader>()
            .ok_or_else(|| Error::Internal("glu: the load context is not a CubeLoader".into()))?;
    let tuned = LaunchRegistry::get(LAUNCH)
        .ok_or_else(|| Error::Internal(format!("glu: no launcher {LAUNCH}")))?
        .tune(&[h, h], &mut *c.tuner)?;
    Ok(rules::RulePrep {
        bufs: vec![
            ("g", BufId::Val(gv, 0)),
            ("u", BufId::Val(uv, 0)),
            ("glu", BufId::Val(out, 0)),
        ],
        args: vec![(LAUNCH, vec![h])],
        tuned: vec![(LAUNCH, tuned)],
    }
    .into_prep())
}

fn emit(_k: &K, _m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let r = rules::RulePrep::of(p)?;
    let h = r.args_of(LAUNCH).first().copied().unwrap_or(0);
    if h == 0 {
        return Ok(());
    }
    let t = u32::try_from(e.step().nt)
        .map_err(|_| Error::Internal(format!("glu: {} rows do not fit u32", e.step().nt)))?;
    let n = t
        .checked_mul(h)
        .ok_or_else(|| Error::Internal(format!("glu: {t} rows of {h} overflow u32")))?;
    let mut a = vec![n, n];
    a.extend_from_slice(r.tuned_of(LAUNCH));
    let bufs = [r.buf("g")?, r.buf("u")?, r.buf("glu")?];
    rules::launch(e, LAUNCH, &a, &bufs, 1 << 2)
}
