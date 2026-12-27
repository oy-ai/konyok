// SPDX-License-Identifier: Apache-2.0

//! Task M4-R47 (H, T-R;  §2 T-R, §3.2): Cube rule `c_route_cube`, pattern
//! `cube::rules::P_ROUTE` (rank, numerics, back end: the `RULES` row of `route_cube`).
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
use crate::cube::rules::P_ROUTE;
use konyok_backend::devcaps::DevCaps;

cube_rule! {
    RULE = "route_cube", P_ROUTE, rules::R_SINGLE + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

/// The Vulkan launcher (L53, `konyok-quant/src/dev/moe_cube_route.rs`): bufs `[logits, ids, weights]`,
/// args `[tokens, e, k, norm, scale]`.
const CUBE: &str = "q.moe_cube_route";
/// Its Metal twin (L39, `dev/moe_route.rs`), the launcher J0's fixtures record for the route; the
/// same bufs and args. A non-Vulkan plan reproduces the twin's launches where `c_route` does not
/// take them (its decoder-only guard leaves the prefill classes to this rule).
const TWIN: &str = "q.moe_route";

/// The launcher this device has: the Vulkan branch on Vulkan, the Metal twin elsewhere.
fn pick(caps: &DevCaps) -> &'static str {
    if caps.kind == DeviceKind::Vulkan {
        CUBE
    } else {
        TWIN
    }
}

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let Some(caps) = cx.caps else { return false };
    let g = cx.g;
    let Ok(root) = node(g, m.root) else {
        return false;
    };
    if !crate::k::route::is_plain_softmax(root) {
        return false;
    }
    let Ok(k) = int(&root.attrs, "k") else {
        return false;
    };
    let Ok(k) = usize::try_from(k) else {
        return false;
    };
    let Some((_, x)) = m.vals.iter().find(|(n, _)| *n == "x") else {
        return false;
    };
    let Some(Dim::C(e)) = g.vals[*x as usize].ty.dims.last() else {
        return false;
    };
    let norm_w = matches!(
        root.attrs.get("renorm"),
        Some(AttrVal::Val(Val::Bool(true)))
    );
    let scale = if root.attrs.get("scale").is_some() {
        match float(&root.attrs, "scale") {
            Ok(s) => s as f32,
            Err(_) => return false,
        }
    } else {
        0.0
    };
    let a = [1, *e, k as u32, u32::from(norm_w), scale.to_bits()];
    LaunchRegistry::get(pick(caps)).is_some_and(|l| l.describe(&a, caps).is_some())
}

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let root = node(g, m.root)?;
    let k = usize::try_from(int(&root.attrs, "k")?)
        .map_err(|_| Error::Internal("route_cube: k does not fit usize".into()))?;
    let norm_w = matches!(
        root.attrs.get("renorm"),
        Some(AttrVal::Val(Val::Bool(true)))
    );
    let scale = if root.attrs.get("scale").is_some() {
        float(&root.attrs, "scale")? as f32
    } else {
        0.0
    };
    let x = m
        .vals
        .iter()
        .find(|(n, _)| *n == "x")
        .map(|(_, v)| *v)
        .ok_or_else(|| Error::Internal("route_cube: no `x` binding".into()))?;
    let e = match g.vals[x as usize].ty.dims.last() {
        Some(Dim::C(e)) => *e as usize,
        _ => {
            return Err(Error::Internal(format!(
                "route_cube: value {x} is not [T, N]"
            )));
        }
    };
    let sel = *root
        .outs
        .first()
        .ok_or_else(|| Error::Internal(format!("route_cube: node {} has no output", root.name)))?;
    let args: Vec<u32> = vec![e as u32, k as u32, norm_w as u32, scale.to_bits()];
    let c = ld.x.downcast_mut::<CubeLoader>().ok_or_else(|| {
        Error::Internal("route_cube: the load context is not a CubeLoader".into())
    })?;
    let l = pick(&c.caps);
    let tuned = {
        let launcher = LaunchRegistry::get(l)
            .ok_or_else(|| Error::Internal(format!("route_cube: no launcher {l}")))?;
        launcher.tune(&args, &mut *c.tuner)?
    };
    let prep = rules::RulePrep {
        bufs: vec![
            ("x", BufId::Val(x, 0)),
            ("sel", BufId::Val(sel, 0)),
            ("w.sel", BufId::Val(sel, 1)),
        ],
        args: vec![(l, args)],
        tuned: vec![(l, tuned)],
    };
    Ok(prep.into_prep())
}

fn emit(_k: &K, _m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let r = rules::RulePrep::of(p)?;
    let l = if r.args_of(CUBE).is_empty() {
        TWIN
    } else {
        CUBE
    };
    if !matches!(e.step().class.t, TBucket::One) && e.step().nt <= 1 {
        return Ok(());
    }
    let mut a = vec![e.step().nt as u32];
    a.extend_from_slice(r.args_of(l));
    a.extend_from_slice(r.tuned_of(l));
    let bufs = [r.buf("x")?, r.buf("sel")?, r.buf("w.sel")?];
    rules::launch(e, l, &a, &bufs, (1 << 1) | (1 << 2))
}
