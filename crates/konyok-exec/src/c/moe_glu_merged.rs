// SPDX-License-Identifier: Apache-2.0

//! Task M4-R41 (H, T-R;  §2 T-R, §3.2): Cube rule `c_moe_glu_merged`, pattern
//! `cube::rules::P_MOE_GLU_MERGED` (rank, numerics, back end: the `RULES` row of `moe_glu_merged`).
//! Launches: `q.moe_glu` (L48); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): gemma4 `lib.rs:1045–1111`.
//! Recipe: `guard` = gemma4 merged `gate_up` bank; Metal, and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`). Every stub of this task is replaced below.

use crate::cube::rules::accepts_f32 as accepts;
use crate::cube::rules::prelude::*;
use crate::cube::rules::P_MOE_GLU_MERGED;
use konyok_quant::cube::moe::GluAct;
use konyok_quant::knobs;

cube_rule! {
    RULE = "moe_glu_merged", P_MOE_GLU_MERGED, rules::R_PAIR + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

/// The launcher of the row (L48): bufs `[w, x, ids, out]` over the merged `gate_up` bank; args
/// the scope line of `glu_merged_into` (`konyok-quant/src/cube/moe.rs`): `[act, fmt.id(), nr, nsg, z,
/// cols, half, rb, stride, xdiv]`. `RulePrep::args` keeps the load-time args in that order
/// without `z` — the one step-dependent arg (token slots = rows × routing `k` = `xdiv`); `emit`
/// splices it back into its slot [`Z`].
const LAUNCH: &str = "q.moe_glu";
/// The slot of `z` in the launcher's args (after `nsg`, before `cols`).
const Z: usize = 4;

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let Some(caps) = cx.caps else { return false };
    if !caps.msl || !matches!(cx.class.t, TBucket::One | TBucket::Few) {
        return false;
    }
    let g = cx.g;
    let Ok(root) = node(g, m.root) else {
        return false;
    };
    let Ok(lnode) = bound(m, "gate_up").and_then(|id| node(g, id)) else {
        return false;
    };
    let merged = matches!(
        root.attrs.get("merged"),
        Some(AttrVal::Val(Val::Bool(true)))
    );
    let act = text(&root.attrs, "fn").is_ok_and(|f| matches!(f, "swiglu" | "geglu_tanh"));
    let bank = weight(lnode, "bank").is_ok_and(|w| w.is_some());
    let rows = lnode
        .sig
        .weights
        .first()
        .and_then(|s| s.shape.get(1))
        .is_some_and(|r| *r > 0 && *r % 2 == 0);
    merged && act && bank && rows
}

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let root = node(g, m.root)?;
    let lnode = node(g, bound(m, "gate_up")?)?;
    let w = weight(lnode, "bank")?.ok_or_else(|| {
        Error::Internal(format!(
            "moe_glu_merged: node {}: no bank weight",
            lnode.name
        ))
    })?;
    let act = match text(&root.attrs, "fn") {
        Ok("swiglu") => GluAct::Silu,
        Ok("geglu_tanh") => GluAct::GeluTanh,
        _ => {
            return Err(Error::Internal(format!(
                "moe_glu_merged: node {}: the merged glu fn has no act",
                root.name
            )));
        }
    };
    let rows = lnode
        .sig
        .weights
        .first()
        .and_then(|s| s.shape.get(1))
        .map(|r| *r as usize)
        .ok_or_else(|| {
            Error::Internal(format!("moe_glu_merged: node {}: no bank slot", lnode.name))
        })?;
    if rows == 0 || !rows.is_multiple_of(2) {
        return Err(Error::Internal(format!(
            "moe_glu_merged: node {}: bank rows {rows} are not a positive even number",
            lnode.name
        )));
    }
    let val = |b: &str| {
        m.vals
            .iter()
            .find(|(n, _)| *n == b)
            .map(|(_, v)| *v)
            .ok_or_else(|| Error::Internal(format!("moe_glu_merged: no binding {b}")))
    };
    let (xin, sel) = (val("xin")?, val("s")?);
    let cols = match g.vals[xin as usize].ty.dims.last() {
        Some(Dim::C(i)) => *i as usize,
        _ => {
            return Err(Error::Internal(format!(
                "moe_glu_merged: value {xin} is not [T, I]"
            )));
        }
    };
    let xdiv = match g.vals[sel as usize].ty.dims.as_slice() {
        [Dim::T, Dim::C(k)] => *k as usize,
        _ => {
            return Err(Error::Internal(format!(
                "moe_glu_merged: value {sel} is not [T, K]"
            )));
        }
    };
    let glu_out = *root.outs.first().ok_or_else(|| {
        Error::Internal(format!("moe_glu_merged: node {} has no output", root.name))
    })?;
    let c = ld.x.downcast_mut::<CubeLoader>().ok_or_else(|| {
        Error::Internal("moe_glu_merged: the load context is not a CubeLoader".into())
    })?;
    let (fmt_id, nr, nsg, rb) = {
        let bw =
            c.r.weights
                .get(w as usize)
                .ok_or_else(|| Error::Internal(format!("moe_glu_merged: no weight {w}")))?;
        let ggml = bw
            .ty
            .as_ref()
            .ok_or_else(|| Error::Internal(format!("moe_glu_merged: weight {w} has no type")))?
            .ggml;
        let fmt_ref = konyok_quant::format_for_ggml(ggml)
            .map_err(|e| Error::Internal(format!("moe_glu_merged: weight {w}: {e}")))?;
        let fmt = KqFmt::of(fmt_ref).ok_or_else(|| {
            Error::Internal(format!(
                "moe_glu_merged: weight {w}: no MoE kernel for {ggml:?}"
            ))
        })?;
        (
            fmt.id(),
            fmt.nr() as u32,
            knobs::kq::get().nsg,
            konyok_quant::row_bytes(fmt_ref, cols)? as u32,
        )
    };
    let args: Vec<u32> = vec![
        act as u32,
        fmt_id,
        nr,
        nsg,
        cols as u32,
        (rows / 2) as u32,
        rb,
        (rows * rb as usize) as u32,
        xdiv as u32,
    ];
    let bank = c.bank(w)?;
    let tuned = {
        let launcher = LaunchRegistry::get(LAUNCH)
            .ok_or_else(|| Error::Internal(format!("moe_glu_merged: no launcher {LAUNCH}")))?;
        launcher.tune(&args, &mut *c.tuner)?
    };
    let prep = rules::RulePrep {
        bufs: vec![
            ("w.gate_up", bank),
            ("xin", BufId::Val(xin, 0)),
            ("s", BufId::Val(sel, 0)),
            ("glu", BufId::Val(glu_out, 0)),
        ],
        args: vec![(LAUNCH, args)],
        tuned: vec![(LAUNCH, tuned)],
    };
    Ok(prep.into_prep())
}

fn emit(_k: &K, _m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let r = rules::RulePrep::of(p)?;
    let fixed = r.args_of(LAUNCH);
    let xdiv = *fixed
        .last()
        .ok_or_else(|| Error::Internal("moe_glu_merged: no load-time args".into()))?;
    let mut a = fixed.to_vec();
    a.splice(Z..Z, [(e.step().nt as u32) * xdiv]);
    a.extend_from_slice(r.tuned_of(LAUNCH));
    let bufs = [
        r.buf("w.gate_up")?,
        r.buf("xin")?,
        r.buf("s")?,
        r.buf("glu")?,
    ];
    rules::launch(e, LAUNCH, &a, &bufs, 1 << 3)
}
