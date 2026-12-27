// SPDX-License-Identifier: Apache-2.0

//! Task M4-R29 (H, T-R;  §2 T-R, §3.2): Cube rule `c_gemv_glu_kq`, pattern
//! `cube::rules::P_GEMV_GLU_KQ` (rank, numerics, back end: the `RULES` row of `gemv_glu_kq`).
//! Launches: `q.kq_swiglu` (L36); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): F02 `L:179–187`.
//! Recipe: `guard` = T One; k-quant; Metal, and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`).

use crate::cube::rules::accepts_f32 as accepts;
use crate::cube::rules::prelude::*;
use crate::cube::rules::P_GEMV_GLU_KQ;
use konyok_quant::cube::kq::gemv_nsg_for;

cube_rule! {
    RULE = "gemv_glu_kq", P_GEMV_GLU_KQ, rules::R_CHAIN + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

/// The launcher of the row (L36): bufs `[wu, wg, x, out]` over the two k-quant weights of the
/// glu. Args (the scope line of `kq_swiglu_into`, `konyok-quant/src/cube/kq.rs`): `[fu.id(),
/// fg.id(), nr, nsg, k, rows, rb[0], rb[1], ksplit]` — none of them step-dependent (the one-token
/// GEMV reads the whole row of `x`), so `prepare` keeps all nine.
const LAUNCH: &str = "q.kq_swiglu";

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let Some(caps) = cx.caps else { return false };
    if !caps.msl || cx.class.t != TBucket::One {
        return false;
    }
    let g = cx.g;
    let Ok(root) = node(g, m.root) else {
        return false;
    };
    if !matches!(text(&root.attrs, "fn"), Ok("swiglu")) {
        return false;
    }
    let Ok(gate) = bound(m, "gate").and_then(|id| node(g, id)) else {
        return false;
    };
    let Ok(up) = bound(m, "up").and_then(|id| node(g, id)) else {
        return false;
    };
    weight(gate, "w").is_ok_and(|w| w.is_some()) && weight(up, "w").is_ok_and(|w| w.is_some())
}

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let root = node(g, m.root)?;
    let gate = node(g, bound(m, "gate")?)?;
    let up = node(g, bound(m, "up")?)?;
    let wg = weight(gate, "w")?.ok_or_else(|| {
        Error::Internal(format!("gemv_glu_kq: node {}: no gate weight", gate.name))
    })?;
    let wu = weight(up, "w")?
        .ok_or_else(|| Error::Internal(format!("gemv_glu_kq: node {}: no up weight", up.name)))?;
    let dim = |v: ValId, what: &str| -> Result<usize> {
        match g.vals[v as usize].ty.dims.last() {
            Some(Dim::C(i)) => Ok(*i as usize),
            _ => Err(Error::Internal(format!(
                "gemv_glu_kq: {} value {v} is not [T, C]",
                what
            ))),
        }
    };
    let xin = *up
        .ins
        .first()
        .ok_or_else(|| Error::Internal(format!("gemv_glu_kq: node {} has no input", up.name)))?;
    let out = *root
        .outs
        .first()
        .ok_or_else(|| Error::Internal(format!("gemv_glu_kq: node {} has no output", root.name)))?;
    let k = dim(xin, "input")?;
    let rows = dim(out, "output")?;
    if rows == 0
        || k == 0
        || dim(
            *gate.outs.first().ok_or_else(|| {
                Error::Internal(format!("gemv_glu_kq: node {} has no output", gate.name))
            })?,
            "gate output",
        )? != rows
    {
        return Err(Error::Internal(format!(
            "gemv_glu_kq: node {}: the glu's weights disagree on the rows",
            root.name
        )));
    }
    let c = ld.x.downcast_mut::<CubeLoader>().ok_or_else(|| {
        Error::Internal("gemv_glu_kq: the load context is not a CubeLoader".into())
    })?;
    let fmt_of = |w: u32| -> Result<(KqFmt, usize)> {
        let bw =
            c.r.weights
                .get(w as usize)
                .ok_or_else(|| Error::Internal(format!("gemv_glu_kq: no weight {w}")))?;
        let ggml = bw
            .ty
            .as_ref()
            .ok_or_else(|| Error::Internal(format!("gemv_glu_kq: weight {w} has no type")))?
            .ggml;
        let fmt_ref = konyok_quant::format_for_ggml(ggml)
            .map_err(|e| Error::Internal(format!("gemv_glu_kq: weight {w}: {e}")))?;
        let fmt = KqFmt::of(fmt_ref).ok_or_else(|| {
            Error::Internal(format!(
                "gemv_glu_kq: weight {w}: no GEMV kernel for {ggml:?}"
            ))
        })?;
        let rb = konyok_quant::row_bytes(fmt_ref, k)?;
        Ok((fmt, rb))
    };
    let (fu, rb0) = fmt_of(wu)?;
    let (fg, rb1) = fmt_of(wg)?;
    let nr = fu.nr().min(fg.nr());
    let nsg = gemv_nsg_for(&[fu, fg]);
    if nr == 0 || nsg == 0 {
        return Err(Error::Internal(format!(
            "gemv_glu_kq: node {}: nr {nr} / nsg {nsg} of the GEMV knobs",
            root.name
        )));
    }
    let args: Vec<u32> = vec![
        fu.id(),
        fg.id(),
        nr as u32,
        nsg as u32,
        k as u32,
        rows as u32,
        rb0 as u32,
        rb1 as u32,
        u32::from(fu.ksplit() && fg.ksplit()),
    ];
    let wu_buf = c.words(wu)?;
    let wg_buf = c.words(wg)?;
    let tuned = {
        let launcher = LaunchRegistry::get(LAUNCH)
            .ok_or_else(|| Error::Internal(format!("gemv_glu_kq: no launcher {LAUNCH}")))?;
        launcher.tune(&args, &mut *c.tuner)?
    };
    let prep = rules::RulePrep {
        bufs: vec![
            ("w.up", wu_buf),
            ("w.gate", wg_buf),
            ("xin", BufId::Val(xin, 0)),
            ("glu", BufId::Val(out, 0)),
        ],
        args: vec![(LAUNCH, args)],
        tuned: vec![(LAUNCH, tuned)],
    };
    Ok(prep.into_prep())
}

fn emit(_k: &K, _m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let r = rules::RulePrep::of(p)?;
    let mut a = r.args_of(LAUNCH).to_vec();
    a.extend_from_slice(r.tuned_of(LAUNCH));
    let bufs = [
        r.buf("w.up")?,
        r.buf("w.gate")?,
        r.buf("xin")?,
        r.buf("glu")?,
    ];
    rules::launch(e, LAUNCH, &a, &bufs, 1 << 3)
}
