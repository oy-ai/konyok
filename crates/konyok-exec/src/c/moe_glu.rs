// SPDX-License-Identifier: Apache-2.0

//! Task M4-R35 (H, T-R;  §2 T-R, §3.2): Cube rule `c_moe_glu`, pattern
//! `cube::rules::P_MOE_GLU` (rank, numerics, back end: the `RULES` row of `moe_glu`).
//! Launches: `q.moe_gemv` (L40); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): F10–F12 `M:179–372`.
//! Recipe: `guard` = T ≤ 8; Metal, and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`). Every stub of this task is replaced below.

use crate::cube::rules::accepts_f32 as accepts;
use crate::cube::rules::prelude::*;
use crate::cube::rules::P_MOE_GLU;
use konyok_quant::knobs;

cube_rule! {
    RULE = "moe_glu", P_MOE_GLU, rules::R_CHAIN + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

/// The launcher of the row (L40): bufs `[w, (gate), x, ids, out]`, args the scope line of
/// `gemv_into` (`konyok-quant/src/cube/moe.rs`): `[w.fmt.id(), has_gate, gate fmt id (0 without), nr,
/// nsg, z, cols, rows, rb, stride, xdiv, gate rb (0), gate stride (0)]`. `RulePrep::args` keeps
/// the load-time args in that order without `z` — the one step-dependent arg (token slots = this
/// step's rows × routing `k` = `xdiv`); `emit` splices it back into its slot [`Z`].
const LAUNCH: &str = "q.moe_gemv";
/// The slot of `z` in the launcher's args (after `nsg`, before `cols`).
const Z: usize = 5;
/// The slot of `xdiv` in the load-time args (after `stride`, before `gate rb`).
const XDIV: usize = 9;

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let Some(caps) = cx.caps else { return false };
    if !caps.msl || !matches!(cx.class.t, TBucket::One | TBucket::Few) {
        return false;
    }
    let g = cx.g;
    let Ok(root) = node(g, m.root) else {
        return false;
    };
    let Ok(gl) = bound(m, "gate").and_then(|id| node(g, id)) else {
        return false;
    };
    let Ok(up) = bound(m, "up").and_then(|id| node(g, id)) else {
        return false;
    };
    root.op == "glu"
        && text(&root.attrs, "fn").is_ok_and(|f| f == "swiglu")
        && gl.op == "linear_id"
        && up.op == "linear_id"
        && weight(gl, "bank").is_ok_and(|w| w.is_some())
        && weight(up, "bank").is_ok_and(|w| w.is_some())
}

/// The format of the bank weight `w` (the file's ggml type), its GEMV rows per simdgroup and the
/// row bytes over `cols`, as `gemv_id` / `gemv_into` read them (`konyok-quant/src/cube/moe.rs`).
fn fmt_of(ld: &mut CubeLoader, w: u32, cols: usize) -> Result<(u32, usize, usize)> {
    let bw =
        ld.r.weights
            .get(w as usize)
            .ok_or_else(|| Error::Internal(format!("moe_glu: no weight {w}")))?;
    let ggml = bw
        .ty
        .as_ref()
        .ok_or_else(|| Error::Internal(format!("moe_glu: weight {w} has no type")))?
        .ggml;
    let fmt_ref = konyok_quant::format_for_ggml(ggml)
        .map_err(|e| Error::Internal(format!("moe_glu: weight {w}: {e}")))?;
    let fmt = KqFmt::of(fmt_ref).ok_or_else(|| {
        Error::Internal(format!("moe_glu: weight {w}: no MoE kernel for {ggml:?}"))
    })?;
    Ok((fmt.id(), fmt.nr(), konyok_quant::row_bytes(fmt_ref, cols)?))
}

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let root = node(g, m.root)?;
    let gl_node = node(g, bound(m, "gate")?)?;
    let up_node = node(g, bound(m, "up")?)?;
    let w_gate = weight(gl_node, "bank")?.ok_or_else(|| {
        Error::Internal(format!("moe_glu: node {}: no bank weight", gl_node.name))
    })?;
    let w_up = weight(up_node, "bank")?.ok_or_else(|| {
        Error::Internal(format!("moe_glu: node {}: no bank weight", up_node.name))
    })?;
    let rows = up_node
        .sig
        .weights
        .first()
        .and_then(|s| s.shape.get(1))
        .map(|r| *r as usize)
        .ok_or_else(|| Error::Internal(format!("moe_glu: node {}: no bank slot", up_node.name)))?;
    if rows == 0 {
        return Err(Error::Internal(format!(
            "moe_glu: node {}: bank rows {rows} are not positive",
            up_node.name
        )));
    }
    let val = |b: &str| {
        m.vals
            .iter()
            .find(|(n, _)| *n == b)
            .map(|(_, v)| *v)
            .ok_or_else(|| Error::Internal(format!("moe_glu: no binding {b}")))
    };
    let (p, s) = (val("p")?, val("s")?);
    let cols = match g.vals[p as usize].ty.dims.last() {
        Some(Dim::C(i)) => *i as usize,
        _ => return Err(Error::Internal(format!("moe_glu: value {p} is not [T, I]"))),
    };
    let xdiv = match g.vals[s as usize].ty.dims.as_slice() {
        [Dim::T, Dim::C(k)] => *k as usize,
        _ => return Err(Error::Internal(format!("moe_glu: value {s} is not [T, K]"))),
    };
    let out = *root
        .outs
        .first()
        .ok_or_else(|| Error::Internal(format!("moe_glu: node {} has no output", root.name)))?;
    let c = ld
        .x
        .downcast_mut::<CubeLoader>()
        .ok_or_else(|| Error::Internal("moe_glu: the load context is not a CubeLoader".into()))?;
    let (fmt_up, nr_up, rb_up) = fmt_of(c, w_up, cols)?;
    let (fmt_gate, nr_gate, rb_gate) = fmt_of(c, w_gate, cols)?;
    let args: Vec<u32> = vec![
        fmt_up,
        1,
        fmt_gate,
        nr_up.min(nr_gate) as u32,
        knobs::kq::get().nsg,
        cols as u32,
        rows as u32,
        rb_up as u32,
        (rows * rb_up) as u32,
        xdiv as u32,
        rb_gate as u32,
        (rows * rb_gate) as u32,
    ];
    let tuned = {
        let launcher = LaunchRegistry::get(LAUNCH)
            .ok_or_else(|| Error::Internal(format!("moe_glu: no launcher {LAUNCH}")))?;
        launcher.tune(&args, &mut *c.tuner)?
    };
    let prep = rules::RulePrep {
        bufs: vec![
            ("w.up", c.bank(w_up)?),
            ("w.gate", c.bank(w_gate)?),
            ("p", BufId::Val(p, 0)),
            ("s", BufId::Val(s, 0)),
            ("glu", BufId::Val(out, 0)),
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
        .get(XDIV)
        .ok_or_else(|| Error::Internal("moe_glu: no load-time args".into()))?;
    let mut a = fixed.to_vec();
    a.splice(Z..Z, [(e.step().nt as u32) * xdiv]);
    a.extend_from_slice(r.tuned_of(LAUNCH));
    let bufs = [
        r.buf("w.up")?,
        r.buf("w.gate")?,
        r.buf("p")?,
        r.buf("s")?,
        r.buf("glu")?,
    ];
    rules::launch(e, LAUNCH, &a, &bufs, 1 << 4)
}
