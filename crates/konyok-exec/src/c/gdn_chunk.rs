// SPDX-License-Identifier: Apache-2.0

//! Task M4-R53 (H, T-R;  §2 T-R, §3.2): Cube rule `c_gdn_chunk`, pattern
//! `cube::rules::P_GDN_DEV` (rank, numerics, back end: the `RULES` row of `gdn_chunk`).
//! Launches: from M4-J0's Vulkan fixtures (L49–L78; konyok-m4 §3.2 R44–R62): the Linux x86_64 + Vulkan (AMD) prefill rows
//! (`fixtures/launch/{bonsai,qwen36}-cpu`, T Many) record `gdn.conv_qkv` (L22) + `gdn.step_tile`
//! (L78) per GDN layer (no `gdn.chunk`: the eager Vulkan path runs the tiled step, `gdn.chunk` is
//! recorded only by the MDF-less Metal GDN-chunk row); each launcher's args are the `//! Args` line of its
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
use crate::cube::rules::P_GDN_DEV;

cube_rule! {
    RULE = "gdn_chunk", P_GDN_DEV, rules::R_PAIR + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

/// L22 `gdn.conv_qkv` (header of `crates/konyok-gdn/src/dev/conv_qkv.rs`): args `[t, channels, taps, nk,
/// nv, d, eps bits]`, bufs `[x, window, weight, q, k, v, new_window]`; slot 0 is `t`.
const CONV: &str = "gdn.conv_qkv";
const CONV_T: usize = 0;

/// L78 `gdn.step_tile` (header of `crates/konyok-gdn/src/dev/step_tile.rs`): args `[b, t, heads_k,
/// heads_v, d_k, raw]`, bufs `[q, k, v, g, beta, dt_bias, a, state, out, state_out]`; slot 1 is `t`.
const STEP: &str = "gdn.step_tile";
const STEP_T: usize = 1;

/// The smallest row count of this rule's class (`TBucket::Many`: a prefill chunk, 9+ rows).
const MANY: usize = 9;

/// The eps of the fused conv's q / k L2 norms (the layer's `eps` attr; the Linux x86_64 + Vulkan (AMD) rows record 1e-6).
fn eps_of(root: &konyok_ir::ty::Node) -> Result<f32> {
    match root.attrs.get("eps") {
        Some(_) => Ok(float(&root.attrs, "eps")? as f32),
        None => Ok(1e-6),
    }
}

/// `(k heads, v heads, d, conv taps, channels)` of a `gdn` match, if its conv output is `[T, ch]`.
fn shape(
    g: &konyok_ir::Graph,
    root: &konyok_ir::ty::Node,
    conv: &konyok_ir::ty::Node,
) -> Option<(usize, usize, usize, usize, usize)> {
    let hk = int(&root.attrs, "k_heads").ok()? as usize;
    let hv = int(&root.attrs, "v_heads").ok()? as usize;
    let d = int(&root.attrs, "d").ok()? as usize;
    let taps = int(&conv.attrs, "taps").ok()? as usize;
    match g.vals[*conv.outs.first()? as usize].ty.dims.as_slice() {
        [Dim::T, Dim::C(c)] => Some((hk, hv, d, taps, *c as usize)),
        _ => None,
    }
}

/// The load-time args of both launchers (without the step's rows `t`).
fn fixed_args(
    hk: usize,
    hv: usize,
    d: usize,
    taps: usize,
    ch: usize,
    eps: f32,
) -> ([u32; 6], [u32; 5]) {
    let conv = [
        ch as u32,
        taps as u32,
        hk as u32,
        hv as u32,
        d as u32,
        eps.to_bits(),
    ];
    let step = [1, hk as u32, hv as u32, d as u32, 1];
    (conv, step)
}

/// `fixed` with the rows `t` spliced in at `at`.
fn with_t(fixed: &[u32], at: usize, t: usize) -> Vec<u32> {
    let mut a = fixed.to_vec();
    a.splice(at..at, [t as u32]);
    a
}

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let Some(caps) = cx.caps else { return false };
    if !matches!(caps.kind, DeviceKind::Vulkan) || !matches!(cx.class.t, TBucket::Many) {
        return false;
    }
    let (Ok(root), Ok(conv)) = (
        node(cx.g, m.root),
        bound(m, "conv").and_then(|id| node(cx.g, id)),
    ) else {
        return false;
    };
    let Some((hk, hv, d, taps, ch)) = shape(cx.g, root, conv) else {
        return false;
    };
    let Ok(eps) = eps_of(root) else { return false };
    if taps < 2 || ch != (2 * hk + hv) * d {
        return false;
    }
    let weights = weight(conv, "k").is_ok_and(|w| w.is_some())
        && weight(root, "dt").is_ok_and(|w| w.is_some())
        && weight(root, "a").is_ok_and(|w| w.is_some());
    let (ca, sa) = fixed_args(hk, hv, d, taps, ch, eps);
    let fits = |l: &str, a: Vec<u32>| {
        LaunchRegistry::get(l).is_some_and(|l| l.describe(&a, caps).is_some())
    };
    weights && fits(CONV, with_t(&ca, CONV_T, MANY)) && fits(STEP, with_t(&sa, STEP_T, MANY))
}

/// The value bound as `b`.
fn val(m: &Match, b: &str) -> Result<ValId> {
    m.vals
        .iter()
        .find(|(n, _)| *n == b)
        .map(|(_, v)| *v)
        .ok_or_else(|| Error::Internal(format!("gdn_chunk: no binding {b}")))
}

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let root = node(g, m.root)?;
    let conv = node(g, bound(m, "conv")?)?;
    let (hk, hv, d, taps, ch) = shape(g, root, conv).ok_or_else(|| {
        Error::Internal(format!(
            "gdn_chunk: node {} is not a [T, ch] conv with its dims",
            root.name
        ))
    })?;
    if taps < 2 || ch != (2 * hk + hv) * d {
        return Err(Error::Internal(format!(
            "gdn_chunk: node {}: shapes nk {hk} nv {hv} d {d} taps {taps} ch {ch}",
            root.name
        )));
    }
    let eps = eps_of(root)?;
    let cc = *conv
        .outs
        .first()
        .ok_or_else(|| Error::Internal(format!("gdn_chunk: node {} has no output", conv.name)))?;
    let o = *root
        .outs
        .first()
        .ok_or_else(|| Error::Internal(format!("gdn_chunk: node {} has no output", root.name)))?;
    let st = root
        .state
        .ok_or_else(|| Error::Internal(format!("gdn_chunk: node {} has no state", root.name)))?;
    let wt = |n: &konyok_ir::ty::Node, s: &str| -> Result<u32> {
        weight(n, s)?
            .ok_or_else(|| Error::Internal(format!("gdn_chunk: node {}: no {s:?}", n.name)))
    };
    let (wk, wdt, wa) = (wt(conv, "k")?, wt(root, "dt")?, wt(root, "a")?);
    let c = ld
        .x
        .downcast_mut::<CubeLoader>()
        .ok_or_else(|| Error::Internal("gdn_chunk: the load context is not a CubeLoader".into()))?;
    let (bk, bdt, ba) = (
        c.dense(wk, DType::F32)?,
        c.dense(wdt, DType::F32)?,
        c.dense(wa, DType::F32)?,
    );
    let (ca, sa) = fixed_args(hk, hv, d, taps, ch, eps);
    let launcher = |id: &str| {
        LaunchRegistry::get(id)
            .ok_or_else(|| Error::Internal(format!("gdn_chunk: no launcher {id}")))
    };
    let conv_tuned = launcher(CONV)?.tune(&with_t(&ca, CONV_T, MANY), &mut *c.tuner)?;
    let step_tuned = launcher(STEP)?.tune(&with_t(&sa, STEP_T, MANY), &mut *c.tuner)?;
    Ok(rules::RulePrep {
        bufs: vec![
            ("c", BufId::Val(val(m, "c")?, 0)),
            ("conv", BufId::Val(cc, 0)),
            ("al", BufId::Val(val(m, "al")?, 0)),
            ("be", BufId::Val(val(m, "be")?, 0)),
            ("gdn", BufId::Val(o, 0)),
            ("w.k", bk),
            ("w.dt", bdt),
            ("w.a", ba),
            ("st.window", BufId::State(st, 0)),
            ("st.cells", BufId::State(st, 1)),
        ],
        args: vec![(CONV, ca.to_vec()), (STEP, sa.to_vec())],
        tuned: vec![(CONV, conv_tuned), (STEP, step_tuned)],
    }
    .into_prep())
}

fn emit(_k: &K, _m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let r = rules::RulePrep::of(p)?;
    let t = e.step().nt;
    if t < MANY {
        return Ok(());
    }
    let mut ca = with_t(r.args_of(CONV), CONV_T, t);
    ca.extend_from_slice(r.tuned_of(CONV));
    let mut sa = with_t(r.args_of(STEP), STEP_T, t);
    sa.extend_from_slice(r.tuned_of(STEP));
    let conv_bufs = [
        r.buf("c")?,
        r.buf("st.window")?,
        r.buf("w.k")?,
        r.buf("conv")?,
        r.buf("conv")?,
        r.buf("conv")?,
        r.buf("st.window")?,
    ];
    rules::launch(e, CONV, &ca, &conv_bufs, 0b111_1000)?;
    let step_bufs = [
        r.buf("conv")?,
        r.buf("conv")?,
        r.buf("conv")?,
        r.buf("al")?,
        r.buf("be")?,
        r.buf("w.dt")?,
        r.buf("w.a")?,
        r.buf("st.cells")?,
        r.buf("gdn")?,
        r.buf("st.cells")?,
    ];
    rules::launch(e, STEP, &sa, &step_bufs, 1 << 8 | 1 << 9)
}
