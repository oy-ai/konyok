// SPDX-License-Identifier: Apache-2.0

//! Task M4-R33 (H, T-R;  §2 T-R, §3.2): Cube rule `c_gdn_conv_scan`, pattern
//! `cube::rules::P_GDN_CONV_SCAN` (rank, numerics, back end: the `RULES` row of `gdn_conv_scan`).
//! Launches: `gdn.conv_qkv` (L22) + `gdn.scan` (L23); each launcher's args are the `//! Args` line of its
//! `crates/konyok-{ops,attn,gdn,quant}/src/dev/<stem>.rs` header.
//! Twin (the eager code whose launches this rule reproduces): F07 `L:836–960`.
//! Recipe: `guard` = T Many; Metal (`konyok_gdn_scan`), and every launcher's `describe(a, caps)` is `Some` for the match's
//! shapes (`cx.caps`; `None` caps: false); `prepare` = weights through `CubeLoader` (`words`,
//! `dense`, `bank`, `signs`, `table`), the load-time args and `Launcher::tune` knobs into a
//! `cube::rules::RulePrep` (roles = the pattern's bind names, `w.<bind>` for weights); `emit` =
//! the launches above in order through `cube::rules::launch`, args = `RulePrep::args_of` + the
//! step's rows / positions (`e.step()`) + `tuned_of`; `accepts` = `[F32]` unless the row says
//! otherwise; `run` = `Ran::Declined` (`cube_rule!`).

use crate::cube::rules::accepts_f32 as accepts;
use crate::cube::rules::prelude::*;
use crate::cube::rules::P_GDN_CONV_SCAN;

cube_rule! {
    RULE = "gdn_conv_scan", P_GDN_CONV_SCAN, rules::R_PAIR, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

/// L22 `gdn.conv_qkv` (header of `crates/konyok-gdn/src/dev/conv_qkv.rs`): args `[t, channels, taps, nk,
/// nv, d, eps bits]`, bufs `[x, window, weight, q, k, v, new_window]`; slot 0 is `t`.
const CONV: &str = "gdn.conv_qkv";
const CONV_T: usize = 0;

/// L23 `gdn.scan` (header of `crates/konyok-gdn/src/dev/scan.rs`): args `[b, t, hk, hv, d, raw, scale
/// bits]` + the `ScanTile` `[vl, sg]` of `Launcher::tune`; bufs in the launcher's order; slot 1 is `t`.
const SCAN: &str = "gdn.scan";
const SCAN_T: usize = 1;

/// The smallest row count of this rule's class (`TBucket::Many`: a prefill chunk, 9+ rows).
const MANY: usize = 9;

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let Some(caps) = cx.caps else { return false };
    if !caps.msl || !matches!(cx.class.t, TBucket::Many) {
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
    let shapes = d > 0 && d <= 256 && d.is_multiple_of(32) && taps >= 2 && ch == (2 * hk + hv) * d;
    let weights = weight(conv, "k").is_ok_and(|w| w.is_some())
        && weight(root, "dt").is_ok_and(|w| w.is_some())
        && weight(root, "a").is_ok_and(|w| w.is_some());
    shapes && weights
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

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let root = node(g, m.root)?;
    let conv = node(g, bound(m, "conv")?)?;
    let (hk, hv, d, taps, ch) = shape(g, root, conv).ok_or_else(|| {
        Error::Internal(format!(
            "gdn_conv_scan: node {} is not a [T, ch] conv with its dims",
            root.name
        ))
    })?;
    if d == 0 || d > 256 || !d.is_multiple_of(32) || taps < 2 || ch != (2 * hk + hv) * d {
        return Err(Error::Internal(format!(
            "gdn_conv_scan: node {}: shapes nk {hk} nv {hv} d {d} taps {taps} ch {ch}",
            root.name
        )));
    }
    let cc = *conv.outs.first().ok_or_else(|| {
        Error::Internal(format!("gdn_conv_scan: node {} has no output", conv.name))
    })?;
    let (al, be) = (val(m, "al")?, val(m, "be")?);
    let o = *root.outs.first().ok_or_else(|| {
        Error::Internal(format!("gdn_conv_scan: node {} has no output", root.name))
    })?;
    let st = root.state.ok_or_else(|| {
        Error::Internal(format!("gdn_conv_scan: node {} has no state", root.name))
    })?;
    let eps = match root.attrs.get("eps") {
        Some(_) => float(&root.attrs, "eps")? as f32,
        None => 1e-6,
    };
    let scale = 1.0f32 / (d as f32).sqrt();
    let wt = |n: &konyok_ir::ty::Node, s: &str| -> Result<u32> {
        weight(n, s)?
            .ok_or_else(|| Error::Internal(format!("gdn_conv_scan: node {}: no {s:?}", n.name)))
    };
    let (wk, wdt, wa) = (wt(conv, "k")?, wt(root, "dt")?, wt(root, "a")?);
    let c = ld.x.downcast_mut::<CubeLoader>().ok_or_else(|| {
        Error::Internal("gdn_conv_scan: the load context is not a CubeLoader".into())
    })?;
    let (bk, bdt, ba) = (
        c.dense(wk, DType::F32)?,
        c.dense(wdt, DType::F32)?,
        c.dense(wa, DType::F32)?,
    );
    let conv_fixed = [
        ch as u32,
        taps as u32,
        hk as u32,
        hv as u32,
        d as u32,
        eps.to_bits(),
    ];
    let conv_full = [
        1,
        ch as u32,
        taps as u32,
        hk as u32,
        hv as u32,
        d as u32,
        eps.to_bits(),
    ];
    let scan_fixed = [1, hk as u32, hv as u32, d as u32, 1, scale.to_bits()];
    let scan_full = [1, 1, hk as u32, hv as u32, d as u32, 1, scale.to_bits()];
    let launcher = |id: &str| {
        LaunchRegistry::get(id)
            .ok_or_else(|| Error::Internal(format!("gdn_conv_scan: no launcher {id}")))
    };
    let conv_tuned = launcher(CONV)?.tune(&conv_full, &mut *c.tuner)?;
    let scan_tuned = launcher(SCAN)?.tune(&scan_full, &mut *c.tuner)?;
    Ok(rules::RulePrep {
        bufs: vec![
            ("c", BufId::Val(val(m, "c")?, 0)),
            ("conv", BufId::Val(cc, 0)),
            ("al", BufId::Val(al, 0)),
            ("be", BufId::Val(be, 0)),
            ("gdn", BufId::Val(o, 0)),
            ("w.k", bk),
            ("w.dt", bdt),
            ("w.a", ba),
            ("st.window", BufId::State(st, 0)),
            ("st.cells", BufId::State(st, 1)),
        ],
        args: vec![(CONV, conv_fixed.to_vec()), (SCAN, scan_fixed.to_vec())],
        tuned: vec![(CONV, conv_tuned), (SCAN, scan_tuned)],
    }
    .into_prep())
}

/// The value bound as `b`.
fn val(m: &Match, b: &str) -> Result<ValId> {
    m.vals
        .iter()
        .find(|(n, _)| *n == b)
        .map(|(_, v)| *v)
        .ok_or_else(|| Error::Internal(format!("gdn_conv_scan: no binding {b}")))
}

fn emit(_k: &K, _m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let r = rules::RulePrep::of(p)?;
    let t = e.step().nt;
    if t < MANY {
        return Ok(());
    }
    let mut ca = r.args_of(CONV).to_vec();
    ca.splice(CONV_T..CONV_T, [t as u32]);
    ca.extend_from_slice(r.tuned_of(CONV));
    let mut sa = r.args_of(SCAN).to_vec();
    sa.splice(SCAN_T..SCAN_T, [t as u32]);
    sa.extend_from_slice(r.tuned_of(SCAN));
    let conv_bufs = [
        r.buf("c")?,
        r.buf("st.window")?,
        r.buf("w.k")?,
        r.buf("conv")?,
        r.buf("conv")?,
        r.buf("conv")?,
        r.buf("st.window")?,
    ];
    rules::launch(e, CONV, &ca, &conv_bufs, 1 << 3)?;
    let scan_bufs = [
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
    rules::launch(e, SCAN, &sa, &scan_bufs, 1 << 8 | 1 << 9)
}
