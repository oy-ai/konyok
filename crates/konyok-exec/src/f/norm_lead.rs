// SPDX-License-Identifier: Apache-2.0

//! Task F01 (H), template T-F (line numbers at `4c1df10`): `layers.rs:1163–1211` (`norm_in`): `a (+
//! b)` → RMSNorm, the sum exported; with the lead linear's device Hadamard (`seams::lead_of(g, norm
//! output)`, its input memoised under `cx::memo_key(norm output)`) one kernel. `normed_read` = the
//! output has a `linear` reader that reads the plain rows besides the lead (GDN's alpha / beta).
//!
//! Move the cited lines unchanged behind `prepare` (build the seam struct of `crate::seams` from
//! the match: `cx::bound(m, "<bind>")`, `cx::weight`, `Loader`) and `run` (`cx::parts`; the moved
//! code takes `&mut parts.pass`; its `tap(..)` calls go to `Parts::tap` with the root's layer).
//! `guard` as its doc says; the declarations stay. Accept: `cargo test -p konyok-exec --test tiny_diff
//! -- qwen3`.

use crate::eager::cx::{Loader, Pass, bound, int, loader, memo_key, node, parts, weight};
use crate::eager::lightops::NormWeight;
use crate::eager::vals::Dyn;
use crate::f::shared::{float_or, input_width, prepared, prologue};
use crate::seams;
use burn::tensor::Tensor;
use konyok_core::{Error, Result};
use konyok_graph::{Linear, MemoKey};
use konyok_ir::ty::{Graph, Node, NodeId, ValId};
use konyok_ir::{
    Match, SelectCx,
    kernel::{LoadCx, Prep, Ran, RunCx},
};
use konyok_loader::transform::InputTransform;
use konyok_ops::profile::Op;
use std::sync::Arc;

eager_kernels! {
    F_NORM_LEAD = "f_norm_lead", seams::P_NORM_LEAD, 5, true, None;
}

/// Guard: off when tapped (`cx.class.tapped`: the plain path) and for a weightless `rms_norm`.
fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    !cx.class.tapped
        && node(cx.g, m.root)
            .and_then(|n| weight(n, "g"))
            .is_ok_and(|g| g.is_some())
}

/// `norm_in`'s arguments the graph gives: the norm weight and `eps`, the memo key of its output,
/// the lead linear of that output ([`seams::lead_of`]) and whether plain rows are read besides it.
struct NormLead {
    w: NormWeight,
    eps: f32,
    key: MemoKey,
    lead: Option<Arc<Linear>>,
    normed_read: bool,
}

/// The group width: the attr `over`, else the input's last dim (as `k_rms_norm`).
fn over(g: &Graph, n: &Node) -> Result<usize> {
    if n.attrs.get("over").is_some() {
        return Ok(int(&n.attrs, "over")? as usize);
    }
    input_width(g, n)
}

/// The input transform `n`'s weight `w` carries in the loader's plan: what its `Linear` gets.
fn transform<'a>(ld: &'a Loader, n: &Node) -> Result<Option<&'a InputTransform>> {
    let wi = match weight(n, "w")? {
        Some(wi) => wi,
        None => return Ok(None),
    };
    Ok(ld
        .bound(wi)?
        .file
        .as_deref()
        .and_then(|f| ld.transforms.get(f)))
}

/// `normed_read`: a reader of `v` besides the lead reads the plain rows — a `linear` with another
/// (or no) input transform, a GDN block's plain alpha / beta, or a non-linear reader.
fn normed_read(g: &Graph, ld: &Loader, v: ValId, lead: Option<NodeId>) -> Result<bool> {
    let lt = match lead {
        Some(id) => transform(ld, node(g, id)?)?,
        None => None,
    };
    for (i, n) in g.nodes.iter().enumerate() {
        let other = Some(i as NodeId) != lead && n.ins.contains(&v);
        if other && (n.op != "linear" || transform(ld, n)? != lt) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// `layers.rs:1163–1211` (`norm_in`), the cited lines unchanged but for the lead being `Option`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn norm_in(
    pass: &mut Pass<'_, '_>,
    a: Tensor<2>,
    b: Option<Tensor<2>>,
    w: &NormWeight,
    eps: f32,
    lead: Option<&Linear>,
    key: MemoKey,
    normed_read: bool,
) -> Result<(Option<Tensor<2>>, Tensor<2>)> {
    let dev = a.device();
    if let Some(lead) = lead
        && let Some(h) = lead
            .device_hadamard_for(a.dims()[0], pass.adapters)
            .filter(|_| prologue(pass))
            .map(|mut h| {
                let keep = !konyok_ops::knobs::run::get().skip_normed;
                h.skip_normed = !normed_read && !keep;
                h
            })
        && let Some((sum, normed, xt)) = konyok_ops::profile::time(Op::Norm, &dev, || {
            konyok_ops::tensor::norm_hadamard(&a, b.as_ref(), &w.tensor, f64::from(eps), &h)
        })?
    {
        lead.memoize_input(pass.memo, key, xt)?;
        return Ok((sum, normed));
    }
    if prologue(pass)
        && let Some((sum, normed)) = konyok_ops::profile::time(Op::Norm, &dev, || {
            konyok_quant::fused_add_rms_norm(&a, b.as_ref(), &w.tensor, eps)
        })?
    {
        return Ok((sum, normed));
    }
    let (sum, x) = match b {
        Some(b) => {
            let s = a + b;
            (Some(s.clone()), s)
        }
        None => (None, a),
    };
    let normed = konyok_ops::profile::time(Op::Norm, &dev, || pass.ops.rms_norm(x, w, eps))?;
    Ok((sum, normed))
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let g = ld.g;
    let norm_n = node(g, m.root)?;
    let a = &norm_n.attrs;
    let eps = float_or(a, "eps", 1e-6)? as f32;
    let w = over(g, norm_n)?;
    let wi = weight(norm_n, "g")?
        .ok_or_else(|| Error::Internal(format!("{}: `g` unbound", norm_n.name)))?;
    let out = *norm_n
        .outs
        .first()
        .ok_or(Error::Internal("f_norm_lead: no output".into()))?;
    let lead_id = seams::lead_of(g, out);
    let l = loader(ld)?;
    let lead = match lead_id.map(|id| node(g, id)).transpose()? {
        Some(ln) => weight(ln, "w")?.map(|li| l.linear(li)).transpose()?,
        None => None,
    };
    Ok(Prep(Box::new(NormLead {
        w: l.norm(wi, w)?,
        eps,
        key: memo_key(out),
        lead,
        normed_read: normed_read(g, l, out, lead_id)?,
    })))
}

/// The step: `a (+ b)` → norm (`norm_in`), both outputs as `k_add` and `k_rms_norm` write them.
fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let sp: &NormLead = prepared(p, "f_norm_lead")?;
    let mut px = parts(cx)?;
    let norm_n = node(px.g, m.root)?;
    let add_n = bound(m, "add").ok().map(|id| node(px.g, id)).transpose()?;
    let x = px.input(add_n.unwrap_or(norm_n), 0)?;
    let d3 = if let Dyn::A3(t) = x {
        Some(t.dims())
    } else {
        None
    };
    let a = x.a2()?;
    let b = add_n.map(|n| px.input(n, 1)?.a2()).transpose()?;
    let [t0, wd] = a.dims();
    let w = sp.w.width();
    let rows = t0 * wd / w;
    let (sum, normed) = norm_in(
        &mut px.pass,
        a.reshape([rows, w]),
        b.map(|b| b.reshape([rows, w])),
        &sp.w,
        sp.eps,
        sp.lead.as_deref(),
        sp.key,
        sp.normed_read,
    )?;
    if let Some(n) = add_n {
        let s = sum.ok_or_else(|| Error::Internal("f_norm_lead: the sum is missing".into()))?;
        px.output(n, 0, Dyn::A2(s.reshape([t0, wd])))?;
    }
    let y = match d3 {
        Some(d) => Dyn::A3(normed.reshape(d)),
        None => Dyn::A2(normed.reshape([t0, wd])),
    };
    px.output(norm_n, 0, y)?;
    Ok(Ran::Done)
}
