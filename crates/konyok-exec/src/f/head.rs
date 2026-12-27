// SPDX-License-Identifier: Apache-2.0

//! Task F14 (H), template T-F (line numbers at `4c1df10`): `model.rs:709–746` (select rows of `x (+
//! residual)`, output norm through `norm_in`, `hidden_only` taps, output linear).
//!
//! Moved lines: `run` takes `a (+ b)` — the match binds `add` when the head reads a layer's last
//! add, the plugin's deferred one, and its sum is exported, so the step writes it — keeps
//! `Eager::out_rows` of it (the `select` of E04/K15), norms the rows through `Pass::ops`
//! (`norm_in`'s tensor path; the lead linear's Hadamard stays inside `Linear::forward`, keyed by
//! the normed value as `k_linear` does) and runs the output linear over the adapters of the output
//! rows (`Parts::adapters_for`, the plugin's `out_adapters`). `seams` holds no head parts, so the
//! seam struct is local. The moved `tap(..)` calls are not needed: the step writes the normed rows
//! and the logits, and `eager::run` taps them in node order — `l_out` (the exported sum),
//! `result_norm`, `result_output` — today's order; `GraphModel::run` reads the same normed value
//! for a `hidden_only` tap (E06), which is why the lift writes it even though the graph says it is
//! dead. `guard`: the norm has a weight `g` over the whole row (a weightless or `over`-grouped
//! norm stays with `k_rms_norm`, `guards_b`). Accept: `cargo test -p konyok-exec --test tiny_diff`.
//!
//! GW-mdf-lift (konyok-mdf-gap.md, the qwen3 / qwen35moe bits): without a tap and when only
//! `select_rows` reads the sum, `run` is the plugin's order exactly: select the rows of `a` and
//! `b`, then `norm_lead::norm_in` (one `fused_add_rms_norm`, or `norm_hadamard` with the output's
//! Hadamard) — the composed `add` + `RmsNorm` rounded the output norm differently.

use crate::eager::cx::{bound, int, loader, memo_key, node, parts, weight};
use crate::eager::lightops::NormWeight;
use crate::eager::vals::Dyn;
use crate::f::shared::{constant_width, float_or, prepared};
use crate::seams;
use burn::tensor::{Int, Tensor, TensorData};
use konyok_core::{Error, Result};
use konyok_graph::Linear;
use konyok_ir::kernel::{LoadCx, Prep, Ran, RunCx};
use konyok_ir::ty::{Graph, Node};
use konyok_ir::{Match, SelectCx};
use std::sync::Arc;

eager_kernels! {
    F_HEAD = "f_head", seams::P_HEAD, 20, true, Some("output");
}

/// `model.rs::{output_norm, hp.rms_eps, output}` of the plugin; the rows and their adapters come
/// from the [`crate::Eager`] at run time.
struct Head {
    norm: NormWeight,
    eps: f32,
    output: Arc<Linear>,
}

/// Guard: `norm` has a weight `g` and no grouping (`over` absent or the full width): the moved
/// `norm_in` loads one `g` over the whole row; a weightless or grouped norm stays with
/// `k_rms_norm` (`guards_b`).
fn guard(k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let _ = k;
    bound(m, "norm")
        .and_then(|id| node(cx.g, id))
        .is_ok_and(|n| {
            weight(n, "g").is_ok_and(|w| w.is_some())
                && (n.attrs.get("over").is_none()
                    || int(&n.attrs, "over")
                        .is_ok_and(|o| width(cx.g, n).is_ok_and(|w| o as usize == w)))
        })
}

/// The width of the norm's input.
fn width(graph: &Graph, norm: &Node) -> Result<usize> {
    constant_width(graph, norm.ins.first())
        .ok_or_else(|| Error::Internal("f_head: no constant width".into()))
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let g = ld.g;
    let nn = node(g, bound(m, "norm")?)?;
    let w = width(g, nn)?;
    let eps = float_or(&nn.attrs, "eps", 1e-6)? as f32;
    let gi = weight(nn, "g")?.ok_or_else(|| Error::Internal("f_head: `norm` unbound".into()))?;
    let ln = node(g, bound(m, "output")?)?;
    if weight(ln, "b")?.is_some() {
        return Err(Error::Unsupported("f_head: a bound bias `b`".into()));
    }
    let wi = weight(ln, "w")?.ok_or_else(|| Error::Internal("f_head: `output` unbound".into()))?;
    let l = loader(ld)?;
    Ok(Prep(Box::new(Head {
        norm: l.norm(gi, w)?,
        eps,
        output: l.linear(wi)?,
    })))
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let state: &Head = prepared(p, "f_head")?;
    let g = cx.g;
    let root = node(g, m.root)?;
    let sel = node(g, bound(m, "select")?)?;
    let norm = node(g, bound(m, "norm")?)?;
    let add = bound(m, "add").ok().map(|id| node(g, id)).transpose()?;
    let xn_v = *root
        .ins
        .first()
        .ok_or_else(|| Error::Internal("f_head: `output` has no input".into()))?;
    let tapped = cx.tap.is_some();
    let sum_read = match add {
        Some(an) => {
            let v = *an
                .outs
                .first()
                .ok_or_else(|| Error::Internal("f_head: `add` has no output".into()))?;
            let sel_id = bound(m, "select")? as usize;
            g.nodes
                .iter()
                .enumerate()
                .any(|(i, n)| i != sel_id && n.ins.contains(&v))
        }
        None => false,
    };
    let mut pa = parts(cx)?;
    if !tapped && !sum_read {
        let (a, b) = match add {
            Some(an) => (pa.input(an, 0)?.a2()?, Some(pa.input(an, 1)?.a2()?)),
            None => (pa.input(sel, 0)?.a2()?, None),
        };
        let (a, b) = match out_idx(pa.out_rows, a.dims()[0])? {
            None => (a, b),
            Some(idx) => {
                let n = idx.len();
                let it = Tensor::<1, Int>::from_data(TensorData::new(idx, [n]), &a.device());
                (a.select(0, it.clone()), b.map(|b| b.select(0, it)))
            }
        };
        let key = memo_key(xn_v);
        let (_, normed) = crate::f::norm_lead::norm_in(
            &mut pa.pass,
            a,
            b,
            &state.norm,
            state.eps,
            Some(&state.output),
            key,
            true,
        )?;
        pa.output(norm, 0, Dyn::A2(normed.clone()))?;
        let ad = pa.adapters_for(normed.dims()[0]).to_vec();
        let logits = state.output.forward(normed, &ad, pa.pass.memo, key)?;
        pa.output(root, 0, Dyn::A2(logits))?;
        return Ok(Ran::Done);
    }

    let (a, b) = match add {
        Some(an) => (pa.input(an, 0)?.a2()?, Some(pa.input(an, 1)?.a2()?)),
        None => (pa.input(sel, 0)?.a2()?, None),
    };
    let sum = match b {
        Some(b) => a.add(b),
        None => a,
    };
    if let Some(an) = add {
        pa.output(an, 0, Dyn::A2(sum.clone()))?;
    }
    let xs = match out_idx(pa.out_rows, sum.dims()[0])? {
        None => sum,
        Some(idx) => {
            let n = idx.len();
            let it = Tensor::<1, Int>::from_data(TensorData::new(idx, [n]), &sum.device());
            sum.select(0, it)
        }
    };

    let normed = pa.pass.ops.rms_norm(xs, &state.norm, state.eps)?;
    pa.output(norm, 0, Dyn::A2(normed.clone()))?;
    let ad = pa.adapters_for(normed.dims()[0]).to_vec();
    let logits = state
        .output
        .forward(normed, &ad, pa.pass.memo, memo_key(xn_v))?;
    pa.output(root, 0, Dyn::A2(logits))?;
    Ok(Ran::Done)
}

/// The rows `select_rows` keeps of a `t`-row activation (`OutRows::idx`); `None` = all of them.
fn out_idx(rows: &[usize], t: usize) -> Result<Option<Vec<i32>>> {
    if rows.len() == t {
        return Ok(None);
    }
    if let Some(&r) = rows.iter().find(|&&r| r >= t) {
        return Err(Error::Internal(format!("f_head: row {r} of {t}")));
    }
    let idx = rows
        .iter()
        .map(|&r| i32::try_from(r))
        .collect::<std::result::Result<_, _>>()
        .map_err(|_| Error::InvalidInput("f_head: too many rows".into()))?;
    Ok(Some(idx))
}
