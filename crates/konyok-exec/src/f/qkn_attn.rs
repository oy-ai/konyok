// SPDX-License-Identifier: Apache-2.0

//! Task GM4 (H), konyok-m2b §5 (line numbers at `4c1df10`): the q half of gemma4's `attention` (`g4:lib.rs:924`, `930–940`, `950–991`);
//! prepare ← `747`, `753`, `832`, `842–863` (the attention kernel is chosen over every `attend`
//! node of the graph, as `855–863`); on `seams::QknParts` (the k/v fields `None`).
//!
//! Move the cited lines unchanged behind `prepare` and `run`, as the M2a lifts (template T-F).

use crate::eager::cx::{
    bound, cache_slot, float, int, loader, memo_key, node, parts, text, weight,
};
use crate::eager::vals::Dyn;
use crate::f::attn::{attend_cached, attend_params, graph_attention, head_major, window_mask};
use crate::f::prop_rope::Rope;
use crate::f::shared::{flag, prepared, refuse_biases};
use crate::seams::{self, QknParts};
use burn::tensor::Tensor;
use konyok_attn::{AttnParams, MaskSpec};
use konyok_core::{Error, Result};
use konyok_graph::RmsNorm;
use konyok_ir::kernel::{LoadCx, Prep, Ran, RunCx};
use konyok_ir::ty::{Graph, Node, NodeId};
use konyok_ir::{Match, SelectCx};

eager_kernels! {
    F_QKN_ATTN = "f_qkn_attn", seams::P_QKN_ATTN, 12, true, Some("wq");
}

/// Guard: `attend` has `scale` (gemma4's 1.0) and `mask: causal`; an optional `window`. 3v
/// (V14-09 prep): `attend(q, lim)` only with `span: true` (lim = the non-causal image span, as
/// `MaskSpec::until`); the `rope` takes no pos input (gemma4's positions are text positions).
fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let attend_ok = bound(m, "attend")
        .and_then(|id| node(cx.g, id))
        .is_ok_and(|n| {
            let span = flag(&n.attrs, "span");
            n.attrs.get("scale").is_some()
                && text(&n.attrs, "mask").is_ok_and(|s| s == "causal")
                && crate::seams::attend_rest_ok(cx.g, n, span)
        });
    let rope_ok = bound(m, "q_rope")
        .and_then(|id| node(cx.g, id))
        .is_ok_and(|n| n.ins.len() == 1);
    attend_ok && rope_ok
}

/// The bound weight `slot` of node `n` (its index in `Resolved::weights`).
fn wbound(n: &Node, slot: &str) -> Result<u32> {
    weight(n, slot)?.ok_or_else(|| Error::Internal(format!("{}: weight {slot:?} unbound", n.name)))
}

/// The shape and mask of `attend` node `id`: query heads and width from its query, KV heads from
/// the `kv_append` on its state (`seams::kv_inputs`); `scale` and `window` are attrs.
fn attn_of(g: &Graph, id: NodeId) -> Result<(AttnParams, MaskSpec)> {
    let a = node(g, id)?;
    let scale = float(&a.attrs, "scale")? as f32;
    let window = a
        .attrs
        .get("window")
        .map(|_| int(&a.attrs, "window"))
        .transpose()?;
    Ok((
        attend_params("f_qkn_attn", g, id, Some(scale))?,
        window_mask(window.map(|w| w as usize)),
    ))
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let _ = k;
    let (wq_n, wo_n) = (node(g, bound(m, "wq")?)?, node(g, bound(m, "wo")?)?);
    refuse_biases("f_qkn_attn", &[wq_n, wo_n])?;
    let (norm_n, rope_n) = (node(g, bound(m, "q_norm")?)?, node(g, bound(m, "q_rope")?)?);
    let kind = text(&rope_n.attrs, "kind")?;
    if kind != "neox" {
        return Err(Error::Unsupported(format!(
            "f_qkn_attn: rope kind {kind:?}"
        )));
    }
    let (attn, mask) = attn_of(g, bound(m, "attend")?)?;
    let n_rot = int(&rope_n.attrs, "n_rot")? as usize;
    let theta = float(&rope_n.attrs, "theta")? as f32;
    let factors = match weight(rope_n, "freqs").ok().flatten() {
        Some(wi) => Some(loader(ld)?.dense(wi, n_rot / 2)?),
        None => None,
    };
    let kernel = graph_attention(ld, attn_of)?;
    let l = loader(ld)?;
    let wq = l.linear(wbound(wq_n, "w")?)?;
    let wo = l.linear(wbound(wo_n, "w")?)?;
    let q_norm = RmsNorm::new(
        l.norm(wbound(norm_n, "g")?, attn.head_dim)?.tensor,
        float(&norm_n.attrs, "eps")?,
    )?;
    Ok(Prep(Box::new(QknParts {
        attn_norm: None,
        wq: Some(wq),
        wk: None,
        wv: None,
        wo: Some(wo),
        q_norm: Some(q_norm),
        k_norm: None,
        v_norm: None,
        rope: Rope::new(n_rot, theta, factors),
        window: mask.sliding_window,
        attn,
        kernel,
    })))
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let block: &QknParts = prepared(p, "f_qkn_attn")?;
    let missing = || Error::Internal("f_qkn_attn: prep has no q half".into());
    let query = block.wq.as_ref().ok_or_else(missing)?;
    let wo = block.wo.as_ref().ok_or_else(missing)?;
    let query_norm = block.q_norm.as_ref().ok_or_else(missing)?;
    let mut px = parts(cx)?;
    let g = px.g;
    let (wq_n, wo_n) = (node(g, bound(m, "wq")?)?, node(g, bound(m, "wo")?)?);
    let attend_n = node(g, bound(m, "attend")?)?;
    let root = node(g, m.root)?;
    let (nh, width) = (block.attn.n_head, block.attn.head_dim);
    let mask = window_mask(block.window);
    let h = px.input(wq_n, 0)?.a2()?;
    let t = h.dims()[0];
    let span = flag(&attend_n.attrs, "span");
    let lim = match span {
        false => None,
        true => Some(px.input(attend_n, attend_n.ins.len() - 1)?.ids()?.to_vec()),
    };
    if lim.as_ref().is_some_and(|l| l.len() != t) {
        return Err(Error::Format("f_qkn_attn: lim rows differ from q's".into()));
    }
    let ad = px.adapters_for(t).to_vec();
    let q = query
        .forward(h, &ad, px.pass.memo, memo_key(wq_n.ins[0]))?
        .reshape([t, nh, width]);
    let seqs = px.pass.seqs;
    let mut outs = Vec::with_capacity(seqs.len());
    for s in seqs {
        let (rows, pos0) = (s.rows.clone(), s.pos0);
        let n = rows.len();
        let queries = block
            .rope
            .apply(query_norm.forward(head_major(&q, rows, nh, width))?, pos0);
        let layer = px.pass.caches[s.slot].kv(cache_slot(g, attend_n)?)?;
        let mut mask = mask.clone();
        if let Some(l) = &lim {
            mask.until = crate::k::attend::spans(&l[s.rows.clone()], pos0, pos0 + n)?;
        }
        let context = &px.pass.kctx;
        let o = attend_cached(
            block.kernel.0,
            &block.attn,
            &mask,
            queries,
            &*layer,
            pos0,
            context,
        )?;
        outs.push(
            o.reshape([nh, n, width])
                .swap_dims(0, 1)
                .reshape([n, nh * width]),
        );
    }
    let y = wo.forward(
        Tensor::cat(outs, 0),
        &ad,
        px.pass.memo,
        memo_key(wo_n.ins[0]),
    )?;
    px.output(root, 0, Dyn::A2(y))?;
    Ok(Ran::Done)
}
