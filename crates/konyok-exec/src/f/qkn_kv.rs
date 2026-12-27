// SPDX-License-Identifier: Apache-2.0

//! Task GM3 (H), konyok-m2b §5 (line numbers at `4c1df10`): the k/v half of gemma4's `attention` (`g4:lib.rs:902–992` split as F03/F04: `916–929`,
//! `941–949`), `head_major` `661–668`, with `attn_norm` (`stack` `1147`); prepare ← `745–752`,
//! `818–834`; on `seams::QknParts` (`wq`, `wo`, `q_norm` = `None`).
//!
//! Move the cited lines unchanged behind `prepare` and `run`, as the M2a lifts (template T-F).

use crate::eager::cx::{
    Loader, bound, cache_slot, float, int, loader, memo_key, node, parts, text, weight,
};
use crate::eager::vals::Dyn;
use crate::f::attn::head_major;
use crate::f::prop_rope::Rope;
use crate::f::shared::{float_or, node_weight, output_width, prepared, put_kv_version};
use crate::seams;
use burn::tensor::Tensor;
use konyok_core::{Error, Result};
use konyok_graph::{Linear, RmsNorm};
use konyok_ir::kernel::{LoadCx, Prep, Ran, RunCx};
use konyok_ir::ty::Node;
use konyok_ir::{Match, SelectCx};
use std::sync::Arc;

eager_kernels! {
    F_QKN_KV = "f_qkn_kv", seams::P_QKN_KV, 12, true, Some("wk");
    F_QKN_KV_TIED = "f_qkn_kv_tied", seams::P_QKN_KV_TIED, 12, true, Some("wk");
}

/// The k/v half's load-time state: `attn_norm` (the input of the linears), `wk`, `wv` (absent when
/// tied), the head norms and gemma4's RoPE.
struct KvParts {
    attn_norm: RmsNorm,
    wk: Arc<Linear>,
    wv: Option<Arc<Linear>>,
    k_norm: RmsNorm,
    v_norm: RmsNorm,
    rope: Rope,
    heads: usize,
    hd: usize,
}

/// Guard: `wv` (`f_qkn_kv`) reads `attn_norm`'s output, `v_norm` (`f_qkn_kv_tied`) reads `k_view`'s
/// output; the rope is `neox`.
fn guard(k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let at = |b: &str| bound(m, b).and_then(|id| node(cx.g, id));
    let val = |b: &str| m.vals.iter().find(|(n, _)| *n == b).map(|(_, v)| *v);
    match (at("attn_norm"), at("k_view"), at("k_rope")) {
        (Ok(an), Ok(kv), Ok(rope)) => {
            let src = if k.id == "f_qkn_kv_tied" {
                val("k3") == kv.outs.first().copied()
            } else {
                val("h") == an.outs.first().copied()
            };
            matches!(text(&rope.attrs, "kind"), Ok("neox")) && src
        }
        _ => false,
    }
}

/// A `rms_norm` node over `w` columns: weight `g` (unit when absent), `eps` from its attrs.
fn norm(l: &mut Loader, n: &Node, w: usize) -> Result<RmsNorm> {
    let eps = float_or(&n.attrs, "eps", 1e-6)?;
    let g = match weight(n, "g")? {
        Some(wi) => l.vec1(wi, w)?,
        None => Tensor::ones([w], &l.device),
    };
    RmsNorm::new(g, eps)
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let g = ld.g;
    let an_n = node(g, bound(m, "attn_norm")?)?;
    let (wk_n, view_n) = (node(g, bound(m, "wk")?)?, node(g, bound(m, "k_view")?)?);
    let (kn_n, rope_n, vn_n) = (
        node(g, bound(m, "k_norm")?)?,
        node(g, bound(m, "k_rope")?)?,
        node(g, bound(m, "v_norm")?)?,
    );
    let wv_n = m
        .nodes
        .iter()
        .find(|x| x.bind == "wv")
        .map(|x| node(g, x.id))
        .transpose()?;
    let (heads, hd) = (
        int(&view_n.attrs, "heads")? as usize,
        int(&view_n.attrs, "width")? as usize,
    );
    let columns = output_width(g, an_n)?;
    let rotary = int(&rope_n.attrs, "n_rot")? as usize;
    let theta = float(&rope_n.attrs, "theta")? as f32;
    let l = loader(ld)?;
    let factors = match weight(rope_n, "freqs") {
        Ok(Some(wi)) => Some(l.dense(wi, rotary / 2)?),
        _ => None,
    };
    Ok(Prep(Box::new(KvParts {
        attn_norm: norm(l, an_n, columns)?,
        wk: l.linear(node_weight(wk_n, "w")?)?,
        wv: wv_n.map(|n| l.linear(node_weight(n, "w")?)).transpose()?,
        k_norm: norm(l, kn_n, hd)?,
        v_norm: norm(l, vn_n, hd)?,
        rope: Rope::new(rotary, theta, factors),
        heads,
        hd,
    })))
}

fn run(_: &K, found: &Match, prep: &Prep, context: &mut RunCx<'_, '_>) -> Result<Ran> {
    let kv: &KvParts = prepared(prep, "f_qkn_kv")?;
    let (nkv, hd) = (kv.heads, kv.hd);
    let mut px = parts(context)?;
    let g = px.g;
    let norm_node = node(g, bound(found, "attn_norm")?)?;
    let append = node(g, found.root)?;
    let h = kv.attn_norm.forward(px.input(norm_node, 0)?.a2()?)?;
    px.output(norm_node, 0, Dyn::A2(h.clone()))?;
    let t = h.dims()[0];
    let ad = px.adapters_for(t).to_vec();
    let linears: Vec<&Linear> = std::iter::once(&*kv.wk).chain(kv.wv.as_deref()).collect();
    let mut outs =
        Linear::forward_many(&linears, h, &ad, px.pass.memo, memo_key(norm_node.outs[0]))?
            .into_iter();
    let k_raw = outs
        .next()
        .ok_or_else(|| Error::Internal("f_qkn_kv: no k".into()))?
        .reshape([t, nkv, hd]);
    let v_raw = match outs.next() {
        Some(v) => v.reshape([t, nkv, hd]),
        None => k_raw.clone(),
    };
    let slot = cache_slot(g, append)?;
    for s in px.pass.seqs {
        let (rows, n) = (s.rows.clone(), s.rows.len());
        let ks = kv.rope.apply(
            kv.k_norm
                .forward(head_major(&k_raw, rows.clone(), nkv, hd))?,
            s.pos0,
        );
        let vs = kv.v_norm.forward(head_major(&v_raw, rows, nkv, hd))?;
        let cache = px
            .pass
            .caches
            .get_mut(s.slot)
            .ok_or_else(|| Error::Internal(format!("f_qkn_kv: no cache {}", s.slot)))?;
        cache
            .kv(slot)?
            .append(ks.reshape([nkv, n, hd]), vs.reshape([nkv, n, hd]))?;
    }
    put_kv_version(&mut px, append)?;
    Ok(Ran::Done)
}
