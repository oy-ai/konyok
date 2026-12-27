// SPDX-License-Identifier: Apache-2.0

//! Task F03 (H), template T-F (line numbers at `4c1df10`): the k/v half of `AttnBlock::forward`
//! (`layers.rs:335–516`: `wk`, `wv`, k norm and rope, per sequence; then `517–532`: `KvQ8` rounding
//! and append), on `seams::AttnParts` with `wq`, `wo`, `q_norm` = `None`.
//!
//! Move the cited lines unchanged behind `prepare` (build the seam struct of `crate::seams` from
//! the match: `cx::bound(m, "<bind>")`, `cx::weight`, `Loader`) and `run` (`cx::parts`; the moved
//! code takes `&mut parts.pass`; its `tap(..)` calls go to `Parts::tap` with the root's layer).
//! `guard` as its doc says; the declarations stay. Accept: `cargo test -p konyok-exec --test tiny_diff
//! -- qwen3`.
//!
//! V12-18 (3v, konyok-m3v.md §5.1, decision 5): a `k_rope` with a second input (`rope(k, pos)`)
//! rotates at the rows of that input, 4 per row, else at `pos0..` (`layers.rs:509–513`), through
//! `f_attn`'s `rope_rows` / `seq_positions` (V12-17). The fused norm + rope + append launches
//! (`layers.rs:411–486`, text positions from `p0`) do not run in this lift, so both take the
//! composed path (`:496–515`); the cache row stays `pos0` (decision 3).

use crate::eager::cx::{
    Parts, bound, cache_slot, float, int, loader, memo_key, node, parts, text, weight,
};
use crate::eager::lightops::NormWeight;
use crate::f::attn::{head_major, rope_attrs_ok, rope_rows, seq_positions};
use crate::f::shared::{
    bound_node, float_or, input_width, prepared, put_kv_version, refuse_biases, rope_sections,
    seq_cache,
};
use crate::seams::{self, KvQ8};
use burn::tensor::Tensor;
use konyok_attn::rope::{FreqConvention, RopeKind, RopeParams};
use konyok_core::{Error, Result};
use konyok_graph::Linear;
use konyok_ir::kernel::{LoadCx, Prep, Ran, RunCx};
use konyok_ir::ty::{Attrs, Graph, Node};
use konyok_ir::{Match, SelectCx};
use konyok_ops::profile::{Op, time};
use std::sync::Arc;

eager_kernels! {
    F_ATTN_KV = "f_attn_kv", seams::P_ATTN_KV, 10, true, Some("wk");
}

/// The k/v half's load-time state: the two projections, the k norm and RoPE, the two `view` shapes
/// `(heads, stride, off, width)` and the state's `round: q8_0` store.
struct KvParts {
    wk: Arc<Linear>,
    wv: Arc<Linear>,
    k_norm: NormWeight,
    eps: f32,
    rope: RopeParams,
    k_view: (usize, usize, usize, usize),
    v_view: (usize, usize, usize, usize),
    kv_q8: Option<KvQ8>,
}

/// Guard: the k rope, with or without a pos input (3v `Pat::Rest` on `k_rope`, V12-18), only with
/// the attrs the lift implements (`f_attn::rope_attrs_ok`: no `freqs`, `off`, `inverse`, `yarn`,
/// which the moved code would silently drop) and a kind [`rope_params`] maps; else the
/// single-brick `rope` kernels take it.
fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    bound(m, "k_rope")
        .and_then(|id| node(cx.g, id))
        .is_ok_and(|n| {
            matches!(n.ins.len(), 1 | 2) && rope_attrs_ok(n) && rope_params(&n.attrs).is_ok()
        })
}

/// The bound weight `w` of a node (its index into `Resolved::weights`).
fn wbound(n: &Node) -> Result<u32> {
    weight(n, "w")?.ok_or_else(|| Error::Internal(format!("{}: weight `w` unbound", n.name)))
}

/// A `view` node's `(heads, stride, off, width)`; the defaults as `k_view` (stride = W / heads,
/// off = 0, width = stride − off), `W` the input's last dim.
pub(crate) fn view(g: &Graph, n: &Node) -> Result<(usize, usize, usize, usize)> {
    let w = input_width(g, n)?;
    let heads = int(&n.attrs, "heads")? as usize;
    let optional = |key: &str| {
        let given = n.attrs.get(key).map(|_| int(&n.attrs, key));
        given.transpose()
    };
    let stride = optional("stride")?.map_or(w / heads, |given| given as usize);
    let off = optional("off")?.map_or(0, |given| given as usize);
    let width = optional("width")?.map_or(stride - off, |given| given as usize);
    Ok((heads, stride, off, width))
}

/// The rope node's `RopeParams`, as `k_rope` (`model.rs:273–282`): `multi` is the qwen35
/// interleaved mrope, `imrope` its interleaved variant, `neox` and `normal` plain pairs.
fn rope_params(a: &Attrs) -> Result<RopeParams> {
    let n_rot = int(a, "n_rot")? as usize;
    let theta = float(a, "theta")? as f32;
    let kind = match text(a, "kind")? {
        "neox" => RopeKind::Neox,
        "normal" => RopeKind::Normal,
        word @ ("multi" | "imrope") => RopeKind::Multi {
            sections: rope_sections(a)
                .ok_or_else(|| Error::Format(format!("rope `{word}`: attr `sections` missing")))?,
            interleaved: word == "imrope",
        },
        word => return Err(Error::Unsupported(format!("rope kind {word:?}"))),
    };
    Ok(RopeParams {
        kind,
        n_rot,
        theta,
        freq_scale: 1.0,
    })
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let g = ld.g;
    let root = node(g, m.root)?;
    let (wk_n, wv_n) = (node(g, bound(m, "wk")?)?, node(g, bound(m, "wv")?)?);
    refuse_biases("f_attn_kv", &[wk_n, wv_n])?;
    let (kn_n, rope_n) = (node(g, bound(m, "k_norm")?)?, node(g, bound(m, "k_rope")?)?);
    let k_view = view(g, node(g, bound(m, "k_view")?)?)?;
    let v_view = view(g, node(g, bound(m, "v_view")?)?)?;
    let eps = float_or(&kn_n.attrs, "eps", 1e-6)? as f32;
    let l = loader(ld)?;
    let k_norm = match weight(kn_n, "g")? {
        Some(wi) => l.norm(wi, k_view.3)?,
        None => NormWeight::new(vec![1.0; k_view.3], &l.device)?,
    };
    let (wk, wv) = (l.linear(wbound(wk_n)?)?, l.linear(wbound(wv_n)?)?);
    let rope = rope_params(&rope_n.attrs)?;
    Ok(Prep(Box::new(KvParts {
        wk,
        wv,
        k_norm,
        eps,
        rope,
        k_view,
        v_view,
        kv_q8: KvQ8::of_append(g, root, &l.device),
    })))
}

/// The k and v projections of the step, one launch each (bit-identical to one `forward_many`).
pub(crate) fn project_pair(
    px: &mut Parts<'_, '_>,
    found: &Match,
    keys: &Linear,
    values: &Linear,
) -> Result<(Tensor<2>, Tensor<2>)> {
    let graph = px.g;
    let (key_node, value_node) = (
        bound_node(graph, found, "wk")?,
        bound_node(graph, found, "wv")?,
    );
    let key_rows = px.input(key_node, 0)?.a2()?;
    let value_rows = px.input(value_node, 0)?.a2()?;
    let adapters = px.adapters_for(key_rows.dims()[0]).to_vec();
    let memo = &mut *px.pass.memo;
    Ok((
        keys.forward(key_rows, &adapters, memo, memo_key(key_node.ins[0]))?,
        values.forward(value_rows, &adapters, memo, memo_key(value_node.ins[0]))?,
    ))
}

fn run(_: &K, found: &Match, prep: &Prep, context: &mut RunCx<'_, '_>) -> Result<Ran> {
    let kv: &KvParts = prepared(prep, "f_attn_kv")?;
    let mut px = parts(context)?;
    let g = px.g;
    let root = node(g, found.root)?;
    let rope_node = node(g, bound(found, "k_rope")?)?;
    let (k, v) = project_pair(&mut px, found, &kv.wk, &kv.wv)?;
    let t = k.dims()[0];
    let pos = rope_rows(&px, rope_node, t)?;
    let dev = k.device();
    let (heads_k, stride_k, off_k, width_k) = kv.k_view;
    let (heads_v, stride_v, off_v, width_v) = kv.v_view;
    let k3 = k.reshape([t, heads_k, stride_k]).narrow(2, off_k, width_k);
    let v3 = v.reshape([t, heads_v, stride_v]).narrow(2, off_v, width_v);
    let kn = px
        .pass
        .ops
        .rms_norm(k3.reshape([t * heads_k, width_k]), &kv.k_norm, kv.eps)?;
    let kn = kn.reshape([t, heads_k, width_k]);
    let slot = cache_slot(g, root)?;
    let chain = px.pass.chain.is_some();
    for (i, s) in px.pass.seqs.iter().enumerate() {
        let n = s.rows.len();
        let positions = seq_positions(pos.as_deref(), s.rows.clone(), s.pos0)?;
        let xs = head_major(&kn, s.rows.clone(), heads_k, width_k);
        let ks = if matches!(kv.rope.kind, RopeKind::Normal) {
            crate::eager::lightops::rope_tensor(
                &kv.rope,
                FreqConvention::for_profile(px.pass.ops.profile),
                xs,
                &positions,
            )?
        } else {
            px.pass.ops.rope(&kv.rope, xs, &positions)?
        };
        let values = head_major(&v3, s.rows.clone(), heads_v, width_v);
        let (keys, values) = KvQ8::round_pair(
            kv.kv_q8.as_ref(),
            ks.reshape([heads_k, n, width_k]),
            values.reshape([heads_v, n, width_v]),
        )?;
        let layer = seq_cache(px.pass.caches, chain, i)?.kv(slot)?;
        time(Op::KvAppend, &dev, || layer.append(keys, values))?;
        if layer.len() != s.pos0 + n {
            return Err(Error::Internal(format!(
                "attention slot {slot}: KV holds {} tokens after appending {n} at {}",
                layer.len(),
                s.pos0
            )));
        }
    }
    put_kv_version(&mut px, root)?;
    Ok(Ran::Done)
}
