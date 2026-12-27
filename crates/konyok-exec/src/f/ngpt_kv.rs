// SPDX-License-Identifier: Apache-2.0

//! Task DY1 (H), konyok-m2b §5 (line numbers at `4c1df10`): the k/v half of dory's `attention` (`dy:lib.rs:799–967` split as F03/F04:
//! `826–830`, the k side of `841–887` with `norm_rope_heads` in place of the pair, `888`,
//! `894–895`), `head_major` `578–585`; prepare ← `652–667`, `699–700`, `731–740`; on
//! `seams::NgptAttnParts`. Without caches (training) it writes `kn` and `v3` to `vals` and appends
//! nothing.
//!
//! Move the cited lines unchanged behind `prepare` and `run`, as the M2a lifts (template T-F).

use crate::eager::cx::{bound, cache_slot, float, int, loader, node, parts, text, weight};
use crate::eager::lightops::rope_tensor;
use crate::eager::vals::Dyn;
use crate::f::attn::{head_layout, head_major, seq_positions};
use crate::f::attn_kv::project_pair;
use crate::f::shared::{prepared, put_kv_version};
use crate::seams;
use burn::tensor::Tensor;
use konyok_attn::rope::{FreqConvention, RopeKind, RopeParams, norm_rope_heads};
use konyok_core::{Error, Result};
use konyok_graph::{Linear, RmsNorm};
use konyok_ir::kernel::{LoadCx, Prep, Ran, RunCx};
use konyok_ir::{Match, SelectCx};
use std::sync::Arc;

eager_kernels! {
    F_NGPT_KV = "f_ngpt_kv", seams::P_NGPT_KV, 12, true, Some("wk");
}

/// The k/v half's load-time state: the two linears, dory's head norm and the RoPE.
struct KvParts {
    wk: Arc<Linear>,
    wv: Arc<Linear>,
    head: RmsNorm,
    rope: RopeParams,
    heads: usize,
    hd: usize,
}

/// Guard: `l2_norm.mode == add`.
fn guard(k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let _ = k;
    bound(m, "k_norm")
        .and_then(|id| node(cx.g, id))
        .is_ok_and(|n| text(&n.attrs, "mode").is_ok_and(|s| s == "add"))
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let g = ld.g;
    let (wk_n, wv_n) = (node(g, bound(m, "wk")?)?, node(g, bound(m, "wv")?)?);
    let (view_n, rope_n) = (node(g, bound(m, "k_view")?)?, node(g, bound(m, "k_rope")?)?);
    let kind = text(&rope_n.attrs, "kind")?;
    if kind != "neox" {
        return Err(Error::Unsupported(format!("ngpt_kv: rope kind {kind:?}")));
    }
    let heads = int(&view_n.attrs, "heads")? as usize;
    let hd = int(&view_n.attrs, "width")? as usize;
    let rope = RopeParams {
        kind: RopeKind::Neox,
        n_rot: int(&rope_n.attrs, "n_rot")? as usize,
        theta: float(&rope_n.attrs, "theta")? as f32,
        freq_scale: 1.0,
    };
    let wk_i = weight(wk_n, "w")?.ok_or_else(|| Error::Internal("ngpt_kv: `wk` unbound".into()))?;
    let wv_i = weight(wv_n, "w")?.ok_or_else(|| Error::Internal("ngpt_kv: `wv` unbound".into()))?;
    let l = loader(ld)?;
    let (wk, wv) = (l.linear(wk_i)?, l.linear(wv_i)?);
    let head = seams::l2_norm_block(hd, &l.device)?;
    Ok(Prep(Box::new(KvParts {
        wk,
        wv,
        head,
        rope,
        heads,
        hd,
    })))
}

/// `norm(rope(x))` of one sequence's `[t, heads, width]` rows from tensor ops, head-major.
pub(crate) fn rotated_norm(
    norm: &RmsNorm,
    rope: &RopeParams,
    conv: FreqConvention,
    projected: &Tensor<3>,
    rows: std::ops::Range<usize>,
    start: usize,
) -> Result<Tensor<4>> {
    let [_, heads, width] = projected.dims();
    let positions = seq_positions(None, rows.clone(), start)?;
    let major = head_major(projected, rows, heads, width);
    norm.forward(rope_tensor(rope, conv, major, &positions)?)
}

fn run(_: &K, found: &Match, prep: &Prep, context: &mut RunCx<'_, '_>) -> Result<Ran> {
    let kv: &KvParts = prepared(prep, "ngpt_kv")?;
    let (nkv, hd) = (kv.heads, kv.hd);
    let mut px = parts(context)?;
    let append = node(px.g, found.root)?;
    let (k, v) = project_pair(&mut px, found, &kv.wk, &kv.wv)?;
    let t = k.dims()[0];
    let (k3, v3) = (k.clone().reshape([t, nkv, hd]), v.reshape([t, nkv, hd]));
    let conv = FreqConvention::for_profile(px.pass.kctx.numerics);
    let train = px.pass.caches.is_empty();
    let seqs = px.pass.seqs;
    let mut kns = Vec::with_capacity(seqs.len());
    for s in seqs {
        let (rows, n) = (s.rows.clone(), s.rows.len());
        let fused = if train {
            None
        } else {
            norm_rope_heads(
                &kv.rope,
                conv,
                &k,
                head_layout(nkv, hd, hd),
                rows.clone(),
                s.pos0,
                kv.head.weight(),
                kv.head.eps() as f32,
            )?
        };
        let kn = match fused {
            Some(kn) => kn,
            None => rotated_norm(&kv.head, &kv.rope, conv, &k3, rows.clone(), s.pos0)?,
        };
        if train {
            kns.push(kn.reshape([nkv, n, hd]).swap_dims(0, 1));
        } else {
            let vs = head_major(&v3, rows, nkv, hd);
            let layer = px.pass.caches[s.slot].kv(cache_slot(px.g, append)?)?;
            layer.append(kn.reshape([nkv, n, hd]), vs.reshape([nkv, n, hd]))?;
        }
    }
    if train {
        px.put(append.ins[0], Dyn::A3(Tensor::cat(kns, 0)))?;
        px.put(append.ins[1], Dyn::A3(v3))?;
    }
    put_kv_version(&mut px, append)?;
    Ok(Ran::Done)
}
