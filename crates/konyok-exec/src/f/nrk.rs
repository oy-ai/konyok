// SPDX-License-Identifier: Apache-2.0

//! Task T02-q35-attn (H, konyok-modeldef.md "m3e rows"; line numbers at `4c1df10`): the
//! qwen35 plugin's fused q/k norm + rope (+ KV append) for the graph path. Today the eager lifts
//! `f_attn_kv` (k: `rms_norm` → `rope` → `kv_append`) and `f_attn` (q: `rms_norm` → `rope`) both
//! take the composed path (`layers.rs:496–515`), so on Metal a full-attention layer runs
//! `RmsNormKernel`, burn binops, `Slice`/`SliceAssign`, `CopyKernel` and a `KvStoreKernel` per
//! token where the plugin runs ONE `NormRope2KvKernel` (Apple M-series (Metal) GATES-c: `bonsai-metal` 160,256 →
//! 243,296 launches, prefill 0.964×; `qwen38-metal` 58,753 → 82,081, decode 0.945×; bits red:
//! bonsai max|d| 0.30, cos 0.99996; qwen38 0.024).
//!
//! This file holds the two pieces of the merged lift `f_attn_nrk` (`f/attn_nrk.rs`, row
//! T02-q35-wire; (c) 2026-12-09: one lift on the new pattern
//! `seams::P_ATTN_NRK`, no side channel between the split lifts): [`pair`] is the core of its
//! `guard`, [`norm_rope_kv`] its fused per-sequence kernel call. This task fills only these two:
//! * [`pair`]: the graph side. Given the `kv_append` root of a `seams::P_ATTN_KV` match, the q
//!   chain of the same layer: `attend` = the node whose second input is the `kv_append`'s output
//!   (`ver`, M4-C0b), `q_rope` = the writer of the attend's first input (op `rope`), `q_norm` its
//!   first input's writer (`rms_norm`), `q_view` (`view`), `wq` (`linear`); `k_rope` / `k_norm`
//!   = the writers of the `kv_append`'s first input and of that rope's first input. `Some` only
//!   when every op is as named, both ropes have the same attrs (`kind`, `n_rot`, `theta`,
//!   `sections`) and the same inputs after the first (both `pos`, or both none), and the two
//!   norms' `eps` agree; else `Ok(None)` (the lifts keep the composed path). A node or value id
//!   out of range is `Error::Internal`, never a panic. ≈ 40 lines.
//! * [`norm_rope_kv`]: the device side, MOVED from `layers.rs:411–486` (the `fused_qk` block):
//!   with `layer` = `Some` (no `KvQ8`, i.e. `kv_q8.is_none()` at `:439`), `layer.append_with(n,
//!   ..)` around `konyok_attn::rope::norm_rope_heads_pair_kv` (`:440–468`, `kv_done` = its result);
//!   then, if that did not produce q and k, `konyok_attn::rope::norm_rope_heads_pair` (`:476–485`),
//!   then the two single `konyok_attn::rope::norm_rope_heads` (`:487–489`). Substitutions: `qg` →
//!   `q.0`, `lq` → `q.1`, `wq` → `q.2` (likewise `k`), `self.rope` → `rope`, `self.eps` → `eps`,
//!   `r` → `rows`, `p0` → `pos0`, `vs` → `v` sliced as `:443–446` (`v.clone().slice([rows, 0..
//!   heads_k, 0..head_dim]).swap_dims(0, 1)`), the `konyok_ops::profile::time(Op::Norm, ..)` wrapper
//!   stays. Returns `Ok(None)` when every fused kernel declined (not a CubeCL device,
//!   `KONYOK_UNFUSED*`): the caller composes as today. The kernels are bit-identical to each other
//!   (`konyok-attn` `cube.rs` tests at `:3710`, `:3741`), so the q / k bits equal the plugin's.
//!
//! konyok-attn signatures (`crates/konyok-attn/src/rope.rs` on an earlier branch): `norm_rope_heads` `:433`,
//! `norm_rope_heads_pair` `:468`, `norm_rope_heads_pair_kv` `:506`, `KvPairOut` `:557`.
//!

use burn::tensor::Tensor;
use konyok_attn::rope::{FreqConvention, HeadLayout, RopeParams};
use konyok_core::{Error, Result};
use konyok_graph::KvLayer;
use konyok_ir::ty::{Graph, NodeId};
use konyok_ops::profile::Op;

/// The q and k chains of one full-attention layer (node ids of the graph).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pair {
    pub wq: NodeId,
    pub q_view: NodeId,
    pub q_norm: NodeId,
    pub q_rope: NodeId,
    pub attend: NodeId,
    pub k_norm: NodeId,
    pub k_rope: NodeId,
    pub kv_append: NodeId,
}

/// The writer of input `k` of node `n`, if it is an op `op`; `None` when the input is absent or
/// written by a different op. A node or value id out of range is `Error::Internal`.
fn writer_of(g: &Graph, n: NodeId, k: usize, op: &str) -> Result<Option<NodeId>> {
    let n = g
        .nodes
        .get(n as usize)
        .ok_or_else(|| Error::Internal(format!("node {n} out of range")))?;
    let Some(&v) = n.ins.get(k) else {
        return Ok(None);
    };
    let src = g
        .vals
        .get(v as usize)
        .ok_or_else(|| Error::Internal(format!("value {v} out of range")))?
        .src;
    Ok(match src {
        Some(w) => {
            let node = g
                .nodes
                .get(w as usize)
                .ok_or_else(|| Error::Internal(format!("node {w} out of range")))?;
            (node.op == op).then_some(w)
        }
        None => None,
    })
}

/// The writers up the first inputs from `reader`, one per op of `ops`; `None` when an op differs.
fn chain<const LINKS: usize>(
    graph: &Graph,
    reader: NodeId,
    ops: [&str; LINKS],
) -> Result<Option<[NodeId; LINKS]>> {
    let mut chain = [reader; LINKS];
    let mut last = reader;
    for (link, op) in chain.iter_mut().zip(ops) {
        let Some(writer) = writer_of(graph, last, 0, op)? else {
            return Ok(None);
        };
        *link = writer;
        last = writer;
    }
    Ok(Some(chain))
}

/// The q and k chains around `kv_append` (see the module doc), `Ok(None)` when they do not form
/// the plugin's fused shape.
pub fn pair(g: &Graph, kv_append: NodeId) -> Result<Option<Pair>> {
    let Some(&ver) = g
        .nodes
        .get(kv_append as usize)
        .ok_or_else(|| Error::Internal(format!("node {kv_append} out of range")))?
        .outs
        .first()
    else {
        return Ok(None);
    };
    let Some(attend) = g
        .nodes
        .iter()
        .position(|n| n.op == "attend" && n.ins.get(1) == Some(&ver))
        .map(|i| i as NodeId)
    else {
        return Ok(None);
    };
    let query_ops = ["rope", "rms_norm", "view", "linear"];
    let Some([query_rope, query_norm, query_view, query]) = chain(g, attend, query_ops)? else {
        return Ok(None);
    };
    let Some([key_rope, key_norm]) = chain(g, kv_append, ["rope", "rms_norm"])? else {
        return Ok(None);
    };
    let (qr, kr) = (&g.nodes[query_rope as usize], &g.nodes[key_rope as usize]);
    let same_rope = qr.ins.len() == kr.ins.len()
        && qr.attrs.get("kind") == kr.attrs.get("kind")
        && qr.attrs.get("n_rot") == kr.attrs.get("n_rot")
        && qr.attrs.get("theta") == kr.attrs.get("theta")
        && qr.attrs.get("sections") == kr.attrs.get("sections");
    if !same_rope
        || g.nodes[query_norm as usize].attrs.get("eps")
            != g.nodes[key_norm as usize].attrs.get("eps")
    {
        return Ok(None);
    }
    Ok(Some(Pair {
        wq: query,
        q_view: query_view,
        q_norm: query_norm,
        q_rope: query_rope,
        attend,
        k_norm: key_norm,
        k_rope: key_rope,
        kv_append,
    }))
}

/// What [`norm_rope_kv`] produced for one sequence: the rotated q `[1, heads_q, n, head_dim]`, k
/// `[1, heads_k, n, head_dim]`, and whether the KV append already ran (`kv_done`).
#[derive(Debug, Clone)]
pub struct Fused {
    pub q: Tensor<4>,
    pub k: Tensor<4>,
    pub kv_done: bool,
}

/// One sequence's q / k norm + rope (+ KV append into `layer`) in the plugin's fused kernels
/// (see the module doc); `q`, `k` = (source rows `[t, ..]`, head layout, norm weight), `v` the
/// token-major `[t, heads_k, head_dim]` values.
#[allow(clippy::too_many_arguments)]
pub fn norm_rope_kv(
    rope: &RopeParams,
    conv: FreqConvention,
    q: (&Tensor<2>, HeadLayout, &Tensor<1>),
    k: (&Tensor<2>, HeadLayout, &Tensor<1>),
    v: &Tensor<3>,
    rows: std::ops::Range<usize>,
    pos0: usize,
    eps: f32,
    layer: Option<&mut dyn KvLayer>,
) -> Result<Option<Fused>> {
    let (qg, lq, wq) = q;
    let (kg, lk, wk) = k;
    let n = rows.len();
    let mut pre: Option<(Tensor<4>, Tensor<4>)> = None;
    let mut kv_done = false;
    if let Some(layer) = layer {
        let vs = v
            .clone()
            .slice([rows.clone(), 0..lk.heads, 0..lk.head_dim])
            .swap_dims(0, 1);
        kv_done = layer.append_with(n, &mut |tg| {
            let got = konyok_attn::rope::norm_rope_heads_pair_kv(
                rope,
                conv,
                (qg, lq, wq),
                (kg, lk, wk),
                rows.clone(),
                pos0,
                eps,
                &vs,
                (&tg.k_pool, &tg.v_pool),
                tg.page,
                tg.row,
                tg.dtype,
                tg.table.as_ref(),
            )?;
            Ok(got.map(|(q, kk, kp, vp)| {
                pre = Some((q, kk));
                (kp, vp)
            }))
        })?;
    }
    let dev = qg.device();
    let (qs, ks) = konyok_ops::profile::time(Op::Norm, &dev, || {
        if let Some((qs, ks)) = pre.take() {
            return Ok::<_, Error>((Some(qs), Some(ks)));
        }
        if let Some((qs, ks)) = konyok_attn::rope::norm_rope_heads_pair(
            rope,
            conv,
            (qg, lq, wq),
            (kg, lk, wk),
            rows.clone(),
            pos0,
            eps,
        )? {
            return Ok::<_, Error>((Some(qs), Some(ks)));
        }
        let queries =
            konyok_attn::rope::norm_rope_heads(rope, conv, qg, lq, rows.clone(), pos0, wq, eps)?;
        let keys = konyok_attn::rope::norm_rope_heads(rope, conv, kg, lk, rows, pos0, wk, eps)?;
        Ok::<_, Error>((queries, keys))
    })?;
    Ok(qs.zip(ks).map(|(q, k)| Fused { q, k, kv_done }))
}
