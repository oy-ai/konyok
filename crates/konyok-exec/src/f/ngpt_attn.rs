// SPDX-License-Identifier: Apache-2.0

//! Task DY2 (H), konyok-m2b §5 (line numbers at `4c1df10`): the q half of dory's `attention` (`dy:lib.rs:823–837`, the q side of
//! `841–887`, `896–930`), the cache-free branch `931–952` with `train_mask` `587–596` (k and v
//! from `seams::kv_inputs`), `glu_norm` and `wo` `956–966`; prepare ← `698`, `701–730`; on
//! `seams::NgptAttnParts`.
//!
//! Move the cited lines unchanged behind `prepare` and `run`, as the M2a lifts (template T-F).

use crate::eager::cx::{bound, cache_slot, float, int, loader, node, parts, text};
use crate::eager::vals::Dyn;
use crate::f::attn::{attend_cached, head_layout, head_major, select_attention, window_mask};
use crate::f::ngpt_kv::rotated_norm;
use crate::f::shared::{node_weight, prepared, put_kv_version};
use crate::seams::{self, NgptAttnParts};
use burn::tensor::{Bool, Device, Tensor, TensorData, activation};
use konyok_attn::rope::{FreqConvention, RopeKind, RopeParams, norm_rope_heads};
use konyok_attn::{AttnParams, MaskSpec};
use konyok_core::{Error, Result};
use konyok_graph::{Linear, MemoKey};
use konyok_ir::kernel::{LoadCx, Prep, Ran, RunCx};
use konyok_ir::ty::{Dim, Node};
use konyok_ir::{Match, SelectCx};
use std::sync::Arc;

eager_kernels! {
    F_NGPT_ATTN = "f_ngpt_attn", seams::P_NGPT_ATTN, 12, true, Some("wq");
    F_NGPT_NRK = "f_ngpt_nrk", seams::P_NGPT_NRK, 13, true, Some("wq");
}

/// Guard: every `l2_norm` has `mode: add`; `gate.fn == sigmoid`; `attend` without `scale`.
fn guard(k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let _ = k;
    let at = |b: &str| bound(m, b).and_then(|id| node(cx.g, id));
    let add = |b: &str| at(b).is_ok_and(|n| matches!(text(&n.attrs, "mode"), Ok("add")));
    add("q_norm")
        && add("o_norm")
        && at("gate").is_ok_and(|n| matches!(text(&n.attrs, "fn"), Ok("sigmoid")))
        && at("attend").is_ok_and(|n| {
            n.attrs.get("scale").is_none() && crate::seams::attend_rest_ok(cx.g, n, false)
        })
        && (!merged(m) || nrk_ok(m, cx.g))
}

/// DY-nrk: the match is `f_ngpt_nrk`'s (the k/v side bound too).
fn merged(m: &Match) -> bool {
    bound(m, "kv_append").is_ok()
}

/// `f_ngpt_nrk`: the k chain is `f_ngpt_kv`'s (`l2_norm.mode == add`, a neox rope without a pos
/// input) with the q rope's attrs, so the plugin's pair launch covers both; the k and v views are
/// `heads × width` of the attend's kv heads and head dim.
fn nrk_ok(m: &Match, g: &konyok_ir::Graph) -> bool {
    let at = |b: &str| bound(m, b).and_then(|id| node(g, id));
    let (Ok(qr), Ok(kr), Ok(kn), Ok(kv), Ok(vv)) = (
        at("q_rope"),
        at("k_rope"),
        at("k_norm"),
        at("k_view"),
        at("v_view"),
    ) else {
        return false;
    };
    let same = |k: &str| qr.attrs.get(k) == kr.attrs.get(k);
    let view_ok = |n: &Node| {
        int(&n.attrs, "width").is_ok()
            && int(&n.attrs, "heads").is_ok()
            && n.attrs.get("off").is_none()
            && n.attrs.get("stride").is_none()
    };
    qr.ins.len() == 1
        && kr.ins.len() == 1
        && same("kind")
        && same("n_rot")
        && same("theta")
        && kr.attrs.0.len() == qr.attrs.0.len()
        && text(&kn.attrs, "mode").is_ok_and(|s| s == "add")
        && view_ok(kv)
        && view_ok(vv)
        && int(&kv.attrs, "width").ok() == int(&vv.attrs, "width").ok()
        && int(&kv.attrs, "heads").ok() == int(&vv.attrs, "heads").ok()
}

/// Mask for a whole training sequence: `true` = hidden (causal, and outside the window)
/// (`dy:lib.rs:587–596`).
fn train_mask(n: usize, window: Option<usize>, device: &Device) -> Tensor<2, Bool> {
    let v: Vec<bool> = (0..n * n)
        .map(|i| {
            let (q, k) = (i / n, i % n);
            k > q || window.is_some_and(|w| q - k >= w)
        })
        .collect();
    Tensor::<2, Bool>::from_data(TensorData::new(v, [n, n]), device)
}

/// `(s · mul)²` per element of the scale node `n` (`fn: sq`), `len` long.
fn sq_scale(ld: &mut LoadCx<'_>, n: &Node, len: usize) -> Result<Tensor<1>> {
    if text(&n.attrs, "fn")? != "sq" {
        return Err(Error::Unsupported(format!(
            "f_ngpt_attn: {} is not `sq`",
            n.name
        )));
    }
    let wi = node_weight(n, "s")?;
    let x = loader(ld)?
        .vec1(wi, len)?
        .mul_scalar(float(&n.attrs, "mul")? as f32);
    Ok(x.clone() * x)
}

/// The linear of `n`'s weight `w` (shared through the loader's memo).
fn lin(ld: &mut LoadCx<'_>, n: &Node) -> Result<Arc<Linear>> {
    loader(ld)?.linear(node_weight(n, "w")?)
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let g = ld.g;
    let wq_n = node(g, bound(m, "wq")?)?;
    let q_view = node(g, bound(m, "q_view")?)?;
    let rope_n = node(g, bound(m, "q_rope")?)?;
    let attend = bound(m, "attend")?;
    let attend_n = node(g, attend)?;
    let (kin, _) = seams::kv_inputs(g, attend)
        .ok_or_else(|| Error::Internal("f_ngpt_attn: attend without kv_append".into()))?;
    let (nh, hd) = (
        int(&q_view.attrs, "heads")? as usize,
        int(&q_view.attrs, "width")? as usize,
    );
    let nq = nh * hd;
    let nkv = match g.vals.get(kin as usize).and_then(|v| v.ty.dims.get(1)) {
        Some(Dim::C(c)) => *c as usize,
        _ => {
            return Err(Error::Internal(
                "f_ngpt_attn: k heads are not constant".into(),
            ));
        }
    };
    if text(&rope_n.attrs, "kind")? != "neox" {
        return Err(Error::Unsupported(
            "f_ngpt_attn: rope kind is not neox".into(),
        ));
    }
    let sliding = attend_n
        .attrs
        .get("window")
        .map(|_| int(&attend_n.attrs, "window"))
        .transpose()?
        .map(|w| w as usize);
    let attn = AttnParams {
        n_head: nh,
        n_head_kv: nkv,
        head_dim: hd,
        scale: 1.0 / (hd as f32).sqrt(),
    };
    let rope = RopeParams {
        kind: RopeKind::Neox,
        n_rot: hd,
        theta: float(&rope_n.attrs, "theta")? as f32,
        freq_scale: 1.0,
    };
    let mut shapes = vec![(attn, MaskSpec::causal())];
    if sliding.is_some() {
        shapes.push((attn, window_mask(sliding)));
    }
    let kernel = select_attention(ld, &shapes)?;
    let q_scale: Tensor<4> =
        sq_scale(ld, node(g, bound(m, "qk_scale")?)?, nq)?.reshape([1, nh, 1, hd]);
    let gate_scale = sq_scale(ld, node(g, bound(m, "gate_scale")?)?, nq)?;
    let dev = loader(ld)?.device.clone();
    Ok(Prep(Box::new(NgptAttnParts {
        wq: Some(lin(ld, wq_n)?),
        wk: if merged(m) {
            Some(lin(ld, node(g, bound(m, "wk")?)?)?)
        } else {
            None
        },
        wv: if merged(m) {
            Some(lin(ld, node(g, bound(m, "wv")?)?)?)
        } else {
            None
        },
        wo: Some(lin(ld, node(g, bound(m, "wo")?)?)?),
        wgate: Some(lin(ld, node(g, bound(m, "wgate")?)?)?),
        q_scale: Some(q_scale),
        gate_scale: Some(gate_scale),
        sliding,
        rope,
        attn,
        kernel,
        head: seams::l2_norm_block(hd, &dev)?,
        q: Some(seams::l2_norm_block(nq, &dev)?),
    })))
}

/// The prepared state lacks `what`.
fn unset(what: &str) -> Error {
    Error::Internal(format!("f_ngpt_attn: {what} is unset"))
}

/// The prepared `part`, which this lift cannot run without.
fn set<'p, Part>(part: Option<&'p Part>, what: &str) -> Result<&'p Part> {
    part.ok_or_else(|| unset(what))
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let block: &NgptAttnParts = prepared(p, "f_ngpt_attn")?;
    let g = cx.g;
    let root = node(g, bound(m, "wo")?)?;
    let wq_n = node(g, bound(m, "wq")?)?;
    let attend = bound(m, "attend")?;
    let slot = cache_slot(g, node(g, attend)?)?;
    let (kin, vin) = seams::kv_inputs(g, attend)
        .ok_or_else(|| Error::Internal("f_ngpt_attn: attend without kv_append".into()))?;
    let (query, gating, output) = (
        set(block.wq.as_deref(), "wq")?,
        set(block.wgate.as_deref(), "wgate")?,
        set(block.wo.as_deref(), "wo")?,
    );
    let query_scale = set(block.q_scale.as_ref(), "q_scale")?;
    let gate_scale = set(block.gate_scale.as_ref(), "gate_scale")?;
    let query_norm = set(block.q.as_ref(), "q norm")?;
    let mut px = parts(cx)?;
    let x = px.input(wq_n, 0)?.a2()?;
    let t = x.dims()[0];
    let adapters = px.adapters_for(t).to_vec();
    let (nh, kv_heads, width) = (block.attn.n_head, block.attn.n_head_kv, block.attn.head_dim);
    let conv = FreqConvention::for_profile(px.pass.kctx.numerics);
    let kctx = px.pass.kctx;
    let mask = window_mask(block.sliding);
    let train = px.pass.caches.is_empty();
    let kv_side = match (merged(m), block.wk.as_deref(), block.wv.as_deref()) {
        (true, Some(wk), Some(wv)) => Some((wk, wv)),
        (true, ..) => return Err(unset("wk / wv")),
        (false, ..) => None,
    };
    let mut linears = vec![query];
    if let Some((wk, wv)) = kv_side {
        linears.extend([wk, wv]);
    }
    linears.push(gating);
    let mut proj = Linear::forward_many(
        &linears,
        x,
        &adapters,
        px.pass.memo,
        MemoKey::new(slot, "attn_in"),
    )?
    .into_iter();
    let mut next = || {
        proj.next()
            .ok_or_else(|| Error::Internal("f_ngpt_attn: q/k/v/gate projections".into()))
    };
    let q2 = next()?;
    let kv2 = match kv_side {
        Some(_) => Some((next()?, next()?)),
        None => None,
    };
    let gate_lin = next()?;
    let q = q2.clone().reshape([t, nh, width]);
    let kv_n = match kv_side {
        Some(_) => Some(node(g, bound(m, "kv_append")?)?),
        None => None,
    };
    let kv_slot = match kv_n {
        Some(n) => cache_slot(g, n)?,
        None => slot,
    };
    let seqs = px.pass.seqs;
    let layout = |heads| head_layout(heads, width, width);
    let rotated_keys = |keys: &Tensor<2>, rows: std::ops::Range<usize>, start: usize| {
        let split = keys.clone().reshape([t, kv_heads, width]);
        rotated_norm(&block.head, &block.rope, conv, &split, rows, start)
    };
    if let (true, Some((k, v))) = (train, kv2.as_ref()) {
        let mut kns = Vec::with_capacity(seqs.len());
        for s in seqs {
            let n = s.rows.len();
            kns.push(
                rotated_keys(k, s.rows.clone(), s.pos0)?
                    .reshape([kv_heads, n, width])
                    .swap_dims(0, 1),
            );
        }
        px.put(kin, Dyn::A3(Tensor::cat(kns, 0)))?;
        px.put(vin, Dyn::A3(v.clone().reshape([t, kv_heads, width])))?;
    }
    let mut outs = Vec::with_capacity(seqs.len());
    for seq in seqs {
        let (rows, pos0) = (seq.rows.clone(), seq.pos0);
        let n = rows.len();
        let (w, eps) = (block.head.weight(), block.head.eps() as f32);
        let (fused, mut ks) = match (train, kv2.as_ref()) {
            (true, _) => (None, None),
            (false, Some((k, _))) => {
                match konyok_attn::rope::norm_rope_heads_pair(
                    &block.rope,
                    conv,
                    (&q2, layout(nh), w),
                    (k, layout(kv_heads), w),
                    rows.clone(),
                    pos0,
                    eps,
                )? {
                    Some((qs, ks)) => (Some(qs), Some(ks)),
                    None => (
                        norm_rope_heads(
                            &block.rope,
                            conv,
                            &q2,
                            layout(nh),
                            rows.clone(),
                            pos0,
                            w,
                            eps,
                        )?,
                        norm_rope_heads(
                            &block.rope,
                            conv,
                            k,
                            layout(kv_heads),
                            rows.clone(),
                            pos0,
                            w,
                            eps,
                        )?,
                    ),
                }
            }
            (false, None) => (
                norm_rope_heads(
                    &block.rope,
                    conv,
                    &q2,
                    layout(nh),
                    rows.clone(),
                    pos0,
                    w,
                    eps,
                )?,
                None,
            ),
        };
        if let (false, Some((k, v))) = (train, kv2.as_ref()) {
            let ks = match ks.take() {
                Some(ks) => ks,
                None => rotated_keys(k, rows.clone(), pos0)?,
            };
            let values = head_major(
                &v.clone().reshape([t, kv_heads, width]),
                rows.clone(),
                kv_heads,
                width,
            );
            let cache = px.pass.caches.get_mut(seq.slot).ok_or_else(|| {
                Error::Internal(format!("dory: no cache for sequence {}", seq.slot))
            })?;
            cache.kv(kv_slot)?.append(
                ks.reshape([kv_heads, n, width]),
                values.reshape([kv_heads, n, width]),
            )?;
        }
        let qs = match fused {
            Some(qs) => qs * query_scale.clone(),
            None => {
                rotated_norm(&block.head, &block.rope, conv, &q, rows.clone(), pos0)?
                    * query_scale.clone()
            }
        };
        let o = if px.pass.caches.is_empty() {
            let ks = head_major(&px.get(kin)?.a3(kv_heads)?, rows.clone(), kv_heads, width);
            let values = head_major(&px.get(vin)?.a3(kv_heads)?, rows.clone(), kv_heads, width);
            let rep = nh / kv_heads;
            let expand = |x: Tensor<4>| -> Tensor<3> {
                let x = x.reshape([kv_heads, n, width]);
                if rep == 1 {
                    return x;
                }
                x.unsqueeze_dim::<4>(1)
                    .expand([kv_heads, rep, n, width])
                    .reshape([nh, n, width])
            };
            let (keys, values) = (expand(ks), expand(values));
            let scores = qs
                .reshape([nh, n, width])
                .matmul(keys.swap_dims(1, 2))
                .mul_scalar(block.attn.scale);
            let hide = train_mask(n, block.sliding, &scores.device()).unsqueeze::<3>();
            let pr = activation::softmax(scores.mask_fill(hide, f32::NEG_INFINITY), 2);
            pr.matmul(values).reshape([1, nh, n, width])
        } else {
            let cache = px.pass.caches.get_mut(seq.slot).ok_or_else(|| {
                Error::Internal(format!("dory: no cache for sequence {}", seq.slot))
            })?;
            let layer = cache.kv(slot)?;
            attend_cached(block.kernel.0, &block.attn, &mask, qs, &*layer, pos0, &kctx)?
        };
        outs.push(
            o.reshape([nh, n, width])
                .swap_dims(0, 1)
                .reshape([n, nh * width]),
        );
    }
    if let Some(append) = kv_n {
        put_kv_version(&mut px, append)?;
    }
    let o = konyok_ops::tensor::glu_norm(
        gate_lin,
        gate_scale.clone(),
        Tensor::cat(outs, 0),
        None,
        query_norm.weight().clone(),
        query_norm.eps(),
        true,
    )?;
    let y = output.forward(
        o,
        &adapters,
        px.pass.memo,
        MemoKey::new(slot, "attn_out_in"),
    )?;
    px.output(root, 0, Dyn::A2(y))?;
    Ok(Ran::Done)
}
