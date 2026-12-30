// SPDX-License-Identifier: Apache-2.0

//! Task T02-q35-wire (konyok-modeldef.md "m3e rows"; konyok-mdf-gap.md fix 1): ONE lift
//! `f_attn_nrk` for the whole gated attention block of qwen35 (`seams::P_ATTN_NRK`: `wq`/`wk`/`wv`
//! → q/k norms → ropes → `kv_append` → `attend` → `gate` → `wo`), so the block runs as the plugin's
//! `AttnBlock::forward` (`plugins/konyok-model-qwen35/src/layers.rs`, moved unchanged):
//! * the three projections in one `Linear::forward_many` (no q-vs-kv split, "decision 3" gone);
//! * where the plugin fuses (`OpsMode::Tensor`, no tap, `use_fused(Rope)`), the q and k norm +
//!   rope and the KV append per sequence in `crate::f::nrk::norm_rope_kv` (T02-q35-attn: the
//!   plugin's `NormRope2Kv` / `NormRope2` / `NormRope` launches); else the composed path;
//! * one decision for the gate branch (the plugin's).
//!
//! T02-q3-wire: `f_attn_nrk_plain` (`seams::P_ATTN_NRK_PLAIN`, no gate: qwen3 and the embed rows)
//! is the same lift with `gated = false` (the plugin's `AttnBlock` with `gated: false`).
//!
//! Rank 11 > the split lifts' 10 (`f_attn_gated` + `f_attn_kv`), so it takes the block where its
//! `guard` holds; else they take it as before. The fused kernels rotate at text positions only:
//! a rope with a pos input (`rope(x, pos)`, 3v) whose rows are not the text positions `pos0..`
//! (an image in the batch) takes the composed path at those rows (V12-17 / V12-18).
//!

use crate::eager::cx::{bound, float, loader, memo_key, node, parts, text, weight};
use crate::eager::lightops::{NormWeight, OpsMode};
use crate::f::attn::{
    AttnStep, attn_of, composed_gate, gate_epilogue, head_layout, head_major, kernel, paged_kv,
    profile_inputs, rope_of, rope_ok, seq_positions, wbound,
};
use crate::f::attn_kv::view;
use crate::f::shared::{Projection, bound_node, computes, prepared, prologue, put_kv_version, seq_cache};
use crate::seams::{self, Kernel, KvQ8};
use burn::tensor::Tensor;
use konyok_attn::rope::{FreqConvention, RopeParams, text_pos};
use konyok_attn::{AttentionKernel, AttnParams, MaskSpec};
use konyok_core::{Error, Result};
use konyok_graph::Linear;
use konyok_ir::kernel::{LoadCx, Prep, Ran, RunCx};
use konyok_ir::ty::Graph;
use konyok_ir::{Match, SelectCx};
use konyok_ops::profile::{Op, time};
use std::sync::Arc;

eager_kernels! {
    F_ATTN_NRK = "f_attn_nrk", seams::P_ATTN_NRK, 11, true, Some("wq");
    F_ATTN_NRK_PLAIN = "f_attn_nrk_plain", seams::P_ATTN_NRK_PLAIN, 11, true, Some("wq");
}

/// The block's load-time state (`layers.rs::AttnBlock`).
struct NrkParts {
    wq: Arc<Linear>,
    wk: Arc<Linear>,
    wv: Arc<Linear>,
    wo: Arc<Linear>,
    q_norm: NormWeight,
    k_norm: NormWeight,
    rope: RopeParams,
    params: AttnParams,
    kernel: Kernel<dyn AttentionKernel>,
    eps: f32,
    gated: bool,
    kv_q8: Option<KvQ8>,
}

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    guard_ok(m, cx.g).unwrap_or(false) && computes(cx.g, m, "gate", "fn", "sigmoid")
}

/// The block has the plugin's shape (see the module doc): `f::nrk::pair` finds the match's own q
/// and k chains, the ropes are ones the moved code implements with the same pos input, `attend`
/// is `f_attn`'s (causal, no scale / window / lim), the views are the plugin's reshapes (q
/// interleaved with the gate at stride 2·hd, or plain; k, v plain; the gate view the other half
/// of `wq`'s output), both norms carry a weight, no projection has a bias, head dim ≤ 256 (the
/// fused kernels' limit) and `kv_append` / `attend` share one state.
fn guard_ok(m: &Match, g: &Graph) -> Result<bool> {
    let kv = bound(m, "kv_append")?;
    let Some(p) = crate::f::nrk::pair(g, kv)? else {
        return Ok(false);
    };
    if p.attend != bound(m, "attend")?
        || p.q_rope != bound(m, "q_rope")?
        || p.k_rope != bound(m, "k_rope")?
        || p.q_norm != bound(m, "q_norm")?
        || p.k_norm != bound(m, "k_norm")?
        || p.q_view != bound(m, "q_view")?
        || p.wq != bound(m, "wq")?
    {
        return Ok(false);
    }
    let (qr, kr) = (node(g, p.q_rope)?, node(g, p.k_rope)?);
    if !(matches!(qr.ins.len(), 1 | 2)
        && rope_ok(qr)
        && rope_ok(kr)
        && qr.ins.get(1) == kr.ins.get(1))
    {
        return Ok(false);
    }
    let (att, kvn) = (node(g, p.attend)?, node(g, kv)?);
    let attend_ok = att.attrs.get("scale").is_none()
        && att.attrs.get("window").is_none()
        && text(&att.attrs, "mask").is_ok_and(|s| s == "causal")
        && seams::attend_rest_ok(g, att, false)
        && att.state.is_some()
        && att.state == kvn.state;
    if !attend_ok {
        return Ok(false);
    }
    let ap = attn_of(g, p.attend)?;
    let (nh, nkv, hd) = (ap.n_head, ap.n_head_kv, ap.head_dim);
    let gated = bound(m, "gate").is_ok();
    let qs = if gated { 2 * hd } else { hd };
    let views_ok = view(g, node(g, p.q_view)?)? == (nh, qs, 0, hd)
        && view(g, node(g, bound(m, "k_view")?)?)? == (nkv, hd, 0, hd)
        && view(g, node(g, bound(m, "v_view")?)?)? == (nkv, hd, 0, hd);
    let gate_ok = !gated || {
        let gv = node(g, bound(m, "g_view")?)?;
        let wq_out = node(g, p.wq)?.outs.first().copied();
        view(g, gv)? == (nh, 2 * hd, hd, hd) && gv.ins.first().copied() == wq_out
    };
    let norms_ok = [p.q_norm, p.k_norm]
        .iter()
        .all(|&n| node(g, n).is_ok_and(|n| matches!(weight(n, "g"), Ok(Some(_)))));
    let linears = [p.wq, bound(m, "wk")?, bound(m, "wv")?, bound(m, "wo")?];
    let no_bias = linears
        .iter()
        .all(|&n| node(g, n).is_ok_and(|n| !matches!(weight(n, "b"), Ok(Some(_)))));
    Ok(views_ok && gate_ok && norms_ok && no_bias && hd <= 256)
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let g = ld.g;
    let n = |bind: &str| bound_node(g, m, bind);
    let (wq_n, wk_n, wv_n, wo_n) = (n("wq")?, n("wk")?, n("wv")?, n("wo")?);
    let (qn_n, kn_n, rope_n, kv_n) = (n("q_norm")?, n("k_norm")?, n("q_rope")?, n("kv_append")?);
    let params = attn_of(g, bound(m, "attend")?)?;
    let kernel = kernel(ld)?;
    let l = loader(ld)?;
    let hd = params.head_dim;
    Ok(Prep(Box::new(NrkParts {
        wq: l.linear(wbound(wq_n, "w")?)?,
        wk: l.linear(wbound(wk_n, "w")?)?,
        wv: l.linear(wbound(wv_n, "w")?)?,
        wo: l.linear(wbound(wo_n, "w")?)?,
        q_norm: l.norm(wbound(qn_n, "g")?, hd)?,
        k_norm: l.norm(wbound(kn_n, "g")?, hd)?,
        rope: rope_of(rope_n)?,
        params,
        kernel,
        eps: float(&qn_n.attrs, "eps")? as f32,
        gated: bound(m, "gate").is_ok(),
        kv_q8: KvQ8::of_append(g, kv_n, &l.device),
    })))
}

/// The step: `AttnBlock::forward` (`layers.rs`) unchanged but for `self` being the prep, the
/// memo keys being the input values' ([`memo_key`]), the fused q/k block being
/// `f::nrk::norm_rope_kv` (the same lines, moved there by T02-q35-attn), the rope rows of a pos
/// input (composed path only) and the `tap(..)` calls being written-back values (as `f_attn`).
fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let ab: &NrkParts = prepared(p, "f_attn_nrk")?;
    let keep = cx.tap.is_some();
    let mut px = parts(cx)?;
    let (step, input) = AttnStep::begin(&mut px, m, keep)?;
    let (slot, pos) = (step.slot, step.positions.as_deref());
    let append = bound_node(px.g, m, "kv_append")?;
    let [t, _] = input.dims();
    let dev = input.device();
    let text_only = pos.is_none()
        || px.pass.seqs.iter().all(|s| {
            seq_positions(pos, s.rows.clone(), s.pos0).is_ok_and(|p| {
                p.iter()
                    .zip(s.pos0..)
                    .all(|(&r, i)| r == text_pos(i as i64))
            })
        });
    let (nh, nkv, hd) = (ab.params.n_head, ab.params.n_head_kv, ab.params.head_dim);
    let output = Projection {
        linear: &ab.wo,
        adapters: &step.adapters,
        key: step.key,
    };
    let [projected, k, v]: [Tensor<2>; 3] = Linear::forward_many(
        &[&ab.wq, &ab.wk, &ab.wv],
        input,
        &step.adapters,
        px.pass.memo,
        memo_key(step.query.ins[0]),
    )?
    .try_into()
    .map_err(|_| Error::Internal("attn: forward_many arity".into()))?;
    let fused = px.pass.ops.mode == OpsMode::Tensor
        && !px.pass.tapping
        && text_only
        && konyok_ops::tensor::use_fused(&projected.device(), konyok_ops::tensor::Fusion::Rope);
    let conv = FreqConvention::for_profile(px.pass.ops.profile);
    let qs_stride = if ab.gated { 2 * hd } else { hd };
    let (mut q3, mut k3) = (None, None);
    if !fused {
        let projected = projected.clone().reshape([t, nh, qs_stride]);
        let q = projected.narrow(2, 0, hd).reshape([t * nh, hd]);
        let q = px.pass.ops.rms_norm(q, &ab.q_norm, ab.eps)?;
        let k = px
            .pass
            .ops
            .rms_norm(k.clone().reshape([t * nkv, hd]), &ab.k_norm, ab.eps)?;
        q3 = Some(q.reshape([t, nh, hd]));
        k3 = Some(k.reshape([t, nkv, hd]));
    }
    let v3 = v.reshape([t, nkv, hd]);

    let mut outs = Vec::with_capacity(px.pass.seqs.len());
    let single = ab.gated && fused && px.pass.seqs.len() == 1 && t == 1;
    let fuse = single && prologue(&px.pass) && ab.kv_q8.is_none();
    let epilogue = gate_epilogue(&ab.wo, &projected, hd, fuse);
    let mut fused_out: Option<(Tensor<2>, Tensor<2>)> = None;
    let chain = px.pass.chain.is_some();
    let seqs = px.pass.seqs;
    for (i, s) in seqs.iter().enumerate() {
        let n = s.rows.len();
        let fused_qk = if fused {
            let layer = match ab.kv_q8 {
                None => Some(seq_cache(px.pass.caches, chain, i)?.kv(slot)?),
                Some(_) => None,
            };
            crate::f::nrk::norm_rope_kv(
                &ab.rope,
                conv,
                (
                    &projected,
                    head_layout(nh, hd, qs_stride),
                    &ab.q_norm.tensor,
                ),
                (&k, head_layout(nkv, hd, hd), &ab.k_norm.tensor),
                &v3,
                s.rows.clone(),
                s.pos0,
                ab.eps,
                layer,
            )?
        } else {
            None
        };
        let (qs, ks, vs, kv_done) = match fused_qk {
            Some(f) => {
                let vs = v3
                    .clone()
                    .slice([s.rows.clone(), 0..nkv, 0..hd])
                    .swap_dims(0, 1);
                (f.q, f.k.reshape([nkv, n, hd]), vs, f.kv_done)
            }
            None => {
                let (q, k) = match (&q3, &k3) {
                    (Some(q), Some(k)) => (q.clone(), k.clone()),
                    _ => {
                        let q = projected
                            .clone()
                            .reshape([t, nh, qs_stride])
                            .narrow(2, 0, hd);
                        let q = q.reshape([t * nh, hd]);
                        let q = px.pass.ops.rms_norm(q, &ab.q_norm, ab.eps)?;
                        let kk = k.clone().reshape([t * nkv, hd]);
                        let kk = px.pass.ops.rms_norm(kk, &ab.k_norm, ab.eps)?;
                        (q.reshape([t, nh, hd]), kk.reshape([t, nkv, hd]))
                    }
                };
                let positions = seq_positions(pos, s.rows.clone(), s.pos0)?;
                let qh = head_major(&q, s.rows.clone(), nh, hd);
                let kh = head_major(&k, s.rows.clone(), nkv, hd);
                let qs = px.pass.ops.rope(&ab.rope, qh, &positions)?;
                let ks = px.pass.ops.rope(&ab.rope, kh, &positions)?;
                let vs = head_major(&v3, s.rows.clone(), nkv, hd).reshape([nkv, n, hd]);
                (qs, ks.reshape([nkv, n, hd]), vs, false)
            }
        };
        let layer = seq_cache(px.pass.caches, chain, i)?.kv(slot)?;
        if !kv_done {
            let (keys, values) = KvQ8::round_pair(ab.kv_q8.as_ref(), ks, vs)?;
            time(Op::KvAppend, &dev, || layer.append(keys, values))?;
        }
        let len = layer.len();
        if len != s.pos0 + n {
            return Err(Error::Internal(format!(
                "attention slot {slot}: KV holds {len} tokens after appending {n} at {}",
                s.pos0
            )));
        }
        let mask = MaskSpec::causal();
        let kctx = px.pass.kctx;
        let o = match (px.pass.ops.mode, layer.pages()) {
            (OpsMode::Tensor, Some(pv)) => {
                let stored = pv.len;
                let kv = paged_kv(pv, stored);
                if let Some(epi) = epilogue.as_ref() {
                    let got = time(Op::Attention, &dev, || {
                        ab.kernel.0.forward_paged_gate_hadamard(
                            &ab.params,
                            &mask,
                            qs.clone(),
                            &kv,
                            s.pos0,
                            epi,
                            &kctx,
                        )
                    })?;
                    if let Some((gated, xt)) = got {
                        fused_out = Some((gated, xt));
                        break;
                    }
                }
                time(Op::Attention, &dev, || {
                    ab.kernel
                        .0
                        .forward_paged(&ab.params, &mask, qs, &kv, s.pos0, &kctx)
                })?
            }
            (mode, _) => {
                let cells = px.pass.kv_cells;
                let inputs = profile_inputs(qs, &*layer, len, s.pos0, mode, cells)?;
                time(Op::Attention, &dev, || {
                    ab.kernel.0.forward(&ab.params, &mask, inputs, &kctx)
                })?
            }
        };
        outs.push(o.swap_dims(1, 2).reshape([n, nh * hd]));
    }
    put_kv_version(&mut px, append)?;
    if let Some(fused) = fused_out {
        return output.write_transformed(&mut px, step.root, fused);
    }
    let attn = step.join(&mut px, outs, keep)?;
    if !ab.gated {
        return output.write(&mut px, step.root, attn);
    }
    if let Some(args) = output.hadamard(&px.pass) {
        let fused = time(Op::Other, &dev, || {
            konyok_ops::tensor::gate_hadamard(&attn, &projected, hd, 2 * hd, hd, &args)
        })?;
        if let Some(rows) = fused {
            return output.write_transformed(&mut px, step.root, rows);
        }
    }
    let gated = if px.pass.ops.mode == OpsMode::Tensor {
        time(Op::Other, &dev, || {
            konyok_ops::tensor::sigmoid_gate(attn, projected, hd, 2 * hd, hd)
        })?
    } else {
        composed_gate(&px.pass.ops, attn, projected, hd)?
    };
    step.finish_gated(&mut px, &output, keep.then_some(m), gated)
}
