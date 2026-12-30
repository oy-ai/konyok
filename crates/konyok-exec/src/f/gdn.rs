// SPDX-License-Identifier: Apache-2.0

//! Task F06 (H), template T-F (line numbers at `4c1df10`): `layers.rs:734–835` (`GdnBlock::forward`
//! up to the mixer) on `seams::GdnParts`; the rest is `GdnParts::{mix, out, decode_fused}`
//! (F07–F09).
//!
//! Move the cited lines unchanged behind `prepare` (build the seam struct of `crate::seams` from
//! the match: `cx::bound(m, "<bind>")`, `cx::weight`, `Loader`) and `run` (`cx::parts`; the moved
//! code takes `&mut parts.pass`). The moved `tap(..)` calls have no `TapFn` here (F02, F14): the
//! step and the closure it hands `mix`/`out` write the tapped values under their nodes, so
//! `eager::run` taps them in node order; the plain path runs whenever a tap is attached.
//! `guard` as its doc says; the declarations stay. Accept: `cargo test -p konyok-exec --test tiny_diff
//! -- qwen35`.

use crate::eager::cx::{bound, cache_slot, int, loader, memo_key, node, parts};
use crate::eager::vals::Dyn;
use crate::f::shared::{Projection, computes, float_or, prepared, refuse_bias, slot_weight};
use crate::seams;
use burn::tensor::Tensor;
use konyok_core::{Error, Result};
use konyok_gdn::{GateGemv, GdnShape, select_gdn, select_short_conv};
use konyok_graph::{Linear, MemoKey};
use konyok_ir::kernel::{LoadCx, Prep, Ran, RunCx};
use konyok_ir::{Match, SelectCx};

eager_kernels! {
    F_GDN = "f_gdn", seams::P_GDN, 10, true, Some("wqkv");
}

/// Guard: the convolution and the output gate use SiLU, the one activation the fused kernels
/// compute; other graphs keep one step per node.
fn guard(_kernel: &K, found: &Match, select: &SelectCx<'_>) -> bool {
    computes(select.g, found, "conv", "act", "silu")
        && computes(select.g, found, "gate", "fn", "silu")
}

/// `layers.rs::GdnBlock`'s load (the plugin's `model.rs`): the five linears, the conv weight,
/// `dt_bias` and `a`, the gated norm's weight and the two kernels (`kernel_force`: `gdn`,
/// `short_conv`).
fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let g = ld.g;
    refuse_bias(
        "f_gdn",
        g,
        m,
        &["wqkv", "wgate", "wbeta", "walpha", "ssm_out"],
    )?;
    let index_of = |bind: &str, slot: &str| slot_weight("f_gdn", g, m, bind, slot);
    let (gdn_n, conv_n) = (node(g, bound(m, "gdn")?)?, node(g, bound(m, "conv")?)?);
    let shape = GdnShape {
        d_state: int(&gdn_n.attrs, "d")? as usize,
        n_k_heads: int(&gdn_n.attrs, "k_heads")? as usize,
        n_v_heads: int(&gdn_n.attrs, "v_heads")? as usize,
        d_conv: int(&conv_n.attrs, "taps")? as usize,
    };
    let (ch, nv) = (shape.conv_channels(), shape.n_v_heads);
    let eps = float_or(&gdn_n.attrs, "eps", 1e-6)? as f32;
    let l = loader(ld)?;
    let (dt, a) = (
        l.vec1(index_of("gdn", "dt")?, nv)?,
        l.vec1(index_of("gdn", "a")?, nv)?,
    );
    Ok(Prep(Box::new(seams::GdnParts {
        wqkv: l.linear(index_of("wqkv", "w")?)?,
        wgate: l.linear(index_of("wgate", "w")?)?,
        wbeta: l.linear(index_of("wbeta", "w")?)?,
        walpha: l.linear(index_of("walpha", "w")?)?,
        ssm_out: l.linear(index_of("ssm_out", "w")?)?,
        conv_w: l
            .vec1(index_of("conv", "k")?, ch * shape.d_conv)?
            .reshape([ch, shape.d_conv]),
        dt_bias: dt,
        a,
        ssm_norm: l.norm(index_of("ssm_norm", "g")?, shape.d_state)?,
        shape,
        gdn: seams::Kernel(select_gdn(
            &l.kctx,
            l.kernel_force.get("gdn").map(String::as_str),
        )?),
        conv: seams::Kernel(select_short_conv(
            &l.kctx,
            l.kernel_force.get("short_conv").map(String::as_str),
        )?),
        eps,
    })))
}

/// `layers.rs:734–835` (`GdnBlock::forward` up to the mixer): the four projections (one launch
/// where the kernel can, the plain-gate GEMV of a pure decode inside it), their taps and the fused
/// decode; the mixer and the gated norm are [`GdnParts::mix`] and [`GdnParts::out`] (F07, F08).
/// `slot` is the state's layer ([`cache_slot`]); the projections memoise the block input
/// ([`memo_key`], the eager convention), `ssm_out` keeps the plugin's `("ssm_out_in", slot)` key
/// (`decode_fused` memoises the fused Hadamard input under it).
fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let gdn: &seams::GdnParts = prepared(p, "f_gdn")?;
    let g = cx.g;
    let root = node(g, m.root)?;
    let (wqkv_n, wgate_n, wbeta_n, walpha_n) = (
        node(g, bound(m, "wqkv")?)?,
        node(g, bound(m, "wgate")?)?,
        node(g, bound(m, "wbeta")?)?,
        node(g, bound(m, "walpha")?)?,
    );
    let (conv_n, gate_n) = (node(g, bound(m, "conv")?)?, node(g, bound(m, "gate")?)?);
    let slot = cache_slot(g, node(g, bound(m, "gdn")?)?)?;
    let out_key = MemoKey::new(slot, "ssm_out_in");
    let keep = cx.tap.is_some();
    let mut px = parts(cx)?;
    px.pass.tapping |= keep;
    let output = Projection {
        linear: &gdn.ssm_out,
        adapters: px.pass.adapters,
        key: out_key,
    };
    let x = px.input(wqkv_n, 0)?.a2()?;
    let key = memo_key(wqkv_n.ins[0]);
    let gates_in_gdn = if !px.pass.tapping
        && px.pass.seqs.iter().all(|s| s.rows.len() == 1)
        && !konyok_ops::knobs::run::get().gdn_gates_gemv
        && let (Some((wa, da, ka)), Some((wb, db, kb))) = (
            gdn.walpha.plain_device_weight(px.pass.adapters),
            gdn.wbeta.plain_device_weight(px.pass.adapters),
        )
        && da == db
        && ka == kb
    {
        Some(GateGemv {
            x: x.clone(),
            w_alpha: wa,
            w_beta: wb,
            dtype: da,
            k: ka,
        })
    } else {
        None
    };
    let (qkv, z, beta, alpha) = if let Some(gg) = gates_in_gdn {
        let [qkv, z]: [Tensor<2>; 2] = Linear::forward_many(
            &[gdn.wqkv.as_ref(), gdn.wgate.as_ref()],
            x.clone(),
            px.pass.adapters,
            px.pass.memo,
            key,
        )?
        .try_into()
        .map_err(|_| Error::Internal("gdn: forward_many arity".into()))?;
        if let Some(fused) =
            gdn.decode_fused(&qkv, &z, seams::GateSrc::Gemv(&gg), &mut px.pass, slot)?
        {
            return output.write(&mut px, root, fused);
        }
        let [beta, alpha]: [Tensor<2>; 2] = Linear::forward_many(
            &[gdn.wbeta.as_ref(), gdn.walpha.as_ref()],
            x,
            px.pass.adapters,
            px.pass.memo,
            key,
        )?
        .try_into()
        .map_err(|_| Error::Internal("gdn: forward_many arity".into()))?;
        (qkv, z, beta, alpha)
    } else {
        let (mixed, gates) = Linear::forward_many_plain(
            &[gdn.wqkv.as_ref(), gdn.wgate.as_ref()],
            &[gdn.wbeta.as_ref(), gdn.walpha.as_ref()],
            x,
            px.pass.adapters,
            px.pass.memo,
            key,
        )?;
        let [qkv, z]: [Tensor<2>; 2] = mixed
            .try_into()
            .map_err(|_| Error::Internal("gdn: forward_many arity".into()))?;
        let [beta, alpha]: [Tensor<2>; 2] = gates
            .try_into()
            .map_err(|_| Error::Internal("gdn: forward_many_plain arity".into()))?;
        (qkv, z, beta, alpha)
    };
    if keep {
        px.output(wqkv_n, 0, Dyn::A2(qkv.clone()))?;
        px.output(wgate_n, 0, Dyn::A2(z.clone()))?;
        px.output(wbeta_n, 0, Dyn::A2(beta.clone()))?;
        px.output(walpha_n, 0, Dyn::A2(alpha.clone()))?;
    }
    if let Some(fused) = gdn.decode_fused(
        &qkv,
        &z,
        seams::GateSrc::Raw(&alpha, &beta),
        &mut px.pass,
        slot,
    )? {
        return output.write(&mut px, root, fused);
    }
    let conv_v = *conv_n
        .outs
        .first()
        .ok_or_else(|| Error::Internal("f_gdn: no output".into()))?;
    let gate_v = *gate_n
        .outs
        .first()
        .ok_or_else(|| Error::Internal("f_gdn: no output".into()))?;
    let vals = &mut px.vals;
    let mut tap = |name: &str, t: &Tensor<2>| -> Result<()> {
        let v = match name {
            "conv_output_silu" => conv_v,
            "final_output" => gate_v,
            _ => return Err(Error::Internal(format!("f_gdn: tap {name:?}"))),
        };
        let s = vals
            .get_mut(v as usize)
            .ok_or_else(|| Error::Internal(format!("value %{v} out of range")))?;
        *s = Some(Dyn::A2(t.clone()));
        Ok(())
    };
    let o = gdn.mix(&qkv, &alpha, &beta, &mut px.pass, slot, &mut tap)?;
    let y = gdn.out(o, z, &mut px.pass, slot, &mut tap)?;
    px.output(root, 0, Dyn::A2(y))?;
    Ok(Ran::Done)
}
