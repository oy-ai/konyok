// SPDX-License-Identifier: Apache-2.0

//! Task F02 (H), template T-F (line numbers at `4c1df10`): `layers.rs:141–216` (`Ffn::forward` on
//! `seams::FfnParts`).
//!
//! Move the cited lines unchanged behind `prepare` (build the seam struct of `crate::seams` from
//! the match: `cx::bound(m, "<bind>")`, `cx::weight`, `Loader`) and `run` (`cx::parts`; the moved
//! code takes `&mut parts.pass`). Its three `tap(..)` calls have no `TapFn` here: a lifted kernel
//! returns the intermediates they named and [`crate::eager::run`] taps the nodes of the match from
//! the graph (`crate::taps` names them), so the plain path runs whenever a tap is attached.
//! `guard` as its doc says; the declarations stay. Accept: `cargo test -p konyok-exec --test tiny_diff
//! -- qwen3`.

use crate::eager::cx::{Pass, bound, loader, memo_key, node, parts, text};
use crate::eager::vals::Dyn;
use crate::f::shared::{bound_node, prepared, prologue, refuse_bias, slot_weight};
use crate::seams::{self, FfnParts};
use burn::tensor::Tensor;
use konyok_core::{Error, Result};
use konyok_graph::{Linear, MemoKey};
use konyok_ir::{
    Match, SelectCx,
    kernel::{LoadCx, Prep, Ran, RunCx},
    ty::Node,
};
use konyok_mdf::resolved::{AttrVal, Val};
use konyok_ops::profile::Op;

eager_kernels! {
    F_FFN = "f_ffn", seams::P_FFN, 10, true, Some("up");
}

/// Guard: `glu.fn == swiglu` (the moved code's SwiGLU is `LightOps::swiglu`) and no clamp
/// (`k_glu` declines a clamped SwiGLU too: M4 owns one); the fused paths pick themselves, in
/// [`prologue`].
fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    bound_node(cx.g, m, "glu").is_ok_and(plain_swiglu)
}

/// `glu` node `n` is `fn: swiglu` with no active `clamp` (> 1e-6; the brick's convention).
pub(crate) fn plain_swiglu(n: &Node) -> bool {
    let clamped = match n.attrs.get("clamp") {
        Some(AttrVal::Val(Val::Float(v))) => *v as f32 > 1e-6,
        Some(AttrVal::Val(Val::Int(v))) => *v as f32 > 1e-6,
        Some(_) => true,
        None => false,
    };
    !clamped && text(&n.attrs, "fn").is_ok_and(|f| f == "swiglu")
}

/// The three linears of the FFN, from the loader (so a weight shared with another kernel is the
/// same `Linear`; a bound bias is not a field of [`FfnParts`], as in `k_linear`).
fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let g = ld.g;
    refuse_bias("f_ffn", g, m, &["gate", "up", "down"])?;
    let index_of = |bind: &str| slot_weight("f_ffn", g, m, bind, "w");
    let l = loader(ld)?;
    Ok(Prep(Box::new(FfnParts {
        gate: l.linear(index_of("gate")?)?,
        up: l.linear(index_of("up")?)?,
        down: l.linear(index_of("down")?)?,
    })))
}

/// What [`ffn`] hands back: the intermediates its paths materialise (`up` and `gate` are `None`
/// where one kernel computed both GEMVs and the SwiGLU), then the FFN's output.
type Out = (Option<Tensor<2>>, Option<Tensor<2>>, Tensor<2>, Tensor<2>);

/// `layers.rs:141–216` (`Ffn::forward`): the cited lines unchanged but for `self` being the seam
/// `p` (`self.down` is the local `down`) and the memo keys being the input values' ([`memo_key`], the eager convention that linears
/// reading one value share one transform) instead of `(slot, "ffn_in")` and
/// `(slot, "ffn_down_in")`. The `tap(..)` calls are the returned intermediates (see the docs).
fn ffn(
    p: &FfnParts,
    x: Tensor<2>,
    pass: &mut Pass<'_, '_>,
    key: MemoKey,
    down_key: MemoKey,
) -> Result<Out> {
    let down = p.down.as_ref();
    if down.device_hadamard().is_none()
        && prologue(pass)
        && x.dims()[0] == 1
        && let Some(mid) =
            Linear::forward_swiglu(p.up.as_ref(), p.gate.as_ref(), x.clone(), pass.adapters)?
    {
        let y = down.forward(mid.clone(), pass.adapters, pass.memo, down_key)?;
        return Ok((None, None, mid, y));
    }
    let [up, gate]: [Tensor<2>; 2] = Linear::forward_many(
        &[p.up.as_ref(), p.gate.as_ref()],
        x,
        pass.adapters,
        pass.memo,
        key,
    )?
    .try_into()
    .map_err(|_| Error::Internal("ffn: forward_many arity".into()))?;
    let fused = match down
        .device_hadamard_for(gate.dims()[0], pass.adapters)
        .filter(|_| prologue(pass))
    {
        Some(h) => konyok_ops::profile::time(Op::Other, &gate.device(), || {
            konyok_ops::tensor::swiglu_hadamard(&gate, &up, &h)
        })?,
        None => None,
    };
    let mid = match fused {
        Some((mid, xt)) => {
            down.memoize_input(pass.memo, down_key, xt)?;
            mid
        }
        None => konyok_ops::profile::time(Op::Other, &gate.device(), || {
            pass.ops.swiglu(gate.clone(), up.clone())
        })?,
    };
    let y = down.forward(mid.clone(), pass.adapters, pass.memo, down_key)?;
    Ok((Some(up), Some(gate), mid, y))
}

/// The step: the FFN of one layer. The values of `gate`, `up` and `glu` go into the graph only
/// when a tap is attached — nothing else reads them, and the fused paths may not materialise
/// `gate` and `up` at all (`eager::run` reads every node of the match back when it taps).
fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let block: &FfnParts = prepared(p, "f_ffn")?;
    let g = cx.g;
    let (root, gate_n, up_n, glu_n) = (
        node(g, m.root)?,
        node(g, bound(m, "gate")?)?,
        node(g, bound(m, "up")?)?,
        node(g, bound(m, "glu")?)?,
    );
    let keep = cx.tap.is_some();
    let mut px = parts(cx)?;
    px.pass.tapping |= keep;
    let x = px.input(gate_n, 0)?.a2()?;
    let (up, gate, mid, y) = ffn(
        block,
        x,
        &mut px.pass,
        memo_key(gate_n.ins[0]),
        memo_key(glu_n.outs[0]),
    )?;
    if keep {
        for (n, t) in [(gate_n, gate), (up_n, up), (glu_n, Some(mid))] {
            if let Some(t) = t {
                px.output(n, 0, Dyn::A2(t))?;
            }
        }
    }
    px.output(root, 0, Dyn::A2(y))?;
    Ok(Ran::Done)
}
