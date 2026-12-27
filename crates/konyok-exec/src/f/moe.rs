// SPDX-License-Identifier: Apache-2.0

//! Task F10 (H), template T-F (line numbers at `4c1df10`): `moe.rs:179–221` (`MoeFfn::forward`) on
//! `seams::MoeParts`; its last fallback (the host reference) returns `Ran::Declined`: the reference
//! path is K12–K14.
//!
//! Move the cited lines unchanged behind `prepare` (build the seam struct of `crate::seams` from
//! the match: `cx::bound(m, "<bind>")`, `cx::weight`, `Loader`) and `run` (`cx::parts`; the moved
//! code takes `&mut parts.pass`; its `tap(..)` calls go to `Parts::tap` with the root's layer).
//! `guard` as its doc says; the declarations stay. Accept: `cargo test -p konyok-exec --test tiny_diff
//! -- qwen35moe`.

use crate::eager::cx::{Pass, bound, int, loader, memo_key, node, parts, text};
use crate::eager::vals::Dyn;
use crate::f::ffn::plain_swiglu;
use crate::f::shared::{bound_node, flag, float_or, prepared, refuse_bias, slot_weight};
use crate::seams::{self, FfnParts, MoeParts};
use burn::tensor::Tensor;
use konyok_core::{Error, Result};
use konyok_graph::{Linear, MemoKey};
use konyok_ir::kernel::{LoadCx, Prep, Ran, RunCx};
use konyok_ir::{Match, SelectCx};
use konyok_ops::profile::Op;

eager_kernels! {
    F_MOE_SHARED = "f_moe_shared", seams::P_MOE_SHARED, 10, true, Some("router");
    F_MOE = "f_moe", seams::P_MOE, 10, true, Some("router");
}

/// Guard: the route is `fn: softmax` (absent `fn` = softmax) without a bias; another router
/// (hy_v4's `sigmoid`, deepseek41's `sqrt_softplus`) stays with `k_route` (`guards_b`). The moved
/// code also assumes a plain SwiGLU in the experts and the shared expert (`moe.rs:251–352` at
/// `4c1df10`: `swiglu` launches, no clamp) and a sigmoid shared-expert gate (`moe.rs:447`), so
/// every bound `glu` is `fn: swiglu` without an active `clamp` (as `f_ffn`'s guard) and
/// `f_moe_shared`'s `gate` is `fn: sigmoid`; anything else stays with the single-brick kernels.
fn guard(k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let at = |bind: &str| bound_node(cx.g, m, bind);
    let Ok(rt) = at("route") else {
        return false;
    };
    let softmax = crate::k::route::is_plain_softmax(rt);
    let shared = k.id != "f_moe_shared"
        || (at("sh_glu").is_ok_and(plain_swiglu)
            && at("sh_out").is_ok_and(|n| text(&n.attrs, "fn").is_ok_and(|f| f == "sigmoid")));
    softmax && at("glu").is_ok_and(plain_swiglu) && shared
}

konyok_backend::with_cube! {
    fn fused_here(mp: &MoeParts) -> bool {
        mp.up.dev.is_some() && mp.gate.dev.is_some() && mp.down.dev.is_some()
    }
}
konyok_backend::without_cube! {
    fn fused_here(_mp: &MoeParts) -> bool {
        false
    }
}

/// The router and the three expert banks (MOE_CORE's binds: `gate`/`up`/`down` are
/// `ffn_{gate,up,down}_exps`), the shared expert for `f_moe_shared`; the route's attrs are the
/// router's (`k`, `renorm`, `scale` — K12's convention).
fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let shared = k.id == "f_moe_shared";
    let linears: &[&str] = if shared {
        &["router", "sh_gate", "sh_up", "sh_down", "sh_gate_inp"]
    } else {
        &["router"]
    };
    refuse_bias("f_moe", g, m, linears)?;
    let index_of = |bind: &str, slot: &str| slot_weight("f_moe", g, m, bind, slot);
    let ra = &node(g, bound(m, "route")?)?.attrs;
    let l = loader(ld)?;
    let shared = if shared {
        Some((
            FfnParts {
                gate: l.linear(index_of("sh_gate", "w")?)?,
                up: l.linear(index_of("sh_up", "w")?)?,
                down: l.linear(index_of("sh_down", "w")?)?,
            },
            l.linear(index_of("sh_gate_inp", "w")?)?,
        ))
    } else {
        None
    };
    Ok(Prep(Box::new(MoeParts {
        router: l.linear(index_of("router", "w")?)?,
        up: l.bank(index_of("up", "bank")?)?,
        gate: l.bank(index_of("gate", "bank")?)?,
        down: l.bank(index_of("down", "bank")?)?,
        n_used: int(ra, "k")? as usize,
        norm_w: flag(ra, "renorm"),
        w_scale: float_or(ra, "scale", 1.0)? as f32,
        shared,
    })))
}

/// The shared expert `down(silu(gate(x)) · up(x))`: the plugin's `Ffn::forward` plain path
/// (`FfnParts` has no `forward`; F02's `ffn` is private to `f/ffn.rs`, the plain path is exact),
/// with its taps `ffn_up`, `ffn_gate`, `ffn_swiglu` (`layers.rs:195–214`).
fn shared_ffn(
    ffn: &FfnParts,
    x: Tensor<2>,
    pass: &mut Pass<'_, '_>,
    tap: &mut dyn FnMut(&str, &Tensor<2>) -> Result<()>,
    key: MemoKey,
    down_key: MemoKey,
) -> Result<Tensor<2>> {
    let [up, gate]: [Tensor<2>; 2] = Linear::forward_many(
        &[ffn.up.as_ref(), ffn.gate.as_ref()],
        x,
        pass.adapters,
        pass.memo,
        key,
    )?
    .try_into()
    .map_err(|_| Error::Internal("moe: forward_many arity".into()))?;
    tap("ffn_up", &up)?;
    tap("ffn_gate", &gate)?;
    let mid = konyok_ops::profile::time(Op::Other, &gate.device(), || {
        pass.ops.swiglu(gate.clone(), up.clone())
    })?;
    tap("ffn_swiglu", &mid)?;
    ffn.down.forward(mid, pass.adapters, pass.memo, down_key)
}

/// `moe.rs:179–221` (`MoeFfn::forward`): the cited lines but for `self` being the seam `mp`, the
/// memo keys being the input values' ([`memo_key`]) and the shared expert's `ffn.forward` being
/// [`shared_ffn`]. `None`: both fused paths declined — the host reference is K12–K14.
fn moe_forward(
    mp: &MoeParts,
    x: Tensor<2>,
    pass: &mut Pass<'_, '_>,
    tap: &mut dyn FnMut(&str, &Tensor<2>) -> Result<()>,
    key: MemoKey,
    sh_down_key: Option<MemoKey>,
) -> Result<Option<Tensor<2>>> {
    let (logits, g_logit) = match &mp.shared {
        Some((_, g)) => {
            let [l, gl]: [Tensor<2>; 2] = Linear::forward_many(
                &[mp.router.as_ref(), g.as_ref()],
                x.clone(),
                pass.adapters,
                pass.memo,
                key,
            )?
            .try_into()
            .map_err(|_| Error::Internal("moe: forward_many arity".into()))?;
            (l, Some(gl))
        }
        None => (
            Linear::forward(&mp.router, x.clone(), pass.adapters, pass.memo, key)?,
            None,
        ),
    };
    tap("ffn_moe_logits", &logits)?;
    if let Some(g) = &g_logit {
        tap("shared_expert_gate", g)?;
    }
    if let Some(out) = mp.forward_decode(&x, &logits, g_logit.as_ref(), pass, tap)? {
        return Ok(Some(out));
    }
    let shared = match (&mp.shared, g_logit) {
        (Some((ffn, _)), Some(gl)) => {
            let dk =
                sh_down_key.ok_or_else(|| Error::Internal("moe: shared expert pieces".into()))?;
            let s = shared_ffn(ffn, x.clone(), pass, tap, key, dk)?;
            tap("ffn_shexp", &s)?;
            Some((s, gl))
        }
        _ => None,
    };
    if let Some(out) = mp.forward_device(&x, &logits, shared.as_ref(), pass, tap)? {
        return Ok(Some(out));
    }
    Ok(None)
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let mp: &MoeParts = prepared(p, "f_moe")?;
    if !fused_here(mp) {
        return Ok(Ran::Declined);
    }
    let g = cx.g;
    let (root, router_n) = (node(g, m.root)?, node(g, bound(m, "router")?)?);
    let mut px = parts(cx)?;
    let x = px.input(router_n, 0)?.a2()?;
    let mut tap = |name: &str, t: &Tensor<2>| -> Result<()> {
        match px.tap.as_deref_mut() {
            Some(tp) => tp.tap(name, root.layer.map(|l| l as usize), t),
            None => Ok(()),
        }
    };
    let key = memo_key(router_n.ins[0]);
    let sh_down_key = if mp.shared.is_some() {
        Some(memo_key(node(g, bound(m, "sh_glu")?)?.outs[0]))
    } else {
        None
    };
    match moe_forward(mp, x, &mut px.pass, &mut tap, key, sh_down_key)? {
        Some(out) => {
            px.output(root, 0, Dyn::A2(out))?;
            Ok(Ran::Done)
        }
        None => Ok(Ran::Declined),
    }
}
