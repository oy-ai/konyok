// SPDX-License-Identifier: Apache-2.0

//! Task K04 (H), template T-K (line numbers in `plugins/konyok-model-qwen35/src/` at `4c1df10`): `act`
//! (`fn: silu | sigmoid`) → `LightOps::{silu, sigmoid}`, `gelu` / `gelu_tanh` →
//! `konyok_ops::tensor::{gelu_erf, gelu_tanh}` (V12-09, the vision towers), `relu_squared` →
//! `konyok_ops::tensor::relu_squared`; `glu` (`fn: swiglu`) →
//! `LightOps::swiglu(ins[0], ins[1])`, `geglu` / `geglu_tanh` → `konyok_ops::tensor::glu` (`GeluErf` /
//! `GeluTanh`, the brick's reference math; TDK, gemma4); `merged: true` (one input `[.., 2W]`, the
//! first half activated) is the one-input decl `k_glu1`; a `[T, K, W]` expert input stays
//! `[T, K, W]` (`linear_id` reads it per pick); `gate(a, g)` = `a · fn(g)`: `id` → `a * g`,
//! `sigmoid` → `a * ops.sigmoid(g)`, `silu` → `ops.swiglu(g, a)` (as `layers.rs:999`); a `[T, 1]`
//! gate broadcasts over `a`. `guard` (KX-act) refuses a `fn` that `run` does not implement and a
//! `clamp`ed glu.
//!
//! Replace the `not_yet` bodies of `prepare` and `run` so that `cargo test -p konyok-exec --test k_act`
//! passes; the declarations and `guard` stay. Work through `crate::eager::cx::{parts, loader}`.

use crate::eager::prelude::*;
use konyok_ops::tensor::Glu;

eager_kernels! {
    K_ACT = "k_act", single("act", 1), 0, false, None;
    K_GLU = "k_glu", single("glu", 2), 0, false, None;
    K_GLU1 = "k_glu1", single("glu", 1), 0, false, None;
    K_GATE = "k_gate", single("gate", 2), 0, false, None;
}

fn guard(k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let Ok(n) = node(cx.g, m.root) else {
        return false;
    };
    let lim = match n.attrs.get("clamp") {
        Some(AttrVal::Val(Val::Float(v))) => *v,
        Some(AttrVal::Val(Val::Int(v))) => *v as f64,
        Some(_) => return false,
        None => 0.0,
    };
    let ran: &[&str] = match n.op {
        "act" => &["silu", "sigmoid", "gelu", "gelu_tanh", "relu_squared"],
        "glu" => &["swiglu", "geglu", "geglu_tanh"],
        _ => &["id", "sigmoid", "silu"],
    };
    if !text(&n.attrs, "fn").is_ok_and(|f| ran.contains(&f)) {
        return false;
    }
    if n.op != "glu" {
        return true;
    }
    let merged = matches!(n.attrs.get("merged"), Some(AttrVal::Val(Val::Bool(true))));
    lim as f32 <= 1e-6 && merged == (k.id == "k_glu1")
}

/// A `[N, W]` or `[T, K, W]` activation as rows `[N·K, W]`, with the `(T, K)` to restore.
fn rows(v: &Dyn) -> Result<(Tensor<2>, Option<[usize; 2]>)> {
    Ok(match v {
        Dyn::A3(t) => {
            let [a, b, w] = t.dims();
            (t.clone().reshape([a * b, w]), Some([a, b]))
        }
        v => (v.a2()?, None),
    })
}

fn prepare(_k: &K, _m: &Match, _ld: &mut LoadCx<'_>) -> Result<Prep> {
    Ok(Prep(Box::new(())))
}

fn run(k: &K, m: &Match, _p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let g = cx.g;
    let n = node(g, m.root)?;
    let fun = text(&n.attrs, "fn")?;
    let mut px = parts(cx)?;
    let ops = px.pass.ops;
    if k.id != "k_act" && k.id != "k_gate" {
        let (x, shape) = rows(px.input(n, 0)?)?;
        let (g, u) = if k.id == "k_glu1" {
            let w = x.dims()[1];
            if w % 2 != 0 {
                return Err(Error::Internal(format!("glu: merged width {w} is odd")));
            }
            (x.clone().narrow(1, 0, w / 2), x.narrow(1, w / 2, w / 2))
        } else {
            (x, rows(px.input(n, 1)?)?.0)
        };
        let y = match fun {
            "swiglu" => ops.swiglu(g, u)?,
            "geglu" => konyok_ops::tensor::glu(Glu::GeluErf, g, u)?,
            "geglu_tanh" => konyok_ops::tensor::glu(Glu::GeluTanh, g, u)?,
            f => return Err(Error::Unsupported(format!("{}: fn {f:?}", k.id))),
        };
        let y = match shape {
            Some([a, b]) => {
                let w = y.dims()[1];
                Dyn::A3(y.reshape([a, b, w]))
            }
            None => Dyn::A2(y),
        };
        px.output(n, 0, y)?;
        return Ok(Ran::Done);
    }
    let x = px.input(n, 0)?.a2()?;
    let y = match (k.id, fun) {
        ("k_act", "silu") => ops.silu(x)?,
        ("k_act", "sigmoid") => ops.sigmoid(x)?,
        ("k_act", "gelu") => konyok_ops::tensor::gelu_erf(x),
        ("k_act", "gelu_tanh") => konyok_ops::tensor::gelu_tanh(x),
        ("k_act", "relu_squared") => konyok_ops::tensor::relu_squared(x),
        ("k_gate", "id" | "sigmoid" | "silu") => {
            let mut gt = px.input(n, 1)?.a2()?;
            if gt.dims()[1] == 1 {
                gt = gt.expand(x.dims());
            }
            match fun {
                "id" => x * gt,
                "silu" => ops.swiglu(gt, x)?,
                _ => x * ops.sigmoid(gt)?,
            }
        }
        (id, f) => return Err(Error::Unsupported(format!("{id}: fn {f:?}"))),
    };
    px.output(n, 0, Dyn::A2(y))?;
    Ok(Ran::Done)
}
