// SPDX-License-Identifier: Apache-2.0

//! Task K12 (H), template T-K (line numbers in `plugins/konyok-model-qwen35/src/` at `4c1df10`):
//! `route` (`fn: softmax`, `k`, `renorm`, `scale`) → `konyok_quant` `moe::route` on CubeCL devices,
//! else `route_host` (`moe.rs:454–499` moves here, `pub`). Output `Dyn::Sel`.
//!
//! Replace the `not_yet` bodies of `prepare` and `run` so that `cargo test -p konyok-exec --test
//! k_route` passes; the declarations and `guard` stay. Work through `crate::eager::cx::{parts,
//! loader}`.

use crate::eager::prelude::*;
use crate::eager::vals::Sel;
use konyok_ops::tensor::to_host;

eager_kernels! {
    K_ROUTE = "k_route", single("route", 1), 0, false, None;
}

fn guard(_k: &K, m: &Match, context: &SelectCx<'_>) -> bool {
    node(context.g, m.root).is_ok_and(is_plain_softmax)
}

/// Whether the router is a softmax over the logits alone. The kernels and launchers here know no
/// other `fn` and no `bias`.
pub(crate) fn is_plain_softmax(router: &konyok_ir::ty::Node) -> bool {
    let softmax = router.attrs.get("fn").is_none() || text(&router.attrs, "fn").is_ok_and(|f| f == "softmax");
    softmax && router.w.iter().all(Option::is_none)
}

/// The attrs of a `route` node.
struct Args {
    k: usize,
    norm: bool,
    scale: f32,
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let a = &node(ld.g, m.root)?.attrs;
    let f = if a.get("fn").is_some() {
        text(a, "fn")?
    } else {
        "softmax"
    };
    if f != "softmax" {
        return Err(Error::Unsupported(format!(
            "route: fn {f:?} (the eager router is softmax)"
        )));
    }
    let norm = matches!(a.get("renorm"), Some(AttrVal::Val(Val::Bool(true))));
    let scale = if a.get("scale").is_some() {
        float(a, "scale")? as f32
    } else {
        1.0
    };
    Ok(Prep(Box::new(Args {
        k: int(a, "k")? as usize,
        norm,
        scale,
    })))
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let a =
        p.0.downcast_ref::<Args>()
            .ok_or_else(|| Error::Internal("route: prep of another kernel".into()))?;
    let mut pa = parts(cx)?;
    let n = node(pa.g, m.root)?;
    let logits = pa.input(n, 0)?.a2()?;
    let [t, e] = logits.dims();
    let sel = match cube_route(&logits, a)? {
        Some(sel) => sel,
        None => {
            let (ids, wts) = route_host(&to_host(logits.clone())?, e, a.k, a.norm, a.scale)?;
            Sel {
                k: a.k,
                ids: ids.into_iter().map(|i| i as u32).collect(),
                w: Tensor::from_data(TensorData::new(wts, [t, a.k]), &logits.device()),
            }
        }
    };
    pa.output(n, 0, Dyn::Sel(sel))?;
    Ok(Ran::Done)
}

konyok_backend::with_cube! {
    use konyok_ops::tensor::is_cube_device;
    use konyok_quant::cube::moe;

    /// `moe::route` on a CubeCL device (`None`: not that device, or the router declines).
    fn cube_route(logits: &Tensor<2>, a: &Args) -> Result<Option<Sel>> {
        if !is_cube_device(&logits.device()) {
            return Ok(None);
        }
        let Some(r) = moe::route(logits, a.k, a.norm, a.scale)? else {
            return Ok(None);
        };
        let ids = r
            .ids
            .into_data()
            .try_into_vec::<i32>()
            .map_err(|er| Error::Backend(format!("route ids: {er:?}")))?;
        Ok(Some(Sel {
            k: a.k,
            ids: ids.into_iter().map(|i| i as u32).collect(),
            w: r.weights,
        }))
    }
}

konyok_backend::without_cube! {
    fn cube_route(_logits: &Tensor<2>, _a: &Args) -> Result<Option<Sel>> {
        Ok(None)
    }
}

/// Softmax → top-k (largest first, lowest id on ties) → weights (renormalised when `norm`, the
/// sum clamped at 6.103515625e-5; scaled when `scale` is neither 0 nor 1), per token of `logits`
/// (`[T, E]` row-major). Returns `(ids [T·k], weights [T·k])`.
pub fn route_host(
    logits: &[f32],
    e: usize,
    k: usize,
    norm: bool,
    scale: f32,
) -> Result<(Vec<usize>, Vec<f32>)> {
    if e == 0 || k == 0 || k > e || !logits.len().is_multiple_of(e) {
        return Err(Error::InvalidInput(format!(
            "moe route: {} logits, {e} experts, top {k}",
            logits.len()
        )));
    }
    let t = logits.len() / e;
    let mut ids = Vec::with_capacity(t * k);
    let mut wts = Vec::with_capacity(t * k);
    for row in logits.chunks(e) {
        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut p: Vec<f32> = row.iter().map(|&v| (v - m).exp()).collect();
        let s: f32 = p.iter().sum();
        let inv = 1.0 / s;
        for v in &mut p {
            *v *= inv;
        }
        let mut idx: Vec<usize> = (0..e).collect();
        idx.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
        let sel = &idx[..k];
        let sum: f32 = sel.iter().map(|&i| p[i]).sum();
        for &i in sel {
            let mut w = p[i];
            if norm {
                w /= sum.max(6.103_515_6e-5);
            }
            if scale != 0.0 && scale != 1.0 {
                w *= scale;
            }
            ids.push(i);
            wts.push(w);
        }
    }
    Ok((ids, wts))
}
