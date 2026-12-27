// SPDX-License-Identifier: Apache-2.0

//! Task K03 (H), template T-K (line numbers in `plugins/konyok-model-qwen35/src/` at `4c1df10`):
//! `rms_norm` → `LightOps::rms_norm` (weight `g` by `Loader::norm`; `over` = rows of that width:
//! reshape `[T·W/over, over]` and back), `l2_norm` → `LightOps::l2_norm`, `layer_norm` →
//! `konyok_graph::LayerNorm`. Output keeps the input's layout (`A2` / `A3`).
//!
//! Replace the `not_yet` bodies of `prepare` and `run` so that `cargo test -p konyok-exec --test
//! k_norm` passes; the declarations and `guard` stay. Work through `crate::eager::cx::{parts,
//! loader}`.

use crate::eager::prelude::*;
use crate::eager::lightops::NormWeight;
use konyok_graph::LayerNorm;
use konyok_ir::ty::{Dim, Graph, Node};

eager_kernels! {
    K_RMS_NORM = "k_rms_norm", single("rms_norm", 1), 0, false, None;
    K_LAYER_NORM = "k_layer_norm", single("layer_norm", 1), 0, false, None;
    K_L2_NORM = "k_l2_norm", single("l2_norm", 1), 0, false, None;
}

enum Op {
    Rms(Box<NormWeight>),
    Layer(Box<LayerNorm>),
    /// Group width; `mode: add` (`x / sqrt(Σx² + eps)`, nGPT) instead of the clamp.
    L2(usize, bool),
}

struct Pre {
    op: Op,
    eps: f32,
}

/// The group width: the attr `over`, else the input's last dim.
fn over(g: &Graph, n: &Node) -> Result<usize> {
    if n.attrs.get("over").is_some() {
        return Ok(int(&n.attrs, "over")? as usize);
    }
    match n
        .ins
        .first()
        .and_then(|&v| g.vals.get(v as usize))
        .and_then(|v| v.ty.dims.last())
    {
        Some(Dim::C(c)) => Ok(*c as usize),
        _ => Err(Error::Internal(format!("{}: no constant last dim", n.name))),
    }
}

/// Every norm and `l2_norm` mode (`clamp`, `add`; KX-norm) is implemented.
fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    node(cx.g, m.root).is_ok_and(|n| {
        n.attrs.get("mode").is_none() || matches!(text(&n.attrs, "mode"), Ok("clamp" | "add"))
    })
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let n = node(ld.g, m.root)?;
    let eps = if n.attrs.get("eps").is_some() {
        float(&n.attrs, "eps")? as f32
    } else {
        1e-6
    };
    let w = over(ld.g, n)?;
    let l = loader(ld)?;
    let op = match k.id {
        "k_l2_norm" => {
            let add = n.attrs.get("mode").is_some() && text(&n.attrs, "mode")? == "add";
            Op::L2(w, add)
        }
        "k_rms_norm" => Op::Rms(Box::new(match weight(n, "g")? {
            Some(wi) => l.norm(wi, w)?,
            None => NormWeight::new(vec![1.0; w], &l.device)?,
        })),
        _ => {
            let g = match weight(n, "g")? {
                Some(wi) => l.vec1(wi, w)?,
                None => Tensor::ones([w], &l.device),
            };
            let b = weight(n, "b")?.map(|wi| l.vec1(wi, w)).transpose()?;
            Op::Layer(Box::new(LayerNorm::new(g, b, f64::from(eps))?))
        }
    };
    Ok(Prep(Box::new(Pre { op, eps })))
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let pre =
        p.0.downcast_ref::<Pre>()
            .ok_or_else(|| Error::Internal("k_norm: foreign prep".into()))?;
    let mut pa = parts(cx)?;
    let n = node(pa.g, m.root)?;
    let x = pa.input(n, 0)?;
    let d3 = if let Dyn::A3(t) = x {
        Some(t.dims())
    } else {
        None
    };
    let x = x.a2()?;
    let [t, wd] = x.dims();
    let w = match &pre.op {
        Op::Rms(g) => g.width(),
        Op::Layer(l) => l.width(),
        Op::L2(w, _) => *w,
    };
    let x = x.reshape([t * wd / w, w]);
    let y = match &pre.op {
        Op::Rms(g) => pa.pass.ops.rms_norm(x, g, pre.eps)?,
        Op::L2(_, true) => l2_add(x, pre.eps)?,
        Op::L2(w, false) => pa.pass.ops.l2_norm(x, *w, pre.eps)?,
        Op::Layer(l) => l.forward(x)?,
    };
    let y = match d3 {
        Some(d) => Dyn::A3(y.reshape(d)),
        None => Dyn::A2(y.reshape([t, wd])),
    };
    pa.output(n, 0, y)?;
    Ok(Ran::Done)
}

/// `l2_norm` `mode: add` on rows of `x` (`[r, n]`, one group per row): `x / sqrt(Σx² + eps)`
/// (KX-norm, from mdf/KX-norm d75a2d2e).
fn l2_add(x: Tensor<2>, eps: f32) -> Result<Tensor<2>> {
    let [_, n] = x.dims();
    let dims = x.dims();
    let device = x.device();
    let mut v = konyok_ops::tensor::to_host(x)?;
    for row in v.chunks_mut(n) {
        let s = (row.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
        row.iter_mut().for_each(|x| *x /= s);
    }
    Ok(Tensor::from_data(TensorData::new(v, dims), &device))
}
