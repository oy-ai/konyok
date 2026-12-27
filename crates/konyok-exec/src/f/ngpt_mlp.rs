// SPDX-License-Identifier: Apache-2.0

//! Task DY3 (H), konyok-m2b §5 (line numbers at `4c1df10`): ← `mlp` `dy:lib.rs:969–1006`; prepare ← `684–696`; on `seams::NgptMlpParts`.
//!
//! Move the cited lines unchanged behind `prepare` and `run`, as the M2a lifts (template T-F).

use crate::eager::cx::{Pass, bound, float, loader, node, parts, text};
use crate::eager::vals::Dyn;
use crate::f::shared::{declared_len, prepared, slot_weight};
use crate::seams::{self, NgptMlpParts};
use burn::tensor::{Tensor, TensorData};
use konyok_core::{Error, Result};
use konyok_graph::{Linear, MemoKey, RmsNorm};
use konyok_ir::kernel::{LoadCx, Prep, Ran, RunCx};
use konyok_ir::{Match, SelectCx};

eager_kernels! {
    F_NGPT_MLP = "f_ngpt_mlp", seams::P_NGPT_MLP, 12, true, Some("gate");
}

/// Guard: `glu.fn == swiglu`, `l2_norm.mode == add`.
fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let attr = |b: &str, a: &str, v: &str| {
        bound(m, b)
            .and_then(|i| node(cx.g, i))
            .is_ok_and(|n| text(&n.attrs, a).is_ok_and(|t| t == v))
    };
    attr("glu", "fn", "swiglu") && attr("norm", "mode", "add")
}

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let index_of = |bind: &str, slot: &str| slot_weight("ngpt_mlp", g, m, bind, slot);
    let l = loader(ld)?;
    let gate = l.linear(index_of("gate", "w")?)?;
    let up = l.linear(index_of("up", "w")?)?;
    let down = l.linear(index_of("down", "w")?)?;
    let mut scale = |b: &str| -> Result<Tensor<1>> {
        let n = node(g, bound(m, b)?)?;
        let values = l.vec1(index_of(b, "s")?, declared_len(n, "s"))?;
        Ok(values.mul_scalar(float(&n.attrs, "mul")? as f32))
    };
    let gate_scale = scale("gate_scale")?;
    let up_scale = scale("up_scale")?;
    let n = gate_scale.dims()[0];
    let nf = n as f32;
    let eps = float(&node(g, bound(m, "norm")?)?.attrs, "eps")? as f32;
    let w = Tensor::from_data(TensorData::new(vec![1.0 / nf.sqrt(); n], [n]), &l.device);
    let ff = RmsNorm::new(w, f64::from(eps / nf))?;
    Ok(Prep(Box::new(NgptMlpParts {
        gate,
        up,
        down,
        gate_scale,
        up_scale,
        ff,
    })))
}

/// `Dory::mlp` (`dy:lib.rs:969–1006`) on the seam: `self.norms.ff` is `p.ff`.
fn mlp(x: Tensor<2>, p: &NgptMlpParts, pass: &mut Pass<'_, '_>, slot: usize) -> Result<Tensor<2>> {
    let NgptMlpParts {
        gate,
        up,
        down,
        gate_scale,
        up_scale,
        ff,
    } = p;
    let key = MemoKey::new(slot, "ffn_in");
    let [g, u]: [Tensor<2>; 2] = Linear::forward_many(
        &[gate.as_ref(), up.as_ref()],
        x,
        pass.adapters,
        pass.memo,
        key,
    )?
    .try_into()
    .map_err(|_| Error::Internal("dory: gate/up projections".into()))?;
    let h = konyok_ops::tensor::glu_norm(
        g,
        gate_scale.clone(),
        u,
        Some(up_scale.clone()),
        ff.weight().clone(),
        ff.eps(),
        false,
    )?;
    down.forward(
        h,
        pass.adapters,
        pass.memo,
        MemoKey::new(slot, "ffn_down_in"),
    )
}

fn run(_k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let block: &NgptMlpParts = prepared(p, "ngpt_mlp")?;
    let g = cx.g;
    let (root, gate) = (node(g, m.root)?, node(g, bound(m, "gate")?)?);
    let mut px = parts(cx)?;
    let x = px.input(gate, 0)?.a2()?;
    let y = mlp(x, block, &mut px.pass, m.root as usize)?;
    px.output(root, 0, Dyn::A2(y))?;
    Ok(Ran::Done)
}
