// SPDX-License-Identifier: Apache-2.0

//! Task GM9 (H), konyok-m2b §5 (line numbers at `4c1df10`): ← `logits` `g4:lib.rs:1177–1195`; prepare ← `864–870`; on
//! `seams::CappedHeadParts`.
//!
//! Move the cited lines unchanged behind `prepare` and `run`, as the M2a lifts (template T-F).

use crate::eager::cx::{bound, float, loader, node, parts, weight};
use crate::eager::vals::Dyn;
use crate::f::shared::{constant_width, float_or, prepared};
use crate::seams;
use konyok_core::{Error, Result};
use konyok_graph::{MemoKey, RmsNorm};
use konyok_ir::kernel::{LoadCx, Prep, Ran, RunCx};
use konyok_ir::{Match, SelectCx};

eager_kernels! {
    F_CAPPED_HEAD = "f_capped_head", seams::P_CAPPED_HEAD, 25, true, Some("output");
}

/// Guard: `softcap.cap > 0`.
fn guard(k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let _ = k;
    node(cx.g, m.root).is_ok_and(|n| float(&n.attrs, "cap").is_ok_and(|c| c > 0.0))
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let cap = float(&node(ld.g, m.root)?.attrs, "cap")? as f32;
    let nn = node(ld.g, bound(m, "output_norm")?)?;
    let eps = float_or(&nn.attrs, "eps", 1e-6)? as f32;
    let width = constant_width(ld.g, nn.ins.first())
        .ok_or_else(|| Error::Internal("f_capped_head: no constant width".into()))?;
    let gi = weight(nn, "g")?
        .ok_or_else(|| Error::Internal("f_capped_head: `output_norm` unbound".into()))?;
    let ln = node(ld.g, bound(m, "output")?)?;
    let wi = weight(ln, "w")?
        .ok_or_else(|| Error::Internal("f_capped_head: `output` unbound".into()))?;
    let l = loader(ld)?;
    Ok(Prep(Box::new(seams::CappedHeadParts {
        output_norm: RmsNorm::new(l.vec1(gi, width)?, f64::from(eps))?,
        output: l.linear(wi)?,
        cap,
    })))
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let head: &seams::CappedHeadParts = prepared(p, "f_capped_head")?;
    let mut pa = parts(cx)?;
    let n = node(pa.g, m.root)?;
    let xs = pa.get(node(pa.g, bound(m, "output_norm")?)?.ins[0])?.a2()?;
    let ad = pa.adapters_for(xs.dims()[0]).to_vec();
    let y = head.output.forward(
        head.output_norm.forward(xs)?,
        &ad,
        pa.pass.memo,
        MemoKey::new(usize::MAX, "result_norm"),
    )?;
    let c = head.cap;
    let y = y.div_scalar(c).tanh().mul_scalar(c);
    pa.output(n, 0, Dyn::A2(y))?;
    Ok(Ran::Done)
}
