// SPDX-License-Identifier: Apache-2.0

//! Task DY4 (H), konyok-m2b §5 (line numbers at `4c1df10`): ← `stack` `dy:lib.rs:1048–1060`
//! (`konyok_ops::tensor::ngpt_residual`, tap `l_out` with the root's layer); prepare ← `679–683`
//! (`alpha = |s · mul|` from the lerp's weight); on `seams::NgptResParts` (`renorm` for
//! `f_ngpt_res_end`, the loop end's extra norm).
//!

use crate::eager::cx::{bound, loader, node, parts, text, weight};
use crate::eager::vals::Dyn;
use crate::f::shared::{declared_len, float_or, prepared};
use crate::seams;
use konyok_core::{Error, Result};
use konyok_ir::kernel::{LoadCx, Prep, Ran, RunCx};
use konyok_ir::{Match, SelectCx};

eager_kernels! {
    F_NGPT_RES = "f_ngpt_res", seams::P_NGPT_RES, 12, true, None;
    F_NGPT_RES_END = "f_ngpt_res_end", seams::P_NGPT_RES_END, 13, true, None;
}

/// Guard: every `l2_norm` has `mode: add`; `lerp.fn == abs`.
fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let add = |b: &str| {
        bound(m, b)
            .and_then(|id| node(cx.g, id))
            .is_ok_and(|n| matches!(text(&n.attrs, "mode"), Ok("add")))
    };
    let abs = bound(m, "alpha")
        .and_then(|id| node(cx.g, id))
        .is_ok_and(|n| matches!(text(&n.attrs, "fn"), Ok("abs")));
    abs && add("l_out") && add("a") && add("b") && (bound(m, "y").is_err() || add("y"))
}

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let lerp = node(g, bound(m, "alpha")?)?;
    let e = declared_len(lerp, "s");
    let wi = weight(lerp, "s")?
        .ok_or_else(|| Error::Format("f_ngpt_res: the lerp has no weight `s`".into()))?;
    let factor = float_or(&lerp.attrs, "mul", 1.0)?;
    let dev = loader(ld)?.device.clone();
    let alpha = loader(ld)?.vec1(wi, e)?.mul_scalar(factor as f32).abs();
    let embd = seams::l2_norm_block(e, &dev)?;
    let renorm = bound(m, "y").is_ok();
    Ok(Prep(Box::new(seams::NgptResParts {
        alpha,
        embd,
        renorm,
    })))
}

fn run(_k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let block: &seams::NgptResParts = prepared(p, "f_ngpt_res")?;
    let g = cx.g;
    let root = node(g, m.root)?;
    let xn = node(g, bound(m, "a")?)?;
    let fnode = node(g, bound(m, "b")?)?;
    let mut px = parts(cx)?;
    let x = px.input(xn, 0)?.a2()?;
    let f = px.input(fnode, 0)?.a2()?;
    let y = konyok_ops::tensor::ngpt_residual(
        x,
        f,
        block.alpha.clone(),
        block.embd.weight().clone(),
        block.embd.eps(),
        block.renorm,
    )?;
    px.tap("l_out", root.layer, &y)?;
    px.output(root, 0, Dyn::A2(y))?;
    Ok(Ran::Done)
}
