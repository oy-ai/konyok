// SPDX-License-Identifier: Apache-2.0

//! Task DY5 (H), konyok-m2b §5 (line numbers at `4c1df10`): `f_ngpt_reinject` ← `stack` `dy:lib.rs:1037–1042`; `f_ngpt_head` ← `logits`
//! `1065–1075`, prepare ← `748–760`; on `seams::NgptGlueParts`.
//!
//! Move the cited lines unchanged behind `prepare` and `run`, as the M2a lifts (template T-F).
//! The head's `1/σ` of `748–760` is the scale node's `mul` attr here (the MDF carries it; `σ` is not a tensor).

use crate::eager::cx::{bound, float, loader, node, parts, text, weight};
use crate::eager::vals::Dyn;
use crate::f::shared::{declared_len, float_or, input_width, prepared};
use crate::seams::{self, NgptGlueParts};
use konyok_core::{Error, Result};
use konyok_graph::MemoKey;
use konyok_ir::kernel::{LoadCx, Prep, Ran, RunCx};
use konyok_ir::{Match, SelectCx};

eager_kernels! {
    F_NGPT_REINJECT = "f_ngpt_reinject", seams::P_NGPT_REINJECT, 12, true, None;
    F_NGPT_HEAD = "f_ngpt_head", seams::P_NGPT_HEAD, 25, true, Some("output");
}

/// Guard: `l2_norm.mode == add`, `eps` 1e-6, no `over` (`f_ngpt_reinject`); `scale` without `over`
/// and with `fn` `id` (`f_ngpt_head`).
fn guard(k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let Ok(n) = node(cx.g, m.root) else {
        return false;
    };
    if n.attrs.get("over").is_some() {
        return false;
    }
    if k.id == "f_ngpt_reinject" {
        let eps_ok = n
            .attrs
            .get("eps")
            .is_none_or(|_| float(&n.attrs, "eps").is_ok_and(|e| (e - 1e-6).abs() < 1e-12));
        return eps_ok && text(&n.attrs, "mode").is_ok_and(|s| s == "add");
    }
    n.attrs
        .get("fn")
        .is_none_or(|_| text(&n.attrs, "fn").is_ok_and(|s| s == "id"))
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let n = node(g, m.root)?;
    let l = loader(ld)?;
    let parts = if k.id == "f_ngpt_reinject" {
        NgptGlueParts {
            embd: Some(seams::l2_norm_block(input_width(g, n)?, &l.device)?),
            output: None,
            output_scale: None,
        }
    } else {
        let lin = node(g, bound(m, "output")?)?;
        let wi =
            weight(lin, "w")?.ok_or_else(|| Error::Internal("f_ngpt_head: `w` unbound".into()))?;
        let sw =
            weight(n, "s")?.ok_or_else(|| Error::Internal("f_ngpt_head: `s` unbound".into()))?;
        let factor = float_or(&n.attrs, "mul", 1.0)? as f32;
        NgptGlueParts {
            embd: None,
            output: Some(l.linear(wi)?),
            output_scale: Some(l.vec1(sw, declared_len(n, "s"))?.mul_scalar(factor)),
        }
    };
    Ok(Prep(Box::new(parts)))
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let block: &NgptGlueParts = prepared(p, "f_ngpt_glue")?;
    let g = cx.g;
    let n = node(g, m.root)?;
    let mut px = parts(cx)?;
    let y = match block {
        NgptGlueParts {
            embd: Some(embd), ..
        } => {
            let a = node(g, bound(m, "add")?)?;
            let x = px.input(a, 0)?.a2()?;
            let h = px.input(a, 1)?.a2()?;
            embd.forward(x + h)?
        }
        NgptGlueParts {
            output: Some(lin),
            output_scale: Some(s),
            ..
        } => {
            let ln = node(g, bound(m, "output")?)?;
            let x = px.input(ln, 0)?.a2()?;
            let ad = px.adapters_for(x.dims()[0]).to_vec();
            let y = lin.forward(
                x,
                &ad,
                px.pass.memo,
                MemoKey::new(usize::MAX, "result_norm"),
            )?;
            y * s.clone().unsqueeze::<2>()
        }
        _ => return Err(Error::Internal("f_ngpt_glue: no part".into())),
    };
    px.output(n, 0, Dyn::A2(y))?;
    Ok(Ran::Done)
}
