// SPDX-License-Identifier: Apache-2.0

//! Task GM6 (H), konyok-m2b §5 (line numbers at `4c1df10`): gemma4's dense GeGLU MLP. Prepare ←
//! `g4:lib.rs:754–764` (`GluFfn::new`, `GluProj::Separate`) with `ffn_norm` (`836`) and
//! `post_norm_1` (`807`); run = `stack` `1153` and `1157`; on `seams::GluFfnParts`.
//!
//! Move the cited lines unchanged behind `prepare` and `run`, as the M2a lifts (template T-F).

use crate::eager::cx::{bound, float, loader, node, parts, text};
use crate::eager::vals::Dyn;
use crate::f::shared::{node_weight, output_width, prepared, refuse_biases};
use crate::seams::{self, GluFfnParts};
use konyok_core::{Error, Result};
use konyok_graph::{GluActivation, GluFfn, GluProj, Linear, RmsNorm};
use konyok_ir::{
    Match, SelectCx,
    kernel::{LoadCx, Prep, Ran, RunCx},
    ty::Node,
};
use std::sync::Arc;

eager_kernels! {
    F_GLU_FFN = "f_glu_ffn", seams::P_GLU_FFN, 12, true, Some("gate");
    F_GLU_FFN_POST = "f_glu_ffn_post", seams::P_GLU_FFN_POST, 12, true, Some("gate");
}

/// Guard: `glu.fn` is `geglu` or `geglu_tanh`; `up` reads `ffn_norm`'s output.
fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let at = |bind: &str| bound(m, bind).and_then(|id| node(cx.g, id));
    match (at("glu"), at("ffn_norm"), at("up")) {
        (Ok(glu), Ok(norm), Ok(up)) => {
            matches!(text(&glu.attrs, "fn"), Ok("geglu" | "geglu_tanh"))
                && up.ins.first() == norm.outs.first()
        }
        _ => false,
    }
}

/// The `rms_norm` node `n` as an [`RmsNorm`] (weight `g`, `eps` from its attrs).
fn norm(ld: &mut LoadCx<'_>, n: &Node) -> Result<RmsNorm> {
    let wi = node_weight(n, "g")?;
    let w = output_width(ld.g, n)?;
    let eps = float(&n.attrs, "eps")?;
    RmsNorm::new(loader(ld)?.norm(wi, w)?.tensor, eps)
}

/// The bound linear `wi` by value (a `GluFfn` owns its linears): the loader's memo entry goes.
fn take(ld: &mut LoadCx<'_>, wi: u32) -> Result<Linear> {
    let l = loader(ld)?;
    let a = l.linear(wi)?;
    l.linears.remove(&wi);
    Arc::try_unwrap(a).map_err(|_| Error::Unsupported(format!("linear {wi} is shared")))
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let g = ld.g;
    let norm_n = node(g, bound(m, "ffn_norm")?)?;
    let gate_n = node(g, bound(m, "gate")?)?;
    let up_n = node(g, bound(m, "up")?)?;
    let down_n = node(g, bound(m, "down")?)?;
    let glu_n = node(g, bound(m, "glu")?)?;
    refuse_biases("f_glu_ffn", &[gate_n, up_n, down_n])?;
    let act = match text(&glu_n.attrs, "fn")? {
        "geglu" => GluActivation::GeluErf,
        _ => GluActivation::GeluTanh,
    };
    let gate = take(ld, node_weight(gate_n, "w")?)?;
    let up = take(ld, node_weight(up_n, "w")?)?;
    let down = take(ld, node_weight(down_n, "w")?)?;
    let mlp = GluFfn::new(
        GluProj::Separate {
            gate: Box::new(gate),
            up: Box::new(up),
        },
        down,
        act,
    )?;
    let ffn_norm = norm(ld, norm_n)?;
    let post = match bound(m, "post") {
        Ok(id) => Some(norm(ld, node(g, id)?)?),
        Err(_) => None,
    };
    Ok(Prep(Box::new(GluFfnParts {
        ffn_norm,
        mlp,
        post,
    })))
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let gp: &GluFfnParts = prepared(p, "f_glu_ffn")?;
    let norm_n = node(cx.g, bound(m, "ffn_norm")?)?;
    let root = node(cx.g, m.root)?;
    let slot = *norm_n
        .outs
        .first()
        .ok_or_else(|| Error::Internal("f_glu_ffn: ffn_norm has no output".into()))?
        as usize;
    let mut px = parts(cx)?;
    let a = px.input(norm_n, 0)?.a2()?;
    let adapters = px.adapters_for(a.dims()[0]).to_vec();
    let m_ = gp
        .mlp
        .forward(gp.ffn_norm.forward(a)?, &adapters, px.pass.memo, slot)?;
    let f = match &gp.post {
        Some(post) => post.forward(m_)?,
        None => m_,
    };
    px.output(root, 0, Dyn::A2(f))?;
    Ok(Ran::Done)
}

/// The linears a `GluFfnParts` owns (taken out of the loader's memo): gate, up, down (EB1 hook).
#[derive(Debug)]
struct Owned;

impl konyok_core::Plugin for Owned {
    fn id(&self) -> &'static str {
        "f_glu_ffn"
    }
}

impl crate::model::PrepLinears for Owned {
    fn visit(&self, p: &Prep, f: &mut dyn FnMut(&Linear)) -> bool {
        use konyok_graph::LinearSites;
        match p.0.downcast_ref::<GluFfnParts>() {
            Some(g) => {
                g.mlp.visit_linears(f);
                true
            }
            None => false,
        }
    }
}

konyok_core::register!(crate::model::PrepLinearsRegistry, Owned);
