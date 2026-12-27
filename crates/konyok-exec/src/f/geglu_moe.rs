// SPDX-License-Identifier: Apache-2.0

//! Task GM7 (H), konyok-m2b §5 (line numbers at `4c1df10`): `MoeBlock` `g4:lib.rs:373–386`; prepare ← `765–813` with
//! `Loader::{vector 613–631, experts 641–658}`; run ← `moe` `994–1042` without the
//! `KONYOK_GEMMA4_FORCE_ROUTES` diagnostic (`996–1000` becomes the plain device try, `1008–1026`
//! dropped), then `stack` `1159–1163` (taps `ffn_mlp`, `ffn_moe`, `m + e`); on
//! `seams::GegluMoeParts`.
//!
//! Move the cited lines unchanged behind `prepare` and `run`, as the M2a lifts (template T-F).

use crate::eager::cx::{Loader, bound, float, int, loader, node, parts, text, weight};
use crate::eager::load::format_of;
use crate::eager::vals::Dyn;
use crate::f::expert_rows::{ExpertMatrix, Experts, GateUp, dot};
use crate::f::geglu_moe_dev::{dev_moe, moe_device};
use crate::f::shared::{bound_node, flag, prepared};
use crate::seams::{self, GegluMoeParts};
use burn::tensor::{Tensor, TensorData};
use konyok_core::{Error, Result};
use konyok_graph::RmsNorm;
use konyok_ir::kernel::{LoadCx, Prep, Ran, RunCx};
use konyok_ir::ty::Node;
use konyok_ir::{Match, SelectCx};

eager_kernels! {
    F_GEGLU_MOE = "f_geglu_moe", seams::P_GEGLU_MOE, 13, true, Some("router");
    F_GEGLU_MOE_SPLIT = "f_geglu_moe_split", seams::P_GEGLU_MOE_SPLIT, 13, true, Some("router");
}

/// Guard: `s` is the route's output (and `xin` is `pre`'s, split); `route.fn == softmax` with
/// `renorm` and no bias; `glu.fn` is `geglu_tanh` (`merged` for `f_geglu_moe`).
fn guard(k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let at = |b: &str| bound(m, b).and_then(|id| node(cx.g, id));
    let route_ok = at("route").is_ok_and(|r| {
        matches!(text(&r.attrs, "fn"), Ok("softmax"))
            && flag(&r.attrs, "renorm")
            && weight(r, "bias").is_ok_and(|b| b.is_none())
    });
    let glu_ok = at("glu").is_ok_and(|n| {
        matches!(text(&n.attrs, "fn"), Ok("geglu_tanh"))
            && flag(&n.attrs, "merged") == (k.id == "f_geglu_moe")
    });
    let s_ok = match (at("combine"), at("route")) {
        (Ok(c), Ok(r)) => c.ins.get(1) == r.outs.first(),
        _ => false,
    };
    let xin = m.vals.iter().find(|(n, _)| *n == "xin").map(|(_, v)| *v);
    let pre_out = at("pre").ok().and_then(|p| p.outs.first().copied());
    let xin_ok = k.id != "f_geglu_moe_split" || xin == pre_out;
    route_ok && glu_ok && s_ok && xin_ok
}

/// The weight slot `s` of node `n`.
fn wt(n: &Node, s: &str) -> Result<u32> {
    weight(n, s)?.ok_or_else(|| Error::Internal(format!("{}: weight {s:?} unbound", n.name)))
}

/// The `rms_norm` node `n` as an [`RmsNorm`] (`e` wide, `eps` from its attrs).
fn norm(l: &mut Loader, n: &Node, e: usize) -> Result<RmsNorm> {
    RmsNorm::new(l.norm(wt(n, "g")?, e)?.tensor, float(&n.attrs, "eps")?)
}

/// `Loader::vector` (`g4:lib.rs:613–631`): a vector decoded to f32 on the host.
fn vector(l: &mut Loader, wi: u32, n: usize) -> Result<Vec<f32>> {
    let raw = l.raw(l.bound(wi)?)?;
    if raw.shape.iter().product::<usize>() != n {
        return Err(Error::Format(format!(
            "{}: shape {:?}, expected {n} values",
            raw.name, raw.shape
        )));
    }
    let format = format_of(&raw)?;
    l.bytes += raw.bytes.len() as u64;
    let v = konyok_quant::decode_row(format, raw.bytes.as_slice(), n)?;
    if v.iter().any(|x| !x.is_finite()) {
        return Err(Error::Format(format!("{}: non-finite values", raw.name)));
    }
    Ok(v)
}

/// `Loader::experts` (`g4:lib.rs:641–658`): a `[n_expert, rows, cols]` expert matrix.
fn experts(l: &mut Loader, wi: u32, rows: usize, cols: usize) -> Result<ExpertMatrix> {
    let raw = l.raw(l.bound(wi)?)?;
    let shape: [usize; 3] = match raw.shape.as_slice() {
        [e, r, c] if *r == rows && *c == cols => [*e, *r, *c],
        s => {
            return Err(Error::Format(format!(
                "{}: shape {s:?}, expected [n_expert, {rows}, {cols}]",
                raw.name
            )));
        }
    };
    let format = format_of(&raw)?;
    let m = ExpertMatrix::new(raw.name, format, shape, raw.bytes)?;
    l.bytes += m.stored_bytes();
    Ok(m)
}

/// `MoeBlock` (`g4:lib.rs:765–813`): the router and its folded scale, the experts, `pre_norm_2`
/// and `post_norm_2`, the device copies. `n_embd` is `down`'s `out`, `n_ff_exp` the gate's.
fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let g = ld.g;
    let at = |bind: &str| bound_node(g, m, bind);
    let router_node = at("router")?;
    let e = int(&at("down")?.attrs, "out")? as usize;
    let expert_count = int(&router_node.attrs, "out")? as usize;
    let used = int(&at("route")?.attrs, "k")? as usize;
    let l = loader(ld)?;
    let router = vector(l, wt(router_node, "w")?, expert_count * e)?;
    l.linear(wt(router_node, "w")?)?;
    let inv = 1.0f32 / (e as f32).sqrt();
    let scale = vector(l, wt(at("router_scale")?, "s")?, e)?;
    let router_scale: Vec<f32> = scale.iter().map(|s| s * inv).collect();
    let (gate_up, fe) = match bound(m, "gate_up") {
        Ok(id) => {
            let n = node(g, id)?;
            let rows = int(&n.attrs, "out")? as usize;
            let gu = experts(l, wt(n, "bank")?, rows, e)?;
            (GateUp::Merged(gu), rows / 2)
        }
        Err(_) => {
            let (gate_node, up_node) = (at("gate")?, at("up")?);
            let rows = int(&gate_node.attrs, "out")? as usize;
            let gate = experts(l, wt(gate_node, "bank")?, rows, e)?;
            let up = experts(l, wt(up_node, "bank")?, rows, e)?;
            (GateUp::Split { gate, up }, rows)
        }
    };
    let down = experts(l, wt(at("down")?, "bank")?, e, fe)?;
    let down_scale = match weight(at("combine")?, "scale")? {
        Some(si) => vector(l, si, expert_count)?,
        None => vec![1.0; expert_count],
    };
    let experts = Experts {
        gate_up,
        down,
        down_scale,
        n_used: used,
        n_ff: fe,
        n_embd: e,
    };
    #[allow(
        clippy::let_unit_value,
        reason = "`DevMoe` is `()` without a cube backend"
    )]
    let dev = dev_moe(&router, &router_scale, &experts, &l.device)?;
    Ok(Prep(Box::new(GegluMoeParts {
        router,
        router_scale,
        pre_norm_2: norm(l, at("pre")?, e)?,
        post_norm_2: norm(l, at("post")?, e)?,
        experts,
        dev,
        eps: float(&at("rn")?.attrs, "eps")? as f32,
    })))
}

/// `host` (`g4:lib.rs:670–673`): `x` as f32 on the host.
fn host(x: &Tensor<2>, what: &str) -> Result<Vec<f32>> {
    x.try_to_vec_as::<f32>()
        .map_err(|e| Error::Internal(format!("f_geglu_moe: reading {what}: {e:?}")))
}

/// `moe` (`g4:lib.rs:994–1042`): the device try, then the host experts routed from `a`.
fn moe(a: &Tensor<2>, mb: &GegluMoeParts) -> Result<Tensor<2>> {
    if let Some(y) = moe_device(a, mb)? {
        return Ok(y);
    }
    let [t, e] = a.dims();
    let eps = mb.eps;
    konyok_ops::graph::note_baked("the host MoE experts");
    let av = host(a, "attn_out")?;
    let n_exp = mb.experts.n_expert();
    let mut routes = Vec::with_capacity(t);
    let mut tmp = vec![0f32; e];
    for row in av.chunks_exact(e) {
        let ss: f32 = row.iter().map(|v| v * v).sum::<f32>() / e as f32;
        let r = 1.0 / (ss + eps).sqrt();
        for ((o, &x), &s) in tmp.iter_mut().zip(row).zip(&mb.router_scale) {
            *o = x * r * s;
        }
        let logits: Vec<f32> = (0..n_exp)
            .map(|x| dot(&mb.router[x * e..(x + 1) * e], &tmp))
            .collect();
        routes.push(mb.experts.route(&logits));
    }
    let xin = host(&mb.pre_norm_2.forward(a.clone())?, "expert input")?;
    let y = mb.experts.forward(&xin, &routes)?;
    mb.post_norm_2
        .forward(Tensor::from_data(TensorData::new(y, [t, e]), &a.device()))
}

/// `moe` of `a`, then `stack` 1159–1163: the taps and `m + e` (`m` = `m1`, the add's first input).
fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let mb: &GegluMoeParts = prepared(p, "f_geglu_moe")?;
    let g = cx.g;
    let (sum, pre) = (node(g, m.root)?, node(g, bound(m, "pre")?)?);
    let mut px = parts(cx)?;
    let a = px.input(pre, 0)?.a2()?;
    let e = moe(&a, mb)?;
    let m = px.input(sum, 0)?.a2()?;
    px.tap("ffn_mlp", sum.layer, &m)?;
    px.tap("ffn_moe", sum.layer, &e)?;
    px.output(sum, 0, Dyn::A2(m + e))?;
    Ok(Ran::Done)
}
