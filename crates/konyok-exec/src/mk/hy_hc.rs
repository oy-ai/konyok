// SPDX-License-Identifier: Apache-2.0

//! Seam S-hy-1 (T-S): the hy hyper-connection groups between blocks.
//!
//! - `hy_hc` (root `rms_norm(hc_collapse(x, hc_mix(x)))`, the mix exported to its `hc_post`):
//!   the engine's `hc_mix` (`hc_mix` + `hc_norm` launches); its dots came with the `hc_post`
//!   before it.
//! - `hy_hc_dots` (the same pattern where `x` is the embedding; rank above `hy_hc`): the first
//!   layer's `hc_dots` launch (`post_dots(None, ..)` after `embed`), then the mix.
//! - `hy_hc_post` (root `hc_post`): `x += out · post` fused with the next mix's dots
//!   (`hc_post_dots`): the next mix is the reader of the new `x` (a layer's `hc_mix`, or after
//!   `select_rows` the head's: `nm = hc` there, `2·hc` in the layers); `out` is `aout` after
//!   attention (its `wo` reads a `gate`), else `ffo`.
//!
//! Fragment F-hy-03 `hy_hc_f.rs` (`post_dots`, `hc_mix` ← `hy:metal.rs` `865–900`; the calls of
//! `forward_chunk` ← `1114–1129`).

#![allow(dead_code)]

use super::hy::{self, Cx, HyEnc};
use super::hy_hc_f;
use super::seam::{self, PK, decl, node, op, opx, out, readers, src_op, val};
use super::shared_ds::prelude::*;

const X: Pat = Pat::Any("x");

/// `rms_norm(hc_collapse(x, hc_mix(x)))`.
pub(crate) const P_MIX: Pat = op(
    "rms_norm",
    &[op(
        "hc_collapse",
        &[X, opx("hc_mix", &[X], "mix")],
        "collapse",
    )],
    "norm",
);

/// `hc_post(x, out, mix)`.
pub(crate) const P_POST: Pat = op("hc_post", &[X, Pat::Any("out"), Pat::Any("mix")], "post");

/// A mix's weights: `(fn, scale, base, fn row bytes)` (`hy:metal.rs` `hcw`).
pub(crate) type HcFn = (B, B, B, usize);

/// `hy_hc`, `hy_hc_dots`: the mix and the norm weight after it.
#[derive(Debug, Clone)]
pub(crate) struct HcW {
    pub hc: HcFn,
    pub nw: B,
}

/// `hy_hc_post`: the block output it adds, the next mix's `fn` weight, its row bytes and
/// mixes (`nm`).
#[derive(Debug, Clone)]
pub(crate) struct PostW {
    pub out: B,
    pub fnw: B,
    pub rb: usize,
    pub nm: usize,
}

/// The weights of the `hc_mix` node `n`.
pub(crate) fn hc_fn(ld: &mut PlanLoad, n: NodeId) -> Result<HcFn> {
    let f = ld.wt(n, "fn")?;
    Ok((f.buf.clone(), ld.vec(n, "scale")?, ld.vec(n, "base")?, f.rb))
}

fn indep(g: &Graph, m: &Match) -> bool {
    seam::node_opt(m, "mix").is_some_and(|n| seam::lit(g, n, "kind") == Some("indep"))
}

/// A layer's mix: not the first (`hy_hc_dots`), not the head's (`hy_head`).
fn guard_mix(m: &Match, cx: &SelectCx<'_>) -> bool {
    indep(cx.g, m)
        && !matches!(
            val(m, "x").and_then(|x| src_op(cx.g, x)),
            Some("embed" | "select_rows")
        )
}

fn guard_dots(m: &Match, cx: &SelectCx<'_>) -> bool {
    indep(cx.g, m) && val(m, "x").and_then(|x| src_op(cx.g, x)) == Some("embed")
}

fn guard_post(m: &Match, cx: &SelectCx<'_>) -> bool {
    hy::is_hy(cx.g)
        && val(m, "mix")
            .and_then(|v| seam::src(cx.g, v))
            .is_some_and(|n| seam::lit(cx.g, n, "kind") == Some("indep"))
}

fn layer_of(g: &Graph, m: &Match) -> usize {
    seam::layer(g, m.root).map_or(0, |l| l as usize)
}

fn prep_mix(m: &Match, g: &Graph, ld: &mut PlanLoad) -> Result<Prep> {
    let (hp, k, a) = hy::base(ld)?;
    let hc = hc_fn(ld, node(m, "mix")?)?;
    let nw = ld.vec(node(m, "norm")?, "g")?;
    let mc = ld.max_ctx();
    Ok(Prep(Box::new(hy::prepared(
        hp,
        k,
        a,
        HcW { hc, nw },
        layer_of(g, m),
        mc,
    ))))
}

/// The mix that reads `x` next: a layer's, or the head's after `select_rows`.
fn next_mix(g: &Graph, x: u32) -> Option<(NodeId, bool)> {
    for r in readers(g, x) {
        match g.nodes[r as usize].op {
            "hc_mix" => return Some((r, false)),
            "select_rows" => {
                let xs = out(g, r)?;
                let h = readers(g, xs)
                    .into_iter()
                    .find(|&n| g.nodes[n as usize].op == "hc_mix")?;
                return Some((h, true));
            }
            _ => {}
        }
    }
    None
}

fn prep_post(m: &Match, g: &Graph, ld: &mut PlanLoad) -> Result<Prep> {
    let (hp, k, a) = hy::base(ld)?;
    let xo = out(g, m.root).ok_or_else(|| Error::Format("hc_post: no output".into()))?;
    let (nx, head) = next_mix(g, xo)
        .ok_or_else(|| Error::Unsupported("hy_hc_post: no hc_mix reads the new streams".into()))?;
    let (fnw, _, _, rb) = hc_fn(ld, nx)?;
    let nm = if head { hp.hc } else { 2 * hp.hc };
    let o = val(m, "out").ok_or_else(|| Error::Internal("hc_post: no out".into()))?;
    let attn = seam::src(g, o).is_some_and(|n| {
        g.nodes[n as usize].op == "linear"
            && g.nodes[n as usize].ins.first().and_then(|&v| src_op(g, v)) == Some("gate")
    });
    let out = if attn { a.aout.clone() } else { a.ffo.clone() };
    let mc = ld.max_ctx();
    Ok(Prep(Box::new(hy::prepared(
        hp,
        k,
        a,
        PostW { out, fnw, rb, nm },
        layer_of(g, m),
        mc,
    ))))
}

fn frags_mix<'e>() -> [Frag<Cx<HcW, ()>, HyEnc<'e>>; 1] {
    [Frag {
        id: "hy_hc_f",
        emit: hy_hc_f::mix,
    }]
}

fn frags_dots<'e>() -> [Frag<Cx<HcW, ()>, HyEnc<'e>>; 2] {
    [
        Frag {
            id: "hy_hc_f",
            emit: hy_hc_f::dots,
        },
        Frag {
            id: "hy_hc_f",
            emit: hy_hc_f::mix,
        },
    ]
}

fn frags_post<'e>() -> [Frag<Cx<PostW, ()>, HyEnc<'e>>; 1] {
    [Frag {
        id: "hy_hc_f",
        emit: hy_hc_f::post,
    }]
}

fn emit_mix(_m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    hy::emit_with("hy_hc", p, e, |_, _| (), &frags_mix())
}

fn emit_dots(_m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    hy::emit_with("hy_hc_dots", p, e, |_, _| (), &frags_dots())
}

fn emit_post(_m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    hy::emit_with("hy_hc_post", p, e, |_, _| (), &frags_post())
}

pub(crate) static HY_HC: PK = PK {
    id: "hy_hc",
    decl: &decl(&P_MIX, 10),
    guard: guard_mix,
    prepare: prep_mix,
    emit: emit_mix,
};
konyok_core::register!(KernelRegistry, HY_HC);

pub(crate) static HY_HC_DOTS: PK = PK {
    id: "hy_hc_dots",
    decl: &decl(&P_MIX, 11),
    guard: guard_dots,
    prepare: prep_mix,
    emit: emit_dots,
};
konyok_core::register!(KernelRegistry, HY_HC_DOTS);

pub(crate) static HY_HC_POST: PK = PK {
    id: "hy_hc_post",
    decl: &decl(&P_POST, 10),
    guard: guard_post,
    prepare: prep_post,
    emit: emit_post,
};
konyok_core::register!(KernelRegistry, HY_HC_POST);
