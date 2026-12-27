// SPDX-License-Identifier: Apache-2.0

//! Seam S-hy-4 (T-S): the hy embedding and head (`hy:metal.rs` `forward_chunk`).
//!
//! - `hy_embed` (root `embed(tokens)`, `lanes: hc`): the `embed` launch (`ds_embed`, Q8_0 table).
//! - `hy_head` (root `output(output_norm(hc_collapse(select_rows(x), hc_mix(xs))))`): per wanted
//!   row the head's mix over that row's streams (`hc_mix(.., head = true)`), then the logits and
//!   the pick (`argmax`, or `sample` under the request's sampling) of every wanted row, into
//!   `Io::Chosen`. The head tensors are fed twice in the MDF (`concat` on dim
//!   0, `hc_mix` indep wants pre and post rows); the engine reads each once, as `wt` does here.
//!
//! Prologue ([`head_st`]): the wanted rows (`StepCx.want`). Fragment F-hy-09 `hy_head_f.rs`
//! (`1111–1112`: embed; `1130–1163`: the head).

#![allow(dead_code)]

use super::hy::{self, Cx, HyEnc};
use super::hy_hc::{HcFn, hc_fn};
use super::hy_head_f;
use super::seam::{self, PK, decl, node, op, out, val};
use crate::plan::{B, Frag, PlanLoad, Wt};
use konyok_core::{Error, Result};
use konyok_ir::kernel::{Encoder, Io, PickRun, Prep, StepCx};
use konyok_ir::pat::{Match, Pat};
use konyok_ir::ty::Graph;
use konyok_ir::{KernelRegistry, SelectCx};

/// `embed(tokens)`.
pub(crate) const P_EMBED: Pat = op("embed", &[Pat::Any("tokens")], "tok_embd");

/// `output(output_norm(hc_collapse(select_rows(x), hc_mix(xs))))`.
pub(crate) const P_HEAD: Pat = op(
    "linear",
    &[op(
        "rms_norm",
        &[op(
            "hc_collapse",
            &[
                op("select_rows", &[Pat::Any("x")], "select_last"),
                op("hc_mix", &[Pat::Any("xs")], "output_hc"),
            ],
            "output_hc_pre",
        )],
        "output_norm",
    )],
    "output",
);

/// The token table.
#[derive(Debug, Clone)]
pub(crate) struct EmbedW {
    pub tok_embd: Wt,
}

/// The head (`hy:metal.rs` `Engine` fields `head`, `output_norm`, `output`).
#[derive(Debug, Clone)]
pub(crate) struct HeadW {
    pub head: HcFn,
    pub output_norm: B,
    pub output: Wt,
    /// The io buffers of a sampled pick: uniforms, drafts, kept flags.
    pub sample_io: [B; 3],
}

/// The head's per-step locals.
#[derive(Debug, Clone)]
pub(crate) struct HeadSt {
    /// Rows of the step whose logits are wanted, in order.
    pub want: Vec<usize>,
    /// The wanted rows by sampling chain.
    pub picks: Vec<PickRun>,
    /// The rows carry drafts to keep or refuse.
    pub drafts: bool,
}

/// The prologue: the wanted rows of the step.
pub(crate) fn head_st(s: &StepCx) -> HeadSt {
    HeadSt {
        want: s.want.iter().map(|&r| r as usize).collect(),
        picks: s.sampling.runs(&s.want),
        drafts: s.drafts,
    }
}

fn guard_embed(m: &Match, cx: &SelectCx<'_>) -> bool {
    hy::is_hy(cx.g)
        && val(m, "tokens").is_some_and(|t| seam::src(cx.g, t).is_none())
        && cx.g.nodes[m.root as usize].attrs.get("lanes").is_some()
}

fn guard_head(m: &Match, cx: &SelectCx<'_>) -> bool {
    let g = cx.g;
    node(m, "output_hc").is_ok_and(|n| seam::lit(g, n, "kind") == Some("indep"))
        && node(m, "select_last").ok().and_then(|n| out(g, n)) == val(m, "xs")
}

fn prep_embed(m: &Match, _g: &Graph, ld: &mut PlanLoad) -> Result<Prep> {
    let (hp, k, a) = hy::base(ld)?;
    let tok_embd = ld.wt(m.root, "table")?;
    if tok_embd.ty != konyok_core::GgmlType::Q8_0.0 {
        return Err(Error::Unsupported("token_embd: Q8_0 only".into()));
    }
    let mc = ld.max_ctx();
    Ok(Prep(Box::new(hy::prepared(
        hp,
        k,
        a,
        EmbedW { tok_embd },
        0,
        mc,
    ))))
}

fn prep_head(m: &Match, g: &Graph, load: &mut PlanLoad) -> Result<Prep> {
    let (hp, k, mut a) = hy::base(load)?;
    let logits_value =
        out(g, m.root).ok_or_else(|| Error::Internal("hy_head: no output".into()))?;
    a.argmax = load.io(Io::Chosen);
    a.logits = load.logits(logits_value, (hp.n_vocab * 4) as u64);
    let w = HeadW {
        head: hc_fn(load, node(m, "output_hc")?)?,
        output_norm: load.vec(node(m, "output_norm")?, "g")?,
        output: load.wt(m.root, "w")?,
        sample_io: [Io::Uniforms, Io::Drafts, Io::Kept].map(|io| load.io(io)),
    };
    hy::add_gemv(load, &[&w.output])?;
    let mc = load.max_ctx();
    Ok(Prep(Box::new(hy::prepared(hp, k, a, w, 0, mc))))
}

fn frags_embed<'e>() -> [Frag<Cx<EmbedW, ()>, HyEnc<'e>>; 1] {
    [Frag {
        id: "hy_head_f",
        emit: hy_head_f::embed,
    }]
}

fn frags_head<'e>() -> [Frag<Cx<HeadW, HeadSt>, HyEnc<'e>>; 1] {
    [Frag {
        id: "hy_head_f",
        emit: hy_head_f::head,
    }]
}

fn emit_embed(_m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    hy::emit_with("hy_embed", p, e, |_, _| (), &frags_embed())
}

fn emit_head(_m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    hy::emit_with("hy_head", p, e, |_, s| head_st(s), &frags_head())
}

pub(crate) static HY_EMBED: PK = PK {
    id: "hy_embed",
    decl: &decl(&P_EMBED, 10),
    guard: guard_embed,
    prepare: prep_embed,
    emit: emit_embed,
};
konyok_core::register!(KernelRegistry, HY_EMBED);

pub(crate) static HY_HEAD: PK = PK {
    id: "hy_head",
    decl: &decl(&P_HEAD, 10),
    guard: guard_head,
    prepare: prep_head,
    emit: emit_head,
};
konyok_core::register!(KernelRegistry, HY_HEAD);
