// SPDX-License-Identifier: Apache-2.0

//! Task S-q-7 (S, T-S;  §3.6): the q output head, the tail of
//! `forward_chunk_once` (`2259–2304` at `4c1df10`, `@m 5154–5250`), three kernels over the graph's
//! last nodes in `models/qwen4exp.mdf.yaml`:
//!
//! - `q_last` (root `select_rows(hc_post(x, f, mf))`): the last layer's FFN combine (`hc_post`
//!   with the head's norm), the `l_last` tap, the MTP's copy of the trunk rows (`mtp_keep_h`, a
//!   model with an MTP block), the wanted rows gathered to rows `0..nw` (`gather_row`,
//!   `xw_to_x`). Fragment F-q-20 `q_head_rows`.
//! - `q_rows` (root `hc_collapse(xs, hc_mix(xs))`, the mix with `post: false`): the head's mix
//!   over the wanted rows, S-q-2's fragments (`q_hc::frags`) on the head's mixer with no combine
//!   and no inject (`hc_mix(&head, nw, None, true, None, -1)`), then the `result_norm` tap (seam
//!   code). In the MTP graph (a graph with a `port`) it mixes the picking rows and has no tap
//!   (`mtp_layer`: `hc_mix(e, &m.head, 1, None, true, None, -1)`).
//! - `q_pick` (root `linear` writing the graph's `logits`, the trunk): the output GEMV over the
//!   wanted rows and the device pick (`argmax`, or the sampling chain `sample` when the call
//!   samples). Fragment F-q-21 `q_head_pick`.
//!
//! The pick's buffers are the plan's call io (W2-17 `plan/device.rs`), not the engine's `Act`
//! fields: logits = the `logits` value's part 0, the chosen tokens `Io::Chosen` (`act.argmax`),
//! the uniforms `Io::Uniforms` (`act.uni`), the drafts `Io::Drafts` (`act.sdr`, written by the
//! device decode instead of `self.act.sdr.write(&drafts)`), the kept flags `Io::Kept`
//! (`act.sacc`). The MTP graph's `select_rows` and `linear` are S-q-8's (`q_mtp`).
//!
//! `W`: [`LastW`], [`RowsW`], [`PickW`]. Accept: `cargo test -p konyok-exec --test mk_q_head_seam`.

use super::q::{self, Cx, Hp, Pre, QEnc, St};
use super::q_hc::{self, HcK};
use super::shared_q::{context, emit_one, register_kernel};
use super::{q_head_pick, q_head_rows};
use crate::plan::cx::{B, PlanLoad, Wt};
use konyok_core::{Error, Result};
use konyok_ir::kernel::{Encoder, Io, LoadCx, Prep};
use konyok_ir::{Graph, Match, Pat, SelectCx};
use konyok_mdf::resolved::Val;

/// `select_rows(hc_post(x, f, mf))`.
pub(crate) const PAT_LAST: Pat = Pat::Op {
    brick: "select_rows",
    args: &[Pat::Op {
        brick: "hc_post",
        args: &[Pat::Any("x0"), Pat::Any("f"), Pat::Any("mf")],
        bind: "post",
        export: false,
    }],
    bind: "select",
    export: false,
};

/// `hc_collapse(xs, hc_mix(xs))`.
pub(crate) const PAT_ROWS: Pat = Pat::Op {
    brick: "hc_collapse",
    args: &[
        Pat::Any("xs"),
        Pat::Op {
            brick: "hc_mix",
            args: &[Pat::Any("xs")],
            bind: "mix",
            export: false,
        },
    ],
    bind: "collapse",
    export: false,
};

/// `linear(xn)` writing `logits`.
pub(crate) const PAT_PICK: Pat = Pat::Op {
    brick: "linear",
    args: &[Pat::Any("xn")],
    bind: "output",
    export: true,
};

register_kernel!(
    Q_LAST,
    "q_last",
    PAT_LAST,
    guard_trunk,
    prepare_last,
    emit_last
);
register_kernel!(
    Q_ROWS,
    "q_rows",
    PAT_ROWS,
    guard_rows,
    prepare_rows,
    emit_rows
);
register_kernel!(
    Q_PICK,
    "q_pick",
    PAT_PICK,
    guard_pick,
    prepare_pick,
    emit_pick
);

/// `q_last`'s part.
#[derive(Clone, Debug)]
pub(crate) struct LastW {
    /// The head mixer's norm (`head.norm`: the combine's unused norm arguments).
    pub norm: B,
    /// `mtp.h`: the trunk's final residual rows `[max_t][hc][n]` for the MTP block.
    pub mtp_h: Option<B>,
}

/// `q_rows`'s part: the head's mixer.
#[derive(Clone, Debug)]
pub(crate) struct RowsW {
    pub head: q::HcW,
    /// The MTP graph's head (one draft row, no tap).
    pub mtp: bool,
}

/// `q_pick`'s part.
#[derive(Clone, Debug)]
pub(crate) struct PickW {
    pub output: Wt,
    pub logits: B,
    pub chosen: B,
    pub uni: B,
    pub drafts: B,
    pub kept: B,
}

/// The MTP head's graph: its trunk streams come in through a `port`.
pub(crate) fn mtp_graph(g: &Graph) -> bool {
    g.nodes.iter().any(|n| n.op == "port")
}

fn guard_trunk(_m: &Match, cx: &SelectCx<'_>) -> bool {
    !mtp_graph(cx.g)
}

/// The head's mix: `post: false`.
fn guard_rows(m: &Match, cx: &SelectCx<'_>) -> bool {
    q::bound(m, "mix")
        .is_ok_and(|mix| matches!(q::attr_val(cx.g, mix, "post"), Some(Val::Bool(false))))
}

/// Whether the matched root writes `logits`.
pub(crate) fn writes_logits(m: &Match, select: &SelectCx<'_>) -> bool {
    select.g.logits.is_some_and(|v| {
        select
            .g
            .nodes
            .get(m.root as usize)
            .is_some_and(|n| n.outs.first() == Some(&v))
    })
}

/// The trunk's output projection: the linear that writes `logits`.
fn guard_pick(m: &Match, cx: &SelectCx<'_>) -> bool {
    !mtp_graph(cx.g) && writes_logits(m, cx)
}

/// The wanted rows of the step (`want`, sorted).
pub(crate) fn want(e: &QEnc<'_>) -> Vec<usize> {
    e.step().want.iter().map(|&r| r as usize).collect()
}

/// The head's mixer (`head`: `output_hc_*`, Q8_0 down / up, no inject, no interleaved up).
fn head_w(ld: &mut PlanLoad, g: &Graph) -> Result<q::HcW> {
    let mix = g
        .nodes
        .iter()
        .position(|n| {
            n.op == "hc_mix"
                && matches!(
                    n.attrs.get("post"),
                    Some(konyok_mdf::resolved::AttrVal::Val(Val::Bool(false)))
                )
        })
        .ok_or_else(|| Error::Format("q head: no head mix (hc_mix post: false)".into()))?;
    hc_head(ld, mix as u32)
}

/// [`q::hc_w`] of a mix without an inject slot (the head's: `hc_w` asks for the slot): norm,
/// down and up (Q8_0 unless `KONYOK_Q4X_HC_NATIVE`), under `hc_w`'s keys.
fn hc_head(ld: &mut PlanLoad, mix: konyok_ir::NodeId) -> Result<q::HcW> {
    let hc_q8 = std::env::var("KONYOK_Q4X_HC_NATIVE").map_or(true, |v| v == "0");
    let key = |s: &str| format!("q.hc.{mix}.{s}");
    let up0 = ld.wt(mix, "up")?;
    let up = q::rows_wt(ld, &key("up"), &up0, 0, up0.rows, hc_q8)?;
    let down0 = ld.wt(mix, "down")?;
    let down = q::rows_wt(ld, &key("down"), &down0, 0, down0.rows, hc_q8)?;
    q::add_fmt(ld, &down);
    q::add_fmt(ld, &up);
    Ok(q::HcW {
        norm: ld.vec(mix, "norm")?,
        down,
        up,
        inject: None,
        up_il: None,
    })
}

fn prepare_last(m: &Match, lx: &mut LoadCx<'_>) -> Result<Prep> {
    let g = lx.g;
    let _ = q::bound(m, "post")?;
    let ld = q::plan_load(lx)?;
    let hp = Hp::of(ld)?;
    let norm = head_w(ld, g)?.norm;
    let rows = (ld.max_t() * hp.hc * hp.n_embd * 4) as u64;
    let trunk = (!ld.headless()).then(|| ld.scratch("q.mtp.h", rows));
    let il = hp.n_layer as i32 - 1;
    Ok(Pre(context(ld, hp, LastW { norm, mtp_h: trunk }, il)).prep())
}

fn prepare_rows(m: &Match, lx: &mut LoadCx<'_>) -> Result<Prep> {
    let g = lx.g;
    let mix = q::bound(m, "mix")?;
    let mtp = mtp_graph(g);
    let ld = q::plan_load(lx)?;
    let hp = Hp::of(ld)?;
    let head = hc_head(ld, mix)?;
    Ok(Pre(context(ld, hp, RowsW { head, mtp }, -1)).prep())
}

fn prepare_pick(m: &Match, lx: &mut LoadCx<'_>) -> Result<Prep> {
    let g = lx.g;
    let lv = g
        .logits
        .ok_or_else(|| Error::Format("q_pick: the graph has no logits".into()))?;
    let ld = q::plan_load(lx)?;
    let hp = Hp::of(ld)?;
    let output = q::wt(ld, m, "output", "w")?;
    let logits = ld.logits(lv, (hp.n_vocab * 4) as u64);
    let l = PickW {
        output,
        logits,
        chosen: ld.io(Io::Chosen),
        uni: ld.io(Io::Uniforms),
        drafts: ld.io(Io::Drafts),
        kept: ld.io(Io::Kept),
    };
    Ok(Pre(context(ld, hp, l, -1)).prep())
}

fn emit_last(_m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    emit_one(p, e, "F-q-20", q_head_rows::emit)
}

/// `hc_mix(&head, nw, None, true, None, -1)` through S-q-2's fragments, then the `result_norm` tap.
fn emit_rows(_m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let c = Pre::<RowsW>::of(p, e)?;
    let mut e = QEnc::new(e);
    let nw = match c.l.mtp {
        true => super::q_mtp::picks(&mut e),
        false => want(&e).len(),
    };
    if nw == 0 {
        return Ok(());
    }
    let mut h = Cx {
        hp: c.hp.clone(),
        l: HcK {
            h: c.l.head.clone(),
            post: None,
            norm: true,
            inj: None,
            il: -1,
            attn: false,
        },
        a: c.a.clone(),
        s: c.s.clone(),
        k: c.k.clone(),
        st: St {
            il: -1,
            nt: nw,
            ..c.st.clone()
        },
    };
    q_hc::prologue(&mut e);
    q::run(&q_hc::frags(), &mut h, &mut e)?;
    if !c.l.mtp && e.only().is_none() {
        let cur = c.a.cur.clone();
        e.tap("result_norm", -1, &cur, c.hp.n_embd, nw.min(c.k.tap_rows))?;
    }
    Ok(())
}

fn emit_pick(_m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    emit_one(p, e, "F-q-21", q_head_pick::emit)
}
