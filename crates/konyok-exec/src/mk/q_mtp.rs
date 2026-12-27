// SPDX-License-Identifier: Apache-2.0

//! Task S-q-8 (S, T-S;  §3.6): the q MTP (nextn) head, attached as
//! `models/qwen4exp_mtp.mdf.yaml` (`attach.mtp`, W2-18 `plan/attach.rs`). Sources: `MtpW`,
//! `mtp_subvocab` (`163–226` at `4c1df10`, `@m 244–338`), `mtp_layer` (`2326–2380`, `@m
//! 5321–5474`), `mtp_fill_chunk`, `mtp_draft` (`2384–2434`, `@m 5478–5564`) of
//! `plugins/konyok-model-qwen4exp/src/metal/mod.rs`.
//!
//! `mtp_layer` is the MDF's MTP graph in node order; its middle (the two hyper-connection sites,
//! the attention, the FFN) is the trunk's kernels (S-q-2, S-q-4, S-q-6) on the block's layer, the
//! head mix is `q_rows` (S-q-7). This seam adds the three MTP-only kernels of that graph (a graph
//! with a `port`):
//!
//! - `q_mtp_in` (root `view(linear(concat(rms_norm(embed(tokens)), scale(rms_norm(port)))))`): the
//!   next tokens' embedding (`mtp_embed`), the staged `[rms(e) enorm | rms(h_s) hnorm_s]` rows
//!   (`mtp_stage`), `eh_proj` over every stream, `xi = 0`. F-q-23 `q_mtp_layer::stage`.
//! - `q_mtp_post` (root `select_rows(hc_post(..))`): the last combine (`mtp_post`), the last row's
//!   residual kept for the chain (`mtp_keep_r`), with several rows the kept row back to row 0
//!   (`mtp_r_to_x`). F-q-23 `q_mtp_layer::post`.
//! - `q_mtp_pick` (root the `linear` writing `logits`): the draft head over the sub-vocabulary
//!   (F-q-22 `q_mtp_vocab`, the output's rows of the kept tokens) or the whole output, the draft's
//!   argmax into its slot (`mtp_argmax`), the slot mapped back to the token id (`mtp_vmap`).
//!   F-q-23 `q_mtp_layer::pick`.
//!
//! The chain: one MTP pass per draft (`mtp_draft`: the first over the trunk rows `mtp.h` with the
//! target's next tokens, then `k - 1` passes over the kept residual `mtp.r` with the previous
//! draft) and the prompt fill (`mtp_fill_chunk`: history rows, attention only) are F-q-24
//! `q_mtp_draft`: [`q_mtp_draft::passes`] lists them; the attach driver (W2-18 / BAT-07) emits
//! the MTP plan once per pass with the pass in the per-call registers [`R_PASS`] (`slot`, rows,
//! source). The kernels read it through [`pass`].
//!
//! Buffers (`MtpW`, one scratch each, shared with the trunk's `q_last` by name): `q.mtp.h`,
//! `q.mtp.e`, `q.mtp.cat`, `q.mtp.r`, `q.mtp.tok`, `q.mtp.am`.
//!
//! `W`: [`InW`], [`PostW`], [`PickW`]. Accept: `cargo test -p konyok-exec --test mk_q_mtp_seam`.

use super::q::{self, GEMV_T, Hp, Pre, QEnc};
use super::q_head::{mtp_graph, writes_logits};
use super::shared_q::{context, emit_one, register_kernel};
use super::{q_mtp_layer, q_mtp_vocab};
use crate::plan::cx::{B, PlanLoad, Wt};
use konyok_core::{Error, Result};
use konyok_ir::kernel::{Encoder, LoadCx, Prep};
use konyok_ir::{Match, Pat, SelectCx};

/// `view(linear(concat(rms_norm(embed(tokens)), scale(rms_norm(port)))))`.
pub(crate) const PAT_IN: Pat = Pat::Op {
    brick: "view",
    args: &[Pat::Op {
        brick: "linear",
        args: &[Pat::Op {
            brick: "concat",
            args: &[
                Pat::Op {
                    brick: "rms_norm",
                    args: &[Pat::Op {
                        brick: "embed",
                        args: &[Pat::Any("tokens")],
                        bind: "tok_embd",
                        export: false,
                    }],
                    bind: "enorm",
                    export: false,
                },
                Pat::Op {
                    brick: "scale",
                    args: &[Pat::Op {
                        brick: "rms_norm",
                        args: &[Pat::Op {
                            brick: "port",
                            args: &[],
                            bind: "hidden",
                            export: false,
                        }],
                        bind: "hnorm",
                        export: false,
                    }],
                    bind: "hnorm_g",
                    export: false,
                },
            ],
            bind: "stage",
            export: false,
        }],
        bind: "eh_proj",
        export: false,
    }],
    bind: "x_view",
    export: true,
};

/// `select_rows(hc_post(x, f, mf))`.
pub(crate) const PAT_POST: Pat = super::q_head::PAT_LAST;

/// `linear(xn)` writing `logits`.
pub(crate) const PAT_PICK: Pat = super::q_head::PAT_PICK;

register_kernel!(Q_MTP_IN, "q_mtp_in", PAT_IN, guard_mtp, prepare_in, emit_in);
register_kernel!(
    Q_MTP_POST,
    "q_mtp_post",
    PAT_POST,
    guard_mtp,
    prepare_post,
    emit_post
);
register_kernel!(
    Q_MTP_PICK,
    "q_mtp_pick",
    PAT_PICK,
    guard_pick,
    prepare_pick,
    emit_pick
);

/// The MTP block's buffers (`MtpW` but the weights).
#[derive(Clone, Debug)]
pub(crate) struct MtpBufs {
    /// The trunk's final residual rows `[max_t][hc][n]` (written by `q_last`).
    pub h: B,
    /// Next-token embeddings `[rows][n]`, the staged inputs `[rows][hc][2n]`.
    pub e: B,
    pub cat: B,
    /// The last MTP output residual `[requests][hc][n]` (the chained drafts' h), a row per request
    /// of the pass.
    pub r: B,
    pub tok: B,
    /// Drafted tokens (device argmaxes), one per row of the largest call.
    pub am: B,
}

impl MtpBufs {
    pub fn of(ld: &mut PlanLoad, hp: &Hp) -> MtpBufs {
        let (max_t, hd_all, n, f4) = (ld.max_t(), hp.hc * hp.n_embd, hp.n_embd, 4usize);
        let requests = ld.call_rows();
        let mut sh = |name: &'static str, len: usize| ld.scratch(name, len.max(16) as u64);
        MtpBufs {
            h: sh("q.mtp.h", max_t * hd_all * f4),
            e: sh("q.mtp.e", max_t * n * f4),
            cat: sh("q.mtp.cat", max_t * hd_all * 2 * f4),
            r: sh("q.mtp.r", requests * hd_all * f4),
            tok: sh("q.mtp.tok", (max_t + GEMV_T) * 4),
            am: sh("q.mtp.am", max_t.max(GEMV_T) * 4),
        }
    }

    /// The drafted tokens `first..first + count`; an error when the buffer ends before them.
    pub fn drafts(&self, first: usize, count: usize) -> Result<B> {
        entries(&self.am, first, count)
    }
}

/// The four-byte entries `first..first + count` of `buffer`, one per draft.
pub(crate) fn entries(buffer: &B, first: usize, count: usize) -> Result<B> {
    let held = buffer.len() / 4;
    match first.checked_add(count) {
        Some(end) if end <= held => Ok(buffer.at(first * 4, count * 4)),
        _ => Err(Error::Internal(format!(
            "MTP head: drafts {first}+{count} of a buffer of {held}"
        ))),
    }
}

/// `q_mtp_in`'s part.
#[derive(Clone, Debug)]
pub(crate) struct InW {
    /// The host's token table, as `q_embed`'s.
    pub tok_embd: Wt,
    pub eh: Wt,
    pub enorm: B,
    pub hnorm: B,
    pub m: MtpBufs,
}

/// `q_mtp_post`'s part.
#[derive(Clone, Debug)]
pub(crate) struct PostW {
    /// The MTP head mixer's norm (the combine's unused norm arguments).
    pub norm: B,
    pub m: MtpBufs,
}

/// `q_mtp_pick`'s part.
#[derive(Clone, Debug)]
pub(crate) struct PickW {
    pub output: Wt,
    /// The draft head over a sub-vocabulary: the output's rows of the kept tokens, the row → token
    /// id map (`mtp_subvocab`; `KONYOK_Q4X_MTP_VOCAB=0`: none).
    pub sub: Option<(Wt, B)>,
    /// The probability of each draft in `mtp.am` ([`SURE`]).
    pub sure: B,
    pub m: MtpBufs,
}

/// The scratch of the drafts' probabilities, one per entry of `mtp.am`, an upper bound each (`rated_argmax`).
pub(crate) const SURE: &str = "q.mtp.sure";

/// The per-call register of the pass being emitted: `[slot + 1 (0: a fill pass), the first row
/// of `mtp.h` (`u64::MAX`: `mtp.r`), the first row of `mtp.tok` + 1 (0: the previous
/// drafts, from `mtp.am[slot - back]` on), 1 (set), back (0: 1), 0]`. The pass's rows and
/// position are the step's; the step's `want`, when it names any, are the rows of `mtp.h` to read.
pub(crate) const R_PASS: &str = "q.mtp.pass";

/// One MTP pass (`mtp_layer`'s `h`, `tok`, `slot`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Pass {
    /// The draft slot (`None`: history rows of the prompt fill, attention only).
    pub slot: Option<usize>,
    /// The first row of `mtp.h` it reads (`None`: the kept residual `mtp.r`).
    pub trunk_row: Option<usize>,
    /// The first row of `mtp.tok` (`None`: the previous drafts, from `mtp.am[slot - back]` on).
    pub token_row: Option<usize>,
    /// How many drafts the pass before made (0 counts as 1).
    pub back: usize,
}

impl Pass {
    /// The pass that only stores the keys and values of its rows, their tokens from row 0 on.
    pub fn fill() -> Pass {
        Pass {
            trunk_row: Some(0),
            token_row: Some(0),
            ..Pass::default()
        }
    }

    /// What the attach driver writes into [`R_PASS`] before it emits the pass.
    pub fn regs(&self) -> [u64; 6] {
        [
            self.slot.map_or(0, |s| s as u64 + 1),
            self.trunk_row.map_or(u64::MAX, |r| r as u64),
            self.token_row.map_or(0, |r| r as u64 + 1),
            1,
            self.back as u64,
            0,
        ]
    }
}

/// The pass in [`R_PASS`]; unset (a plain emit of the plan): the first draft, rows `0..nt` of
/// `mtp.h` and `mtp.tok` (`mtp_draft`'s first `mtp_layer`).
pub(crate) fn pass(e: &mut QEnc<'_>) -> Pass {
    let r = *e.e.regs(R_PASS);
    if r[3] == 0 {
        return Pass {
            slot: Some(0),
            trunk_row: Some(0),
            token_row: Some(0),
            back: 0,
        };
    }
    Pass {
        slot: r[0].checked_sub(1).map(|s| s as usize),
        trunk_row: (r[1] != u64::MAX).then_some(r[1] as usize),
        token_row: r[2].checked_sub(1).map(|t| t as usize),
        back: r[4] as usize,
    }
}

/// How many rows of the pass being emitted pick a draft: all rows of a pass over several requests,
/// else only the last.
pub(crate) fn picks(e: &mut QEnc<'_>) -> usize {
    if e.e.seqs().len() > 1 { e.step().nt } else { 1 }
}

/// Whether the call is a fill pass of an MTP head ([`Pass::slot`] `None`): the attention block
/// only stores the rows' keys and values.
pub(crate) fn fills(e: &mut dyn Encoder) -> bool {
    let words = *e.regs(R_PASS);
    words[3] != 0 && words[0] == 0
}

fn guard_mtp(_m: &Match, cx: &SelectCx<'_>) -> bool {
    mtp_graph(cx.g)
}

fn guard_pick(m: &Match, cx: &SelectCx<'_>) -> bool {
    mtp_graph(cx.g) && writes_logits(m, cx)
}

/// The token table as `q_embed` reads it: the host's table (`src: host`) converted here where it
/// must be, since [`q::derive`] reads only the part's own file; a table of the part's file by
/// [`super::q_embed::token_table`].
fn table(ld: &mut PlanLoad, te: &Wt) -> Result<Wt> {
    let Some((src_id, name)) = q::file_of(ld, te).filter(|(s, _)| s != "main") else {
        return super::q_embed::token_table(ld, te);
    };
    if matches!(te.ty, q::Q8_0 | q::IQ4_NL) {
        return Ok(te.clone());
    }
    let src = ld
        .source(&src_id)
        .cloned()
        .ok_or_else(|| Error::NotFound(format!("q_mtp_in: source {src_id:?} is not open")))?;
    let (ty, k, n) = (te.ty, te.k, te.rows);
    let d = ld.derived("q.tok_embd", &mut |_| {
        let raw = src.tensor(&name)?;
        let bytes = if raw.bytes.is_empty() {
            Vec::new()
        } else {
            super::q_derive::to_q8(ty, raw.bytes.as_slice(), k, n)?
        };
        Ok((bytes, q::Q8_0, k, n))
    })?;
    Ok(Wt {
        fmt: crate::metal::fmt::Fmt::of_ggml(q::Q8_0),
        ty: q::Q8_0,
        k,
        rows: n,
        n_expert: 1,
        rb: k / 32 * 34,
        ..d
    })
}

fn prepare_in(m: &Match, lx: &mut LoadCx<'_>) -> Result<Prep> {
    let g = lx.g;
    let il = q::layer(g, q::bound(m, "eh_proj")?) as i32;
    let ld = q::plan_load(lx)?;
    let hp = Hp::of(ld)?;
    let te = ld.wt(q::bound(m, "tok_embd")?, "table")?;
    let tok_embd = table(ld, &te)?;
    let eh = q::wt(ld, m, "eh_proj", "w")?;
    let enorm = q::vec(ld, m, "enorm", "g")?;
    let hnorm = q::vec(ld, m, "hnorm_g", "s")?;
    let mb = MtpBufs::of(ld, &hp);
    let l = InW {
        tok_embd,
        eh,
        enorm,
        hnorm,
        m: mb,
    };
    Ok(Pre(context(ld, hp, l, il)).prep())
}

fn prepare_post(m: &Match, lx: &mut LoadCx<'_>) -> Result<Prep> {
    let g = lx.g;
    let il = q::layer(g, q::bound(m, "post")?) as i32;
    let mix = g
        .nodes
        .iter()
        .position(|n| n.op == "hc_mix" && n.name.ends_with("head_hc"))
        .or_else(|| g.nodes.iter().rposition(|n| n.op == "hc_mix"))
        .ok_or_else(|| Error::Format("q_mtp_post: no head mix".into()))?;
    let ld = q::plan_load(lx)?;
    let hp = Hp::of(ld)?;
    let norm = ld.vec(mix as u32, "norm")?;
    let mb = MtpBufs::of(ld, &hp);
    Ok(Pre(context(ld, hp, PostW { norm, m: mb }, il)).prep())
}

fn prepare_pick(m: &Match, lx: &mut LoadCx<'_>) -> Result<Prep> {
    let ld = q::plan_load(lx)?;
    let hp = Hp::of(ld)?;
    let output = q::wt(ld, m, "output", "w")?;
    let sub = if std::env::var("KONYOK_Q4X_MTP_VOCAB").map_or(true, |v| v != "0") {
        sub(ld, &output)?
    } else {
        None
    };
    let mb = MtpBufs::of(ld, &hp);
    let sure = ld.scratch(SURE, mb.am.len() as u64);
    let part = PickW {
        output,
        sub,
        sure,
        m: mb,
    };
    let logits = ld.scratch("q.logits", (ld.head_rows() * hp.n_vocab * 4) as u64);
    let mut picked = context(ld, hp, part, -1);
    picked.a.logits = logits;
    Ok(Pre(picked).prep())
}

/// `mtp_subvocab`: the output's rows of the tokens F-q-22 keeps (`q_mtp_vocab::ids` over the
/// main file's `tokenizer.ggml.tokens` / `token_type`) and the row → token id map, both derived at
/// load. `None` without a token list (a header: the list is a digest), for an output that is not
/// one matrix of the main file, or one whose rows are not the vocabulary.
fn sub(ld: &mut PlanLoad, output: &Wt) -> Result<Option<(Wt, B)>> {
    let Some(src) = ld.source("main").cloned() else {
        return Ok(None);
    };
    let meta = src.metadata();
    let Some(toks) = meta.get("tokenizer.ggml.tokens").and_then(|v| v.as_array()) else {
        return Ok(None);
    };
    if toks.len() != output.rows || output.n_expert != 1 {
        return Ok(None);
    }
    let Some((sid, name)) = q::file_of(ld, output) else {
        return Ok(None);
    };
    if sid != "main" {
        return Ok(None);
    }
    let types: Option<Vec<Option<f64>>> = meta
        .get("tokenizer.ggml.token_type")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().map(|v| v.as_f64()).collect());
    let toks: Vec<Option<&str>> = toks.iter().map(|v| v.as_str()).collect();
    let lim: usize = std::env::var("KONYOK_Q4X_MTP_VOCAB_LIM")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(98304);
    let ids = q_mtp_vocab::ids(&toks, types.as_deref(), lim)?;
    let (rb, ty, k, nr) = (output.rb, output.ty, output.k, ids.len());
    let off = output.buf.0.off as usize;
    let rows = ld.derived("q.mtp.sub", &mut |s| {
        let t = s.tensor(&name)?;
        if t.bytes.is_empty() {
            return Ok((Vec::new(), ty, k, nr));
        }
        let mut v = Vec::with_capacity(nr * rb);
        for &id in &ids {
            let o = off + id as usize * rb;
            let row = t
                .bytes
                .as_slice()
                .get(o..o + rb)
                .ok_or_else(|| Error::Format(format!("{name}: row {id} past the tensor")))?;
            v.extend_from_slice(row);
        }
        Ok((v, ty, k, nr))
    })?;
    let map = ld.derived("q.mtp.vmap", &mut |_| {
        Ok((
            ids.iter().flat_map(|i| i.to_le_bytes()).collect(),
            q::F32,
            1,
            nr,
        ))
    })?;
    Ok(Some((
        Wt {
            fmt: output.fmt,
            ty,
            k,
            rows: nr,
            n_expert: 1,
            rb,
            buf: rows.buf,
        },
        map.buf,
    )))
}

/// A pass of several requests that drafts has one row of each. A fill pass takes any rows of them.
fn rows_fit(e: &mut dyn Encoder) -> Result<()> {
    let single = e.seqs().iter().all(|seq| seq.rows.len() == 1);
    let several = e.seqs().len() > 1;
    let pass = pass(&mut QEnc::new(e));
    if several && pass.slot.is_some() && !single {
        return Err(Error::Unsupported(
            "q MTP pass: drafts of several requests with more than a row each".into(),
        ));
    }
    Ok(())
}

fn emit_in(_m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    rows_fit(e)?;
    emit_one(p, e, "F-q-23", q_mtp_layer::stage)
}

fn emit_post(_m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    rows_fit(e)?;
    emit_one(p, e, "F-q-23", q_mtp_layer::post)
}

fn emit_pick(_m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    rows_fit(e)?;
    emit_one(p, e, "F-q-23", q_mtp_layer::pick)
}
