// SPDX-License-Identifier: Apache-2.0

//! Task S-q-5 (S, T-S;  §3.6): the PLE layer, kernel `q_ple` (root `ngram_gate(x,
//! concat(linear(ngram_rows(tokens)), linear(..)))`, with the previous layer's FFN combine
//! `hc_post` that wrote `x` when there is one): `forward_chunk_once`'s PLE branch (`hc_mix(hc_attn,
//! post = inj_f, norm = false)`, the `l_last` tap) and `Engine::ple_layer` of
//! `plugins/konyok-model-qwen4exp/src/metal/mod.rs` (`1991–2009` at `4c1df10`, `@m 4199–4254`). The
//! rows of `ngram_rows` are made on the host by `q_embed` (S-q-1), before the embedding, as the
//! engine does.
//!
//! `W` ([`PleK`]): `ple` (the engine's `PleW`: `key`, `value`, `nk`, `nq`, `nc`, `conv` (f32)),
//! `il`, `comb` (the combine-only `hc_mix` call: the next site's [`HcK`] with `norm` false and no
//! `inj`, emitted through F-q-07 `q_hc_pre`; `None` on layer 0). State ([`Sq`]): `ple_hist` (part 0
//! of the block's `conv`), its verify snapshots `c.s.hslot` (part [`HSLOT`], `c.s.sslot` set
//! as the on switch).
//!
//! Fragments: the combine (seam code over F-q-07), F-q-14 `q_ple_gate` (the whole `ple_layer`;
//! header `let pw = c.l.ple.clone(); let (il, nt) = (c.l.il, c.st.nt);`). Accept: `cargo test -p
//! konyok-exec --test mk_q_ple_seam`; the fragment `--test mk_q_ple`.

#![allow(dead_code)]

use super::attn_rows::state_offset;
use super::q::{self, Act, Cx, Hp, Knobs, PleW, Pre, QEnc, QK, Sq, St};
use super::q_hc::{self, HcK, POST};
use super::{conv_rows, q_hc_pre, q_ple_gate};
use crate::plan::frag::Frag;
use konyok_core::{Error, Result};
use konyok_ir::kernel::{Encoder, LoadCx, Prep};
use konyok_ir::{Match, NodeId, Pat, SelectCx};

const fn op(brick: &'static str, args: &'static [Pat], bind: &'static str) -> Pat {
    Pat::Op {
        brick,
        args,
        bind,
        export: false,
    }
}

/// The block (`models/qwen4exp.mdf.yaml` `blocks.ple`).
pub(crate) const PAT: Pat = op(
    "ngram_gate",
    &[
        Pat::Opt(&POST),
        op(
            "concat",
            &[
                op(
                    "linear",
                    &[op("ngram_rows", &[Pat::Any("ids")], "ple_rows")],
                    "ple_key",
                ),
                op("linear", &[Pat::Any("er")], "ple_value"),
            ],
            "ple_kv",
        ),
    ],
    "ple_gate",
);

static DECL: konyok_ir::KernelDecl = q::decl(&PAT, 10);

pub(crate) static Q_PLE: QK = QK {
    id: "q_ple",
    decl: &DECL,
    guard,
    prepare,
    emit,
};
konyok_core::register!(konyok_ir::KernelRegistry, Q_PLE);

/// The kernel's part.
#[derive(Clone, Debug)]
pub(crate) struct PleK {
    pub ple: PleW,
    pub il: usize,
    /// The previous layer's FFN combine (`hc_mix(&l.hc_attn, nt, Some(&inj_f), false, None, il)`).
    pub comb: Option<HcK>,
}

fn guard(_m: &Match, _cx: &SelectCx<'_>) -> bool {
    true
}

fn prepare(m: &Match, lx: &mut LoadCx<'_>) -> Result<Prep> {
    let g = lx.g;
    let gate = q::bound(m, "ple_gate")?;
    let il = q::layer(g, gate);
    let st = g.nodes.get(gate as usize).and_then(|n| n.state);
    let post = m.nodes.iter().any(|n| n.bind == "post");
    let y = g
        .nodes
        .get(gate as usize)
        .and_then(|n| n.outs.first().copied());
    let mix = g
        .nodes
        .iter()
        .position(|n| n.op == "hc_mix" && y.is_some_and(|y| n.ins.first() == Some(&y)))
        .map(|i| i as NodeId);
    let ld = q::plan_load(lx)?;
    let hp = Hp::of(ld)?;
    let a = Act::of(ld, &hp);
    let ple = PleW {
        key: q::wt(ld, m, "ple_key", "w")?,
        value: q::wt(ld, m, "ple_value", "w")?,
        nk: q::vec(ld, m, "ple_gate", "nk")?,
        nq: q::vec(ld, m, "ple_gate", "nq")?,
        nc: q::vec(ld, m, "ple_gate", "nc")?,
        conv: q::vec(ld, m, "ple_gate", "conv")?,
    };
    let comb = match (post, mix) {
        (false, _) => None,
        (true, None) => {
            return Err(Error::Format(format!(
                "q_ple: layer {il}: no hc_mix reads the PLE output"
            )));
        }
        (true, Some(mix)) => Some(HcK {
            h: q::hc_w(ld, &hp, mix, true)?,
            post: Some(a.inj_f.clone()),
            norm: false,
            inj: None,
            il: il as i32,
            attn: true,
        }),
    };
    let hist = ((hp.ple_conv.saturating_sub(1)) * hp.ple_ngram * hp.hc * hp.n_embd * 4) as u64;
    let p = q::state_parts(ld, st, &[(0, hist)])?;
    let mut s = Sq::none(&a);
    s.ple_hist = p[0].clone();
    if let Some(st) = st.filter(|_| ld.undo_rows() > 1) {
        s.hslot = super::q_state::ple_snapshots(ld, &hp, st);
        s.sslot = Some(s.hslot.clone());
    }
    let k = Knobs::of(ld);
    Ok(Pre(Cx {
        hp,
        l: PleK { ple, il, comb },
        a,
        s,
        k,
        st: St {
            il: il as i32,
            ..St::default()
        },
    })
    .prep())
}

pub(crate) fn frags<'a>() -> [Frag<Cx<PleK>, QEnc<'a>>; 2] {
    [
        Frag {
            id: "combine",
            emit: combine,
        },
        Frag {
            id: "F-q-14",
            emit: q_ple_gate::emit,
        },
    ]
}

/// `forward_chunk_once`: `hc_mix(&l.hc_attn, nt, Some(&inj_f), false, None, il)` (through
/// F-q-07; F-q-08 does nothing without `norm`), then the `l_last` tap of the layer before.
fn combine(c: &mut Cx<PleK>, e: &mut QEnc<'_>) -> Result<()> {
    let Some(h) = c.l.comb.clone() else {
        return Ok(());
    };
    let mut hc = Cx {
        hp: c.hp.clone(),
        l: h,
        a: c.a.clone(),
        s: c.s.clone(),
        k: c.k.clone(),
        st: c.st.clone(),
    };
    q_hc::prologue(e);
    q_hc_pre::emit(&mut hc, e)?;
    let (n, nc, nt) = (c.hp.n_embd, c.hp.hc, c.st.nt);
    let xi = e.xi();
    let xb = c.a.xs[xi].clone();
    e.tap(
        "l_last",
        c.l.il as i32 - 1,
        &xb,
        n,
        nc * nt.min(c.k.tap_rows),
    )
}

/// The combine once over every row; the PLE layer per sequence (BAT-06,
/// §2: `ple_conv` reads and writes the slot's conv history), `pemb` and the residual streams
/// from the sequence's first row. The decode rows of several sequences share the gate, and the conv
/// too when every slot's history can be addressed from one binding.
fn emit(_m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let mut c = Pre::<PleK>::of(p, e)?;
    q::run(&frags()[..1], &mut c, &mut QEnc::new(&mut *e))?;
    if e.seqs().len() <= 1 || e.only().is_some() {
        return q::per_seq(&c, e, &at_ple, &mut |c, e| q::run(&frags()[1..], c, e));
    }
    q_ple_gate::gate(&mut c, &mut QEnc::new(&mut *e))?;
    match histories(&c, e)? {
        Some(table) => q_ple_gate::conv_all(&c, &mut QEnc::new(e), &table),
        None => q::per_seq(&c, e, &at_conv, &mut q_ple_gate::conv),
    }
}

/// Per sequence its words of [`conv_rows`]' table (`None`: a history is too long for the kernel, or a
/// slot's place is not known).
fn histories(
    c: &Cx<PleK>,
    e: &mut dyn Encoder,
) -> Result<Option<Vec<[u64; conv_rows::SEQUENCE_WORDS]>>> {
    let sequences = e.seqs().to_vec();
    let kept = c.hp.ple_conv.saturating_sub(1) * c.hp.ple_ngram;
    if kept > conv_rows::MAX_HISTORY {
        return Ok(None);
    }
    let mut table = Vec::with_capacity(sequences.len());
    for (index, sequence) in sequences.iter().enumerate() {
        let rows = sequence.rows.len();
        e.focus(Some(index))?;
        let history = state_offset(e, &c.s.ple_hist, size_of::<f32>());
        let snapshots = if q_ple_gate::snapshots(c, rows) {
            state_offset(e, &c.s.hslot, size_of::<f32>()).map(|first| first + 1)
        } else {
            Some(0)
        };
        e.focus(None)?;
        let (Some(history), Some(snapshots)) = (history, snapshots) else {
            return Ok(None);
        };
        table.push([sequence.rows.start as u64, rows as u64, history, snapshots]);
    }
    Ok(Some(table))
}

/// [`at_ple`], and the gate's rows from row `first_row`.
fn at_conv(c: &mut Cx<PleK>, first_row: usize) {
    at_ple(c, first_row);
    let row = c.hp.hc * c.hp.n_embd * 4;
    c.a.pgated = q::from_row(&c.a.pgated, first_row, row);
    c.a.pnorm = q::from_row(&c.a.pnorm, first_row, row);
}

/// [`q::per_seq`]'s `at` of the PLE layer: `pemb [T][n]`, `xs [T][hc][n]` from row `r0`.
fn at_ple(c: &mut Cx<PleK>, r0: usize) {
    let n = c.hp.n_embd * 4;
    let x = c.hp.hc * n;
    c.a.pemb = q::from_row(&c.a.pemb, r0, n);
    c.a.xs = [
        q::from_row(&c.a.xs[0], r0, x),
        q::from_row(&c.a.xs[1], r0, x),
    ];
}
