// SPDX-License-Identifier: Apache-2.0

//! Task S-q-3 (S, T-S;  §3.6): the gated delta-net block, kernel `q_gdn` (root =
//! the block's `ssm_out` linear: `linear(gate(rms_norm(gdn(short_conv(linear(h)), linear(h),
//! linear(h))), linear(h)))`): `Engine::gdn` of `plugins/konyok-model-qwen4exp/src/metal/mod.rs`
//! (`1827–1894` at `4c1df10`, `@m 3724–3927`).
//!
//! `W` ([`GdnK`]): `mixer` (the engine's `Mixer::Gdn`: `qkv`, `gate` (views of the fused
//! `attn_qkv_gate` when the file has it), `beta`, `alpha`, `beta_alpha` (one F32 copy of both: the fused
//! `ssm_beta_alpha` decoded, or the two F32 tensors stacked), `conv` (f32), `dt`, `a`, `norm`,
//! `out`), `il`, the prologue's `prefill` ([`prefill`]). State ([`Sq`]): `conv` (parts 0, 1: the two
//! history buffers), `ssm` (part 2) of the block's `rec`.
//!
//! Fragments (each starts with the moved fn's header: `let Mixer::Gdn { .. } = c.l.mixer.clone()
//! else { unreachable!() };` → `else { return Err(Error::Internal(..)) }`, `let il = c.l.il;
//! let nt = c.st.nt;`, the `hp` and `ac` lets): F-q-09 `q_gdn_pre` (the `qkv`/`gate` GEMVs and the
//! prefill branch through its `return Ok(())`; its `if` is the prologue's `c.l.prefill`), F-q-10
//! `q_gdn_dec` (from `let own_ab` to the end; guard `if c.l.prefill { return Ok(()) }`).

#![allow(dead_code)]

use super::attn_rows::state_offset;
use super::q::{self, Act, Cx, GEMV_T, Hp, Knobs, Mixer, Pre, QEnc, QK, Sq, St};
use super::q_rollback::{KEPT_ROWS, restore_state};
use super::{delta_net_rows, q_gdn_dec, q_gdn_pre};
use crate::plan::cx::B;
use crate::plan::frag::Frag;
use konyok_core::Result;
use konyok_ir::kernel::{Encoder, LoadCx, Prep};
use konyok_ir::{Match, Pat, SelectCx};

const fn op(brick: &'static str, args: &'static [Pat], bind: &'static str) -> Pat {
    Pat::Op {
        brick,
        args,
        bind,
        export: false,
    }
}

const H: Pat = Pat::Any("h");

/// The block (`models/qwen4exp.mdf.yaml` `blocks.gdn`).
pub(crate) const PAT: Pat = op(
    "linear",
    &[op(
        "gate",
        &[
            op(
                "rms_norm",
                &[op(
                    "gdn",
                    &[
                        op("short_conv", &[op("linear", &[H], "wqkv")], "conv1d"),
                        op("linear", &[H], "alpha"),
                        op("linear", &[H], "beta"),
                    ],
                    "gdn",
                )],
                "ssm_norm",
            ),
            op("linear", &[H], "wqkv_gate"),
        ],
        "final_output",
    )],
    "ssm_out",
);

static DECL: konyok_ir::KernelDecl = q::decl(&PAT, 10);

pub(crate) static Q_GDN: QK = QK {
    id: "q_gdn",
    decl: &DECL,
    guard,
    prepare,
    emit,
};
konyok_core::register!(konyok_ir::KernelRegistry, Q_GDN);

/// The kernel's part.
#[derive(Clone, Debug)]
pub(crate) struct GdnK {
    pub mixer: Mixer,
    pub il: usize,
    /// Prologue: the prefill branch ([`prefill`]).
    pub prefill: bool,
    /// The decode rows of several sequences: the `qkv` / `gate` and `ssm_out` projections run
    /// once over every row ([`emit`]); the fragments run what lies between them.
    pub lifted: bool,
}

fn guard(_m: &Match, _cx: &SelectCx<'_>) -> bool {
    true
}

/// `gdn`'s prefill branch: more rows than the GEMVs take, unless `KONYOK_Q4X_GDN_FUSED_PREFILL`.
pub(crate) fn prefill(nt: usize) -> bool {
    nt > GEMV_T && std::env::var("KONYOK_Q4X_GDN_FUSED_PREFILL").map_or(true, |v| v == "0")
}

fn prepare(m: &Match, lx: &mut LoadCx<'_>) -> Result<Prep> {
    let g = lx.g;
    let gn = q::bound(m, "gdn")?;
    let il = q::layer(g, gn);
    let st = g.nodes.get(gn as usize).and_then(|n| n.state);
    let ld = q::plan_load(lx)?;
    let hp = Hp::of(ld)?;
    let a = Act::of(ld, &hp);
    let key = |s: &str| format!("q.gdn.{il}.{s}");
    let (nq, inner, hv) = (hp.conv_ch(), hp.ssm_inner, hp.ssm_vheads);
    let fused_qkv = ld.wt(q::bound(m, "wqkv")?, "w")?;
    let (qkv, gate) = if fused_qkv.rows == nq + inner {
        q::add_fmt(ld, &fused_qkv);
        (
            q::rows_wt(ld, &key("qkv"), &fused_qkv, 0, nq, false)?,
            q::rows_wt(ld, &key("gate"), &fused_qkv, nq, inner, false)?,
        )
    } else {
        q::matrix(ld, &fused_qkv)?;
        (fused_qkv, q::wt(ld, m, "wqkv_gate", "w")?)
    };
    let fused_beta = ld.wt(q::bound(m, "beta")?, "w")?;
    let (beta, alpha, beta_alpha) = if fused_beta.rows == 2 * hv {
        q::add_fmt(ld, &fused_beta);
        let cat = q::f32_rows(ld, &key("beta_alpha"), &fused_beta, 0, 2 * hv)?;
        (
            q::rows_view(&cat, 0, hv),
            q::rows_view(&cat, hv, hv),
            Some(cat),
        )
    } else {
        q::matrix(ld, &fused_beta)?;
        let alpha = q::wt(ld, m, "alpha", "w")?;
        let cat = q::cat2(ld, &key("beta_alpha"), &fused_beta, &alpha)?;
        (fused_beta, alpha, cat)
    };
    let mixer = Mixer::Gdn {
        qkv,
        gate,
        beta,
        alpha,
        beta_alpha,
        conv: q::vec(ld, m, "conv1d", "k")?,
        dt: q::vec(ld, m, "gdn", "dt")?,
        a: q::vec(ld, m, "gdn", "a")?,
        norm: q::vec(ld, m, "ssm_norm", "g")?,
        out: q::wt(ld, m, "ssm_out", "w")?,
    };
    let f4 = 4u64;
    let hist = ((hp.ssm_conv - 1) * nq) as u64 * f4;
    let cells = (hv * hp.ssm_state * hp.ssm_state) as u64 * f4;
    let p = q::state_parts(ld, st, &[(0, hist), (0, hist), (0, cells)])?;
    let mut s = Sq::none(&a);
    s.conv = (p[0].clone(), p[1].clone());
    s.ssm = p[2].clone();
    if let Some(st) = st.filter(|_| ld.undo_rows() > 1) {
        let (state_snapshots, conv_snapshots) = super::q_state::snapshots(ld, &hp, st);
        s.sslot = Some(state_snapshots);
        s.qsave = Some(conv_snapshots);
    }
    let k = Knobs::of(ld);
    Ok(Pre(Cx {
        hp,
        l: GdnK {
            mixer,
            il,
            prefill: false,
            lifted: false,
        },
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

pub(crate) fn frags<'a>() -> [Frag<Cx<GdnK>, QEnc<'a>>; 2] {
    [
        Frag {
            id: "F-q-09",
            emit: q_gdn_pre::emit,
        },
        Frag {
            id: "F-q-10",
            emit: q_gdn_dec::emit,
        },
    ]
}

/// Per sequence (BAT-06,  §2: the conv window and delta-net state are the
/// slot's): the prologue on the sequence's rows, `cur` / `bo` from its first row. A batched call
/// never mixes prefill and decode rows, so each sequence takes the branch it takes alone.
///
/// Decode rows of several sequences: the `qkv` / `gate` and `ssm_out` projections run once over
/// every row (a decode row's sums do not depend on the call's other rows), and so does the core
/// ([`q_gdn_dec::bat`]) where [`sequence_table`] can place every sequence; else it runs per
/// sequence. One sequence keeps the launch list of the per-sequence form.
fn emit(_m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let mut c = Pre::<GdnK>::of(p, e)?;
    if e.seqs().len() <= 1 || e.only().is_some() {
        return q::per_seq(&c, e, &q::at_mixer, &mut |c, e| {
            c.l.prefill = prefill(c.st.pick(c.st.nt));
            q::run(&frags(), c, e)
        });
    }
    c.l.lifted = true;
    let mut all = c.clone();
    q_gdn_pre::proj(&mut all, &mut QEnc::new(&mut *e))?;
    match sequence_table(&c, e)? {
        Some(table) => q_gdn_dec::bat(&mut all, &mut QEnc::new(&mut *e), &table)?,
        None => q::per_seq(&c, e, &at_lifted, &mut |c, e| {
            restore(c, e)?;
            q::run(&frags(), c, e)
        })?,
    }
    q_gdn_dec::out(&mut all, &mut QEnc::new(e))
}

/// The table of a [`delta_net_rows`] launch over the call's sequences, or `None` when the kernel
/// cannot take one of them: another state size, beta and alpha products computed apart, more rows
/// than it holds, or a slot whose state the encoder cannot place ([`state_offset`]).
fn sequence_table(c: &Cx<GdnK>, e: &mut dyn Encoder) -> Result<Option<Vec<u64>>> {
    if c.hp.ssm_state != delta_net_rows::STATE || !q_gdn_dec::own_products(c, c.st.nt) {
        return Ok(None);
    }
    let sequences = e.seqs().to_vec();
    let mut table = Vec::with_capacity(sequences.len() * delta_net_rows::SEQUENCE_WORDS);
    for (index, sequence) in sequences.iter().enumerate() {
        if sequence.rows.len() > delta_net_rows::MAX_ROWS {
            return Ok(None);
        }
        e.focus(Some(index))?;
        let placed = place(c, e, sequence.rows.clone());
        e.focus(None)?;
        let Some(placed) = placed else {
            return Ok(None);
        };
        table.extend(placed.words());
    }
    Ok(Some(table))
}

/// Brings the focused sequence's state back from the snapshot it starts from ([`KEPT_ROWS`]).
fn restore(c: &Cx<GdnK>, e: &mut QEnc<'_>) -> Result<()> {
    let kept = e.e.regs(KEPT_ROWS)[0] as usize;
    match &c.s.sslot {
        Some(snapshots) if kept > 0 => {
            let values = c.hp.ssm_vheads * c.hp.ssm_state * c.hp.ssm_state;
            restore_state(e, snapshots, &c.s.ssm, kept, values)
        }
        _ => Ok(()),
    }
}

/// The focused sequence's `rows` and where its slot's parts lie.
fn place(
    c: &Cx<GdnK>,
    e: &mut dyn Encoder,
    rows: std::ops::Range<usize>,
) -> Option<delta_net_rows::Sequence> {
    let kept = e.regs(KEPT_ROWS)[0] as usize;
    let mut offset = |part: &B| state_offset(&mut *e, part, size_of::<f32>());
    let (first_part, second_part) = &c.s.conv;
    let keeps_rows = q_gdn_dec::keeps_snapshots(c, rows.len());
    let (channel_rows, state_rows) = if keeps_rows || kept > 0 {
        (offset(c.s.qsave.as_ref()?)?, offset(c.s.sslot.as_ref()?)?)
    } else {
        (0, 0)
    };
    Some(delta_net_rows::Sequence {
        first_row: rows.start,
        rows: rows.len(),
        keeps_rows,
        kept,
        first_history: offset(first_part)?,
        second_history: offset(second_part)?,
        state: offset(&c.s.ssm)?,
        channel_rows,
        state_rows,
        flipped: QEnc::new(e).flip(),
    })
}

/// [`q::per_seq`]'s `at` of the lifted decode: [`q::at_mixer`], and the projections' rows
/// (`qkv [T][conv_ch]`, `z` / `gy [T][hv·s]`) from row `first_row`.
fn at_lifted(c: &mut Cx<GdnK>, first_row: usize) {
    q::at_mixer(c, first_row);
    let (channel_bytes, value_bytes) = (c.hp.conv_ch() * 4, c.hp.ssm_vheads * c.hp.ssm_state * 4);
    c.a.qkv = q::from_row(&c.a.qkv, first_row, channel_bytes);
    c.a.z = q::from_row(&c.a.z, first_row, value_bytes);
    c.a.gy = q::from_row(&c.a.gy, first_row, value_bytes);
}

#[cfg(test)]
mod tests {
    /// The prologue of `gdn` per `nt` (no `KONYOK_Q4X_GDN_FUSED_PREFILL`): the prefill branch past the
    /// GEMV rows.
    #[test]
    fn prologue_table() {
        if std::env::var_os("KONYOK_Q4X_GDN_FUSED_PREFILL").is_some() {
            return;
        }
        let want: Vec<(usize, bool)> = (1..=40).map(|t| (t, t > 8)).collect();
        assert_eq!(super::q::table(40, super::prefill), want);
    }
}
