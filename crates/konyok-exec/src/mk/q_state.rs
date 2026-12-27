// SPDX-License-Identifier: Apache-2.0

//! Task S-q-9 (S, T-S;  §3.6): the q family's verify snapshots and rollback.
//! Sources: `Seq` (`sslot`, `qsave`, `hslot`), `enable_snapshots_rows` (`1444–1479` at
//! `4c1df10`, `@m 2970–3004`), `rollback` and `encode_rollback` (`1481–1505`, `@m 3006–3069`) of
//! `plugins/konyok-model-qwen4exp/src/metal/mod.rs`.
//!
//! **Snapshot slots** are more parts of the recurrent states, fixed-size, for calls of `R` rows
//! (`PlanLoad::undo_rows`): GDN `rec` (S-q-3 parts 0, 1 the conv pair, 2 the delta-net
//! state) part [`SSLOT`] = the state after each verify row but the last `[R - 1][Hv][S][S]`,
//! part [`QSAVE`] = the raw conv inputs `[R][ch]`; PLE `conv` (S-q-5 part 0 the history)
//! part [`HSLOT`] = the history after each row `[R][(K-1) dil][hc n]`. [`snapshots`] declares
//! them; a GDN / PLE kernel that writes snapshots (`c.k.undo_rows`) takes its `c.s.sslot`, `qsave`,
//! `hslot` from it (S-q-3 / S-q-5 leave them `None` until the plan turns snapshots on).
//!
//! **Rollback**: `Engine::rollback(keep)` truncates the tokens and leaves `pending_rb = Some(keep)`;
//! the next call's command stream starts by restoring every GDN state, conv history and the PLE
//! history to the state after row `keep - 1`. In the plan the pending count is the per-call
//! register [`R_RB`] (`[keep, 0, ..]`, 0: none), written by the decode driver's rollback (W2-17 /
//! BAT-07, which keeps `last_snap`); the restore is F-q-25 `q_rollback`, emitted first by kernel
//! `q_state`.
//!
//! Kernel `q_state` (root `embed(tokens)`, the trunk's, rank 11 over S-q-1's `q_embed` at 10):
//! the call prologue of `forward_chunk_once` before the embedding: the rollback (F-q-25), then
//! S-q-1's `q_embed` (its prepare and emit, unchanged). The optimistic-decode backup between
//! them is streaming-only (S-q-10, not in M3).
//!
//! `W`: [`StateW`]. Accept: `cargo test -p konyok-exec --test mk_q_state_seam`.

use super::q::{self, Act, Cx, Hp, Knobs, QEnc, QK, Sq, St};
use super::q_embed;
use super::q_head::mtp_graph;
use super::q_rollback;
use crate::plan::cx::{B, PlanLoad};
use crate::plan::frag::Frag;
use crate::plan::state::Tail;
use konyok_core::{Error, Result};
use konyok_ir::kernel::{Encoder, LoadCx, Prep};
use konyok_ir::{Graph, Match, SelectCx};

/// GDN `rec` part: the states after each verify row but the last.
pub(crate) const SSLOT: u8 = 3;
/// GDN `rec` part: the raw conv inputs of the verify rows.
pub(crate) const QSAVE: u8 = 4;
/// PLE `conv` part: the history after each verify row.
pub(crate) const HSLOT: u8 = 1;

/// The per-call register of a pending rollback: `[keep, 0, 0, 0, 0, 0]` (0: none).
pub(crate) const R_RB: &str = crate::plan::device::SEQ_RB;

static DECL: konyok_ir::KernelDecl = q::decl(&q_embed::PAT, 11);

pub(crate) static Q_STATE: QK = QK {
    id: "q_state",
    decl: &DECL,
    guard,
    prepare,
    emit,
};
konyok_core::register!(konyok_ir::KernelRegistry, Q_STATE);

/// One GDN layer's state parts and snapshots.
#[derive(Clone, Debug)]
pub(crate) struct GdnSnap {
    pub conv: (B, B),
    pub ssm: B,
    pub sslot: B,
    pub qsave: B,
}

/// `q_state`'s part: every recurrent state the rollback restores.
#[derive(Clone, Debug)]
pub(crate) struct StateW {
    pub gdn: Vec<GdnSnap>,
    /// The PLE history and its snapshots (a model with PLE).
    pub ple: Option<(B, B)>,
}

/// The trunk's embedding (the MTP graph's `embed` is `q_mtp_in`'s).
fn guard(_m: &Match, cx: &SelectCx<'_>) -> bool {
    !mtp_graph(cx.g)
}

/// Rows the snapshot parts hold: none where a sequence never goes back into a call.
fn kept_rows(load: &PlanLoad) -> u64 {
    match load.undo_rows() {
        1 => 0,
        rows => rows as u64,
    }
}

/// The snapshot parts of a GDN layer's state `st`: (`sslot`, `qsave`).
pub(crate) fn snapshots(ld: &mut PlanLoad, hp: &Hp, st: u32) -> (B, B) {
    let f4 = 4u64;
    let cells = (hp.ssm_vheads * hp.ssm_state * hp.ssm_state) as u64 * f4;
    let rows = kept_rows(ld);
    q::tails(ld, Some(st), &[(SSLOT, Tail::Verify), (QSAVE, Tail::Verify)]);
    (
        ld.state(st, SSLOT, 0, rows.saturating_sub(1) * cells),
        ld.state(st, QSAVE, 0, rows * hp.conv_ch() as u64 * f4),
    )
}

/// The PLE history's snapshot part of state `st`.
pub(crate) fn ple_snapshots(ld: &mut PlanLoad, hp: &Hp, st: u32) -> B {
    q::tails(ld, Some(st), &[(HSLOT, Tail::Verify)]);
    ld.state(st, HSLOT, 0, kept_rows(ld) * ple_hist(hp) as u64 * 4)
}

/// Floats of the PLE conv history `(K-1) dil hc n`.
pub(crate) fn ple_hist(hp: &Hp) -> usize {
    hp.ple_conv.saturating_sub(1) * hp.ple_ngram * hp.hc * hp.n_embd
}

/// The states of the graph's nodes of brick `op`, in layer order.
fn states(g: &Graph, op: &str) -> Vec<u32> {
    g.nodes
        .iter()
        .filter(|n| n.op == op)
        .filter_map(|n| n.state)
        .collect()
}

/// What `q_state` keeps: its context and S-q-1's prepared embedding.
struct Both {
    c: Cx<StateW>,
    embed: Prep,
}

fn prepare(m: &Match, lx: &mut LoadCx<'_>) -> Result<Prep> {
    let g = lx.g;
    let gdn_st = states(g, "gdn");
    let ple_st = states(g, "ngram_gate");
    let embed = (q_embed::Q_EMBED.prepare)(m, &mut LoadCx { g, x: &mut *lx.x })?;
    let ld = q::plan_load(lx)?;
    let hp = Hp::of(ld)?;
    let f4 = 4u64;
    let hist = (hp.ssm_conv.saturating_sub(1) * hp.conv_ch()) as u64 * f4;
    let cells = (hp.ssm_vheads * hp.ssm_state * hp.ssm_state) as u64 * f4;
    let mut gdn = Vec::with_capacity(gdn_st.len());
    for st in gdn_st {
        let p = q::state_parts(ld, Some(st), &[(0, hist), (0, hist), (0, cells)])?;
        let (sslot, qsave) = snapshots(ld, &hp, st);
        gdn.push(GdnSnap {
            conv: (p[0].clone(), p[1].clone()),
            ssm: p[2].clone(),
            sslot,
            qsave,
        });
    }
    let ple = match ple_st.first() {
        Some(&st) if hp.ple_layer.is_some() => {
            let h = (ple_hist(&hp) * 4) as u64;
            let p = q::state_parts(ld, Some(st), &[(0, h)])?;
            Some((p[0].clone(), ple_snapshots(ld, &hp, st)))
        }
        _ => None,
    };
    let a = Act::of(ld, &hp);
    let s = Sq::none(&a);
    let k = Knobs::of(ld);
    let c = Cx {
        hp,
        l: StateW { gdn, ple },
        a,
        s,
        k,
        st: St::default(),
    };
    Ok(Prep(Box::new(Both { c, embed })))
}

fn frags<'a>() -> [Frag<Cx<StateW>, QEnc<'a>>; 1] {
    [Frag {
        id: "F-q-25",
        emit: q_rollback::emit,
    }]
}

/// The pending rollback of this call (`pending_rb.take()`): the register [`R_RB`], cleared.
pub(crate) fn take_rb(e: &mut QEnc<'_>) -> Option<usize> {
    let r = e.e.regs(R_RB);
    let keep = r[0] as usize;
    r[0] = 0;
    (keep > 0).then_some(keep)
}

fn emit(m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let both =
        p.0.downcast_ref::<Both>()
            .ok_or_else(|| Error::Internal("q_state: foreign Prep".into()))?;
    let mut c = both.c.clone();
    c.st.nt = e.step().nt;
    c.st.pos0 = e.step().p0;
    let shared = e.seqs().len() > 1 && e.only().is_none();
    if !(shared && q_rollback::emit_shared(&c, &mut *e)?) {
        q::per_seq(&c, &mut *e, &|_, _| {}, &mut |c, qe| {
            let f = qe.flip();
            qe.set_flip(!f);
            q::run(&frags(), c, qe)
        })?;
    }
    (q_embed::Q_EMBED.emit)(m, &both.embed, e)
}
