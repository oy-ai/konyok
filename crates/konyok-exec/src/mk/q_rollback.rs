// SPDX-License-Identifier: Apache-2.0

//! Task F-q-25 (H, T-M;  §3.6; from S-q-9): `Engine::encode_rollback`
//! (`1481–1505` at `4c1df10`, `@m 3022–3069`): with a pending rollback to `keep` rows, every GDN
//! layer's delta-net state restored from its snapshot slot (`rb_ssm`) and its conv history rebuilt
//! from the saved raw inputs (`rb_conv`, the current buffer by `flip`), the PLE history restored
//! (`rb_ple`). Moved with the substitution table of `mk/q.rs`; the per-layer `self.seq.*[&il]` =
//! the entries of `c.l.gdn`, `self.seq.hslot` / `ple_hist` = `c.l.ple`, `pending_rb.take()` =
//! [`q_state::take_rb`]. Accept: `cargo test -p konyok-exec --test mk_q_state_seam`.

use super::attn_rows::state_offset;
use super::history_rows;
use super::q::{self, Cx, QEnc};
use super::q_state::{self, StateW};
use crate::plan::cx::B;
use konyok_core::{Error, Result};
use konyok_ir::kernel::Encoder;

/// The register of a call of several sequences: the rows its sequence keeps of its last call, whose
/// state lies in their snapshot and not in the state itself (0: the state is the current one).
pub(crate) const KEPT_ROWS: &str = "q.kept";

fn refuse_past_snapshots(keep: usize, rows: usize) -> Result<()> {
    if keep >= rows {
        return Err(Error::Internal(format!(
            "rollback to row {keep} of the last call: snapshots cover calls of at most {rows} rows"
        )));
    }
    Ok(())
}

pub(crate) fn emit(c: &mut Cx<StateW>, e: &mut QEnc<'_>) -> Result<()> {
    let Some(m) = q_state::take_rb(e) else {
        return Ok(());
    };
    refuse_past_snapshots(m, c.k.undo_rows)?;
    let hp = c.hp.clone();
    let st = hp.ssm_vheads * hp.ssm_state * hp.ssm_state;
    let ch = hp.conv_ch();
    let prb = e.pso("q_gdn_conv_rb")?;
    for l in c.l.gdn.clone() {
        restore_state(e, &l.sslot, &l.ssm, m, st)?;
        let (sa, sb) = l.conv.clone();
        let (cur, old) = if e.flip() { (sb, sa) } else { (sa, sb) };
        let qs = l.qsave.clone();
        e.dispatch(
            "rb_conv",
            &prb,
            &[&old, &qs, &cur],
            &[ch as u64, m as u64],
            (ch.div_ceil(256), 1, 1),
            256,
        );
    }
    restore_ngrams(c, e, m)
}

/// The state after the first `kept` rows of the last call becomes the state: `values` of it.
pub(crate) fn restore_state(
    e: &mut QEnc<'_>,
    snapshots: &B,
    state: &B,
    kept: usize,
    values: usize,
) -> Result<()> {
    let copy = e.pso("q_copy")?;
    e.dispatch(
        "rb_ssm",
        &copy,
        &[&snapshots.at((kept - 1) * values * 4, values * 4), state],
        &[values as u64],
        (values.div_ceil(256), 1, 1),
        256,
    );
    Ok(())
}

/// The history of the n-gram layer after the first `m` rows of the last call.
fn restore_ngrams(c: &Cx<StateW>, e: &mut QEnc<'_>, m: usize) -> Result<()> {
    if let Some((hist, hs)) = c.l.ple.clone() {
        let pc = e.pso("q_copy")?;
        let history_len = q_state::ple_hist(&c.hp);
        e.dispatch(
            "rb_ple",
            &pc,
            &[&hs.at((m - 1) * history_len * 4, history_len * 4), &hist],
            &[history_len as u64],
            (history_len.div_ceil(256), 1, 1),
            256,
        );
    }
    Ok(())
}

/// The prologue of a call of several sequences: the convolution histories of all that roll back in
/// one launch per layer, and for each the register [`KEPT_ROWS`] with the snapshot its states start
/// from, which the layers read. `false`, with nothing done: the encoder cannot place a slot's parts.
pub(crate) fn emit_shared(c: &Cx<StateW>, e: &mut dyn Encoder) -> Result<bool> {
    let count = e.seqs().len();
    let mut back = Vec::new();
    for index in 0..count {
        e.focus(Some(index))?;
        let keep = e.regs(q_state::R_RB)[0] as usize;
        let flipped = !QEnc::new(&mut *e).flip();
        e.focus(None)?;
        refuse_past_snapshots(keep, c.k.undo_rows)?;
        if keep > 0 {
            back.push((index, keep, flipped));
        }
    }
    let mut tables = Vec::with_capacity(c.l.gdn.len());
    for layer in c.l.gdn.iter().filter(|_| !back.is_empty()) {
        let mut table = Vec::with_capacity(back.len() * history_rows::SEQUENCE_WORDS);
        for &(index, keep, flipped) in &back {
            e.focus(Some(index))?;
            let parts = [&layer.conv.0, &layer.conv.1, &layer.qsave]
                .map(|part| state_offset(&mut *e, part, size_of::<f32>()));
            e.focus(None)?;
            let [Some(first_history), Some(second_history), Some(channel_rows)] = parts else {
                return Ok(false);
            };
            let sequence = history_rows::Sequence {
                keep,
                flipped,
                first_history,
                second_history,
                channel_rows,
            };
            table.extend(sequence.words());
        }
        tables.push((layer, table));
    }
    let channels = c.hp.conv_ch();
    for (layer, table) in tables {
        let mut encoder = QEnc::new(&mut *e);
        let pipeline = encoder.pso(history_rows::ENTRY)?;
        let mut info = vec![0; history_rows::HEAD_WORDS];
        info[0] = channels as u64;
        info.extend(table);
        encoder.dispatch(
            "rb_conv",
            &pipeline,
            &[&layer.conv.0, &layer.conv.1, &layer.qsave],
            &info,
            (channels.div_ceil(history_rows::THREADS), back.len(), 1),
            history_rows::THREADS,
        );
    }
    q::per_seq(c, e, &|_, _| {}, &mut |c, e| {
        let flip = e.flip();
        e.set_flip(!flip);
        let keep = q_state::take_rb(e);
        e.e.regs(KEPT_ROWS)[0] = keep.unwrap_or(0) as u64;
        keep.map_or(Ok(()), |keep| restore_ngrams(c, e, keep))
    })?;
    Ok(true)
}
