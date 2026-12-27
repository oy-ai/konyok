// SPDX-License-Identifier: Apache-2.0

//! Task F-q-23 (H, T-M;  §3.6; from S-q-8): the MTP-only lines of
//! `Engine::mtp_layer` (`2326–2380` at `4c1df10`, `@m 5321–5474`), split over the three kernels
//! of `mk/q_mtp.rs`: [`stage`] (from `self.xa_key = None` through `self.mm(e, &m.eh, ..)`),
//! [`post`] (the last combine `mtp_post`, `mtp_keep_r`, `mtp_r_to_x`), [`pick`] (the draft head:
//! the output GEMV over the sub-vocabulary or the whole vocabulary, `mtp_argmax`, `mtp_vmap`).
//! The sites, attention and FFN between them are the trunk's kernels; the head mix is `q_rows`.
//! Moved with the substitution table of `mk/q.rs`; `m.<buf>` = `c.l.m.<buf>`, `h` / `tokens` /
//! `slot` from the pass ([`q_mtp::pass`]), `nr` / `pos` = the step's rows / position. A fill pass
//! (`slot` `None`) stops after the attention (`post` and `pick` emit nothing). Accept: `cargo
//! test -p konyok-exec --test mk_q_mtp_seam`; the trace `attach::mtp_in_file` with W2-18's chain.

use super::q::{self, Cx, QEnc};
use super::q_mtp::{self, InW, PickW, PostW};
use super::shared_q::last_combine;
use super::{gather_rows, q_mm};
use konyok_core::Result;

/// `mtp_layer` up to the first site: embedding, staged rows, `eh_proj` on every stream.
pub(crate) fn stage(c: &mut Cx<InW>, e: &mut QEnc<'_>) -> Result<()> {
    let ps = q_mtp::pass(e);
    let nr = c.st.nt;
    let hp = c.hp.clone();
    let (n, hc) = (hp.n_embd, hp.hc);
    let row = hc * n;
    let m = c.l.m.clone();
    let from: Vec<u64> = e.step().want.iter().map(|&row| row.into()).collect();
    let h = match ps.trunk_row {
        Some(_) if !from.is_empty() => {
            let gather = e.pso(gather_rows::ENTRY)?;
            let info = [&[row as u64], &from[..]].concat();
            e.dispatch(
                "gather_rows",
                &gather,
                &[&m.h, &m.r],
                &info,
                (row.div_ceil(gather_rows::THREADS), nr, 1),
                gather_rows::THREADS,
            );
            m.r.at(0, nr * row * 4)
        }
        Some(r) => m.h.at(r * row * 4, nr * row * 4),
        None => m.r.at(0, nr * row * 4),
    };
    let tokens = match (ps.token_row, ps.slot) {
        (Some(r), _) => m.tok.at(r * 4, nr * 4),
        (None, Some(j)) => m.drafts(j.saturating_sub(ps.back.max(1)), nr)?,
        (None, None) => m.tok.at(0, nr * 4),
    };
    e.set_xa_key(None);
    let pe = e.pso("q_embed")?;
    let te = c.l.tok_embd.clone();
    e.dispatch(
        "mtp_embed",
        &pe,
        &[&te.buf, &tokens, &m.e],
        &super::q_embed::embed_words(&te, n, 1),
        (n.div_ceil(256), nr, 1),
        256,
    );
    let pst = e.pso("q_mtp_stage")?;
    e.dispatch(
        "mtp_stage",
        &pst,
        &[&m.e, &h, &c.l.enorm, &c.l.hnorm, &m.cat],
        &[n as u64, hc as u64, q::fb(hp.eps)],
        (hc, nr, 1),
        256,
    );
    e.set_xi(0);
    let x = c.a.xs[0].clone();
    let eh = c.l.eh.clone();
    q_mm::mm(c, e, &eh, &m.cat, 2 * n, &x, nr * hc)
}

/// `mtp_layer`'s last combine and the kept residual: the last row's, or every request's.
pub(crate) fn post(c: &mut Cx<PostW>, e: &mut QEnc<'_>) -> Result<()> {
    let ps = q_mtp::pass(e);
    if ps.slot.is_none() {
        return Ok(());
    }
    let nr = c.st.nt;
    let row = c.hp.hc * c.hp.n_embd;
    let m = c.l.m.clone();
    let combined = last_combine(c, e, "mtp_post", &c.l.norm)?;
    let kept = q_mtp::picks(e);
    let pc = e.pso("q_copy")?;
    e.dispatch(
        "mtp_keep_r",
        &pc,
        &[
            &combined.at((nr - kept) * row * 4, kept * row * 4),
            &m.r.at(0, kept * row * 4),
        ],
        &[(kept * row) as u64],
        ((kept * row).div_ceil(256), 1, 1),
        256,
    );
    if nr > kept {
        e.dispatch(
            "mtp_r_to_x",
            &pc,
            &[&m.r.at(0, row * 4), &combined],
            &[row as u64],
            (row.div_ceil(256), 1, 1),
            256,
        );
    }
    Ok(())
}

/// `mtp_layer`'s draft head after the head mix: over the pass's last row, which [`post`] moved to
/// row 0, or over every row ([`q_mtp::picks`]).
pub(crate) fn pick(c: &mut Cx<PickW>, e: &mut QEnc<'_>) -> Result<()> {
    let Some(slot) = q_mtp::pass(e).slot else {
        return Ok(());
    };
    let picks = q_mtp::picks(e);
    let n = c.hp.n_embd;
    let cur = c.a.cur.clone();
    let lgb = c.a.logits.clone();
    let sub = c.l.sub.clone();
    let head = match &sub {
        Some((rows, _)) => rows.clone(),
        None => c.l.output.clone(),
    };
    let columns = match &sub {
        Some((rows, _)) => rows.rows,
        None => c.hp.n_vocab,
    };
    let drafts = c.l.m.drafts(slot, picks)?;
    let sure = q_mtp::entries(&c.l.sure, slot, picks)?;
    let pa = e.pso("rated_argmax")?;
    q_mm::mm(c, e, &head, &cur, n, &lgb, picks)?;
    let bufs = [&lgb, &drafts, &sure];
    let grid = (picks, 1, 1);
    e.dispatch("mtp_argmax", &pa, &bufs, &[columns as u64], grid, 1024);
    if let Some((_, map)) = &sub {
        let pv = e.pso("q_vmap")?;
        for row in 0..picks {
            let draft = drafts.at(row * 4, 4);
            e.dispatch("mtp_vmap", &pv, &[&draft, map], &[], (1, 1, 1), 1);
        }
    }
    Ok(())
}
