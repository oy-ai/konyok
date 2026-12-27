// SPDX-License-Identifier: Apache-2.0

//! Task F-q-14 (H, T-M;  §3.6; stub from S-q-5): `Engine::ple_layer`: the key / value pair, `ple_gate`, the tap, `ple_conv` into `x` (`plugins/konyok-model-qwen4exp/src/
//! metal/mod.rs` `1991–2009` (`@m 4199–4254`) at `4c1df10`; the function of this name on an earlier branch).
//!
//! Replace the `not_yet` body by the moved lines with the substitution table of `mk/q.rs` and the
//! fragment header of `mk/q_ple.rs`. Accept: `cargo test -p konyok-exec --test mk_q_ple -- f_q_14`.

use super::q::{Cx, QEnc, fb};
use super::q_ple::PleK;
use super::{conv_rows, q_mm2};
use konyok_core::Result;

pub(crate) fn emit(c: &mut Cx<PleK>, e: &mut QEnc<'_>) -> Result<()> {
    gate(c, e)?;
    conv(c, e)
}

/// The key / value pair, `ple_gate` and the tap: each row on its own, so a decode call of several
/// sequences runs them once over all its rows.
pub(crate) fn gate(c: &mut Cx<PleK>, e: &mut QEnc<'_>) -> Result<()> {
    let pw = c.l.ple.clone();
    let (il, nt) = (c.l.il, c.st.nt);
    let hp = &c.hp;
    let (n, hc, eps) = (hp.n_embd, hp.hc, hp.eps);
    let a = &c.a;
    let (pemb, pkey, pval, pgated, pnorm, pgate, x) = (
        a.pemb.clone(),
        a.pkey.clone(),
        a.pval.clone(),
        a.pgated.clone(),
        a.pnorm.clone(),
        a.pgate.clone(),
        a.xs[e.xi()].clone(),
    );
    q_mm2::mm2(c, e, &pw.key, &pw.value, &pemb, n, &pkey, &pval, nt)?;
    let p = e.pso("q_ple_gate")?;
    e.dispatch(
        "ple_gate",
        &p,
        &[
            &pkey, &pval, &x, &pw.nk, &pw.nq, &pw.nc, &pgated, &pnorm, &pgate,
        ],
        &[n as u64, hc as u64, fb(eps)],
        (hc, nt, 1),
        256,
    );
    e.tap("ple_gate", il as i32, &pgate, hc, nt.min(c.k.tap_rows))
}

/// Whether a run of `nt` rows of one sequence keeps the history after each of them.
pub(crate) fn snapshots(c: &Cx<PleK>, nt: usize) -> bool {
    (2..=c.k.undo_rows).contains(&nt) && !c.s.sslot.is_none()
}

/// `ple_conv` into the residual streams, from and to the sequence's history.
pub(crate) fn conv(c: &mut Cx<PleK>, e: &mut QEnc<'_>) -> Result<()> {
    let pw = c.l.ple.clone();
    let nt = c.st.nt;
    let channels = c.hp.hc * c.hp.n_embd;
    let (taps, dilation) = (c.hp.ple_conv, c.hp.ple_ngram);
    let (gated, normed, x) = (
        c.a.pgated.clone(),
        c.a.pnorm.clone(),
        c.a.xs[e.xi()].clone(),
    );
    let hist = c.s.ple_hist.clone();
    let p = e.pso("q_ple_conv")?;
    let snap = snapshots(c, nt);
    let hs = if snap {
        c.s.hslot.clone()
    } else {
        c.a.placeholder.clone()
    };
    e.dispatch(
        "ple_conv",
        &p,
        &[&normed, &gated, &hist, &pw.conv, &x, &hs],
        &[
            channels as u64,
            nt as u64,
            taps as u64,
            dilation as u64,
            u64::from(snap),
        ],
        (channels.div_ceil(256), 1, 1),
        256,
    );
    Ok(())
}

/// `ple_conv` of every sequence of the call in one launch. `table`: per sequence its first row, its
/// rows, the first value of its history and of its snapshots ([`conv_rows`]).
pub(crate) fn conv_all(
    c: &Cx<PleK>,
    e: &mut QEnc<'_>,
    table: &[[u64; conv_rows::SEQUENCE_WORDS]],
) -> Result<()> {
    let channels = c.hp.hc * c.hp.n_embd;
    let pipeline = e.pso(conv_rows::ENTRY)?;
    let streams = c.a.xs[e.xi()].clone();
    let mut info = vec![
        channels as u64,
        c.hp.ple_conv as u64,
        c.hp.ple_ngram as u64,
        0,
    ];
    info.extend(table.iter().flatten());
    e.dispatch(
        "ple_conv_rows",
        &pipeline,
        &[
            &c.a.pnorm,
            &c.a.pgated,
            &c.s.ple_hist,
            &c.l.ple.conv,
            &streams,
            if c.s.sslot.is_none() {
                &c.a.placeholder
            } else {
                &c.s.hslot
            },
        ],
        &info,
        (channels.div_ceil(conv_rows::THREADS), table.len(), 1),
        conv_rows::THREADS,
    );
    Ok(())
}
