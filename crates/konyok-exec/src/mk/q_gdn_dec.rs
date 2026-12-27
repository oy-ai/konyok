// SPDX-License-Identifier: Apache-2.0

//! Task F-q-10 (H, T-M;  §3.6; stub from S-q-3): `Engine::gdn` from `let own_ab`: the decode beta / alpha, the fused conv + recurrence (snapshot slots when `c.k.snap`), `ssm_out`, the tap (`plugins/konyok-model-qwen4exp/src/
//! metal/mod.rs` `1873–1894` (`@m 3801–3927`) at `4c1df10`; the function of this name on an earlier branch).
//!
//! Replace the `not_yet` body by the moved lines with the substitution table of `mk/q.rs` and the
//! fragment header of `mk/q_gdn.rs`; first line `if c.l.prefill { return Ok(()) }`. Accept: `cargo test -p konyok-exec --test mk_q_gdn -- f_q_10`.

use super::attn_rows::TABLE;
use super::q::{Cx, F32, GEMV_T, Mixer, QEnc, fb};
use super::q_gdn::GdnK;
use super::{delta_net_rows, q_mm, q_mm2};
use konyok_core::{Error, Result};

/// Whether the decode kernel computes the beta and alpha products of `rows` rows itself.
pub(crate) fn own_products(c: &Cx<GdnK>, rows: usize) -> bool {
    let Mixer::Gdn { beta, alpha, .. } = &c.l.mixer else {
        return false;
    };
    c.st.pick(rows) <= GEMV_T
        && beta.ty == F32
        && alpha.ty == F32
        && c.hp.n_embd.is_multiple_of(4)
        && std::env::var("KONYOK_Q4X_NO_OWNAB").map_or(true, |v| v == "0")
}

/// Whether a sequence's `rows` decode rows write rollback snapshots.
pub(crate) fn keeps_snapshots(c: &Cx<GdnK>, rows: usize) -> bool {
    (2..=c.k.undo_rows).contains(&rows) && !c.s.sslot.is_none()
}

pub(crate) fn emit(c: &mut Cx<GdnK>, e: &mut QEnc<'_>) -> Result<()> {
    if c.l.prefill {
        return Ok(());
    }
    let Mixer::Gdn {
        beta,
        alpha,
        conv,
        dt,
        a,
        norm,
        out,
        ..
    } = c.l.mixer.clone()
    else {
        return Err(Error::Internal("q_gdn: not a Gdn layer".into()));
    };
    let il = c.l.il;
    let nt = c.st.nt;
    let hp = &c.hp;
    let (n, ch, hk, hv, s, eps) = (
        hp.n_embd,
        hp.conv_ch(),
        hp.ssm_groups,
        hp.ssm_vheads,
        hp.ssm_state,
        hp.eps,
    );
    let (cur, qkvb, z, bb, ab, gy, bo, placeholder) = {
        let ac = &c.a;
        (
            ac.cur.clone(),
            ac.qkv.clone(),
            ac.z.clone(),
            ac.beta.clone(),
            ac.alpha.clone(),
            ac.gy.clone(),
            ac.bo.clone(),
            ac.placeholder.clone(),
        )
    };
    let own_ab = own_products(c, nt);
    if !own_ab {
        q_mm2::mm2(c, e, &beta, &alpha, &cur, n, &bb, &ab, nt)?;
    }
    let (sa, sb) = c.s.conv.clone();
    let (st_in, st_out) = if e.flip() { (sb, sa) } else { (sa, sb) };
    let ssm = c.s.ssm.clone();
    let p = e.pso("q_gdn_fused")?;
    let snap = keeps_snapshots(c, nt);
    let (qsave, sslot) = if snap {
        (
            c.s.qsave.clone().unwrap_or_else(|| placeholder.clone()),
            c.s.sslot.clone().unwrap_or_else(|| placeholder.clone()),
        )
    } else {
        (placeholder.clone(), placeholder.clone())
    };
    e.dispatch(
        "gdn_fused",
        &p,
        &[
            &qkvb, &z, &bb, &ab, &conv, &st_in, &st_out, &dt, &a, &ssm, &norm, &gy, &beta.buf,
            &alpha.buf, &cur, &qsave, &sslot,
        ],
        &[
            nt as u64,
            hk as u64,
            hv as u64,
            ch as u64,
            fb(eps),
            ch as u64,
            (hv * s) as u64,
            u64::from(own_ab),
            n as u64,
            u64::from(snap),
            (hv * s * s) as u64,
        ],
        (hv, 1, 1),
        1024,
    );
    if c.l.lifted {
        return Ok(());
    }
    q_mm::mm(c, e, &out, &gy, hv * s, &bo, nt)?;
    e.tap("linear_attn_out", il as i32, &bo, n, nt.min(c.k.tap_rows))?;
    Ok(())
}

/// `ssm_out` over the call's rows and the tap (the lifted decode of [`super::q_gdn`]).
pub(crate) fn out(c: &mut Cx<GdnK>, e: &mut QEnc<'_>) -> Result<()> {
    let Mixer::Gdn { out, .. } = c.l.mixer.clone() else {
        return Err(Error::Internal("q_gdn: not a Gdn layer".into()));
    };
    let (embed, rows) = (c.hp.n_embd, c.st.nt);
    let width = c.hp.ssm_vheads * c.hp.ssm_state;
    let (gated, bo) = (c.a.gy.clone(), c.a.bo.clone());
    q_mm::mm(c, e, &out, &gated, width, &bo, rows)?;
    let tapped = rows.min(c.k.tap_rows);
    e.tap("linear_attn_out", c.l.il as i32, &bo, embed, tapped)
}

/// The convolution, recurrence and gated norm of every sequence of the call in one launch
/// ([`delta_net_rows`]; `table`: its words per sequence). Both history parts are bound; each
/// sequence reads the one that is current for it and writes the other.
pub(crate) fn bat(c: &mut Cx<GdnK>, e: &mut QEnc<'_>, table: &[u64]) -> Result<()> {
    let Mixer::Gdn {
        beta,
        alpha,
        conv,
        dt,
        a,
        norm,
        ..
    } = c.l.mixer.clone()
    else {
        return Err(Error::Internal("q_gdn: not a Gdn layer".into()));
    };
    let hp = &c.hp;
    let (first_part, second_part) = &c.s.conv;
    let channel_rows = c.s.qsave.as_ref().unwrap_or(&c.a.placeholder);
    let state_rows = c.s.sslot.as_ref().unwrap_or(&c.a.placeholder);
    let pipeline = e.pso("delta_net_rows")?;
    let mut info = vec![
        0,
        hp.ssm_groups as u64,
        hp.ssm_vheads as u64,
        hp.conv_ch() as u64,
        fb(hp.eps),
        hp.conv_ch() as u64,
        (hp.ssm_vheads * hp.ssm_state) as u64,
        1,
        hp.n_embd as u64,
        0,
        (hp.ssm_vheads * hp.ssm_state * hp.ssm_state) as u64,
    ];
    info.resize(TABLE, 0);
    let bound = [
        &c.a.qkv,
        &c.a.z,
        channel_rows,
        state_rows,
        &conv,
        first_part,
        second_part,
        &dt,
        &a,
        &c.s.ssm,
        &norm,
        &c.a.gy,
        &beta.buf,
        &alpha.buf,
        &c.a.cur,
    ];
    let words = delta_net_rows::SEQUENCE_WORDS;
    for sequences in table.chunks(delta_net_rows::MAX_SEQUENCES * words) {
        info.truncate(TABLE);
        info.extend_from_slice(sequences);
        e.dispatch(
            "seq_delta_net",
            &pipeline,
            &bound,
            &info,
            (hp.ssm_vheads, sequences.len() / words, 1),
            delta_net_rows::THREADS as usize,
        );
    }
    Ok(())
}
