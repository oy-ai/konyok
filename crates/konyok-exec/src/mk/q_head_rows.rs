// SPDX-License-Identifier: Apache-2.0

//! Task F-q-20 (H, T-M;  §3.6; from S-q-7): `forward_chunk_once`'s last
//! combine and the wanted rows (`2259–2284` at `4c1df10`, `@m 5154–5216`): the last layer's FFN
//! combine into the other residual buffer (`hc_post`, the head's norm as the unused norm
//! arguments), the `l_last` tap, the MTP block's copy of the trunk rows (`mtp_keep_h`), the
//! wanted rows gathered to rows `0..nw` (`gather_row`, `xw_to_x`). Moved with the substitution
//! table of `mk/q.rs`; `head.norm` = `c.l.norm`, `m.h` = `c.l.mtp_h`, `want` = the step's.

use super::q::{self, Cx, QEnc};
use super::q_head::{self, LastW};
use super::shared_q::last_combine;
use super::gather_rows;
use konyok_core::Result;

/// The register of the row of `mtp.h` the call's first trunk row goes to (0 unless
/// `plan/drafts.rs` piles up the rows of several calls).
pub(crate) const TRUNK_ROW: &str = "q.trunk.row";

pub(crate) fn emit(c: &mut Cx<LastW>, e: &mut QEnc<'_>) -> Result<()> {
    let nt = c.st.nt;
    let hp = &c.hp;
    let (n, hc) = (hp.n_embd, hp.hc);
    let combined = last_combine(c, e, "hc_post", &c.l.norm)?;
    e.tap(
        "l_last",
        (hp.n_layer - 1) as i32,
        &combined,
        n,
        hc * nt.min(c.k.tap_rows),
    )?;
    if let Some(h) = c.l.mtp_h.clone() {
        let pc = e.pso("q_copy")?;
        let len = nt * hc * n;
        let h = q::from_row(&h, e.e.regs(TRUNK_ROW)[0] as usize, hc * n * 4);
        e.dispatch(
            "mtp_keep_h",
            &pc,
            &[&combined, &h],
            &[len as u64],
            (len.div_ceil(256), 1, 1),
            256,
        );
    }
    let want = q_head::want(e);
    let nw = want.len();
    if nw > 0 {
        let row = hc * n;
        let pc = e.pso("q_copy")?;
        let xw = c.a.xw.clone();
        let once = (2..=gather_rows::MAX_ROWS).contains(&nw) && e.e.seqs().len() > 1;
        if once {
            let gather = e.pso(gather_rows::ENTRY)?;
            let mut info = vec![row as u64];
            info.extend(want.iter().map(|&wanted| wanted as u64));
            e.dispatch(
                "gather_rows",
                &gather,
                &[&combined, &xw],
                &info,
                (row.div_ceil(gather_rows::THREADS), nw, 1),
                gather_rows::THREADS,
            );
        }
        for (i, &r) in want.iter().enumerate().filter(|_| !once) {
            e.dispatch(
                "gather_row",
                &pc,
                &[
                    &combined.at(r * row * 4, row * 4),
                    &xw.at(i * row * 4, row * 4),
                ],
                &[row as u64],
                (row.div_ceil(256), 1, 1),
                256,
            );
        }
        e.dispatch(
            "xw_to_x",
            &pc,
            &[&xw, &combined],
            &[(nw * row) as u64],
            ((nw * row).div_ceil(256), 1, 1),
            256,
        );
    }
    Ok(())
}
