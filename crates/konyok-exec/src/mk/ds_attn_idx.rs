// SPDX-License-Identifier: Apache-2.0

//! Task F-ds-11 (H, T-M): the indexer of a top-k source (`if c.p.ratio != 0 && c.p.tsrc == c.p.il as i32 && c.st.need`): `iq`, `iw`, `idx_qh` + `idx_score_mm` or `idx_score`, `ds:metal/mod.rs` (at `4c1df10`) lines `1752–1807`. Substitution
//! table: `mk/ds.rs` and the head of `mk/ds_attn.rs`; context and buffers: `mk/ds_attn.rs`.
//!
//! Locals of the moved lines, bound at the top of `emit` (nothing else changes):
//!
//! ```ignore
//! let (n, hd, nh, eps, row_w, nblk) = (c.st.n, c.st.hd, c.st.nh, c.st.eps, c.st.row_w, c.st.nblk);
//! let (il, ratio, rw) = (c.p.il, c.p.ratio, c.p.rw);
//! let (p0, nt) = (e.step().p0, e.step().nt);
//! let (cur, qr_raw, qr, kvr, q, ao, oa, att) = (c.a.cur.clone(), c.a.qr_raw.clone(), c.a.qr.clone(), c.a.kvr.clone(), c.a.q.clone(), c.a.ao.clone(), c.a.oa.clone(), c.a.att.clone());
//! let (iq, iw, score, blist, kc) = (c.a.iq.clone(), c.a.iw.clone(), c.a.score.clone(), c.a.blist.clone(), c.p.kc.clone());
//! let l = c.l.clone(); // `self.layers[il]` → `c.l`
//! let p_x = e.pso("ds_x")?; // each `p_*` of `forward_chunk` (1555–1571) the lines use
//! ```
//!

use super::ds::{self, DsEnc, Src};
use super::ds_attn::AttnCx;
use super::ds_mm;
use konyok_core::{Error, Result};

/// F-ds-11. On the matrix units the queries go to half first, and the rows outside the candidate
/// blocks are never scored (`-inf` in the kernel).
pub fn emit(c: &mut AttnCx, e: &mut DsEnc<'_>) -> Result<()> {
    let (n, hd, row_w, nblk) = (c.st.n, c.st.hd, c.st.row_w, c.st.nblk);
    let (il, ratio, rw) = (c.p.il, c.p.ratio, c.p.rw);
    let (p0, nt) = (e.step().p0, e.step().nt);
    let (cur, qr) = (c.a.cur.clone(), c.a.qr.clone());
    let (iq, iw, score) = (c.a.iq.clone(), c.a.iw.clone(), c.a.score.clone());
    let l = c.l.clone();
    let p_score = e.pso("ds_idx_score")?;
    if ratio != 0 && c.p.tsrc == il as i32 && c.st.need {
        let wq = l
            .idx_q_b
            .as_ref()
            .ok_or_else(|| Error::Format("indexer q".into()))?;
        let wp = l
            .idx_proj
            .as_ref()
            .ok_or_else(|| Error::Format("indexer proj".into()))?;
        ds_mm::mm(
            c,
            e,
            wq,
            &qr,
            Src::Rows {
                xs: c.hp.q_lora,
                grp: (0, 0),
            },
            &iq,
            c.hp.idx_heads * c.hp.idx_dim,
            nt,
        )?;
        ds_mm::mm(
            c,
            e,
            wp,
            &cur,
            Src::Rows { xs: n, grp: (0, 0) },
            &iw,
            c.hp.idx_heads,
            nt,
        )?;
        let rowsb = c.p.rows_src.clone();
        let mut info = vec![
            c.hp.idx_heads as u64,
            c.hp.idx_dim as u64,
            c.hp.n_rot as u64,
            p0 as u64,
            ratio as u64,
            c.st.nmax as u64,
            hd as u64,
            row_w as u64,
            ds::fb(1.0 / ((c.hp.idx_dim * c.hp.idx_heads) as f32).sqrt()),
        ];
        info.extend(rw);
        if c.st.mma_idx {
            let p_qh = e.pso("ds_idx_qh")?;
            let mut qi = vec![
                c.hp.idx_heads as u64,
                c.hp.idx_dim as u64,
                c.hp.n_rot as u64,
                p0 as u64,
            ];
            qi.extend(rw);
            let iqh = c.a.iqh.clone();
            e.dispatch(
                "idx_qh",
                &p_qh,
                &[&iq, &iqh],
                &qi,
                (c.hp.idx_heads, nt, 1),
                128,
            );
            let p_mm = e.pso("ds_idx_score_mm")?;
            let mi = [
                c.hp.idx_heads as u64,
                c.hp.idx_dim as u64,
                p0 as u64,
                ratio as u64,
                c.st.nmax as u64,
                hd as u64,
                row_w as u64,
                nt as u64,
                ds::fb(1.0 / ((c.hp.idx_dim * c.hp.idx_heads) as f32).sqrt()),
                u64::from(c.st.cand_in),
                c.hp.cand_bs as u64,
                nblk as u64,
            ];
            let kb = if c.st.cand_in {
                c.a.bkeep.clone()
            } else {
                score.clone()
            };
            e.dispatch(
                "idx_score_mm",
                &p_mm,
                &[&iqh, &iw, &rowsb, &score, &kb],
                &mi,
                (c.st.nmax.div_ceil(64), nt.div_ceil(4), 1),
                256,
            );
        } else {
            e.dispatch(
                "idx_score",
                &p_score,
                &[&iq, &iw, &rowsb, &score],
                &info,
                (c.st.nmax.div_ceil(64), nt, 1),
                256,
            );
        }
    }
    Ok(())
}
