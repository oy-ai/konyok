// SPDX-License-Identifier: Apache-2.0

//! Task F-ds-12 (H, T-M): the candidate-block mask and the top-k of an index source (`cand_apply`, `topk`, `cand_bmax`, `topk_blocks`, `cand_bits`; `(sb, cb)` = `c.p.sel`; `cand_ready = true` is dropped: `c.st.cand_in` of the later layers), `ds:metal/mod.rs` (at `4c1df10`) lines `1808–1825`. Substitution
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

use super::ds::DsEnc;
use super::ds_attn::AttnCx;
use konyok_core::Result;

/// F-ds-12.
pub fn emit(c: &mut AttnCx, e: &mut DsEnc<'_>) -> Result<()> {
    let (il, ratio, nblk) = (c.p.il, c.p.ratio, c.st.nblk);
    let (p0, nt) = (e.step().p0, e.step().nt);
    let (nmax, score) = (c.st.nmax, c.a.score.clone());
    let p_topk = e.pso(if c.k.idx_v0 { "ds_topk_v0" } else { "ds_topk" })?;
    if c.p.ratio != 0 && c.p.tsrc == il as i32 && c.st.need {
        if c.st.cand_in && !c.st.mma_idx {
            let pa = e.pso("ds_cand_apply")?;
            let info = [
                p0 as u64,
                ratio as u64,
                nmax as u64,
                c.hp.cand_bs as u64,
                nblk as u64,
            ];
            e.dispatch(
                "cand_apply",
                &pa,
                &[&score, &c.a.bkeep],
                &info,
                (nmax.div_ceil(256), nt, 1),
                256,
            );
        }
        let (sb, cb) = c.p.sel.clone();
        e.dispatch(
            "topk",
            &p_topk,
            &[&score, &sb, &cb],
            &[
                c.hp.idx_topk as u64,
                p0 as u64,
                ratio as u64,
                nmax as u64,
                1,
            ],
            (nt, 1, 1),
            1024,
        );
        if c.st.cand_on && c.hp.cand_src == il as i32 {
            let (bsc, bsel, bcnt, bkeep) = (
                c.a.bsc.clone(),
                c.a.bsel.clone(),
                c.a.bcnt.clone(),
                c.a.bkeep.clone(),
            );
            let pb = e.pso("ds_cand_bmax")?;
            let info = [
                p0 as u64,
                ratio as u64,
                nmax as u64,
                c.hp.cand_bs as u64,
                nblk as u64,
            ];
            e.dispatch(
                "cand_bmax",
                &pb,
                &[&score, &bsc],
                &info,
                (nblk.div_ceil(256), nt, 1),
                256,
            );
            let k = c.hp.cand_topk_blocks as u64;
            e.dispatch(
                "topk_blocks",
                &p_topk,
                &[&bsc, &bsel, &bcnt],
                &[k, p0 as u64, ratio as u64, nblk as u64, c.hp.cand_bs as u64],
                (nt, 1, 1),
                1024,
            );
            let pk = e.pso("ds_cand_bits")?;
            e.dispatch(
                "cand_bits",
                &pk,
                &[&bsel, &bcnt, &bkeep],
                &[k, p0 as u64, ratio as u64, c.hp.cand_bs as u64, nblk as u64],
                (nt, 1, 1),
                1024,
            );
        }
    }
    Ok(())
}
