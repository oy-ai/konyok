// SPDX-License-Identifier: Apache-2.0

//! Task F-ds-10 (H, T-M): the compressor of a KV source layer: `skv` / `ssc` GEMVs, the block list (`e.write_i32(&bl.at(c.st.blk_off, ..), &blocks)` for `bl.at(off, ..).write(&blocks)`), `comp_finish`, `ds:metal/mod.rs` (at `4c1df10`) lines `1718–1751`. Substitution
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

use super::ds::{DsEnc, Src};
use super::ds_attn::AttnCx;
use super::ds_mm;
use konyok_core::{Error, Result};

/// F-ds-10. The block list is written at encode time and read when the GPU gets there, so each
/// forward has its own list (`c.st.blk_off`).
pub fn emit(c: &mut AttnCx, e: &mut DsEnc<'_>) -> Result<()> {
    let (n, hd, eps, row_w) = (c.st.n, c.st.hd, c.st.eps, c.st.row_w);
    let (il, ratio, rw) = (c.p.il, c.p.ratio, c.p.rw);
    let (p0, nt) = (e.step().p0, e.step().nt);
    let (cur, blist) = (c.a.cur.clone(), c.a.blist.clone());
    let l = c.l.clone();
    let p_comp = e.pso("ds_comp_finish")?;
    if ratio != 0 && c.hp.kv_src[il] == il as i32 {
        let skv = c.p.skv.clone();
        let ssc = c.p.ssc.clone();
        let w = l
            .comp_wkv
            .as_ref()
            .ok_or_else(|| Error::Format("compressor".into()))?;
        ds_mm::mm(
            c,
            e,
            w,
            &cur,
            Src::Rows { xs: n, grp: (0, 0) },
            &skv.at(p0 * hd * 4, nt * hd * 4),
            hd,
            nt,
        )?;
        if ratio > 1 {
            let wg = l
                .comp_wgate
                .as_ref()
                .ok_or_else(|| Error::Format("compressor gate".into()))?;
            ds_mm::mm(
                c,
                e,
                wg,
                &cur,
                Src::Rows { xs: n, grp: (0, 0) },
                &ssc.at(p0 * hd * 4, nt * hd * 4),
                hd,
                nt,
            )?;
        }
        let blocks: Vec<i32> = (p0..p0 + nt)
            .filter(|p| (p + 1) % ratio == 0)
            .map(|p| (p / ratio) as i32)
            .collect();
        if !blocks.is_empty() {
            let bl = blist.clone();
            e.write_i32(&bl.at(c.st.blk_off, blocks.len() * 4), &blocks)?;
            let ik = l
                .idx_k
                .as_ref()
                .ok_or_else(|| Error::Format("indexer.attn_k".into()))?;
            let mut info = vec![
                ratio as u64,
                eps,
                hd as u64,
                c.hp.idx_dim as u64,
                c.hp.n_rot as u64,
                row_w as u64,
            ];
            info.extend(rw);
            let rows = c.p.rows.clone();
            e.dispatch(
                "comp_finish",
                &p_comp,
                &[
                    &skv,
                    &ssc,
                    l.comp_norm
                        .as_ref()
                        .ok_or_else(|| Error::Format("comp_norm".into()))?,
                    &ik.buf,
                    l.idx_k_norm
                        .as_ref()
                        .ok_or_else(|| Error::Format("k_norm".into()))?,
                    &rows,
                    &bl.at(c.st.blk_off, blocks.len() * 4),
                ],
                &info,
                (blocks.len(), 1, 1),
                256,
            );
        }
    }
    Ok(())
}
