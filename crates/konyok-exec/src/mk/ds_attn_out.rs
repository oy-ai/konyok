// SPDX-License-Identifier: Apache-2.0

//! Task F-ds-14 (H, T-M): the output projection `wo_a` (grouped) + `wo_b`, and the `attn_out` tap, `ds:metal/mod.rs` (at `4c1df10`) lines `1894–1905`. Substitution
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
use konyok_core::Result;

/// F-ds-14.
pub fn emit(c: &mut AttnCx, e: &mut DsEnc<'_>) -> Result<()> {
    let (n, hd, nh) = (c.st.n, c.st.hd, c.st.nh);
    let (il, nt) = (c.p.il, e.step().nt);
    let (ao, oa, att) = (c.a.ao.clone(), c.a.oa.clone(), c.a.att.clone());
    let l = c.l.clone();
    let gd = nh / c.hp.o_groups * hd;
    if nt > ds::GEMV_T && std::env::var("KONYOK_DS41_WOA_SPLIT").is_ok_and(|v| v != "0") {
        let grouped = c.a.oa_tmp.clone();
        ds_mm::mm(
            c,
            e,
            &l.wo_a,
            &ao,
            Src::Rows {
                xs: nh * hd,
                grp: (c.hp.o_lora, gd),
            },
            &grouped,
            c.hp.o_lora,
            nt,
        )?;
        ds_mm::mm(
            c,
            e,
            &l.wo_b,
            &grouped,
            Src::GroupMajor { gk: c.hp.o_lora },
            &att,
            n,
            nt,
        )?;
    } else if nt > ds::GEMV_T {
        ds_mm::mm_grouped(c, e, &l.wo_a, &ao, nh * hd, c.hp.o_lora, gd, &oa, nt)?;
        ds_mm::mm(
            c,
            e,
            &l.wo_b,
            &oa,
            Src::Rows {
                xs: c.hp.o_groups * c.hp.o_lora,
                grp: (0, 0),
            },
            &att,
            n,
            nt,
        )?;
    } else {
        ds_mm::gemv(
            c,
            e,
            &l.wo_a,
            &ao,
            nh * hd,
            &oa,
            c.hp.o_groups * c.hp.o_lora,
            nt,
            (c.hp.o_lora, gd),
        )?;
        ds_mm::gemv(
            c,
            e,
            &l.wo_b,
            &oa,
            c.hp.o_groups * c.hp.o_lora,
            &att,
            n,
            nt,
            (0, 0),
        )?;
    }
    e.tap("attn_out", il as i32, &att, n, nt)?;
    Ok(())
}
