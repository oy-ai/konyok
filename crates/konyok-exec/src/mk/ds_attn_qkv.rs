// SPDX-License-Identifier: Apache-2.0

//! Task F-ds-09 (H, T-M): q / kv: the fused `gemv2_qa_kv` + `qa_kv` or the unfused `rms_q_a` + `qkv_post`, `wq_b`, `ds:metal/mod.rs` (at `4c1df10`) lines `1687–1717`. Substitution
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

use super::ds::{DsEnc, GEMV_T, Src};
use super::ds_attn::AttnCx;
use super::ds_mm;
use super::shared_ds::GemvPair;
use crate::metal::fmt::Fmt;
use konyok_core::Result;

/// `wq_b` over the normed low-rank queries (`c.a.qr`): the queries of every head (`c.a.q`).
fn head_queries(c: &mut AttnCx, e: &mut DsEnc<'_>) -> Result<()> {
    let (weight, normed, queries) = (c.l.wq_b.clone(), c.a.qr.clone(), c.a.q.clone());
    let n = c.hp.q_lora;
    let source = Src::Rows { xs: n, grp: (0, 0) };
    let (width, rows) = (c.st.nh * c.st.hd, e.step().nt);
    ds_mm::mm(c, e, &weight, &normed, source, &queries, width, rows)
}

/// F-ds-09.
pub fn emit(c: &mut AttnCx, e: &mut DsEnc<'_>) -> Result<()> {
    let (n, hd, nh, eps) = (c.st.n, c.st.hd, c.st.nh, c.st.eps);
    let fuse = c.st.fuse;
    let (il, rw) = (c.p.il, c.p.rw);
    let (p0, nt) = (e.step().p0, e.step().nt);
    let (cur, qr_raw, qr) = (c.a.cur.clone(), c.a.qr_raw.clone(), c.a.qr.clone());
    let key_values = c.a.kvr.clone();
    let kc = c.p.kc.clone();
    let l = c.l.clone();
    let (p_rms, p_qkv, p_qakv) = (
        e.pso("ds_rms_norm")?,
        e.pso("ds_qkv_post")?,
        e.pso("ds_qa_kv")?,
    );
    if fuse && nt <= GEMV_T && l.wq_a.fmt == l.wkv.fmt {
        let f = l.wq_a.fmt()?;
        let mt = nt > 1 && c.k.gemvt && f == Fmt::Kq(konyok_quant::cube::kq::KqFmt::Q8_0);
        let p2 = if mt {
            e.pso(&format!("ds_gemv2t_q8_{nt}"))?
        } else {
            e.pso(&format!("ds_gemv2_{}", f.tag()))?
        };
        GemvPair {
            weights: [&l.wq_a, &l.wkv],
            input: &cur,
            width: n,
            outputs: [&qr_raw, &key_values],
            depth: if mt { 1 } else { nt },
        }
        .emit(e, &format!("gemv2_{}_qa_kv", f.tag()), &p2)?;
    } else {
        ds_mm::mm(
            c,
            e,
            &l.wq_a,
            &cur,
            Src::Rows { xs: n, grp: (0, 0) },
            &qr_raw,
            c.hp.q_lora,
            nt,
        )?;
        ds_mm::mm(
            c,
            e,
            &l.wkv,
            &cur,
            Src::Rows { xs: n, grp: (0, 0) },
            &key_values,
            hd,
            nt,
        )?;
    }
    if fuse {
        let mut info = vec![
            c.hp.q_lora as u64,
            eps,
            hd as u64,
            c.hp.n_rot as u64,
            p0 as u64,
        ];
        info.extend(rw);
        e.dispatch(
            "qa_kv",
            &p_qakv,
            &[&qr_raw, &l.q_a_norm, &qr, &key_values, &l.kv_norm, &kc],
            &info,
            (2, nt, 1),
            256,
        );
        head_queries(c, e)?;
    } else {
        e.dispatch(
            "rms_q_a",
            &p_rms,
            &[&qr_raw, &l.q_a_norm, &qr],
            &[
                c.hp.q_lora as u64,
                eps,
                c.hp.q_lora as u64,
                c.hp.q_lora as u64,
            ],
            (nt, 1, 1),
            256,
        );
        head_queries(c, e)?;
        let mut info = vec![nh as u64, hd as u64, c.hp.n_rot as u64, eps, p0 as u64];
        info.extend(rw);
        e.dispatch(
            "qkv_post",
            &p_qkv,
            &[&c.a.q, &key_values, &l.kv_norm, &kc],
            &info,
            (nh + 1, nt, 1),
            256,
        );
        e.tap("q", il as i32, &c.a.q, hd, nt * nh)?;
    }
    Ok(())
}
