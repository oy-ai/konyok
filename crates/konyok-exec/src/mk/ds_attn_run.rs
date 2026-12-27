// SPDX-License-Identifier: Apache-2.0

//! Task F-ds-13 (H, T-M): the attention: `info`, the split-key `attn_fd` + `attn_comb`, `attn_mma`, the per-head `attn_mh` / `attn` (`selb`, `cntb` = `c.p.sel` when `c.st.amode == 2`, else `kvr`; `rowsb` = `c.p.rows_src` when `c.p.ratio != 0`, else `kvr`), `ds:metal/mod.rs` (at `4c1df10`) lines `1838–1893`. Substitution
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
//! The loop-carried and head locals the lines read (`amode`, `fuse`, and the `pl`, `ncomp`,
//! `total`, `fd`, `ch`, `ns`, `mma` of `1843–1874`) are the prologue's: read from `c.st` (the
//! seam header's table; the prologue computes them by the same formulas). `msl::attn_mma_src`
//! was not moved (L-ds-07): the matrix-unit kernel is its own library, assembled here from the
//! `ds_base:76` (HELPERS) and `ds_attn_mma:2504` parts as the old wrapper formatted them.
//!

use super::ds::{self, DsEnc};
use super::ds_attn::AttnCx;
use crate::plan::{LibFmts, MslRegistry};
use konyok_core::{Error, Result};

/// F-ds-13. The split-key kernels read their chunking at `info[16..19]`; the per-head kernels
/// read `info[16]` = 0, no DSpark block window, so a verify chunk runs the kernel of one-token
/// decode row for row.
pub fn emit(c: &mut AttnCx, e: &mut DsEnc<'_>) -> Result<()> {
    let (hd, nh, row_w) = (c.st.hd, c.st.nh, c.st.row_w);
    let (il, ratio, rw) = (c.p.il, c.p.ratio, c.p.rw);
    let (p0, nt) = (e.step().p0, e.step().nt);
    let (q, ao, kvr, kc) = (
        c.a.q.clone(),
        c.a.ao.clone(),
        c.a.kvr.clone(),
        c.p.kc.clone(),
    );
    let l = c.l.clone();
    let (p_attn, p_attn_mh) = (e.pso("ds_attn")?, e.pso("ds_attn_mh")?);
    let (amode, fuse, rep, fd, mma) = (c.st.amode, c.st.fuse, c.k.attn_rep, c.st.fd, c.st.mma);
    let (selb, cntb) = if amode == 2 {
        (c.p.sel.0.clone(), c.p.sel.1.clone())
    } else {
        (kvr.clone(), kvr.clone())
    };
    let rowsb = if ratio != 0 {
        c.p.rows_src.clone()
    } else {
        kvr.clone()
    };
    let mut info = vec![
        nh as u64,
        p0 as u64,
        c.hp.n_swa as u64,
        ratio as u64,
        amode,
        c.hp.idx_topk as u64,
        row_w as u64,
        ds::fb(1.0 / (hd as f32).sqrt()),
    ];
    info.extend(rw);
    info.push(u64::from(fuse));
    if fd {
        let (ch, ns) = (c.st.ch, c.st.ns);
        if ns > ds::ATTN_SPLIT_MAX {
            return Err(Error::Internal(format!("attention: {ns} chunks")));
        }
        info.extend([ch as u64, ns as u64, nt as u64]);
        let ap = c.a.apart.clone();
        let (p_fd, p_comb) = (e.pso("ds_attn_fd")?, e.pso("ds_attn_comb")?);
        for _ in 0..rep {
            e.dispatch(
                "attn_fd",
                &p_fd,
                &[&q, &kc, &rowsb, &selb, &cntb, &l.sinks, &ao, &ap],
                &info,
                (nh / 8, ns, nt),
                256,
            );
            if ns > 1 {
                e.dispatch(
                    "attn_comb",
                    &p_comb,
                    &[&ap, &l.sinks, &ao],
                    &info,
                    (nh, nt, 1),
                    256,
                );
            }
        }
    }
    if mma {
        let mma_src = format!(
            "#include <metal_stdlib>\n#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace metal;\nusing namespace mpp::tensor_ops;\n{}\n{}",
            MslRegistry::require("ds_base:76")?.src(&LibFmts::default()),
            MslRegistry::require("ds_attn_mma:2504")?.src(&LibFmts::default()),
        );
        let p_mma = e.pso_src("ds_attn_mma", &mma_src)?;
        let qh = c.a.xa.clone();
        for _ in 0..rep {
            e.dispatch(
                "attn_mma",
                &p_mma,
                &[&q, &kc, &rowsb, &selb, &cntb, &l.sinks, &ao, &qh],
                &info,
                (nh / 32, nt, 1),
                256,
            );
        }
    }
    if !fd {
        info.push(0);
    }
    for _ in 0..if fd || mma { 0 } else { rep } {
        if nt > ds::GEMV_T {
            e.dispatch(
                "attn_mh",
                &p_attn_mh,
                &[&q, &kc, &rowsb, &selb, &cntb, &l.sinks, &ao],
                &info,
                (nh / 8, nt, 1),
                256,
            );
        } else {
            e.dispatch(
                "attn",
                &p_attn,
                &[&q, &kc, &rowsb, &selb, &cntb, &l.sinks, &ao],
                &info,
                (nh, nt, 1),
                256,
            );
        }
    }
    e.tap("attn_derope", il as i32, &ao, hd, nt * nh)?;
    Ok(())
}
