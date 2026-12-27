// SPDX-License-Identifier: Apache-2.0

//! Task F-ds-23 (H, T-M): the head: `dsp_collapse` (into `c.p.raw`), `dsp_out_norm`, the target's output GEMV, per slot `dsp_w1`, the `w2` GEMV, `dsp_add_argmax` into the drafts `c.a.sdr`, `dsp_conf` (when `c.l.conf`); the reads after `enc.finish()` are the driver's, `ds:metal/dspark.rs` (at `4c1df10`) lines `495–545`.
//! Substitution table: `mk/ds.rs` and the head of `mk/dsp.rs`; context and buffers: `mk/dsp.rs`.
//!
//! Locals of the moved lines, bound at the top of `emit` (nothing else changes):
//!
//! ```ignore
//! let (n, hc, hd, nh, nv) = (c.st.n, c.st.hc, c.st.hd, c.st.nh, c.st.nv);
//! let (eps, heps, iters) = (c.st.eps, c.st.heps, c.st.iters);
//! let (il, b, p0, rw) = (c.p.il, e.step().nt, e.step().p0, c.p.rw);
//! let (x, x2, pa, pf) = (c.a.x[0].clone(), c.a.x[1].clone(), c.a.pa.clone(), c.a.pf.clone());
//! let l = c.l.clone(); // `layers[il]` → `c.l` (module doc of `mk/dsp.rs`)
//! let p_x = e.pso("ds_x")?; // each `p_*` of `dspark_draft` (396–408) the lines use
//! ```
//!

use super::ds::DsEnc;
use super::ds_mm;
use super::dsp::DspCx;
use konyok_core::{Error, Result};

/// F-ds-23.
pub fn emit(c: &mut DspCx, e: &mut DsEnc<'_>) -> Result<()> {
    let (n, nv) = (c.st.n, c.st.nv);
    let (eps, heps) = (c.st.eps, c.st.heps);
    let b = e.step().nt;
    let rank = c.p.rank;
    let (x, pf) = (c.a.x[0].clone(), c.a.pf.clone());
    let (cur, logits) = (c.a.cur.clone(), c.a.logits.clone());
    let (w1f, bias) = (c.p.w1f.clone(), c.p.bias.clone());
    let w2 = c.l.w2.clone();
    let p_coll = e.pso("ds_hc_collapse")?;
    let p_rms = e.pso("ds_rms_norm")?;
    let p_w1 = e.pso("ds_dsp_w1")?;
    let p_add = e.pso("ds_dsp_add_argmax")?;
    let p_conf = e.pso("ds_dsp_conf")?;
    let fi =
        c.st.fprev
            .ok_or_else(|| Error::Internal("draft has no stages".into()))?;
    e.dispatch(
        "dsp_collapse",
        &p_coll,
        &[&x, &pf[fi], &c.l.prev_ffn[1], &c.l.prev_ffn[2], &c.p.raw],
        &[n as u64, eps, heps],
        (b, 1, 1),
        1024,
    );
    e.dispatch(
        "dsp_out_norm",
        &p_rms,
        &[&c.p.raw, &c.l.out_norm, &cur],
        &[n as u64, eps, n as u64, n as u64],
        (b, 1, 1),
        256,
    );
    let out_w = c.l.output.clone();
    ds_mm::gemv(c, e, &out_w, &cur, n, &logits, nv, b, (0, 0))?;
    for i in 0..b {
        e.dispatch(
            "dsp_w1",
            &p_w1,
            &[&c.l.w1, &c.a.sdr, &w1f],
            &[rank as u64, i as u64],
            (1, 1, 1),
            256,
        );
        ds_mm::gemv(c, e, &w2, &w1f, rank, &bias, nv, 1, (0, 0))?;
        e.dispatch(
            "dsp_add_argmax",
            &p_add,
            &[&logits.at(i * nv * 4, nv * 4), &bias, &c.a.sdr],
            &[nv as u64, (i + 1) as u64],
            (1, 1, 1),
            1024,
        );
        if let Some(cw) = &c.l.conf {
            e.dispatch(
                "dsp_conf",
                &p_conf,
                &[cw, &c.p.raw.at(i * n * 4, n * 4), &w1f, &c.p.confv],
                &[n as u64, rank as u64, i as u64],
                (1, 1, 1),
                256,
            );
        }
    }
    Ok(())
}
