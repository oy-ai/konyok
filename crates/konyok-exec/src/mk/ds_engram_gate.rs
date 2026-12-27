// SPDX-License-Identifier: Apache-2.0

//! Task F-ds-05 (H, T-M): the Engram projection and gate of the ds family, `ds:metal/mod.rs`
//! (at `4c1df10`) lines `1624–1650`. The `if let Some(ei) = ..` header becomes
//! `let ei = c.p.ei;` (an embedding-row call never reaches here); `gstep` → `c.st.slot` /
//! `c.st.eng_wait` (`g.slot`, `g.eng_wait`), `eng_waited` → `c.st.eng_waited`, `self.ev_eng` →
//! `c.k.ev_eng`; the non-pipelined branch's commit and join → `e.commit()` only (the host
//! island of F-ds-04 gathered the rows); `eng_s` timing is dropped. Locals:
//!
//! ```ignore
//! let (n, hc, eps, nt) = (c.p.n, c.p.hc, c.p.eps, e.step().nt);
//! let (x, ekv) = (c.a.x[0].clone(), c.a.ekv.clone());
//! let l = c.l.clone(); // `self.layers[il]` → `c.l`
//! let p_eng = e.pso("ds_engram")?;
//! ```
//!
//! Substitution table: `mk/ds.rs` (`self.mm(e,` → `ds_mm::mm(c, e,`); context:
//! `mk/ds_engram.rs`.
//!

use super::ds::{DsEnc, Src};
use super::ds_engram::EngCx;
use super::ds_mm;
use konyok_core::{Error, Result};

/// F-ds-05. A pipelined step waits on the GPU for the host's rows; any other commits, so the GPU
/// starts on what is encoded while the host reads the table (its page faults land here).
pub fn emit(c: &mut EngCx, e: &mut DsEnc<'_>) -> Result<()> {
    let (n, hc, eps, nt) = (c.p.n, c.p.hc, c.p.eps, e.step().nt);
    let (x, ekv) = (c.a.x[0].clone(), c.a.ekv.clone());
    let l = c.l.clone();
    let p_eng = e.pso("ds_engram")?;
    let ei = c.p.ei;
    let er = if let Some(slot) = c.st.slot {
        if !c.st.eng_waited {
            e.wait_event(&c.k.ev_eng, c.st.eng_wait);
            c.st.eng_waited = true;
        }
        let per = c.hp.ple_n_cols * c.hp.ple_head_dim * 4;
        c.a.erows[ei].at(slot * per, per)
    } else {
        e.commit();
        c.a.erows[ei].clone()
    };
    let ekw = l
        .engram_kv
        .as_ref()
        .ok_or_else(|| Error::Format("engram_kv".into()))?;
    ds_mm::mm(
        c,
        e,
        ekw,
        &er,
        Src::Rows {
            xs: ekw.k,
            grp: (0, 0),
        },
        &ekv,
        ekw.rows,
        nt,
    )?;
    let gw = l
        .engram_gate
        .as_ref()
        .ok_or_else(|| Error::Format("engram_gate".into()))?;
    e.dispatch(
        "engram_gate",
        &p_eng,
        &[&x, &ekv, gw],
        &[n as u64, eps, hc as u64],
        (hc, nt, 1),
        256,
    );
    e.tap("engram_out", c.p.il as i32, &x, n, nt * hc)?;
    Ok(())
}
