// SPDX-License-Identifier: Apache-2.0

//! Task F-ds-17 (H, T-M): the output GEMV of the wanted rows (`c.st.contiguous`: one launch, else one per row), `ds:metal/mod.rs` (at `4c1df10`) lines `2081–2092`. Substitution
//! table: `mk/ds.rs` and the head of `mk/ds_head.rs`; context and buffers: `mk/ds_head.rs`.
//!
//! Locals of the moved lines, bound at the top of `emit` (nothing else changes):
//!
//! ```ignore
//! let (n, nv, nw) = (c.st.n, c.st.nv, c.st.nw);
//! let want: Vec<usize> = e.step().want.iter().map(|&w| w as usize).collect();
//! let (cur, logits) = (c.a.cur.clone(), c.a.logits.clone());
//! ```
//!

use super::ds::DsEnc;
use super::ds_head::HeadCx;
use super::ds_mm;
use konyok_core::Result;

/// F-ds-17.
pub fn emit(c: &mut HeadCx, e: &mut DsEnc<'_>) -> Result<()> {
    let (n, nv, nw) = (c.st.n, c.st.nv, c.st.nw);
    let want: Vec<usize> = e.step().want.iter().map(|&w| w as usize).collect();
    let (cur, logits) = (c.a.cur.clone(), c.a.logits.clone());
    let out_w = c.l.output.clone();
    if c.st.contiguous {
        ds_mm::gemv(
            c,
            e,
            &out_w,
            &cur.at(want[0] * n * 4, nw * n * 4),
            n,
            &logits,
            nv,
            nw,
            (0, 0),
        )?;
    } else {
        for (i, &r) in want.iter().take(nw).enumerate() {
            ds_mm::gemv(
                c,
                e,
                &out_w,
                &cur.at(r * n * 4, n * 4),
                n,
                &logits.at(i * nv * 4, nv * 4),
                nv,
                1,
                (0, 0),
            )?;
        }
    }
    Ok(())
}
