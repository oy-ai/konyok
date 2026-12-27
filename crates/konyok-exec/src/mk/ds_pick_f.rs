// SPDX-License-Identifier: Apache-2.0

//! Task F-ds-18 (H, T-M): the device pick: `sample` or `argmax` of every wanted row, into `c.a.argmax` or a pipelined step's `c.st.am_out`, `ds:metal/mod.rs` (at `4c1df10`) lines `2093–2116`. Substitution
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
//! Rows with one chain (`c.st.picks`) are one launch.
//!

use super::ds::{self, DsEnc};
use super::ds_head::HeadCx;
use konyok_core::{Error, Result};

/// F-ds-18. A verify chunk reads the token of every wanted row, a decode the last; the pipelined
/// decode writes the slot of its step.
pub fn emit(c: &mut HeadCx, e: &mut DsEnc<'_>) -> Result<()> {
    let nv = c.st.nv;
    let (logits, uniforms) = (c.a.logits.clone(), c.a.uni.clone());
    let (argmax, drafts, kept) = (c.a.argmax.clone(), c.a.sdr.clone(), c.a.sacc.clone());
    for run in c.st.picks.clone() {
        let grid = (run.count, 1, 1);
        let lg = logits.of_run(&run, nv * 4);
        let out =
            match c.st.pipe_k {
                None => argmax.of_run(&run, 4),
                Some(_) => c.st.am_out.clone().ok_or_else(|| {
                    Error::Internal("ds_pick: pipelined step without am_out".into())
                })?,
            };
        if let Some(sm) = run.sampled() {
            let pipeline = e.pso("ds_sample")?;
            let info = [
                nv as u64,
                sm.top_k as u64,
                ds::fb(sm.top_p),
                ds::fb(sm.min_p),
                ds::fb(sm.temperature),
                u64::from(c.st.drafts),
            ];
            let u = match c.st.pipe_k {
                None => uniforms.of_run(&run, 8),
                Some(k) => uniforms.at((k % ds::UNI_MAX) * 8, 8),
            };
            let (drafts, kept) = (drafts.of_run(&run, 4), kept.of_run(&run, 4));
            let buffers = [&lg, &out, &u, &drafts, &kept];
            e.dispatch("sample", &pipeline, &buffers, &info, grid, 1024);
        } else {
            let pipeline = e.pso("ds_argmax")?;
            e.dispatch("argmax", &pipeline, &[&lg, &out], &[nv as u64], grid, 1024);
        }
    }
    Ok(())
}
