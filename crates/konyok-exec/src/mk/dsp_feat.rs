// SPDX-License-Identifier: Apache-2.0

//! Task F-ds-19 (H, T-M): the target-side features: `dsp_inject` (`335–360`: `fc` as f32 GEMVs, `dsp_enc_norm`, per stage `wkv` + `dsp_kv` into its cache, `ls` = `c.l.kvs`) as this kernel's emit, and `dsp_capture` (`323–332`) as `pub fn capture(c: &mut DspCx, e: &mut DsEnc<'_>, k: usize, x: &B, nt: usize) -> Result<()>` for the target's hook (W2-18), `ds:metal/dspark.rs` (at `4c1df10`) lines `323–360`.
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

use super::ds::{DsEnc, Src};
use super::ds_mm;
use super::dsp::DspCx;
use crate::plan::cx::B;
use konyok_core::Result;

/// F-ds-19. The features are the residual stream before its norm, which overflows the
/// half-precision staging of the GEMM: `fc` runs as f32 GEMVs at every size.
pub fn emit(c: &mut DspCx, e: &mut DsEnc<'_>) -> Result<()> {
    let (n, hd) = (c.st.n, c.st.hd);
    let eps = c.st.eps;
    let (fc, feat, dmain, dmain_n, enc_norm) = (
        c.l.fc.clone(),
        c.p.feat.clone(),
        c.p.dmain.clone(),
        c.p.dmain_n.clone(),
        c.l.enc_norm.clone(),
    );
    let fs = c.p.target_layers.len() * n;
    let rw = c.p.rw;
    let ls = c.l.kvs.clone();
    let (nt, p0) = (e.step().nt, e.step().p0);
    ds_mm::gemv(c, e, &fc, &feat, fs, &dmain, n, nt, (0, 0))?;
    let p_rms = e.pso("ds_rms_norm")?;
    e.dispatch(
        "dsp_enc_norm",
        &p_rms,
        &[&dmain, &enc_norm, &dmain_n],
        &[n as u64, eps, n as u64, n as u64],
        (nt, 1, 1),
        256,
    );
    let p_qkv = e.pso("ds_qkv_post")?;
    let kvr = c.a.kvr.clone();
    for (wkv, kvn, kc) in &ls {
        ds_mm::mm(
            c,
            e,
            wkv,
            &dmain_n,
            Src::Rows { xs: n, grp: (0, 0) },
            &kvr,
            hd,
            nt,
        )?;
        let mut info = vec![0u64, hd as u64, c.hp.n_rot as u64, eps, p0 as u64];
        info.extend(rw);
        e.dispatch(
            "dsp_kv",
            &p_qkv,
            &[&kvr, &kvr, kvn, kc],
            &info,
            (1, nt, 1),
            256,
        );
    }
    Ok(())
}

/// F-ds-19 (`dsp_capture`, `323–332`): the target's hook (W2-18) passes the layer's position
/// `k` in `target_layers` (the plugin's `position` lookup is the caller's).
#[allow(dead_code)]
pub fn capture(c: &mut DspCx, e: &mut DsEnc<'_>, k: usize, x: &B, nt: usize) -> Result<()> {
    let n = c.hp.n_embd;
    let fs = c.p.target_layers.len() * n;
    let feat = c.p.feat.clone();
    let p = e.pso("ds_hc_mean")?;
    e.dispatch(
        "dsp_feat",
        &p,
        &[x, &feat],
        &[n as u64, (k * n) as u64, fs as u64],
        (n.div_ceil(256), nt, 1),
        256,
    );
    Ok(())
}
