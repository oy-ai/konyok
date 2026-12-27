// SPDX-License-Identifier: Apache-2.0

//! Task F-ds-20 (H, T-M): a stage's head: stage 0's `dsp_embed` (`412`), the attention mix `dsp_hc_dots_p` unless `c.st.pa_ready`, the pre-norm `dsp_hc_pre_norm` (`fprev`: the previous stage's FFN mix `c.l.prev_ffn`); the draft's head locals (`366–411`) are this kernel's prologue and the block writes the driver's, `ds:metal/dspark.rs` (at `4c1df10`) lines `366–428`.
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
use super::dsp::DspCx;
use super::shared_ds::{embed_words, mix_dots};
use konyok_core::Result;

/// F-ds-20.
pub fn emit(c: &mut DspCx, e: &mut DsEnc<'_>) -> Result<()> {
    let (n, hc) = (c.st.n, c.st.hc);
    let (eps, heps, iters) = (c.st.eps, c.st.heps, c.st.iters);
    let (il, b) = (c.p.il, e.step().nt);
    let (x, pa, pf, cur, toks) = (
        c.a.x[0].clone(),
        c.a.pa.clone(),
        c.a.pf.clone(),
        c.a.cur.clone(),
        c.a.toks.clone(),
    );
    let l = c.l.clone();
    let p_embed = e.pso("ds_embed")?;
    let p_postd = e.pso("ds_hc_post_d")?;
    let p_pre_p = e.pso("ds_hc_pre_norm_p")?;
    if il == 0 {
        e.dispatch(
            "dsp_embed",
            &p_embed,
            &[&l.tok_embd.buf, &toks, &x],
            &embed_words(&l.tok_embd, n, hc),
            (n.div_ceil(256), b, 1),
            256,
        );
    }
    if !c.st.pa_ready {
        let scalars = [n as u64, eps, heps, iters];
        mix_dots(e, "dsp_hc_dots_p", &p_postd, &x, &l.hc_attn, &pa, scalars);
    }
    match c.st.fprev {
        Some(fi) => e.dispatch(
            "dsp_hc_pre_norm",
            &p_pre_p,
            &[
                &x,
                &pf[fi],
                &l.prev_ffn[1],
                &l.prev_ffn[2],
                &l.attn_norm,
                &cur,
            ],
            &[n as u64, eps, 1, heps],
            (b, 1, 1),
            1024,
        ),
        None => e.dispatch(
            "dsp_hc_pre_norm",
            &p_pre_p,
            &[&x, &pa, &l.hc_attn[1], &l.hc_attn[2], &l.attn_norm, &cur],
            &[n as u64, eps, 0, heps],
            (b, 1, 1),
            1024,
        ),
    }
    Ok(())
}
