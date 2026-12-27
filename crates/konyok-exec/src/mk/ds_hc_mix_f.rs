// SPDX-License-Identifier: Apache-2.0

//! Task F-ds-06 (H, T-M): the hyper-connection mix of the ds family, `ds:metal/mod.rs` (at
//! `4c1df10`) lines `1661–1663` (dots: `hc_dots_p` unless `c.st.pa_ready`), `1672` (fused),
//! `1678–1679` (unfused) for an attention mix, `1941` (fused), `1944–1945` (unfused) for an FFN
//! mix (dots: nothing, `hc_post_d` computed it). Which mix: `c.p.side` in `ds_hc_mix`,
//! `c.p.mix_side` in `ds_hc_post_d` (the mix after the post; its weights are `c.l` for the FFN
//! mix, `c.st.next` for the next layer's attention mix, which reads the post's output `x`).
//! Substitution table: `mk/ds.rs`; context and buffers: `mk/ds_hc.rs`.
//!

use super::ds::DsEnc;
use super::ds_hc::{HcCx, Side};
use super::shared_ds::mix_dots;
use crate::plan::cx::B;
use konyok_core::Result;

/// The mix `weights` over `stream` outside the dots mode, written to `mixed`: one launch when
/// fused, else the raw dots and the finish.
fn mix(c: &HcCx, e: &mut DsEnc<'_>, stream: &B, weights: &[B; 3], mixed: &B) -> Result<()> {
    let nt = e.step().nt;
    let dots = if c.st.fuse { mixed } else { &c.a.m };
    let dots_pipeline = e.pso("ds_hc_dots")?;
    e.dispatch(
        "hc_dots",
        &dots_pipeline,
        &[stream, &weights[0], dots],
        &[(c.p.hc * c.p.n) as u64, c.p.eps, 24],
        (24, nt, 1),
        256,
    );
    if !c.st.fuse {
        let finish_pipeline = e.pso("ds_hc_finish")?;
        e.dispatch(
            "hc_finish",
            &finish_pipeline,
            &[dots, &weights[1], &weights[2], mixed],
            &[nt as u64, c.p.heps, c.p.iters],
            (nt.div_ceil(64), 1, 1),
            64,
        );
    }
    Ok(())
}

/// F-ds-06. In the dots mode the launch of `ds_hc_post_d` has computed the mix after its post.
pub fn emit(c: &mut HcCx, e: &mut DsEnc<'_>) -> Result<()> {
    let dots = c.st.dots;
    let fused_post = c.p.kernel == "ds_hc_post_d";
    if fused_post && dots {
        return Ok(());
    }
    let side = if fused_post {
        c.p.mix_side.unwrap_or(Side::Ffn)
    } else {
        c.p.side
    };
    if side != Side::Attn {
        if dots {
            return Ok(());
        }
        return mix(c, e, &c.a.x[1], &c.l.hc_ffn, &c.a.fmix[c.st.fi]);
    }
    let l = match &c.st.next {
        Some(nl) if fused_post => nl,
        _ => &c.l,
    };
    if !dots {
        return mix(c, e, &c.a.x[0], &l.hc_attn, &c.a.amix);
    }
    if !c.st.pa_ready {
        let post_pipeline = e.pso("ds_hc_post_d")?;
        let scalars = [c.p.n as u64, c.p.eps, c.p.heps, c.p.iters];
        mix_dots(
            e,
            "hc_dots_p",
            &post_pipeline,
            &c.a.x[0],
            &l.hc_attn,
            &c.a.pa,
            scalars,
        );
    }
    Ok(())
}
