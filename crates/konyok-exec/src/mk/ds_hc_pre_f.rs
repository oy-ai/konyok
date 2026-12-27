// SPDX-License-Identifier: Apache-2.0

//! Task F-ds-07 (H, T-M): the hyper-connection pre-norm of the ds family, `ds:metal/mod.rs`
//! (at `4c1df10`) lines `1664–1668`, `1673–1676`, `1680–1684` (attention side, `c.p.side ==
//! Side::Attn`; `attn_cur_ready` → `c.st.attn_cur_ready`, the `fprev`/`prev_l` match on
//! `c.st.fprev`, `c.st.prev_l`; layer 0 is `c.p.lane0`), `1939`, `1942`, `1946` (FFN side,
//! nothing when `c.st.ffn_cur_ready`), `2069–2079` (output, `Side::Out`: `fi` = `c.st.fi`, `pl` =
//! `c.st.prev_l`, `self.output_norm` → `c.l.output_norm`).
//! Substitution table: `mk/ds.rs`; context and buffers: `mk/ds_hc.rs`.
//!

use super::ds::DsEnc;
use super::ds_hc::{HcCx, Side};
use crate::plan::cx::B;
use konyok_core::{Error, Result};

/// The mix a pre-norm collapses its stream with.
struct Mix<'mix> {
    /// The mode word of the kernels.
    mode: u64,
    weights: &'mix [B; 3],
    /// Its partial dots (the dots mode) and its value.
    dots: &'mix B,
    mixed: &'mix B,
}

/// The collapse of `stream` with `mix` and the norm `norm`, into `c.a.cur`.
fn collapse(c: &HcCx, e: &mut DsEnc<'_>, stream: &B, mix: &Mix<'_>, norm: &B) -> Result<()> {
    let (width, eps) = (c.p.n as u64, c.p.eps);
    let grid = (e.step().nt, 1, 1);
    let cur = &c.a.cur;
    if !c.st.dots && !c.st.fuse {
        let pipeline = e.pso("ds_hc_pre_norm")?;
        let bufs = [stream, mix.mixed, norm, cur];
        e.dispatch(
            "hc_pre_norm",
            &pipeline,
            &bufs,
            &[width, eps, mix.mode],
            grid,
            256,
        );
        return Ok(());
    }
    let (entry, mixed, threads) = if c.st.dots {
        ("ds_hc_pre_norm_p", mix.dots, 1024)
    } else {
        ("ds_hc_pre_norm_m", mix.mixed, 256)
    };
    let pipeline = e.pso(entry)?;
    e.dispatch(
        "hc_pre_norm",
        &pipeline,
        &[stream, mixed, &mix.weights[1], &mix.weights[2], norm, cur],
        &[width, eps, mix.mode, c.p.heps],
        grid,
        threads,
    );
    Ok(())
}

/// F-ds-07.
pub fn emit(c: &mut HcCx, e: &mut DsEnc<'_>) -> Result<()> {
    let (a, l) = (&c.a, &c.l);
    let previous = c.st.prev_l.as_ref();
    let attn_mix = |mode: u64| Mix {
        mode,
        weights: &l.hc_attn,
        dots: &a.pa,
        mixed: &a.amix,
    };
    match c.p.side {
        Side::Attn if c.st.attn_cur_ready => Ok(()),
        Side::Attn => {
            let unfused = !c.st.dots && !c.st.fuse;
            let mix = match c.st.fprev {
                Some(fi) if previous.is_some() || unfused => Mix {
                    mode: 1,
                    weights: previous.map_or(&l.hc_attn, |before| &before.hc_ffn),
                    dots: &a.pf[fi],
                    mixed: &a.fmix[fi],
                },
                _ => attn_mix(0),
            };
            collapse(c, e, &a.x[0], &mix, &l.attn_norm)
        }
        Side::Ffn if c.st.ffn_cur_ready => Ok(()),
        Side::Ffn => collapse(c, e, &a.x[1], &attn_mix(1), &l.ffn_norm),
        Side::Out => {
            let last = previous.ok_or_else(|| Error::Internal("no layers".into()))?;
            let mix = Mix {
                mode: 1,
                weights: &last.hc_ffn,
                dots: &a.pf[c.st.fi],
                mixed: &a.fmix[c.st.fi],
            };
            collapse(c, e, &a.x[0], &mix, &l.output_norm)
        }
    }
}
