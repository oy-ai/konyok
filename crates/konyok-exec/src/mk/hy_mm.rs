// SPDX-License-Identifier: Apache-2.0

//! The hy matmuls: `gemv`, `mm` and `glu` of `hy:metal.rs`. Every hy kernel calls them (`self.mm(e,` →
//! `hy_mm::mm(c, e,`); the launches they share with ds are in `mk/shared_matmul.rs`. The knobs are
//! `c.k.q8_nr`, `c.k.q8_nr_small`, the buffers `c.a.rscale`, `c.a.xa`. Substitutions: `mk/hy.rs`. Accept:
//! `cargo test -p konyok-exec --test mk_hy_mm` (the dense FFN of `hy-t4`).

#![allow(clippy::too_many_arguments)]

use super::hy::{Cx, GEMV_T, HyEnc, Src, fb};
use super::shared_matmul::{HalfGemm, Operands, fitted_tile, to_half};
use crate::metal::fmt::{Fmt, NSG, NSG_KS};
use crate::plan::{B, Wt};
use konyok_core::Result;
use konyok_quant::cube::kq::{KqFmt, gemm_source};
use konyok_quant::cube::tensor_ops::TopsMode;

/// `hy:metal.rs` `gemv`: `t` rows of `x` (stride `xs`) through `w` into `out` (stride `os`);
/// `grp`: (rows per group, input offset per group) of a grouped weight.
pub(crate) fn gemv<W, S>(
    c: &mut Cx<W, S>,
    e: &mut HyEnc<'_>,
    w: &Wt,
    x: &B,
    xs: usize,
    out: &B,
    os: usize,
    t: usize,
    grp: (usize, usize),
) -> Result<()> {
    let nr = if w.k <= 512 {
        c.k.q8_nr_small
    } else {
        c.k.q8_nr
    };
    let f = w.fmt()?;
    let operands = Operands {
        weight: w,
        input: x,
        input_stride: xs,
        output: out,
        group: grp,
    };
    if f == Fmt::Kq(KqFmt::Q8_0) && w.k <= 4096 && nr > 1 {
        return operands.gemv(
            e,
            (&format!("hy_gemv_q8_r{nr}"), &format!("gemv_q8r{nr}")),
            os,
            ((w.rows * w.n_expert).div_ceil(nr), 1, t),
            32 * NSG_KS,
        );
    }
    operands.gemv_tokens(e, f, os, t)
}

/// `hy:metal.rs` `mm`: the GEMV up to `GEMV_T` rows, else the half GEMM.
pub(crate) fn mm<W, S>(
    c: &mut Cx<W, S>,
    e: &mut HyEnc<'_>,
    w: &Wt,
    x: &B,
    src: Src,
    out: &B,
    nt: usize,
) -> Result<()> {
    let f = w.fmt()?;
    let rows = w.rows * w.n_expert;
    let kq = match f {
        Fmt::Kq(k) if nt > GEMV_T => k,
        _ => {
            let (xs, grp) = match src {
                Src::Rows { xs } | Src::Scaled { xs } => (xs, (0, 0)),
                Src::Grouped { xs, gr, goff } => (xs, (gr, goff)),
            };
            return gemv(c, e, w, x, xs, out, rows, nt, grp);
        }
    };
    let xa = c.a.xa.clone();
    let kk = w.k;
    let mut tile = fitted_tile(rows, kk);
    match src {
        Src::Rows { xs } | Src::Scaled { xs } => {
            let convert = e.pso("ds_to_half")?;
            let (entry, source) = gemm_source(tile, TopsMode::Half, &[kq]);
            let gemm = HalfGemm {
                tile,
                format: kq,
                pipeline: e.pso_src(&entry, &source)?,
            };
            let scaled = matches!(src, Src::Scaled { .. });
            let rsc = c.a.rscale.clone();
            if scaled {
                let p = e.pso("hy_to_half_scaled")?;
                e.dispatch(
                    "to_half_scaled",
                    &p,
                    &[x, &xa, &rsc],
                    &[kk as u64, xs as u64],
                    (nt, 1, 1),
                    256,
                );
            } else {
                to_half(e, &convert, (x, &xa), (kk, nt), [0, xs, 0, 0]);
            }
            gemm.launch(e, &w.buf, (rows, kk, w.rb), (&xa, out), nt);
            if scaled {
                let p = e.pso("hy_row_unscale")?;
                e.dispatch(
                    "row_unscale",
                    &p,
                    &[out, &rsc],
                    &[rows as u64],
                    (rows.div_ceil(256), nt, 1),
                    256,
                );
            }
        }
        Src::Grouped { xs, gr, goff } => {
            while !gr.is_multiple_of(tile.ra) && tile.ra > 16 {
                tile.ra /= 2;
            }
            let operands = Operands {
                weight: w,
                input: x,
                input_stride: xs,
                output: out,
                group: (gr, goff),
            };
            operands.grouped_half_gemm(e, (tile, kq), kk, &xa, nt)?;
        }
    }
    Ok(())
}

/// `hy:metal.rs` `glu`: the fused gate/up GEMV with SwiGLU (`lim`: the clamp, 0 = none).
pub(crate) fn glu<W, S>(
    _c: &mut Cx<W, S>,
    e: &mut HyEnc<'_>,
    g: &Wt,
    u: &Wt,
    x: &B,
    out: &B,
    z: usize,
    lim: f32,
) -> Result<()> {
    let (fg, fu) = (g.fmt()?, u.fmt()?);
    let nr = fg.nr().min(fu.nr());
    let pso = e.pso(&format!("ds_glu_{}_{}", fg.tag(), fu.tag()))?;
    e.dispatch(
        &format!("glu_{}", fg.tag()),
        &pso,
        &[&g.buf, &u.buf, x, x, out],
        &[
            g.k as u64,
            g.rows as u64,
            g.rb as u64,
            u.rb as u64,
            g.stride(),
            u.stride(),
            1,
            fb(lim),
            0,
        ],
        (g.rows.div_ceil(nr * NSG), 1, z),
        32 * NSG,
    );
    Ok(())
}
