// SPDX-License-Identifier: Apache-2.0

//! Fragment F-hy-07 (T-M, stub of seam S-hy-3): the dense FFN ← `hy:metal.rs` `991–1009` (the
//! `if let Some((gw, uw, dw)) = &l.dense` arm of `ffn` on the base: `glu` up to `GEMV_T` rows,
//! else two `mm`s and `swiglu_f`; then `ffn_down` into `c.a.ffo`). Weights `c.l.dense`.
//! Substitutions: `mk/hy.rs`. Accept: `cargo test -p konyok-exec --test mk_hy_dense`.

use super::hy::{Cx, GEMV_T, HyEnc, Src};
use super::hy_ffn::DenseW;
use super::hy_mm;
use konyok_core::Result;

pub(crate) fn emit(c: &mut Cx<DenseW, ()>, e: &mut HyEnc<'_>) -> Result<()> {
    let hp = c.hp.clone();
    let l = c.l.clone();
    let a = &c.a;
    let (cur, mid, ffo, g_out, u_out) = (
        a.cur.clone(),
        a.mid.clone(),
        a.ffo.clone(),
        a.g_out.clone(),
        a.u_out.clone(),
    );
    let n = hp.n_embd;
    let nt = c.nt;
    let (gw, uw, dw) = &l.dense;
    if nt <= GEMV_T {
        hy_mm::glu(c, e, gw, uw, &cur, &mid, nt, 0.0)?;
    } else {
        hy_mm::mm(c, e, gw, &cur, Src::Rows { xs: n }, &g_out, nt)?;
        hy_mm::mm(c, e, uw, &cur, Src::Rows { xs: n }, &u_out, nt)?;
        let p = e.pso("ds_swiglu")?;
        let zz = nt * hp.n_ff;
        e.dispatch(
            "swiglu_f",
            &p,
            &[&g_out, &u_out, &mid, &mid],
            &[zz as u64, 0, 1],
            (zz.div_ceil(256), 1, 1),
            256,
        );
    }
    hy_mm::mm(c, e, dw, &mid, Src::Scaled { xs: hp.n_ff }, &ffo, nt)?;
    Ok(())
}
