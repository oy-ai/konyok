// SPDX-License-Identifier: Apache-2.0

//! Fragment V10e (T-M, stub of seam V10b): the projector ← `ds:vision/metal.rs` `280–287`
//! (`encode` after the layer loop on the base: `v_rms` (post), `v_merge`, the `mm1` GEMM,
//! `v_gelu_erf`, the `mm2` GEMM into `c.a.out`). Substitutions: `mk/vis.rs`. Accept:
//! `cargo test -p konyok-exec --test mk_vis_proj`.

use super::vis::{Cx, ProjW, VisEnc, VisSt};
use super::vis_patch::gemm;
use konyok_core::Result;

pub(crate) fn emit(c: &mut Cx<ProjW, VisSt>, e: &mut VisEnc<'_>) -> Result<()> {
    let (d, o) = (c.hp.n_embd, c.hp.n_out);
    let eps = c.hp.eps.to_bits() as u64;
    let rms_pipeline = e.pso("v_rms")?;
    let merge_pipeline = e.pso("v_merge")?;
    let gelu_pipeline = e.pso("v_gelu_erf")?;
    let (x, ao, mg, h1, h1h, out) = (
        c.a.x.clone(),
        c.a.ao.clone(),
        c.a.mg.clone(),
        c.a.h1.clone(),
        c.a.h1h.clone(),
        c.a.out.clone(),
    );
    let post = c.l.post_ln.clone();
    e.dispatch(
        "v_rms",
        &rms_pipeline,
        &[&x, &post, &ao],
        &[d as u64, eps, 0],
        (c.st.p, 1, 1),
        256,
    );
    let km = c.hp.merge * c.hp.merge * d;
    e.dispatch(
        "v_merge",
        &merge_pipeline,
        &[&ao, &mg],
        &[d as u64, c.st.npx as u64, c.st.npy as u64, c.st.cw as u64],
        (km.div_ceil(256), c.st.c, 1),
        256,
    );
    let (w1, b1, w2, b2) = (
        c.l.mm1.clone(),
        c.l.mm1_b.clone(),
        c.l.mm2.clone(),
        c.l.mm2_b.clone(),
    );
    let cells = c.st.c;
    gemm(c, e, &w1, &mg, &h1, Some(&b1), false, km, cells, o)?;
    e.dispatch(
        "v_gelu_erf",
        &gelu_pipeline,
        &[&h1, &h1h],
        &[(c.st.c * o) as u64],
        ((c.st.c * o).div_ceil(256), 1, 1),
        256,
    );
    gemm(c, e, &w2, &h1h, &out, Some(&b2), false, o, cells, o)?;
    Ok(())
}
