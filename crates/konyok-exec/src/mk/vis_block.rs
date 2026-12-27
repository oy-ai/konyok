// SPDX-License-Identifier: Apache-2.0

//! Fragment V10d (T-M, stub of seam V10b): one ViT block ← `ds:vision/metal.rs` `264–279` (the
//! body of `encode`'s layer loop on the base: `v_rms`, the QKV GEMM, `v_rope`, `v_attn`,
//! `v_to_half`, the out GEMM, `v_rms`, gate and up GEMMs, `v_swiglu`, the down GEMM). Weights
//! `c.l` (the engine's `Layer`), GEMMs through [`gemm`]. Substitutions: `mk/vis.rs`.

use super::vis::{BlockW, Cx, VisEnc, VisSt};
use super::vis_patch::gemm;
use konyok_core::Result;

pub(crate) fn emit(c: &mut Cx<BlockW, VisSt>, e: &mut VisEnc<'_>) -> Result<()> {
    let (d, f, eps) = (c.hp.n_embd, c.hp.n_ff, c.hp.eps.to_bits() as u64);
    let (p, npx) = (c.st.p, c.st.npx);
    let scale = (1.0f32 / 64f32.sqrt()).to_bits() as u64;
    let (x, hn, qkv, kh, vh, ao, g, u, m) = (
        c.a.x.clone(),
        c.a.hn.clone(),
        c.a.qkv.clone(),
        c.a.kh.clone(),
        c.a.vh.clone(),
        c.a.ao.clone(),
        c.a.g.clone(),
        c.a.u.clone(),
        c.a.m.clone(),
    );
    let (ln1, ln2, wqkv, bqkv, wo, bo, wg, wu, wd) = (
        c.l.ln1.clone(),
        c.l.ln2.clone(),
        c.l.qkv.clone(),
        c.l.qkv_b.clone(),
        c.l.o.clone(),
        c.l.o_b.clone(),
        c.l.gate.clone(),
        c.l.up.clone(),
        c.l.down.clone(),
    );
    let (p_rms, p_rope, p_attn, p_half, p_glu) = (
        e.pso("v_rms")?,
        e.pso("v_rope")?,
        e.pso("v_attn")?,
        e.pso("v_to_half")?,
        e.pso("v_swiglu")?,
    );
    e.dispatch(
        "v_rms",
        &p_rms,
        &[&x, &ln1, &hn],
        &[d as u64, eps, 1],
        (p, 1, 1),
        256,
    );
    gemm(c, e, &wqkv, &hn, &qkv, Some(&bqkv), false, d, p, 3 * d)?;
    e.dispatch(
        "v_rope",
        &p_rope,
        &[&qkv, &kh, &vh],
        &[d as u64, npx as u64, u64::from(c.hp.rope_theta.to_bits())],
        (p, c.hp.n_head, 1),
        32,
    );
    e.dispatch(
        "v_attn",
        &p_attn,
        &[&qkv, &kh, &vh, &ao],
        &[p as u64, d as u64, scale],
        (p.div_ceil(32), c.hp.n_head, 1),
        256,
    );
    e.dispatch(
        "v_to_half",
        &p_half,
        &[&ao, &hn],
        &[(p * d) as u64],
        ((p * d).div_ceil(256), 1, 1),
        256,
    );
    gemm(c, e, &wo, &hn, &x, Some(&bo), true, d, p, d)?;
    e.dispatch(
        "v_rms",
        &p_rms,
        &[&x, &ln2, &hn],
        &[d as u64, eps, 1],
        (p, 1, 1),
        256,
    );
    gemm(c, e, &wg, &hn, &g, None, false, d, p, f)?;
    gemm(c, e, &wu, &hn, &u, None, false, d, p, f)?;
    e.dispatch(
        "v_swiglu",
        &p_glu,
        &[&g, &u, &m],
        &[(p * f) as u64],
        ((p * f).div_ceil(256), 1, 1),
        256,
    );
    gemm(c, e, &wd, &m, &x, None, true, f, p, d)?;
    Ok(())
}
