// SPDX-License-Identifier: Apache-2.0

//! Fragment V10c (T-M, stub of seam V10b): [`gemm`] ← `ds:vision/metal.rs` `223–229` (the
//! function `gemm` on the base: `v_gemm` with bias and residual flags; the block and the
//! projector call it as `vis_patch::gemm(c, e, ..)`) and [`emit`] ← `247–262` (`encode` up to
//! the layer loop: the image and the masked key rows written, `v_im2col`, the patch GEMM).
//! Substitutions: `mk/vis.rs`. Accept: `cargo test -p konyok-exec --test mk_vis_patch`.

#![allow(dead_code, clippy::too_many_arguments)]

use super::vis::{Cx, KP, PatchW, VisEnc, VisSt};
use crate::plan::B;
use konyok_core::Result;

/// `ds:vision/metal.rs` `gemm`: `out (+)= x · wᵀ (+ bias)` over `rows` rows.
pub(crate) fn gemm<W>(
    c: &mut Cx<W, VisSt>,
    e: &mut VisEnc<'_>,
    w: &B,
    x: &B,
    out: &B,
    bias: Option<&B>,
    res: bool,
    k: usize,
    n: usize,
    rows: usize,
) -> Result<()> {
    let pso = e.pso("v_gemm")?;
    let flags = u64::from(bias.is_some()) | if res { 2 } else { 0 };
    let b = bias.unwrap_or(&c.a.dummy);
    e.dispatch(
        "v_gemm",
        &pso,
        &[w, x, out, b, out],
        &[k as u64, n as u64, rows as u64, flags],
        (n.div_ceil(64), rows.div_ceil(64), 1),
        128,
    );
    Ok(())
}

/// The key rows past the patches are masked, but zeroed: the product of P and V needs them finite.
pub(crate) fn emit(c: &mut Cx<PatchW, VisSt>, e: &mut VisEnc<'_>) -> Result<()> {
    let (p, d) = (c.st.p, c.hp.n_embd);
    let (img, ap, x, kh, vh) = (
        c.a.img.clone(),
        c.a.ap.clone(),
        c.a.x.clone(),
        c.a.kh.clone(),
        c.a.vh.clone(),
    );
    let (pw, pb) = (c.l.patch_w.clone(), c.l.patch_b.clone());
    let pk = p.next_multiple_of(64);
    if pk > p {
        let z = vec![0u8; (pk - p) * d * 2];
        e.write(&kh.at(p * d * 2, (pk - p) * d * 2), &z)?;
        e.write(&vh.at(p * d * 2, (pk - p) * d * 2), &z)?;
    }
    let p_im2col = e.pso("v_im2col")?;
    e.dispatch(
        "v_im2col",
        &p_im2col,
        &[&img, &ap],
        &[c.st.w as u64, c.st.npx as u64, KP as u64, c.hp.patch as u64],
        (KP.div_ceil(256), p, 1),
        256,
    );
    gemm(c, e, &pw.buf, &ap, &x, Some(&pb), false, KP, p, d)?;
    Ok(())
}
