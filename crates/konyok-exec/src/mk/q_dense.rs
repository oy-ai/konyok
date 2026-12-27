// SPDX-License-Identifier: Apache-2.0

//! Task F-q-19 (H, T-M;  §3.6; from S-q-6): the dense SwiGLU FFN of the dense
//! Qwen4 models, `Engine::dense_ffn` of `plugins/konyok-model-qwen4exp/src/metal/dense.rs` (`@m
//! 21–67`): prefill one GEMM over `[gate | up]` (`gu`) + `swiglu_cat`, decode the pair GEMV +
//! `swiglu_f`, then the down projection. The `ffn_out` tap stays here (the kernel has no other
//! fragment). Moved with the substitution table of `mk/q.rs`; `d` = `c.l` ([`DenseW`]). Accept:
//! `cargo test -p konyok-exec --test mk_q_ffn` (`q4d-t8`).

use super::q::{Cx, GEMV_T, QEnc};
use super::q_ffn::DenseW;
use super::{q_mm, q_mm2};
use konyok_core::Result;

pub(crate) fn emit(c: &mut Cx<DenseW>, e: &mut QEnc<'_>) -> Result<()> {
    let (nt, il) = (c.st.nt, c.l.il);
    let d = c.l.clone();
    let (n, ff) = (c.hp.n_embd, c.hp.n_ff);
    let a = &c.a;
    let (cur, bo, sg, su, mid) = (
        a.cur.clone(),
        a.bo.clone(),
        a.sh_g.clone(),
        a.sh_u.clone(),
        a.smid.clone(),
    );
    match &d.gu {
        Some(gu) if c.st.product(nt) > GEMV_T => {
            let gub = c.a.gate.clone();
            q_mm::mm(c, e, gu, &cur, n, &gub, nt)?;
            let p = e.pso("q_swiglu_cat")?;
            e.dispatch(
                "swiglu_cat",
                &p,
                &[&gub, &mid],
                &[ff as u64, (nt * ff) as u64],
                ((nt * ff).div_ceil(256), 1, 1),
                256,
            );
        }
        _ => {
            q_mm2::mm2(c, e, &d.gate, &d.up, &cur, n, &sg, &su, nt)?;
            let p = e.pso("q_swiglu")?;
            e.dispatch(
                "swiglu_f",
                &p,
                &[&sg, &su, &mid, &mid],
                &[(nt * ff) as u64, 1],
                ((nt * ff).div_ceil(256), 1, 1),
                256,
            );
        }
    }
    q_mm::mm(c, e, &d.down, &mid, ff, &bo, nt)?;
    e.tap("ffn_out", il as i32, &bo, n, nt.min(c.k.tap_rows))?;
    Ok(())
}
