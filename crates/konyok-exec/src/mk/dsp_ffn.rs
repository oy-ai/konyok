// SPDX-License-Identifier: Apache-2.0

//! A stage's posts and FFN (`ds:metal/dspark.rs`): `dsp_hc_post_d` (attention), `dsp_hc_pre_norm` (FFN),
//! `dsp_router` / GEMV, `dsp_route`, `dsp_glu2`, `dsp_down`, `dsp_hc_post_d` (FFN, with the next stage's
//! mix: outputs `c.p.x_out`, `c.p.pa_next`). Substitution table: `mk/ds.rs` and the head of `mk/dsp.rs`;
//! context and buffers: `mk/dsp.rs`. The engine's `pa_ready` and `fprev` assignments are dropped: the
//! prologue computes them per stage (as in `mk/ds_hc_post_f.rs`).
//!

use super::ds::{DsEnc, fb};
use super::ds_mm;
use super::dsp::DspCx;
use super::shared_matmul::{ExpertDecode, expert_weights, router_gemv};
use konyok_core::Result;

/// The posts and the FFN of stage `c.p.il`.
pub fn emit(c: &mut DspCx, e: &mut DsEnc<'_>) -> Result<()> {
    let (n, il, b) = (c.st.n, c.p.il, e.step().nt);
    let (eps, heps, iters) = (c.st.eps, c.st.heps, c.st.iters);
    let (x, x2, pa, pf) = (
        c.a.x[0].clone(),
        c.a.x[1].clone(),
        c.a.pa.clone(),
        c.a.pf.clone(),
    );
    let (attn, lg) = (c.a.att.clone(), c.a.lg.clone());
    let fi = c.st.fi;
    let l = c.l.clone();
    let experts = ExpertDecode::new(expert_weights!(l), &c.a, n, c.p.n_used, b);
    let cur = &experts.input;
    let p_postd = e.pso("ds_hc_post_d")?;
    let p_pre_p = e.pso("ds_hc_pre_norm_p")?;
    let p_route = e.pso("ds_route")?;
    e.dispatch(
        "dsp_hc_post_d",
        &p_postd,
        &[
            &x,
            &attn,
            &pa,
            &l.hc_attn[1],
            &l.hc_attn[2],
            &x2,
            &l.hc_ffn[0],
            &pf[fi],
        ],
        &[n as u64, eps, heps, iters, 1, 1],
        (20, b, 4),
        256,
    );
    e.dispatch(
        "dsp_hc_pre_norm",
        &p_pre_p,
        &[&x2, &pa, &l.hc_attn[1], &l.hc_attn[2], &l.ffn_norm, cur],
        &[n as u64, eps, 1, heps],
        (b, 1, 1),
        1024,
    );
    if l.gate_inp.ty == 0 {
        router_gemv(
            e,
            "dsp_router",
            &l.gate_inp,
            (cur, &lg),
            (n, c.p.n_expert),
            b,
        )?;
    } else {
        ds_mm::gemv(c, e, &l.gate_inp, cur, n, &lg, c.p.n_expert, b, (0, 0))?;
    }
    e.dispatch(
        "dsp_route",
        &p_route,
        &[&lg, &l.exp_b, &experts.ids, &experts.route_weights],
        &[
            c.p.n_expert as u64,
            c.p.n_used as u64,
            u64::from(c.p.w_norm && c.p.n_used > 1),
            fb(c.p.w_scale),
        ],
        (b, 1, 1),
        32,
    );
    let clamps = (c.p.clamp[il], c.p.clamp_sh[il]);
    experts.gate_up(e, "dsp_glu2", clamps, false)?;
    experts.down(e, "dsp_down", false)?;
    let has_next = c.p.il + 1 < c.p.n_dl;
    let fnn = if has_next {
        &l.next_attn0
    } else {
        &l.hc_ffn[0]
    };
    e.dispatch(
        "dsp_hc_post_d",
        &p_postd,
        &[
            &x2,
            &experts.output,
            &pf[fi],
            &l.hc_ffn[1],
            &l.hc_ffn[2],
            &c.p.x_out,
            fnn,
            &c.p.pa_next,
        ],
        &[n as u64, eps, heps, iters, 1, u64::from(has_next)],
        (20, b, 4),
        256,
    );
    Ok(())
}
