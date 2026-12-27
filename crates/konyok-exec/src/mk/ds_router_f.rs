// SPDX-License-Identifier: Apache-2.0

//! The router of the ds family (`ds:metal/mod.rs`): `router_route` (`c.st.rr`), `gemv_f32ks_router`, or
//! the GEMM + `route` / `route_p` (`c.st.par`), and the `ffn_moe_logits` tap. Substitution table:
//! `mk/ds.rs` and the head of `mk/ds_ffn.rs`; context and buffers: `mk/ds_ffn.rs`.
//!

use super::ds::{self, DsEnc, Src};
use super::ds_ffn::FfnCx;
use super::ds_mm;
use super::shared_matmul::router_gemv;
use konyok_core::Result;

/// The router logits and the expert choice of a step.
pub fn emit(c: &mut FfnCx, e: &mut DsEnc<'_>) -> Result<()> {
    let (il, n, fuse, nt) = (c.p.il, c.st.n, c.st.fuse, e.step().nt);
    let (cur, lg, ids, wts) = (
        c.a.cur.clone(),
        c.a.lg.clone(),
        c.a.ids.clone(),
        c.a.wts.clone(),
    );
    let l = c.l.clone();
    let route = e.pso("ds_route")?;
    if c.st.rr {
        let w = &l.gate_inp;
        let p_rr = e.pso("ds_router_route")?;
        let cnt = c.a.cnt.clone();
        e.dispatch(
            "router_route",
            &p_rr,
            &[&w.buf, &cur, &lg, &l.exp_b, &ids, &wts, &cnt],
            &[
                n as u64,
                w.rows as u64,
                w.rb as u64,
                c.hp.n_used as u64,
                u64::from(c.hp.w_norm && c.hp.n_used > 1),
                ds::fb(c.hp.w_scale),
            ],
            (w.rows.div_ceil(2), 1, 1),
            128,
        );
    } else if fuse && nt <= ds::GEMV_T && l.gate_inp.ty == 0 {
        router_gemv(
            e,
            "gemv_f32ks_router",
            &l.gate_inp,
            (&cur, &lg),
            (n, c.hp.n_expert),
            nt,
        )?;
    } else {
        ds_mm::mm(
            c,
            e,
            &l.gate_inp,
            &cur,
            Src::Rows { xs: n, grp: (0, 0) },
            &lg,
            c.hp.n_expert,
            nt,
        )?;
    }
    e.tap("ffn_moe_logits", il as i32, &lg, c.hp.n_expert, nt)?;
    if !c.st.rr {
        let p_r = if c.st.par {
            e.pso("ds_route_p")?
        } else {
            route.clone()
        };
        e.dispatch(
            "route",
            &p_r,
            &[&lg, &l.exp_b, &ids, &wts],
            &[
                c.hp.n_expert as u64,
                c.hp.n_used as u64,
                u64::from(c.hp.w_norm && c.hp.n_used > 1),
                ds::fb(c.hp.w_scale),
            ],
            (nt, 1, 1),
            if c.st.par { 128 } else { 32 },
        );
    }
    Ok(())
}
