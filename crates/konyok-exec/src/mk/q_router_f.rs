// SPDX-License-Identifier: Apache-2.0

//! Task F-q-15 (H, T-M;  §3.6; from S-q-6): the routing of `Engine::moe`
//! (`2116–2138` at `4c1df10`, `@m 4529–4605`): the fused router + route launch (`rr`, decode
//! with an F32 router and shared gate), else the `[router | shared gate]` GEMM + `route`
//! (prefill), else the pair GEMV + `route`. Moved with the substitution table of `mk/q.rs`;
//! `l` = `c.l` ([`RouterW`]), `rr` = [`q_ffn::rr`]. Accept: `cargo test -p konyok-exec --test
//! mk_q_ffn_seam` (decode launches) and the fragment trace `--test mk_q_ffn`.

use super::q::{Cx, GEMV_T, QEnc};
use super::q_ffn::{self, RouterW};
use super::{q_mm, q_mm2};
use konyok_core::Result;

pub(crate) fn emit(c: &mut Cx<RouterW>, e: &mut QEnc<'_>) -> Result<()> {
    let nt = c.st.nt;
    let hp = &c.hp;
    let (n, k, ne) = (hp.n_embd, hp.n_used, hp.n_expert);
    let a = &c.a;
    let (cur, lg, sgl, sgate, ids, wts) = (
        a.cur.clone(),
        a.lg.clone(),
        a.sgl.clone(),
        a.sgate.clone(),
        a.ids.clone(),
        a.wts.clone(),
    );
    let l = c.l.clone();
    let rr = q_ffn::rr(&c.hp, &l, c.st.pick(nt));
    if rr {
        let rcnt = c.a.rcnt.clone();
        let p = e.pso("q_router_route")?;
        e.dispatch(
            "router_route",
            &p,
            &[
                &l.router.buf,
                &l.sgate.buf,
                &cur,
                &lg,
                &ids,
                &wts,
                &sgate,
                &rcnt,
            ],
            &[n as u64, ne as u64, k as u64, n as u64],
            (ne + 1, 1, nt),
            256,
        );
    } else if let (Some(rc), true) = (&l.rs_cat, c.st.pick(nt) > GEMV_T) {
        let lgc = c.a.lgc.clone();
        q_mm::mm(c, e, rc, &cur, n, &lgc, nt)?;
        let p = e.pso("q_route")?;
        let sgv = lgc.at(ne * 4, lgc.len() - ne * 4);
        e.dispatch(
            "route",
            &p,
            &[&lgc, &sgv, &ids, &wts, &sgate],
            &[ne as u64, k as u64, (ne + 1) as u64, (ne + 1) as u64],
            (nt, 1, 1),
            256,
        );
    } else {
        q_mm2::mm2(c, e, &l.router, &l.sgate, &cur, n, &lg, &sgl, nt)?;
        let p = e.pso("q_route")?;
        e.dispatch(
            "route",
            &p,
            &[&lg, &sgl, &ids, &wts, &sgate],
            &[ne as u64, k as u64, ne as u64, 1],
            (nt, 1, 1),
            256,
        );
    }
    Ok(())
}
