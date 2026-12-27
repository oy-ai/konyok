// SPDX-License-Identifier: Apache-2.0

//! Task F-q-07 (H, T-M;  §3.6; stub from S-q-2): the pre-mix: the `hc_pre` dispatch with its `pre` / `xh_on` / `half_only` / `hf` header, `xa_ext`, the `xi` flip, from
//! `Engine::hc_mix` of `plugins/konyok-model-qwen4exp/src/metal/mod.rs` (`1760–1795` at `4c1df10`,
//! `@m 3464–3722`; the function of this name on an earlier branch).
//!
//! Replace the `not_yet` body by the moved lines with the substitution table of `mk/q.rs` and the
//! header of `mk/q_hc.rs`. Accept:
//! `cargo test -p konyok-exec --test mk_q_hc -- f_q_07`.

use super::q::{self, Cx, QEnc};
use super::q_hc::{self, HcK};
use konyok_core::Result;

pub(crate) fn emit(c: &mut Cx<HcK>, e: &mut QEnc<'_>) -> Result<()> {
    let h = c.l.h.clone();
    let nt = c.st.nt;
    let norm = c.l.norm;
    let hp = &c.hp;
    let (n, hc, eps) = (hp.n_embd, hp.hc, hp.eps);
    let a = &c.a;
    let xi = e.xi();
    let (x, xo) = (a.xs[xi].clone(), a.xs[1 - xi].clone());
    let (xn, bo) = (a.xn.clone(), a.bo.clone());
    let p = e.pso("q_hc_pre")?;
    let split = q_hc::spl(hp, c.st.pick(nt));
    let (scatter, weight, inject_out, inject) = c.l.combine(a);
    let half = q_hc::pre(hp, &h, c.st.pick(nt), norm);
    let with_half = half && std::env::var("KONYOK_Q4X_HC_XNH").map_or(true, |v| v != "0");
    let half_only = with_half && std::env::var("KONYOK_Q4X_HC_EXACT").map_or(true, |v| v == "0");
    let hf = u64::from(with_half) | if half_only { 2 } else { 0 };
    let xnh = c.a.xnh.clone();
    e.dispatch(
        "hc_pre",
        &p,
        &[
            &x,
            &bo,
            &scatter,
            &h.norm,
            &weight,
            &xn,
            &inject_out,
            &xo,
            if with_half { &xnh } else { &xn },
        ],
        &[
            n as u64,
            hc as u64,
            q::fb(eps),
            u64::from(c.l.post.is_some()),
            u64::from(norm),
            u64::from(inject),
            split as u64,
            (hc * split) as u64,
            hf,
        ],
        (hc * split, nt, 1),
        256,
    );
    if with_half {
        let key = (q::buf_key(&xn), xn.0.off as usize, h.down.k, nt, hc * n);
        e.set_xa_ext(Some(key));
    }
    if c.l.post.is_some() {
        e.set_xi(1 - xi);
    }
    Ok(())
}
