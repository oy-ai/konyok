// SPDX-License-Identifier: Apache-2.0

//! Task F-q-08 (H, T-M;  §3.6; stub from S-q-2): after the pre-mix: the down GEMV, the up-mix (`hc_upmix_s`, `gemm_upmix`, `hc_mixed`), the `hc_mixed` tap, from
//! `Engine::hc_mix` of `plugins/konyok-model-qwen4exp/src/metal/mod.rs` (`1796–1825` at `4c1df10`,
//! `@m 3464–3722`; the function of this name on an earlier branch).
//!
//! Replace the `not_yet` body by the moved lines with the substitution table of `mk/q.rs` and the
//! header and guard of `mk/q_hc.rs`: first line `if !c.l.norm { return Ok(()) }`. Accept:
//! `cargo test -p konyok-exec --test mk_q_hc -- f_q_08`.
//!
//! Locals of the moved lines, bound at the top of `emit` (nothing else changes):
//!
//! ```ignore
//! let h = c.l.h.clone();
//! let (nt, il, norm) = (c.st.nt, c.l.il, c.l.norm);
//! let (n, hc, lr) = (c.hp.n_embd, c.hp.hc, c.hp.hc_lr);
//! let (xn, lo, cur, gate) = (c.a.xn.clone(), c.a.lo.clone(), c.a.cur.clone(), c.a.gate.clone());
//! let pre = q_hc::pre(&c.hp, &h, nt, norm); // + the `half_on` / `half_only` / `xnh` env reads
//! ```

use super::q::{Cx, GEMV_T, QEnc};
use super::q_hc::HcK;
use super::shared_q::up_mix;
use super::{q_mm, q_mm2};
use konyok_core::{Error, Result};

pub(crate) fn emit(c: &mut Cx<HcK>, e: &mut QEnc<'_>) -> Result<()> {
    if !c.l.norm {
        return Ok(());
    }
    let h = c.l.h.clone();
    let (nt, il, norm) = (c.st.nt, c.l.il, c.l.norm);
    let (n, hc, lr) = (c.hp.n_embd, c.hp.hc, c.hp.hc_lr);
    let (xn, lo, cur, gate) = (
        c.a.xn.clone(),
        c.a.lo.clone(),
        c.a.cur.clone(),
        c.a.gate.clone(),
    );
    let picked = c.st.pick(nt);
    let half = super::q_hc::pre(&c.hp, &h, picked, norm);
    let half_on = half && std::env::var("KONYOK_Q4X_HC_XNH").map_or(true, |v| v != "0");
    let half_only = half_on && std::env::var("KONYOK_Q4X_HC_EXACT").map_or(true, |v| v == "0");
    let xnh = c.a.xnh.clone();
    let upmix = c.st.product(nt) <= GEMV_T
        && super::q_hc::staged(&c.hp, &h)
        && std::env::var("KONYOK_Q4X_NO_UPMIX").map_or(true, |v| v == "0");
    if upmix {
        q_mm::mm_act(c, e, &h.down, &xn, hc * n, &lo, nt, (1, 1.0 / hc as f32))?;
        up_mix(c, e)?;
    } else {
        q_mm::mm_act(c, e, &h.down, &xn, hc * n, &lo, nt, (1, 1.0 / hc as f32))?;
        if e.take_xa_ext().is_some() {
            return Err(Error::Internal(
                "hc_mix: the half operand was not used".into(),
            ));
        }
        if let (Some(interleaved), true, true) = (&h.up_il, picked > GEMV_T, hc == 4) {
            if half_only {
                q_mm2::gemm_upmix(c, e, interleaved, &lo, &xnh, &cur, nt, true)?;
            } else {
                q_mm2::gemm_upmix(c, e, interleaved, &lo, &xn, &cur, nt, false)?;
            }
        } else {
            q_mm::mm(c, e, &h.up, &lo, lr, &gate, nt)?;
            let p = e.pso("q_hc_mixed")?;
            e.dispatch(
                "hc_mixed",
                &p,
                &[&xn, &gate, &cur],
                &[n as u64, hc as u64],
                (n.div_ceil(256), nt, 1),
                256,
            );
        }
    }
    e.tap("hc_mixed", il, &cur, n, nt.min(c.k.tap_rows))?;
    Ok(())
}
