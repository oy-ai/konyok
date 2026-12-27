// SPDX-License-Identifier: Apache-2.0

//! Task F-q-11 (H, T-M;  §3.6; stub from S-q-4): `Engine::attn_x` up to and with `attn_prep`: the q GEMV, the k / v pair, the norm-rope-cache prep (`plugins/konyok-model-qwen4exp/src/
//! metal/mod.rs` `1901–1923` (`@m 3934–4005`) at `4c1df10`; the function of this name on an earlier branch).
//!
//! Replace the `not_yet` body by the moved lines with the substitution table of `mk/q.rs` and the
//! fragment header of `mk/q_attn.rs`. Accept: `cargo test -p konyok-exec --test mk_q_attn -- f_q_11`.

use super::q::{self, Cx, Mixer, QEnc};
use super::q_attn::AttnK;
use super::{q_mm, q_mm2};
use konyok_core::{Error, Result};

pub(crate) fn emit(c: &mut Cx<AttnK>, e: &mut QEnc<'_>) -> Result<()> {
    let Mixer::Attn {
        q, k, v, qn, kn, ..
    } = c.l.mixer.clone()
    else {
        return Err(Error::Internal(
            "q_attn: the layer's mixer is not Attn".into(),
        ));
    };
    let (nt, pos0) = (c.st.nt, c.st.pos0);
    let kv_only = super::q_mtp::fills(&mut *e.e);
    let hp = &c.hp;
    let (n, nh, nkv, hd) = (hp.n_embd, hp.n_head, hp.n_head_kv, hp.head_dim);
    let (nrot, base, eps) = (hp.n_rot, hp.rope_base, hp.eps);
    let ac = &c.a;
    let (cur, qf, kr, vr, qb, qh) = (
        ac.cur.clone(),
        ac.qf.clone(),
        ac.kr.clone(),
        ac.vr.clone(),
        ac.q.clone(),
        ac.qh.clone(),
    );
    if !c.l.lifted {
        if !kv_only {
            q_mm::mm(c, e, &q, &cur, n, &qf, nt)?;
        }
        q_mm2::mm2(c, e, &k, &v, &cur, n, &kr, &vr, nt)?;
    }
    let (kc, vc) = (c.s.kc.clone(), c.s.vc.clone());
    let p = e.pso("q_attn_prep")?;
    let g0 = if kv_only { nh } else { 0 };
    e.dispatch(
        "attn_prep",
        &p,
        &[&qf, &kr, &vr, &qn, &kn, &qb, &kc, &vc, &qh],
        &[
            nh as u64,
            nkv as u64,
            hd as u64,
            nrot as u64,
            q::fb(base),
            q::fb(eps),
            pos0 as u64,
            g0 as u64,
        ],
        (nh + nkv - g0, nt, 1),
        256,
    );
    Ok(())
}
