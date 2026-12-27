// SPDX-License-Identifier: Apache-2.0

//! Task F-q-12 (H, T-M;  §3.6; stub from S-q-4): `Engine::attn_x`'s QSA indexer: index keys and pools, query, scores, `keep` (`plugins/konyok-model-qwen4exp/src/
//! metal/mod.rs` `1924–1956` (`@m 4006–4110`) at `4c1df10`; the function of this name on an earlier branch).
//!
//! Replace the `not_yet` body by the moved lines with the substitution table of `mk/q.rs` and the
//! fragment header of `mk/q_attn.rs`; it emits nothing when `idx` is `None` or `KONYOK_Q4X_NO_QSA`. Accept: `cargo test -p konyok-exec --test mk_q_attn -- f_q_12`.
//!
//! Locals of the moved lines, bound at the top of `emit`: the fragment header of `mk/q_attn.rs`
//! (`Mixer::Attn`'s `idx`, `(nt, pos0)`, `kv_only`, `hp = &c.hp`), then `n`, `(nrot, base, eps)`
//! and `cur` — the rest of the engine's header the cited lines do not read. `sel` is set here and
//! read by the attn launches of F-q-13's lines in the engine (`u64::from(sel)`); the seam's `St`
//! lists no field for it, so it is consumed here and those recompute it.

use super::q::{self, Cx, Mixer, QEnc};
use super::q_attn::AttnK;
use super::q_mm;
use konyok_core::{Error, Result};

/// The key blocks of `pool` positions that `rows` rows from `position` complete.
pub(crate) fn completed_blocks(
    position: usize,
    rows: usize,
    pool: usize,
) -> std::ops::Range<usize> {
    (position + 1).saturating_sub(pool).div_ceil(pool)..(position + rows) / pool
}

pub(crate) fn emit(c: &mut Cx<AttnK>, e: &mut QEnc<'_>) -> Result<()> {
    let Mixer::Attn { idx, .. } = c.l.mixer.clone() else {
        return Err(Error::Internal(
            "q_attn: the layer's mixer is not Attn".into(),
        ));
    };
    let (nt, pos0) = (c.st.nt, c.st.pos0);
    let kv_only = super::q_mtp::fills(&mut *e.e);
    let hp = &c.hp;
    let n = hp.n_embd;
    let (nrot, base, eps) = (hp.n_rot, hp.rope_base, hp.eps);
    let cur = c.a.cur.clone();
    let (kp, nmax) = (hp.kpool.max(1), c.k.max_ctx / hp.kpool.max(1) + 1);
    let mut sel = false;
    if let Some(ix) = &idx {
        let (nhi, d, ktop) = (hp.idx_heads, hp.idx_dim, hp.idx_topk / kp);
        let (iq, iqo, ik, isc, keep) = (
            c.a.iq.clone(),
            c.a.iqo.clone(),
            c.a.ik.clone(),
            c.a.iscore.clone(),
            c.a.keep.clone(),
        );
        let (ikr, pk) = (c.s.ikr.clone(), c.s.pk.clone());
        if !c.l.lifted {
            q_mm::mm(c, e, &ix.k, &cur, n, &ik, nt)?;
        }
        let p = e.pso("q_idx_store")?;
        e.dispatch(
            "idx_store",
            &p,
            &[&ik, &ikr],
            &[pos0 as u64, d as u64],
            (nt, 1, 1),
            128,
        );
        let blocks = completed_blocks(pos0, nt, kp);
        if !blocks.is_empty() {
            let p = e.pso("q_idx_pool")?;
            e.dispatch(
                "idx_pool",
                &p,
                &[&ikr, &ix.kn, &pk],
                &[
                    blocks.start as u64,
                    kp as u64,
                    d as u64,
                    q::fb(eps),
                    nrot as u64,
                    q::fb(base),
                ],
                (blocks.len(), 1, 1),
                d,
            );
        }
        let last_nv = (pos0 + nt) / kp;
        if kv_only {
            return Ok(());
        }
        if last_nv > ktop && std::env::var("KONYOK_Q4X_NO_QSA").map_or(true, |v| v == "0") {
            sel = true;
            q_mm::mm(c, e, &ix.q, &cur, n, &iq, nt)?;
            let p = e.pso("q_idx_q")?;
            e.dispatch(
                "idx_q",
                &p,
                &[&iq, &ix.qn, &iqo],
                &[
                    nhi as u64,
                    d as u64,
                    q::fb(eps),
                    nrot as u64,
                    q::fb(base),
                    pos0 as u64,
                ],
                (nhi, nt, 1),
                d,
            );
            let ncols = last_nv.min(nmax);
            let p = e.pso("q_idx_score")?;
            e.dispatch(
                "idx_score",
                &p,
                &[&iqo, &pk, &isc],
                &[
                    nhi as u64,
                    d as u64,
                    kp as u64,
                    pos0 as u64,
                    nmax as u64,
                    q::fb(1.0 / (d as f32).sqrt()),
                ],
                (ncols.div_ceil(256), nt, 1),
                256,
            );
            let p = e.pso("q_topk_keep")?;
            e.dispatch(
                "topk_keep",
                &p,
                &[&isc, &keep],
                &[ktop as u64, pos0 as u64, kp as u64, nmax as u64],
                (nt, 1, 1),
                1024,
            );
        }
    }
    let _ = sel;
    Ok(())
}
