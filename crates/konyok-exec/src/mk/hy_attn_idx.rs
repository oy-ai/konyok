// SPDX-License-Identifier: Apache-2.0

//! Fragment F-hy-05 (T-M, stub of seam S-hy-2): the lightning indexer of a layer that owns one (`idx_k`; when `c.st.sparse`: `iq`, `iw`, `idx_score`, `idx_topk`) ← `hy:metal.rs` `936–962` (in
//! `attention` on the base). The prologue's locals are `c.st` (`AttnSt`), the caches
//! `c.l.kc`, `c.l.kci`. Substitutions: `mk/hy.rs`. Accept:
//! `cargo test -p konyok-exec --test mk_hy_attn_idx`.

use super::hy::{HyEnc, Src, fb};
use super::hy_attn::AttnCx;
use super::hy_mm;
use konyok_core::Result;

pub(crate) fn emit(c: &mut AttnCx, e: &mut HyEnc<'_>) -> Result<()> {
    let (cur, qa) = (c.a.cur.clone(), c.a.qa.clone());
    let hp = c.hp.clone();
    let (p0, nt) = (c.p0, c.nt);
    let n = hp.n_embd;
    let kk = hp.idx_topk;
    if let (Some(ix), Some(cache)) = (c.l.idx.clone(), c.l.kci.clone()) {
        let (iq, ik, iw, score, sel, scnt) = (
            c.a.iq.clone(),
            c.a.ik.clone(),
            c.a.iw.clone(),
            c.a.score.clone(),
            c.a.sel.clone(),
            c.a.scnt.clone(),
        );
        let (ih, idd) = (hp.idx_heads, hp.idx_dim);
        hy_mm::mm(c, e, &ix.k, &cur, Src::Rows { xs: n }, &ik, nt)?;
        let p = e.pso("hy_idx_k")?;
        e.dispatch(
            "idx_k",
            &p,
            &[&ik, &ix.k_norm_w, &ix.k_norm_b, &cache],
            &[
                idd as u64,
                hp.n_rot as u64,
                fb(hp.eps),
                p0 as u64,
                fb(hp.rope_base),
            ],
            (nt, 1, 1),
            128,
        );
        if c.st.sparse {
            hy_mm::mm(c, e, &ix.q_b, &qa, Src::Rows { xs: hp.q_lora }, &iq, nt)?;
            hy_mm::mm(c, e, &ix.proj, &cur, Src::Rows { xs: n }, &iw, nt)?;
            let p = e.pso("hy_idx_score")?;
            let sc = 1.0 / ((idd * ih) as f32).sqrt();
            let nk_max = p0 + nt;
            e.dispatch(
                "idx_score",
                &p,
                &[&iq, &iw, &cache, &score],
                &[
                    ih as u64,
                    idd as u64,
                    hp.n_rot as u64,
                    p0 as u64,
                    fb(hp.rope_base),
                    fb(sc),
                    c.max_ctx as u64,
                    nk_max as u64,
                ],
                (nk_max.div_ceil(256), nt, 1),
                256,
            );
            let p = e.pso("hy_topk")?;
            e.dispatch(
                "idx_topk",
                &p,
                &[&score, &sel, &scnt],
                &[kk as u64, p0 as u64, c.max_ctx as u64],
                (nt, 1, 1),
                1024,
            );
        }
    }
    Ok(())
}
