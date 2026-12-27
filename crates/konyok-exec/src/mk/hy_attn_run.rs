// SPDX-License-Identifier: Apache-2.0

//! Fragment F-hy-06 (T-M, stub of seam S-hy-2): `wq_b`, the absorbed queries (`wk_b`), the attention (`attn` or `attn_split` + `attn_comb` by `c.st.split`), the values (`wv_b`), the gate and `wo` ← `hy:metal.rs` `963–989` (in
//! `attention` on the base). The prologue's locals are `c.st` (`AttnSt`), the caches
//! `c.l.kc`, `c.l.kci`. Substitutions: `mk/hy.rs`. Accept:
//! `cargo test -p konyok-exec --test mk_hy_attn_run`.

use super::hy::{HyEnc, Src, fb};
use super::hy_attn::AttnCx;
use super::hy_mm;
use konyok_core::Result;

/// The absorbed queries are per head `kv_lora` rows of `wk_b` over the head's values without rope;
/// the values are per head `head_v` rows of `wv_b` over its latent values.
pub(crate) fn emit(c: &mut AttnCx, e: &mut HyEnc<'_>) -> Result<()> {
    let (cur, qa, q, qlat, ao, av, gt, aout) = (
        c.a.cur.clone(),
        c.a.qa.clone(),
        c.a.q.clone(),
        c.a.qlat.clone(),
        c.a.ao.clone(),
        c.a.av.clone(),
        c.a.gt.clone(),
        c.a.aout.clone(),
    );
    let (apart, aml) = (c.a.apart.clone(), c.a.aml.clone());
    let (wq_b, wk_b, wv_b, wgate, wo) = (
        c.l.wq_b.clone(),
        c.l.wk_b.clone(),
        c.l.wv_b.clone(),
        c.l.wgate.clone(),
        c.l.wo.clone(),
    );
    let (n, nh, hk) = (c.hp.n_embd, c.hp.n_head, c.hp.head_k);
    let kc = c.l.kc.clone();
    let (nt, p0) = (c.nt, c.p0);
    hy_mm::mm(c, e, &wq_b, &qa, Src::Rows { xs: c.hp.q_lora }, &q, nt)?;
    hy_mm::mm(
        c,
        e,
        &wk_b,
        &q,
        Src::Grouped {
            xs: nh * hk,
            gr: c.hp.kv_lora,
            goff: hk,
        },
        &qlat,
        nt,
    )?;
    let scale = 1.0 / (hk as f32).sqrt();
    let p = e.pso("hy_attn")?;
    let (sel, scnt) = (c.a.sel.clone(), c.a.scnt.clone());
    if c.st.split {
        e.dispatch(
            "attn_split",
            &p,
            &[&qlat, &q, &kc, &c.l.sinks, &apart, &aml, &sel, &scnt],
            &[
                nh as u64,
                hk as u64,
                p0 as u64,
                fb(scale),
                c.st.ns as u64,
                c.st.chunk as u64,
                fb(c.hp.rope_base),
                c.st.kflag as u64,
            ],
            (nh / 4, nt, c.st.ns),
            128,
        );
        let pc = e.pso("hy_attn_comb")?;
        e.dispatch(
            "attn_comb",
            &pc,
            &[&apart, &aml, &c.l.sinks, &ao, &scnt],
            &[
                nh as u64,
                c.st.ns as u64,
                c.st.chunk as u64,
                p0 as u64,
                c.st.kflag as u64,
            ],
            (nh, nt, 1),
            128,
        );
    } else {
        e.dispatch(
            "attn",
            &p,
            &[&qlat, &q, &kc, &c.l.sinks, &ao, &aml, &sel, &scnt],
            &[
                nh as u64,
                hk as u64,
                p0 as u64,
                fb(scale),
                1,
                0,
                fb(c.hp.rope_base),
                c.st.kflag as u64,
            ],
            (nh / 4, nt, 1),
            128,
        );
    }
    hy_mm::mm(
        c,
        e,
        &wv_b,
        &ao,
        Src::Grouped {
            xs: nh * c.hp.kv_lora,
            gr: c.hp.head_v,
            goff: c.hp.kv_lora,
        },
        &av,
        nt,
    )?;
    hy_mm::mm(c, e, &wgate, &cur, Src::Rows { xs: n }, &gt, nt)?;
    let p = e.pso("hy_gate_mul")?;
    let nn = nt * nh * c.hp.head_v;
    e.dispatch(
        "gate_mul",
        &p,
        &[&av, &gt],
        &[nn as u64],
        (nn.div_ceil(256), 1, 1),
        256,
    );
    hy_mm::mm(
        c,
        e,
        &wo,
        &av,
        Src::Scaled {
            xs: nh * c.hp.head_v,
        },
        &aout,
        nt,
    )?;
    Ok(())
}
