// SPDX-License-Identifier: Apache-2.0

//! Fragment F-hy-04 (T-M, seam S-hy-2): the q_a / kv projections (`gemv2_qa_kv` or two `mm`s) and the `qkv` launch (q_a norm, kv norm and rope, the cache row) ← `hy:metal.rs` `902–935` (in
//! `attention` on the base). The prologue's locals are `c.st` (`AttnSt`), the caches
//! `c.l.kc`, `c.l.kci`. Substitutions: `mk/hy.rs`. Accept:
//! `cargo test -p konyok-exec --test mk_hy_attn_qkv`.
//!
//! Locals of the moved lines, bound at the top of `emit` (nothing else changes):
//!
//! ```ignore
//! let hp = c.hp.clone(); // `self.m.hp` → `c.hp`
//! let l = c.l.clone(); // `self.layers[il]` → `c.l`
//! let (cur, qa, kv) = (c.a.cur.clone(), c.a.qa.clone(), c.a.kv.clone()); // the `a` of 905–907
//! let (n, nt, p0) = (hp.n_embd, c.nt, c.p0); // `nh`, `hk` and the rest of 906–908 are later fragments'
//! ```

use super::hy::{GEMV_T, HyEnc, Src, fb};
use super::hy_attn::AttnCx;
use super::hy_mm;
use konyok_core::Result;

pub(crate) fn emit(c: &mut AttnCx, e: &mut HyEnc<'_>) -> Result<()> {
    let hp = c.hp.clone();
    let l = c.l.clone();
    let (cur, qa, kv) = (c.a.cur.clone(), c.a.qa.clone(), c.a.kv.clone());
    let (n, nt, p0) = (hp.n_embd, c.nt, c.p0);
    if nt <= GEMV_T && l.wq_a.ty == l.wkv.ty && l.wq_a.fmt()?.ksplit() {
        let f = l.wq_a.fmt()?;
        let p = e.pso(&format!("ds_gemv2_{}", f.tag()))?;
        let (r0, r1) = (l.wq_a.rows, l.wkv.rows);
        e.dispatch(
            "gemv2_qa_kv",
            &p,
            &[&l.wq_a.buf, &l.wkv.buf, &cur, &qa, &kv],
            &[
                n as u64,
                r0 as u64,
                r1 as u64,
                l.wq_a.rb as u64,
                l.wkv.rb as u64,
                f.tiles(r0) as u64,
                n as u64,
            ],
            (f.tiles(r0) + f.tiles(r1), 1, nt),
            f.threads(),
        );
    } else {
        hy_mm::mm(c, e, &l.wq_a, &cur, Src::Rows { xs: n }, &qa, nt)?;
        hy_mm::mm(c, e, &l.wkv, &cur, Src::Rows { xs: n }, &kv, nt)?;
    }
    let p = e.pso("hy_qkv")?;
    let kc = c.l.kc.clone();
    e.dispatch(
        "qkv",
        &p,
        &[&qa, &l.q_a_norm, &kv, &l.kv_norm, &kc],
        &[
            hp.q_lora as u64,
            hp.kv_lora as u64,
            hp.n_rot as u64,
            fb(hp.eps),
            p0 as u64,
            fb(hp.rope_base),
        ],
        (2, nt, 1),
        256,
    );
    Ok(())
}
