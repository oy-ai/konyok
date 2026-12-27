// SPDX-License-Identifier: Apache-2.0

//! Task F-ds-21 (H, T-M): a stage's attention: `dsp_gemv2_qa_kv` or two GEMVs, `dsp_qa_kv` into `c.p.kc`, `wq_b`, `dsp_attn` over the injected positions and the block, `wo_a` + `wo_b`, `ds:metal/dspark.rs` (at `4c1df10`) lines `429–455`.
//! Substitution table: `mk/ds.rs` and the head of `mk/dsp.rs`; context and buffers: `mk/dsp.rs`.
//!
//! Locals of the moved lines, bound at the top of `emit` (nothing else changes):
//!
//! ```ignore
//! let (n, hc, hd, nh, nv) = (c.st.n, c.st.hc, c.st.hd, c.st.nh, c.st.nv);
//! let (eps, heps, iters) = (c.st.eps, c.st.heps, c.st.iters);
//! let (il, b, p0, rw) = (c.p.il, e.step().nt, e.step().p0, c.p.rw);
//! let (x, x2, pa, pf) = (c.a.x[0].clone(), c.a.x[1].clone(), c.a.pa.clone(), c.a.pf.clone());
//! let l = c.l.clone(); // `layers[il]` → `c.l` (module doc of `mk/dsp.rs`)
//! let p_x = e.pso("ds_x")?; // each `p_*` of `dspark_draft` (396–408) the lines use
//! ```
//!

use super::ds::{self, DsEnc};
use super::ds_mm;
use super::dsp::DspCx;
use super::shared_ds::GemvPair;
use crate::metal::fmt::Fmt;
use konyok_core::Result;

/// F-ds-21. The attention reads the injected positions before the block and the whole block.
pub fn emit(c: &mut DspCx, e: &mut DsEnc<'_>) -> Result<()> {
    let (n, hd, nh, eps) = (c.st.n, c.st.hd, c.st.nh, c.st.eps);
    let (b, p0, rw) = (e.step().nt, e.step().p0, c.p.rw);
    let (cur, qr_raw, qr, kvr, q, ao, oa, att) = (
        c.a.cur.clone(),
        c.a.qr_raw.clone(),
        c.a.qr.clone(),
        c.a.kvr.clone(),
        c.a.q.clone(),
        c.a.ao.clone(),
        c.a.oa.clone(),
        c.a.att.clone(),
    );
    let kc = c.p.kc.clone();
    let l = c.l.clone();
    let (p_qakv, p_attn) = (e.pso("ds_qa_kv")?, e.pso("ds_attn")?);
    if l.wq_a.fmt == l.wkv.fmt
        && b > 1
        && c.st.gemvt
        && l.wq_a.fmt == Some(Fmt::Kq(konyok_quant::cube::kq::KqFmt::Q8_0))
    {
        let p2 = e.pso(&format!("ds_gemv2t_q8_{b}"))?;
        GemvPair {
            weights: [&l.wq_a, &l.wkv],
            input: &cur,
            width: n,
            outputs: [&qr_raw, &kvr],
            depth: 1,
        }
        .emit(e, "dsp_gemv2_qa_kv", &p2)?;
    } else {
        ds_mm::gemv(c, e, &l.wq_a, &cur, n, &qr_raw, c.hp.q_lora, b, (0, 0))?;
        ds_mm::gemv(c, e, &l.wkv, &cur, n, &kvr, hd, b, (0, 0))?;
    }
    let mut info = vec![
        c.hp.q_lora as u64,
        eps,
        hd as u64,
        c.hp.n_rot as u64,
        p0 as u64,
    ];
    info.extend(rw);
    e.dispatch(
        "dsp_qa_kv",
        &p_qakv,
        &[&qr_raw, &l.q_a_norm, &qr, &kvr, &l.kv_norm, &kc],
        &info,
        (2, b, 1),
        256,
    );
    ds_mm::gemv(c, e, &l.wq_b, &qr, c.hp.q_lora, &q, nh * hd, b, (0, 0))?;
    let mut info = vec![
        nh as u64,
        p0 as u64,
        (c.p.n_swa + b) as u64,
        0,
        0,
        0,
        hd as u64,
        ds::fb(1.0 / (hd as f32).sqrt()),
    ];
    info.extend(rw);
    info.push(1);
    info.push(b as u64);
    e.dispatch(
        "dsp_attn",
        &p_attn,
        &[&q, &kc, &kvr, &kvr, &kvr, &l.sinks, &ao],
        &info,
        (nh, b, 1),
        256,
    );
    let gd = nh / c.hp.o_groups * hd;
    ds_mm::gemv(
        c,
        e,
        &l.wo_a,
        &ao,
        nh * hd,
        &oa,
        c.hp.o_groups * c.hp.o_lora,
        b,
        (c.hp.o_lora, gd),
    )?;
    ds_mm::gemv(
        c,
        e,
        &l.wo_b,
        &oa,
        c.hp.o_groups * c.hp.o_lora,
        &att,
        n,
        b,
        (0, 0),
    )?;
    Ok(())
}
