// SPDX-License-Identifier: Apache-2.0

//! Fragment F-hy-08 (T-M, seam S-hy-3): the MoE FFN ← `hy:metal.rs` `1010–1048` (the
//! rest of `ffn` on the base: the router (`router_f32ks` or `gemv`), `route`, then past
//! `GEMV_T` rows `hy_moe_pre::moe_prefill(c, e, &mo, il, nt)`, else `glu2` and `down` with the
//! shared expert fused). Weights `c.l.moe`, clamp `c.hp.clamp_exp[c.il]`. Substitutions:
//! `mk/hy.rs`. Accept: `cargo test -p konyok-exec --test mk_hy_moe_dec`.

use super::hy::{Cx, GEMV_T, HyEnc, fb};
use super::hy_ffn::MoeW;
use super::{hy_mm, hy_moe_pre};
use crate::metal::fmt::NSG;
use konyok_core::Result;

pub(crate) fn emit(c: &mut Cx<MoeW, ()>, e: &mut HyEnc<'_>) -> Result<()> {
    let l = c.l.clone();
    let mo = &l.moe;
    let (n, cur, mid, ffo) = (
        c.hp.n_embd,
        c.a.cur.clone(),
        c.a.mid.clone(),
        c.a.ffo.clone(),
    );
    let (lg, ids, wts, smid) = (
        c.a.lg.clone(),
        c.a.ids.clone(),
        c.a.wts.clone(),
        c.a.smid.clone(),
    );
    let (ne, k, ff) = (c.hp.n_expert, c.hp.n_used, c.hp.n_ff_exp);
    if mo.gate_inp.ty == 0 && n.is_multiple_of(4) {
        let p = e.pso("ds_gemv_f32ks")?;
        e.dispatch(
            "router_f32ks",
            &p,
            &[&mo.gate_inp.buf, &cur, &lg],
            &[
                n as u64,
                ne as u64,
                mo.gate_inp.rb as u64,
                n as u64,
                ne as u64,
            ],
            (ne.div_ceil(2), 1, c.nt),
            128,
        );
    } else {
        hy_mm::gemv(c, e, &mo.gate_inp, &cur, n, &lg, ne, c.nt, (0, 0))?;
    }
    let p = e.pso("hy_route")?;
    e.dispatch(
        "route",
        &p,
        &[&lg, &mo.exp_b, &ids, &wts],
        &[
            ne as u64,
            k as u64,
            u64::from(c.hp.w_norm),
            fb(c.hp.w_scale),
        ],
        (c.nt, 1, 1),
        256,
    );
    if c.nt > GEMV_T {
        return hy_moe_pre::moe_prefill(c, e, mo, c.il, c.nt);
    }
    let (fg, fs) = (mo.gate_exps.fmt()?, mo.gate_sh.fmt()?);
    let nr = fg.nr().min(fs.nr());
    let p = e.pso(&format!("ds_glu2_{}_{}", fg.tag(), fs.tag()))?;
    let z = c.nt * k;
    e.dispatch(
        &format!("glu2_{}", fg.tag()),
        &p,
        &[
            &mo.gate_exps.buf,
            &mo.up_exps.buf,
            &cur,
            &ids,
            &mid,
            &mo.gate_sh.buf,
            &mo.up_sh.buf,
            &smid,
        ],
        &[
            n as u64,
            ff as u64,
            mo.gate_exps.rb as u64,
            mo.up_exps.rb as u64,
            mo.gate_exps.stride(),
            mo.up_exps.stride(),
            k as u64,
            fb(c.hp.clamp_exp[c.il]),
            mo.gate_sh.rb as u64,
            mo.up_sh.rb as u64,
            0,
            z as u64,
        ],
        (ff.div_ceil(nr * NSG), 1, z + c.nt),
        32 * NSG,
    );
    let (fd, fsd) = (mo.down_exps.fmt()?, mo.down_sh.fmt()?);
    let nr = fd.nr().min(fsd.nr());
    let p = e.pso(&format!("ds_down_{}_{}", fd.tag(), fsd.tag()))?;
    e.dispatch(
        &format!("down_{}", fd.tag()),
        &p,
        &[
            &mo.down_exps.buf,
            &mid,
            &ids,
            &wts,
            &mo.down_sh.buf,
            &smid,
            &ffo,
        ],
        &[
            ff as u64,
            n as u64,
            mo.down_exps.rb as u64,
            mo.down_exps.stride(),
            k as u64,
            ff as u64,
            mo.down_sh.rb as u64,
            0,
        ],
        (n.div_ceil(nr * NSG), 1, c.nt),
        32 * NSG,
    );
    Ok(())
}
