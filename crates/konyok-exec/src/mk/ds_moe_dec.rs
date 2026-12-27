// SPDX-License-Identifier: Apache-2.0

//! The experts of the ds family (`ds:metal/mod.rs`): `moe_prefill` past `GEMV_T` rows, else `glu2`
//! (+ `glush_t`, `c.st.sh_t`: the shared expert as multi-token launches, one weight read) or the unfused
//! `glu`s, `down` (+ `downsh_t`), and the `ffn_out` tap. Substitution table: `mk/ds.rs` and the head of
//! `mk/ds_ffn.rs`; context and buffers: `mk/ds_ffn.rs`.
//!

use super::ds::{self, DsEnc};
use super::ds_ffn::FfnCx;
use super::shared_matmul::{ExpertDecode, expert_weights};
use super::{ds_glu1, ds_moe_pre};
use crate::metal::fmt::NSG;
use konyok_core::Result;

/// The routed and shared experts of a step, then the `ffn_out` tap.
pub fn emit(c: &mut FfnCx, e: &mut DsEnc<'_>) -> Result<()> {
    let (il, n, nt) = (c.p.il, c.st.n, e.step().nt);
    let l = c.l.clone();
    let experts = ExpertDecode::new(expert_weights!(l), &c.a, n, c.hp.n_used, nt);
    let (cur, ids, output) = (&experts.input, &experts.ids, &experts.output);
    if nt > ds::GEMV_T {
        ds_moe_pre::moe_prefill(c, e, il, cur, ids, &experts.route_weights, output, nt)?;
    } else {
        let (mid, shared_mid) = (&experts.mid, &experts.shared_mid);
        let clamps = (c.hp.clamp_exp[il], c.hp.clamp_shexp[il]);
        if c.st.fuse {
            let name = format!("glu2_{}", l.gate_exps.fmt()?.tag());
            experts.gate_up(e, &name, clamps, c.st.sh_t)?;
            if c.st.sh_t {
                let p = e.pso(&format!("ds_glush_t_q8_{nt}"))?;
                e.dispatch(
                    "glush_t",
                    &p,
                    &[&l.gate_sh.buf, &l.up_sh.buf, cur, shared_mid],
                    &[
                        n as u64,
                        l.gate_sh.rows as u64,
                        l.gate_sh.rb as u64,
                        l.up_sh.rb as u64,
                        ds::fb(clamps.1),
                    ],
                    (l.gate_sh.rows.div_ceil(2 * NSG), 1, 1),
                    32 * NSG,
                );
            }
        } else {
            ds_glu1::glu(
                c,
                e,
                &l.gate_exps,
                &l.up_exps,
                cur,
                Some(ids),
                mid,
                nt * c.hp.n_used,
                c.hp.n_used,
                clamps.0,
            )?;
            ds_glu1::glu(
                c, e, &l.gate_sh, &l.up_sh, cur, None, shared_mid, nt, 1, clamps.1,
            )?;
        }
        let name = format!("down_{}", l.down_exps.fmt()?.tag());
        experts.down(e, &name, c.st.sh_t)?;
        if c.st.sh_t {
            let p = e.pso(&format!("ds_downsh_t_q8_{nt}"))?;
            e.dispatch(
                "downsh_t",
                &p,
                &[&l.down_sh.buf, shared_mid, output],
                &[
                    l.down_sh.k as u64,
                    l.down_sh.rows as u64,
                    l.down_sh.rb as u64,
                ],
                (l.down_sh.rows.div_ceil(2 * NSG), 1, 1),
                32 * NSG,
            );
        }
    }
    e.tap("ffn_out", il as i32, output, n, nt)?;
    Ok(())
}
