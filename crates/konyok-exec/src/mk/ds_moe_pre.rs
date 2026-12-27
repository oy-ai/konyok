// SPDX-License-Identifier: Apache-2.0

//! The prefill MoE of the ds family, `Engine::moe_prefill` of `ds:metal/mod.rs`: device bucketing,
//! gathered half rows, the gate/up pair GEMM-id, SwiGLU, the down GEMM-id (`mk/shared_matmul.rs`), the
//! shared expert's GEMMs and the weighted combine. Substitution table: `mk/ds.rs`. The MoE kernel calls
//! it as `ds_moe_pre::moe_prefill(c, e, ..)` and declares the scratch it reads (`xrows`, `inv`,
//! `tab`, `xg`, `g_out`, `u_out`, `act_h`, `yg`, `sh_g`, `sh_u`, `sh_out`, `smid`, `xa`).
//!

use super::ds::{Cx, DsEnc, FfnW, Src, fb};
use super::ds_mm;
use super::shared_matmul::{env_choice, expert_prefill, expert_weights};
use crate::plan::cx::B;
use konyok_core::Result;

/// `Engine::moe_prefill`.
#[allow(clippy::too_many_arguments)]
pub fn moe_prefill<P, S>(
    c: &mut Cx<P, FfnW, S>,
    e: &mut DsEnc<'_>,
    il: usize,
    cur: &B,
    ids: &B,
    wts: &B,
    ffo: &B,
    nt: usize,
) -> Result<()> {
    let l = c.l.clone();
    let experts = expert_prefill!(c, nt);
    experts.bucket(e, "ds_gather_half", cur, ids)?;
    let mut tile = experts.pair_tile();
    env_choice(&mut tile.rt, "KONYOK_DS41_MOE_RT", &[16, 32, 64, 128]);
    env_choice(&mut tile.ra, "KONYOK_DS41_MOE_RA", &[32, 64, 128]);
    experts.routed(e, expert_weights!(l), tile, c.hp.clamp_exp[il])?;

    let (n, ff, sh_out) = (experts.columns, experts.hidden, c.a.sh_out.clone());
    let rows = |xs| Src::Rows { xs, grp: (0, 0) };
    let (gate, up, mid) = (
        &experts.shared_gate,
        &experts.shared_up,
        &experts.shared_mid,
    );
    ds_mm::mm(c, e, &l.gate_sh, cur, rows(n), gate, ff, nt)?;
    ds_mm::mm(c, e, &l.up_sh, cur, rows(n), up, ff, nt)?;
    experts.activate_shared(e, "ds_swiglu", ff, &[fb(c.hp.clamp_shexp[il]), 1])?;
    ds_mm::mm(c, e, &l.down_sh, mid, rows(ff), &sh_out, n, nt)?;
    experts.combine(e, "ds_combine", &[wts, &sh_out, ffo])
}
