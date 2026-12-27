// SPDX-License-Identifier: Apache-2.0

//! `moe_prefill` of `hy:metal.rs`: the routed experts past `GEMV_T` rows as grouped GEMMs
//! (`mk/shared_matmul.rs`), the shared expert, the combine. Called by `hy_moe_dec`. Substitutions:
//! `mk/hy.rs`. Accept: `cargo test -p konyok-exec --test mk_hy_moe_pre` (prefill calls of `hy-t4`).

use super::hy::{Cx, HyEnc, Moe, Src};
use super::hy_mm;
use super::shared_matmul::{expert_prefill, expert_weights};
use konyok_core::Result;

pub(crate) fn moe_prefill<W, S>(
    c: &mut Cx<W, S>,
    e: &mut HyEnc<'_>,
    mo: &Moe,
    il: usize,
    nt: usize,
) -> Result<()> {
    let (cur, sh_out) = (c.a.cur.clone(), c.a.sh_out.clone());
    let experts = expert_prefill!(c, nt);
    experts.bucket(e, "ds_gather_half", &cur, &c.a.ids)?;
    let tile = experts.pair_tile();
    experts.routed(e, expert_weights!(mo), tile, c.hp.clamp_exp[il])?;

    let (xs, ff) = (experts.columns, experts.hidden);
    let (gate, up) = (&experts.shared_gate, &experts.shared_up);
    hy_mm::mm(c, e, &mo.gate_sh, &cur, Src::Rows { xs }, gate, nt)?;
    hy_mm::mm(c, e, &mo.up_sh, &cur, Src::Rows { xs }, up, nt)?;
    experts.activate_shared(e, "ds_swiglu", ff, &[0, 1])?;
    let mid = &experts.shared_mid;
    hy_mm::mm(c, e, &mo.down_sh, mid, Src::Scaled { xs: ff }, &sh_out, nt)?;
    experts.combine(e, "ds_combine", &[&c.a.wts, &sh_out, &c.a.ffo])
}
