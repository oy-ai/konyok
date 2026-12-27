// SPDX-License-Identifier: Apache-2.0

//! Task F-ds-03 (H, T-M): the one-launch gated GEMV pair of the ds family, `ds:metal/mod.rs`
//! (at `4c1df10`) lines `1082–1096` (`Engine::glu`). Substitution table: `mk/ds.rs`
//! (`self.ctx.pso(` → `e.pso(`; `msl::NSG` → `crate::metal::fmt::NSG`). Called as
//! `ds_glu1::glu(c, e, ..)`.
//!

#![allow(dead_code)]

use super::ds::{Cx, DsEnc, fb};
use crate::plan::cx::{B, Wt};
use konyok_core::Result;

/// F-ds-03. `Engine::glu` (`ds:metal/mod.rs` at `4c1df10`, lines `1082–1096`, moved with the
/// substitution table of `mk/ds.rs`: `self.ctx.pso(` → `e.pso(`, `msl::NSG` →
/// `crate::metal::fmt::NSG`). The moved lines read nothing from the context.
#[allow(clippy::too_many_arguments)]
pub fn glu<P, W, S>(
    c: &mut Cx<P, W, S>,
    e: &mut DsEnc<'_>,
    g: &Wt,
    u: &Wt,
    x: &B,
    ids: Option<&B>,
    out: &B,
    z: usize,
    xdiv: usize,
    lim: f32,
) -> Result<()> {
    let _ = c;
    let (fg, fu) = (g.fmt()?, u.fmt()?);
    let nr = fg.nr().min(fu.nr());
    let pso = e.pso(&format!("ds_glu_{}_{}", fg.tag(), fu.tag()))?;
    let idb = ids.unwrap_or(x);
    e.dispatch(
        &format!(
            "glu_{}{}",
            fg.tag(),
            if ids.is_some() { "_exps" } else { "_sh" }
        ),
        &pso,
        &[&g.buf, &u.buf, x, idb, out],
        &[
            g.k as u64,
            g.rows as u64,
            g.rb as u64,
            u.rb as u64,
            g.stride(),
            u.stride(),
            xdiv as u64,
            fb(lim),
            u64::from(ids.is_some()),
        ],
        (g.rows.div_ceil(nr * crate::metal::fmt::NSG), 1, z),
        32 * crate::metal::fmt::NSG,
    );
    Ok(())
}
