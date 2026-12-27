// SPDX-License-Identifier: Apache-2.0

//! Task M4-L42 (H), template T-L: launcher `q.moe_map` (konyok-m4 §3.2 / §3.4; stub m4a 12-11).
//!
//! Wraps `map_into` (`crates/konyok-quant/src/cube/moe.rs`, M4-S7f: its scope is not in yet at 810d2b01).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim / threads,
//! the bytes of every binding, the info words of hand MSL) over [`DevCaps`] (never
//! `client.properties()`) and the same env statics, with no device; a branch no fixture exercises
//! answers `None`. `launch` unpacks `a` and `bufs` and calls the `_into` (nothing is allocated,
//! outputs are the trailing `bufs`, written in place). Template: `crates/konyok-quant/src/dev/rows.rs`.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): `[z, n_expert, k]` (S7f), element for element (M4-A rule).
//! Bufs: `[ids, xrows, inv, tab]`.
//!

use konyok_kernel::launch::prelude::*;

/// `q.moe_map`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.moe_map"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let _ = (a, caps);
        None
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = (cx, a, bufs);
        Err(Error::not_yet("M4-L42"))
    }
}

konyok_core::register!(LaunchRegistry, L);
