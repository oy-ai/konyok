// SPDX-License-Identifier: Apache-2.0

//! Task M4-L20 (H), template T-L: launcher `attn.fa_mma` (konyok-m4 §3.2 / §3.4; stub m4a 12-11).
//!
//! Wraps `msl_fa_mma::launch_into` (`crates/konyok-attn/src/msl_fa_mma.rs`, M4-S3d); two dispatches (`konyok_kv_half`, then `konyok_fa_mma`) unless `direct`.
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim / threads,
//! the bytes of every binding, the info words of hand MSL) over [`DevCaps`] (never
//! `client.properties()`) and the same env statics, with no device; a branch no fixture exercises
//! answers `None`. `launch` unpacks `a` and `bufs` and calls the `_into` (nothing is allocated,
//! outputs are the trailing `bufs`, written in place). Template: `crates/konyok-quant/src/dev/rows.rs`.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): S3d's list: `[dims[0..9], scale bits, batch, fin]` (12 words), element for element (M4-A rule, decision 12-09).
//! Bufs: `[q, k_pool, v_pool, table, ranges, kh, vh, out]`.
//!

use konyok_kernel::launch::prelude::*;

/// `attn.fa_mma`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "attn.fa_mma"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let _ = (a, caps);
        None
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = (cx, a, bufs);
        Err(Error::not_yet("M4-L20"))
    }
}

konyok_core::register!(LaunchRegistry, L);
