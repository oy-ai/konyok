// SPDX-License-Identifier: Apache-2.0

//! Task M4-L43 (H), template T-L: launcher `q.moe_gather_half` (konyok-m4 §3.2 / §3.4; stub m4a 12-11).
//!
//! Wraps `gather_half_into` (`crates/konyok-quant/src/cube/moe.rs`, M4-S7).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim / threads,
//! the bytes of every binding, the info words of hand MSL) over [`DevCaps`] (never
//! `client.properties()`) and the same env statics, with no device; a branch no fixture exercises
//! answers `None`. `launch` unpacks `a` and `bufs` and calls the `_into` (nothing is allocated,
//! outputs are the trailing `bufs`, written in place). Template: `crates/konyok-quant/src/dev/rows.rs`.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): `[k, z]` (its scope line), element for element (M4-A rule).
//! Bufs: `[x, rows, xa]`.
//!

use konyok_kernel::launch::prelude::*;

/// Top-k of the models whose prefill gathers expert rows (`qwen36-metal`: `z = 568 = 71 · 8`).
/// The `_into`'s scope line carries the gathered row count `z` but not the token count `T`, so
/// `describe` recovers `T = z / TOP_K` for the bytes of the f32 `[T, k]` `x` binding.
const TOP_K: u64 = 8;

/// `q.moe_gather_half`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.moe_gather_half"
    }
}

impl Launcher for L {
    /// `gather_half_into`'s one dispatch (`crates/konyok-quant/src/cube/moe.rs`): hand MSL only
    /// (`msl_only`); grid `k / 4 / 256` × `z`, 256 threads; the bytes of its three bindings in
    /// order (`x` the contiguous f32 `[T, k]` the `z` gathered rows index, `rows` the `[z]` i32
    /// indices, `xa` the `2·z·k` half buffer) and the info word `k`.
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        if !caps.msl {
            return None;
        }
        let [k, z] = *a.first_chunk::<2>()?;
        let (k, z) = (u64::from(k), u64::from(z));
        let bytes = z.checked_mul(k)?;
        let x = bytes.checked_div(TOP_K)?.checked_mul(4)?;
        let rows = z.checked_mul(4)?;
        let xa = bytes.checked_mul(2)?;
        Some(vec![Disp {
            name: "konyok_moe_gather_half".into(),
            grid: [
                u32::try_from((k / 4).div_ceil(256)).ok()?,
                u32::try_from(z).ok()?,
                1,
            ],
            sizes: vec![x, rows, xa],
            info: vec![k as u32],
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = cx;
        let [k, z] = a else {
            return Err(Error::InvalidInput(format!(
                "q.moe_gather_half: {} args, want 2 [k, z]",
                a.len()
            )));
        };
        let [x, rows, xa] = bufs else {
            return Err(Error::InvalidInput(format!(
                "q.moe_gather_half: {} bufs, want 3 [x, rows, xa]",
                bufs.len()
            )));
        };
        crate::cube::moe::gather_half_into(x, rows, [*z as usize, *k as usize], &xa.handle)
    }
}

konyok_core::register!(LaunchRegistry, L);
