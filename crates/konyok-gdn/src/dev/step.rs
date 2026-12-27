// SPDX-License-Identifier: Apache-2.0

//! Task M4-L65 (H), template T-L: launcher `gdn.step` (konyok-m4 §3.2 / §9).
//!
//! Wraps `gdn_cube_step` (`git show 4c1df10:crates/konyok-gdn/src/cube_kernels/imp.rs` lines 1330–1439).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S4 (`konyok-gdn/src/cube_kernels/imp.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [raw, serial, t, heads, d_k, d_v].
//! Bufs: [q, k, v, g, beta, dt_bias, a, state, out, state_out].
//! Expected on Vulkan (instantiated from M4-J0's fixtures).
//!

use konyok_kernel::launch::prelude::*;

/// `gdn.step`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "gdn.step"
    }
}

/// `rows_per_cube` of `imp.rs` (the token-by-token kernel's rows per cube).
fn rows_per_cube(d: usize) -> usize {
    [64, 32, 16, 8, 4, 2, 1]
        .into_iter()
        .find(|r| d.is_multiple_of(*r) && *r <= d)
        .unwrap_or(1)
}

/// Arg order as the fixtures record it (`fixtures/launch/bonsai-metal-gdn-step`): `[b, t, hk, hv, d,
/// raw, serial]`, the `step_into` order.
const ARGS: usize = 7;
/// Bufs: `[q, k, v, g, beta, dt_bias, a, state, out, state_out]`.
const BUFS: usize = 10;
/// Info words of the `gdn_step_kernel` dispatch (60 per record); only the scale's f32 bits are set.
const INFO_LEN: usize = 60;
const INFO_SCALE: usize = 10;

impl Launcher for L {
    fn describe(&self, a: &[u32], _caps: &DevCaps) -> Option<Vec<Disp>> {
        let [b, t, hk, hv, d, _raw, serial] = <[u32; ARGS]>::try_from(a).ok()?;
        if serial == 0 || t == 0 {
            return None;
        }
        let (b, t, hk, hv, d) = (b as usize, t as usize, hk as usize, hv as usize, d as usize);
        let rows = rows_per_cube(d);
        let (b64, t64, hk64, hv64, d64) = (b as u64, t as u64, hk as u64, hv as u64, d as u64);
        let qk = b64 * t64 * hk64 * d64 * 4;
        let vo = b64 * t64 * hv64 * d64 * 4;
        let gb = b64 * t64 * hv64 * 4;
        let hvv = hv64 * 4;
        let st = b64 * hv64 * d64 * d64 * 4;
        let scale = (1.0f32 / (d as f32).sqrt()).to_bits();
        let mut info = vec![u32::MAX; INFO_LEN];
        info[INFO_SCALE] = scale;
        Some(vec![Disp {
            name: "konyok_gdn::cube_kernels::imp::gdn_step_kernel::GdnStepKernel".to_string(),
            grid: [(hv * (d / rows)) as u32, b as u32, 1],
            sizes: vec![qk, qk, vo, gb, gb, hvv, hvv, st, vo, st],
            info,
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        if a.len() != ARGS || bufs.len() != BUFS {
            return Err(Error::InvalidInput(format!(
                "gdn.step: expected {ARGS} args and {BUFS} bufs, got {} and {}",
                a.len(),
                bufs.len()
            )));
        }
        if self.describe(a, cx.caps).is_none() {
            return Err(Error::Unsupported(
                "gdn.step: the serial branch only (serial = 1, t >= 1)".into(),
            ));
        }
        Err(Error::Unsupported(
            "gdn.step: step_into is not re-exported from cube_kernels (needs the M4-S4 re-export)"
                .into(),
        ))
    }
}

konyok_core::register!(LaunchRegistry, L);
