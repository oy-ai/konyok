// SPDX-License-Identifier: Apache-2.0

//! Task M4-L08 (H), template T-L: launcher `ops.rms_norm_gated` (konyok-m4 §3.2 / §9).
//!
//! Wraps `rms_norm_gated_fused` (`git show 4c1df10:crates/konyok-ops/src/cube.rs` lines 1981–2004).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S1 (`konyok-ops/src/cube.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [rows, n, eps].
//! Bufs: [x, w, z, out].
//!

use konyok_kernel::launch::prelude::*;

/// `ops.rms_norm_gated`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "ops.rms_norm_gated"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], _caps: &DevCaps) -> Option<Vec<Disp>> {
        let [rows, n, _eps] = a else {
            return None;
        };
        let (gx, gy, gz) = konyok_backend::padded_grid(*rows as usize);
        let x_bytes = 4 * u64::from(*rows) * u64::from(*n);
        Some(vec![Disp {
            name: "rms_norm_gated_kernel".to_string(),
            grid: [gx, gy, gz],
            sizes: vec![x_bytes, 4 * u64::from(*n), x_bytes, x_bytes],
            info: Vec::new(),
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = cx;
        let [rows, n, eps] = a else {
            return Err(Error::Internal(format!(
                "ops.rms_norm_gated: a = {a:?}, want [rows, n, eps]"
            )));
        };
        let [x, w, z, out] = bufs else {
            return Err(Error::Internal(format!(
                "ops.rms_norm_gated: {} bufs, want [x, w, z, out]",
                bufs.len()
            )));
        };
        let (rows, n) = (*rows as usize, *n as usize);
        crate::cube::rms_norm_gated_into([x, w, z], [out], [rows, n], f32::from_bits(*eps));
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, L);
