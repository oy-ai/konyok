// SPDX-License-Identifier: Apache-2.0

//! Task M4-L09 (H), template T-L: launcher `ops.norm_gated_hadamard` (konyok-m4 §3.2 / §9).
//!
//! Wraps `norm_gated_hadamard_fused` (`git show 4c1df10:crates/konyok-ops/src/cube.rs` lines 2304–2350).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S1 (`konyok-ops/src/cube.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [flags[0], flags[1], rows, n, d, block, perm[0], perm[1], eps].
//! Bufs: [x, w, z, signs, out0, out1].
//!

use konyok_kernel::launch::prelude::*;

/// `ops.norm_gated_hadamard`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "ops.norm_gated_hadamard"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], _caps: &DevCaps) -> Option<Vec<Disp>> {
        let [_flags0, flags1, rows, n, d, block, _, _, _] = a else {
            return None;
        };
        let (rows, n, d, block) = (*rows as usize, *n as usize, *d as usize, *block as usize);
        if d == 0 || block == 0 {
            return None;
        }
        let half = *flags1 != 0;
        let rn = rows * n;
        let (gx, gy, gz) = konyok_backend::padded_grid(rows * (n / block));
        let sel = if half { rn as u64 * 2 } else { rn as u64 * 4 };
        let other = if half { 4 } else { 2 };
        Some(vec![Disp {
            name: "norm_gated_hadamard_kernel".into(),
            grid: [gx, gy, gz],
            sizes: [
                rn as u64 * 4,
                n as u64 * 4,
                rn as u64 * 4,
                n as u64 * 4,
                rn as u64 * 4,
                sel,
                other,
                4,
                4,
                4,
                4,
                4,
                4,
                4,
                4,
            ]
            .to_vec(),
            info: vec![],
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = cx;
        let [flags0, flags1, rows, n, d, block, perm0, perm1, eps] = a else {
            return Err(Error::Internal(
                "ops.norm_gated_hadamard: expected 9 args".into(),
            ));
        };
        let [x, w, z, signs, out0, out1] = bufs else {
            return Err(Error::Internal(
                "ops.norm_gated_hadamard: expected 6 buffers".into(),
            ));
        };
        crate::cube::norm_gated_hadamard_into(
            [x, w, z, signs],
            [out0, out1],
            [*rows as usize, *n as usize, *d as usize, *block as usize],
            [*perm0 as usize, *perm1 as usize],
            f32::from_bits(*eps),
            [*flags0 != 0, *flags1 != 0],
        );
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, L);
