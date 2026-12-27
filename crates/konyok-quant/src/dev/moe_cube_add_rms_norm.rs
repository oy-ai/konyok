// SPDX-License-Identifier: Apache-2.0

//! Task M4-L60 (H), template T-L: launcher `q.moe_cube_add_rms_norm` (konyok-m4 §3.2 / §9).
//!
//! Wraps `add_rms_norm` (`git show 4c1df10:crates/konyok-quant/src/cube/moe_cube.rs` lines 2902–2930).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S7 (`moe.rs`, `moe_cube.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [has_b, rows, n, eps].
//! Bufs: [a, (b), w, (sum), y].
//! Expected on Vulkan (instantiated from M4-J0's fixtures; check the id there before starting).
//!

use konyok_kernel::launch::prelude::*;

/// `q.moe_cube_add_rms_norm`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.moe_cube_add_rms_norm"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [_has_b, rows, n, _eps] = a else {
            return None;
        };
        let _ = caps;
        let (rn, wn) = (u64::from(*rows) * u64::from(*n), u64::from(*n));
        Some(vec![Disp {
            name: "add_rms_norm_cube".to_string(),
            grid: [*rows, 1, 1],
            sizes: vec![
                rn * 4,
                rn * 4,
                wn * 4,
                rn * 4,
                rn * 4,
            ],
            info: Vec::new(),
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let [has_b, rows, n, eps] = a else {
            return Err(Error::Internal(
                "q.moe_cube_add_rms_norm: a must be [has_b, rows, n, eps]".into(),
            ));
        };
        let (a_t, b, w, sum, y) = if *has_b != 0 {
            let [a_t, b, w, sum, y] = bufs else {
                return Err(Error::Internal(
                    "q.moe_cube_add_rms_norm: bufs must be [a, b, w, sum, y]".into(),
                ));
            };
            (a_t, Some(b), w, Some(sum), y)
        } else {
            let [a_t, w, y] = bufs else {
                return Err(Error::Internal(
                    "q.moe_cube_add_rms_norm: bufs must be [a, w, y]".into(),
                ));
            };
            (a_t, None, w, None, y)
        };
        let _ = cx;
        crate::cube::moe_cube::add_rms_norm_into(
            a_t,
            b,
            w,
            sum,
            y,
            [*rows as usize, *n as usize],
            f32::from_bits(*eps),
        )
    }
}

konyok_core::register!(LaunchRegistry, L);
