// SPDX-License-Identifier: Apache-2.0

//! Task M4-L56 (H), template T-L: launcher `q.moe_cube_combine` (konyok-m4 §3.2 / §9).
//!
//! Wraps `combine` (`git show 4c1df10:crates/konyok-quant/src/cube/moe_cube.rs` lines 2394–2433).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S7 (`moe.rs`, `moe_cube.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [has_inv, has_shared, t, k, e].
//! Bufs: [y, (inv), w, (shared.0, shared.1), out].
//! Expected on Vulkan (instantiated from M4-J0's fixtures; check the id there before starting).
//!

use konyok_kernel::launch::prelude::*;

/// `q.moe_cube_combine`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.moe_cube_combine"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [_has_inv, has_shared, t, k, e] = a else {
            return None;
        };
        let has_shared = *has_shared != 0;
        let _ = caps;
        let (t, k, e) = (u64::from(*t), u64::from(*k), u64::from(*e));
        Some(vec![Disp {
            name: "moe_combine".to_string(),
            grid: [e.div_ceil(256) as u32, t as u32, 1],
            sizes: vec![
                t * k * e * 4,
                t * k * 4,
                t * k * 4,
                if has_shared { t * e * 4 } else { t * k * e * 4 },
                if has_shared { t * 4 } else { t * k * 4 },
                t * e * 4,
            ],
            info: Vec::new(),
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let [has_inv, has_shared, t, k, e] = a else {
            return Err(Error::Internal(
                "q.moe_cube_combine: a must be [has_inv, has_shared, t, k, e]".into(),
            ));
        };
        let (y, w, out, inv, shared) = match (*has_inv != 0, *has_shared != 0) {
            (true, true) => {
                let [y, inv, w, sh, g, out] = bufs else {
                    return Err(Error::Internal(
                        "q.moe_cube_combine: bufs must be [y, inv, w, shared.0, shared.1, out]"
                            .into(),
                    ));
                };
                (y, w, out, Some(inv), Some((sh, g)))
            }
            (true, false) => {
                let [y, inv, w, out] = bufs else {
                    return Err(Error::Internal(
                        "q.moe_cube_combine: bufs must be [y, inv, w, out]".into(),
                    ));
                };
                (y, w, out, Some(inv), None)
            }
            (false, true) => {
                let [y, w, sh, g, out] = bufs else {
                    return Err(Error::Internal(
                        "q.moe_cube_combine: bufs must be [y, w, shared.0, shared.1, out]".into(),
                    ));
                };
                (y, w, out, None, Some((sh, g)))
            }
            (false, false) => {
                let [y, w, out] = bufs else {
                    return Err(Error::Internal(
                        "q.moe_cube_combine: bufs must be [y, w, out]".into(),
                    ));
                };
                (y, w, out, None, None)
            }
        };
        let _ = cx;
        crate::cube::moe_cube::combine_into(
            y,
            inv,
            w,
            shared,
            out,
            [*t as usize, *k as usize, *e as usize],
        )
    }
}

konyok_core::register!(LaunchRegistry, L);
