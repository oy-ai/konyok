// SPDX-License-Identifier: Apache-2.0

//! Task M4-L58 (H), template T-L: launcher `q.moe_cube_q8_act` (konyok-m4 §3.2 / §9).
//!
//! Wraps `quant_q8` (`git show 4c1df10:crates/konyok-quant/src/cube/moe_cube.rs` lines 2610–2637; `int8_on` 2582–2609).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S7 (`moe.rs`, `moe_cube.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [has_g, n, k].
//! Bufs: [x, (g), xq, xs] (the `Q8Act` parts in field order).
//! Expected on Vulkan (instantiated from M4-J0's fixtures; check the id there before starting).
//!

use konyok_kernel::launch::prelude::*;

/// `q.moe_cube_q8_act`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.moe_cube_q8_act"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], _caps: &DevCaps) -> Option<Vec<Disp>> {
        if a.len() != 3 || !a[2].is_multiple_of(32) {
            return None;
        }
        let nk = u64::from(a[1]) * u64::from(a[2]);
        let m = u32::try_from((nk / 32).div_ceil(256)).ok()?;
        let x = m.clamp(1, 65_535);
        Some(vec![Disp {
            name: "moe_q8_act".into(),
            grid: [x, m.div_ceil(x).max(1), 1],
            sizes: vec![4 * nk, 4 * nk, nk, nk / 4],
            info: vec![],
        }])
    }

    fn launch(&self, _cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        if a.len() != 3 {
            return Err(Error::InvalidInput(format!(
                "q.moe_cube_q8_act: {} args, want [has_g, n, k]",
                a.len()
            )));
        }
        let (has_g, n, k) = (a[0] != 0, a[1] as usize, a[2] as usize);
        let (x, rest) = bufs
            .split_first()
            .ok_or_else(|| Error::InvalidInput("q.moe_cube_q8_act: no x".into()))?;
        let (g, outs) = if has_g {
            let (g, rest) = rest
                .split_first()
                .ok_or_else(|| Error::InvalidInput("q.moe_cube_q8_act: no g".into()))?;
            (Some(g), rest)
        } else {
            (None, rest)
        };
        match outs {
            [xq, xs] => crate::cube::moe_cube::quant_q8_into(x, g, [xq, xs], [n, k]),
            other => Err(Error::InvalidInput(format!(
                "q.moe_cube_q8_act: {} bufs left, want [xq, xs]",
                other.len()
            ))),
        }
    }
}

konyok_core::register!(LaunchRegistry, L);
