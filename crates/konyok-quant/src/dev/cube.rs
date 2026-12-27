// SPDX-License-Identifier: Apache-2.0

//! Task M4-L73 (H), template T-L: launcher `q.cube` (konyok-m4 §3.2 / §9).
//!
//! Wraps the one-cube-per-row branch of `launch` (`git show 4c1df10:crates/konyok-quant/src/cube/mod.rs` lines 1729–1909, `qgemv`).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S5 (`konyok-quant/src/cube/mod.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [rows, k, tokens, rb, group, mode].
//! Bufs: [w, x (or xq, xd), out].
//! Expected on CUDA (instantiated from M4-J0's cuda:0 fixtures; check the id there before starting).
//!

use crate::cube::kernels::{GEMV_MAX_TOKENS, MODE_F32, MODE_Q8};
use konyok_kernel::launch::prelude::*;

/// `q.cube`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.cube"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], _caps: &DevCaps) -> Option<Vec<Disp>> {
        let [rows, k, tokens, rb, _group, mode] = a else {
            return None;
        };
        if *tokens > GEMV_MAX_TOKENS as u32 || (*mode != MODE_F32 && *mode != MODE_Q8) {
            return None;
        }
        let gx = (*rows).clamp(1, 65_535);
        let gy = rows.div_ceil(gx).max(1);
        let blocks = u64::from(*tokens) * u64::from(*k) / 32;
        let q8 = *mode == MODE_Q8;
        Some(vec![Disp {
            name: "qgemv".to_string(),
            grid: [gx, gy, 1],
            sizes: vec![
                (u64::from(*rows) * u64::from(*rb)).div_ceil(4) * 4 + 8,
                if q8 { blocks * 32 } else { 16 },
                if q8 { blocks * 4 } else { 4 },
                4 * u64::from(*tokens) * u64::from(*k),
                4 * u64::from(*tokens) * u64::from(*rows),
            ],
            info: Vec::new(),
        }])
    }

    fn launch(&self, _cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let [rows, k, tokens, rb, group, mode] = a else {
            return Err(Error::InvalidInput(format!(
                "q.cube: {} args, expected 6",
                a.len()
            )));
        };
        if bufs.len() != 5 {
            return Err(Error::InvalidInput(format!(
                "q.cube: {} bufs, expected 5",
                bufs.len()
            )));
        }
        crate::cube::cube_into(
            [&bufs[0], &bufs[1], &bufs[2], &bufs[3]],
            [&bufs[4]],
            [*rows as usize, *k as usize, *tokens as usize, *rb as usize],
            crate::cube::CubeCodec {
                kind: crate::cube::kernels::KIND_AFFINE2,
                group: *group,
                ternary: false,
            },
            *mode,
        )
    }
}

konyok_core::register!(LaunchRegistry, L);
