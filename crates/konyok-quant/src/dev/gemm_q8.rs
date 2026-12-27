// SPDX-License-Identifier: Apache-2.0

//! Task M4-L74 (H), template T-L: launcher `q.gemm_q8` (konyok-m4 §3.2 / §9).
//!
//! Wraps the `MODE_Q8` GEMM branch of `launch` (`git show 4c1df10:crates/konyok-quant/src/cube/mod.rs` lines 1910–2080, `qgemm_q8`).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S5 (`konyok-quant/src/cube/mod.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [rows, k, tokens, rb, group].
//! Bufs: [w, xq, xd, out].
//! Expected on CUDA (instantiated from M4-J0's cuda:0 fixtures; check the id there before starting).
//!

use konyok_kernel::launch::prelude::*;

use crate::cube::kernels::{GEMM_ROWS, KIND_AFFINE2, KIND_SYMINT8};
use crate::cube::{CubeCodec, gemm_q8_into, gemm_tt};

/// `q.gemm_q8`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.gemm_q8"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], _caps: &DevCaps) -> Option<Vec<Disp>> {
        if a.len() != 5 {
            return None;
        }
        let (rows, k, tokens, rb) = (a[0] as usize, a[1] as usize, a[2] as usize, a[3] as usize);
        let tt = gemm_tt(tokens);
        let token_tiles = tokens.div_ceil(16 * tt);
        let row_tiles = rows.div_ceil(GEMM_ROWS);
        if row_tiles > 65_535 || token_tiles > 65_535 {
            return None;
        }
        let kb = k / 32;
        let sizes = vec![
            (4 * (rows * rb).div_ceil(4) + 8) as u64,
            (32 * tokens * kb) as u64,
            (4 * tokens * kb) as u64,
            (4 * tokens * rows) as u64,
        ];
        Some(vec![Disp {
            name: "qgemm_q8".into(),
            grid: [
                u32::try_from(token_tiles).ok()?,
                u32::try_from(row_tiles).ok()?,
                1,
            ],
            sizes,
            info: vec![],
        }])
    }

    fn launch(&self, _cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        if a.len() != 5 || bufs.len() != 4 {
            return Err(Error::InvalidInput(format!(
                "q.gemm_q8: expected 5 args and 4 bufs, got {} and {}",
                a.len(),
                bufs.len()
            )));
        }
        let codec = CubeCodec {
            kind: if a[4] == 32 {
                KIND_SYMINT8
            } else {
                KIND_AFFINE2
            },
            group: a[4],
            ternary: false,
        };
        gemm_q8_into(
            [&bufs[0], &bufs[1], &bufs[2]],
            [&bufs[3]],
            [a[0] as usize, a[1] as usize, a[2] as usize, a[3] as usize],
            codec,
        )
    }
}

konyok_core::register!(LaunchRegistry, L);
