// SPDX-License-Identifier: Apache-2.0

//! Task M4-L70 (H), template T-L: launcher `q.q8_x` (konyok-m4 §3.2 / §9).
//!
//! Wraps the Q8_1 activation step of `CubeQMatmul::launch` (`git show 4c1df10:crates/konyok-quant/src/cube/mod.rs` lines 1729–1909, the `q8_1_quantize` launch).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S5 (`konyok-quant/src/cube/mod.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [tokens, k].
//! Bufs: [x, xq, xd].
//! Expected on CUDA (instantiated from M4-J0's cuda:0 fixtures; check the id there before starting).
//!

use konyok_kernel::launch::prelude::*;

/// `q.q8_x`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.q8_x"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [tokens, k] = match a {
            [t, k] => [*t as usize, *k as usize],
            _ => return None,
        };
        let n_blocks = tokens.saturating_mul(k) / 32;
        if n_blocks > u32::MAX as usize {
            return None;
        }
        let per = 64usize.min(caps.units() as usize).max(1);
        let cubes = n_blocks.div_ceil(per);
        let x = cubes.clamp(1, 65_535);
        let y = cubes.div_ceil(x).max(1);
        Some(vec![Disp {
            name: "q8_1_quantize".to_string(),
            grid: [x as u32, y as u32, 1],
            sizes: vec![
                4 * tokens as u64 * k as u64,
                32 * n_blocks as u64,
                4 * n_blocks as u64,
            ],
            info: Vec::new(),
        }])
    }

    fn launch(&self, _cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let [tokens, k] = match a {
            [t, k] => [*t as usize, *k as usize],
            _ => return Err(Error::Internal("q.q8_x: a = [tokens, k]".into())),
        };
        let [x, xq, xd] = match bufs {
            [x, xq, xd] => [x, xq, xd],
            _ => return Err(Error::Internal("q.q8_x: bufs = [x, xq, xd]".into())),
        };
        crate::cube::q8_x_into([x], [xq, xd], [tokens, k])
    }
}

konyok_core::register!(LaunchRegistry, L);
