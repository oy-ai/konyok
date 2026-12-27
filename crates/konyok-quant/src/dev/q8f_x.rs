// SPDX-License-Identifier: Apache-2.0

//! Task M4-L68 (H), template T-L: launcher `q.q8f_x` (konyok-m4 §3.2 / §9).
//!
//! Wraps `quantize` (`git show 4c1df10:crates/konyok-quant/src/cube/q8f.rs` lines 552–582).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S8 (`plain`, `q8f`, `universal`, `kq_gemv_cube`, `kq_cube`, `mmq`, `skinny`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [tokens, k].
//! Bufs: [x, xq, xd, xs] (`QuantX` parts in field order).
//! Expected on CUDA (instantiated from M4-J0's cuda:0 fixtures; check the id there before starting).
//!

use konyok_kernel::launch::prelude::*;

/// `q.q8f_x`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.q8f_x"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let (tokens, k) = match a {
            [t, k] => (*t, *k),
            _ => return None,
        };
        if !caps.plane32() || tokens == 0 || k == 0 || !k.is_multiple_of(32) {
            return None;
        }
        let n_blocks = u32::try_from(u64::from(tokens) * u64::from(k) / 32).ok()?;
        let cubes = n_blocks.div_ceil(4);
        let x = cubes.clamp(1, 65_535);
        let y = cubes.div_ceil(x).max(1);
        Some(vec![Disp {
            name: "q8_1_quantize_w".to_string(),
            grid: [x, y, 1],
            sizes: vec![
                4 * u64::from(tokens) * u64::from(k),
                32 * u64::from(n_blocks),
                4 * u64::from(n_blocks),
                4 * u64::from(n_blocks),
            ],
            info: vec![],
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = cx;
        let (tokens, k) = match a {
            [t, k] => (*t, *k),
            _ => {
                return Err(Error::InvalidInput(format!(
                    "q.q8f_x: expected args [tokens, k], got {a:?}"
                )));
            }
        };
        let (x, xq, xd, xs) = match bufs {
            [x, xq, xd, xs] => (x, xq, xd, xs),
            _ => {
                return Err(Error::InvalidInput(format!(
                    "q.q8f_x: expected bufs [x, xq, xd, xs], got {}",
                    bufs.len()
                )));
            }
        };
        let tokens = usize::try_from(tokens).map_err(|_| {
            Error::InvalidInput(format!("q.q8f_x: tokens = {tokens} exceeds usize"))
        })?;
        let k = usize::try_from(k)
            .map_err(|_| Error::InvalidInput(format!("q.q8f_x: k = {k} exceeds usize")))?;
        crate::cube::q8f::quantize_into([x], [xq, xd, xs], [tokens, k])
    }
}

konyok_core::register!(LaunchRegistry, L);
