// SPDX-License-Identifier: Apache-2.0

//! Task M4-L06 (H), template T-L: launcher `ops.sigmoid_gate` (konyok-m4 §3.2 / §9).
//!
//! Wraps `sigmoid_gate_fused` (`git show 4c1df10:crates/konyok-ops/src/cube.rs` lines 1960–1980).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S1 (`konyok-ops/src/cube.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [len (elements of a), n, gate[0], gate[1], gate[2]].
//! Bufs: [a, g, out].
//!

use konyok_kernel::launch::prelude::*;

/// `ops.sigmoid_gate`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "ops.sigmoid_gate"
    }
}

impl Launcher for L {
    /// The one dispatch of `sigmoid_gate_kernel` (`ops:1960–1980`): an elemwise grid over the `n`
    /// output elements (the `elemwise(a, n)` shape of the cited wrapper, over [`DevCaps`]) and the
    /// bytes of its three tensor bindings. The wrapper has no applicability check and no branch, so
    /// a well-formed argument list is always described; a short one (no launch can carry it) is
    /// `None`.
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let (len, n, width, stride) = match a {
            [len, n, width, stride, _] => (*len, *n, *width, *stride),
            _ => return None,
        };
        let units = n.max(1);
        let plane = caps.plane[1].max(1);
        let limit = (caps.max_units / plane).max(1);
        let pcm = (units / plane).max(1);
        let mut plane_count = 1;
        while plane_count * 2 <= pcm && plane_count < 8 {
            plane_count *= 2;
        }
        let dim_y = limit.min(plane_count).max(1);
        let cubes = units.div_ceil(plane * dim_y);
        let g_elems = len.checked_div(width).map_or(len, |q| q * stride);
        Some(vec![Disp {
            name: "sigmoid_gate_kernel".into(),
            grid: [cubes, 1, 1],
            sizes: vec![4 * u64::from(len), 4 * u64::from(g_elems), 4 * u64::from(n)],
            info: vec![],
        }])
    }

    /// Unpacks `a` and `bufs` and issues the cited wrapper's launch through `sigmoid_gate_into`
    /// (M4-S1a): nothing is allocated, `out` (the trailing buf) is written in place.
    fn launch(&self, _cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let (n, width, stride, off) = match a {
            [_, n, width, stride, off] => (
                *n as usize,
                *width as usize,
                *stride as usize,
                *off as usize,
            ),
            _ => {
                return Err(Error::Internal(format!(
                    "ops.sigmoid_gate: expected 5 args, got {}",
                    a.len()
                )));
            }
        };
        let [a_t, g_t, out] = match bufs {
            [a_t, g_t, out] => [a_t, g_t, out],
            _ => {
                return Err(Error::Internal(format!(
                    "ops.sigmoid_gate: expected 3 bufs, got {}",
                    bufs.len()
                )));
            }
        };
        crate::cube::sigmoid_gate_into([a_t, g_t], [out], n, [width, stride, off]);
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, L);
