// SPDX-License-Identifier: Apache-2.0

//! Task M4-L76 (H), template T-L: launcher `q.skinny` (konyok-m4 §3.2 / §9).
//!
//! Wraps `launch` (an earlier branch `crates/konyok-quant/src/cube/skinny.rs` line 137, `skinny_gemm` 39; not at 4c1df10).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S8 (`plain`, `q8f`, `universal`, `kq_gemv_cube`, `kq_cube`, `mmq`, `skinny`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [elem, rows, k].
//! Bufs: [w, x, out].
//! Expected on CUDA (instantiated from M4-J0's cuda:0 fixtures; check the id there before starting).
//!

use konyok_kernel::launch::prelude::*;

/// `q.skinny`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.skinny"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [elem, rows, k] = a else { return None };
        let (rows, k) = (*rows as usize, *k as usize);
        if !crate::knobs::plain::get().skinny
            || rows == 0
            || rows > crate::cube::skinny::MAX_ROWS
            || !k.is_multiple_of(2)
            || !caps.plane32()
        {
            return None;
        }
        let _ = (elem, rows, k);
        None
    }

    fn launch(&self, _cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let [elem, rows, k] = a else {
            return Err(Error::InvalidInput(format!(
                "q.skinny: want 3 args [elem, rows, k], got {}",
                a.len()
            )));
        };
        let [w, x, out] = bufs else {
            return Err(Error::InvalidInput(format!(
                "q.skinny: want 3 bufs [w, x, out], got {}",
                bufs.len()
            )));
        };
        crate::cube::skinny::skinny_into([w, x], [out], *elem, false, [*rows as usize, *k as usize])
    }
}

konyok_core::register!(LaunchRegistry, L);
