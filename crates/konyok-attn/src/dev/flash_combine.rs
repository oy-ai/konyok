// SPDX-License-Identifier: Apache-2.0

//! Task M4-L17 (H), template T-L: launcher `attn.flash_combine` (konyok-m4 §3.2 / §9).
//!
//! Wraps `flash_combine` (`git show 4c1df10:crates/konyok-attn/src/cube.rs` lines 1580–1611).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S2 (`konyok-attn/src/cube.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [want, dims[0..5]].
//! Bufs: [part, ranges, out].
//!

use konyok_kernel::launch::prelude::*;

/// `attn.flash_combine`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "attn.flash_combine"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], _caps: &DevCaps) -> Option<Vec<Disp>> {
        let [_want, batch, n_head, seq_q, splits, d] = a else {
            return None;
        };
        let (b, nh, sq, sp, hd) = (
            u64::from(*batch),
            u64::from(*n_head),
            u64::from(*seq_q),
            u64::from(*splits),
            u64::from(*d),
        );
        let rows = b.checked_mul(nh)?.checked_mul(sq)?;
        let (x, y, z) = konyok_backend::padded_grid(usize::try_from(rows).ok()?);
        let sizes = vec![
            4 * rows.checked_mul(sp)?.checked_mul(hd + 2)?,
            4 * rows.checked_mul(hd)?,
            8 * b.checked_mul(sq)?,
            4,
            4,
            4,
            4,
            4,
            4,
        ];
        Some(vec![Disp {
            name: "flash_combine_kernel".into(),
            grid: [x, y, z],
            sizes,
            info: vec![],
        }])
    }

    fn launch(&self, _cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {

        let _ = konyok_core::Error::not_yet("M4-A16");
        let [want, batch, n_head, seq_q, splits, d] = a else {
            return Err(Error::Internal(format!(
                "attn.flash_combine: {} args, want [want, dims[0..5]]",
                a.len()
            )));
        };
        let [part, ranges, out] = bufs else {
            return Err(Error::Internal(format!(
                "attn.flash_combine: {} bufs, want [part, ranges, out]",
                bufs.len()
            )));
        };
        crate::cube::flash_combine_into(
            part,
            ranges,
            out,
            *want,
            [
                *batch as usize,
                *n_head as usize,
                *seq_q as usize,
                *splits as usize,
                *d as usize,
            ],
        );
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, L);
