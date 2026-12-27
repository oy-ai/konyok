// SPDX-License-Identifier: Apache-2.0

//! Task M4-L13 (H), template T-L: launcher `attn.norm_rope` (konyok-m4 §3.2 / §9).
//!
//! Wraps `CubeOps::norm_rope` (`git show 4c1df10:crates/konyok-attn/src/cube.rs` lines 1612–1700) and its tensor wrapper `norm_rope` (1837–1865).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S2 (`konyok-attn/src/cube.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [ints[0..9], eps, neox, dev_pos].
//! Bufs: [src, w, cos_t, sin_t, pos, out].
//!

use konyok_kernel::launch::prelude::*;

/// `attn.norm_rope`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "attn.norm_rope"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], _caps: &DevCaps) -> Option<Vec<Disp>> {
        if a.len() < 12 {
            return None;
        }
        let (ints, _rest) = a.split_at(9);
        let [_, _, _, _, n_tok, _, n_rot, heads, d] = ints else {
            return None;
        };
        let (gx, gy, gz) = konyok_backend::padded_grid(*heads as usize * *n_tok as usize);
        let row = 4 * u64::from(*heads) * u64::from(*n_tok) * u64::from(*d);
        let table = 4 * u64::from(*n_tok) * (u64::from(*n_rot) / 2);
        let pos = 4 * u64::try_from(konyok_ops::step::WORDS).unwrap_or_default();
        Some(vec![Disp {
            name: "norm_rope_kernel".to_string(),
            grid: [gx, gy, gz],
            sizes: vec![row, 4 * u64::from(*d), table, table, row, pos],
            info: Vec::new(),
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {

        let _ = konyok_core::Error::not_yet("M4-A16");
        if a.len() < 12 {
            return Err(Error::Internal(format!(
                "attn.norm_rope: a = {a:?}, want [ints[0..9], eps, neox, dev_pos]"
            )));
        }
        let [src, w, cos_t, sin_t, pos, out] = bufs else {
            return Err(Error::Internal(format!(
                "attn.norm_rope: {} bufs, want [src, w, cos_t, sin_t, pos, out]",
                bufs.len()
            )));
        };
        let (ints, rest) = a.split_at(9);
        let [eps, neox, dev_pos, ..] = rest else {
            return Err(Error::Internal(format!(
                "attn.norm_rope: a = {a:?}, want [ints[0..9], eps, neox, dev_pos]"
            )));
        };
        let ints: [usize; 9] = ints
            .iter()
            .map(|&v| v as usize)
            .collect::<Vec<usize>>()
            .try_into()
            .map_err(|v: Vec<usize>| {
                Error::Internal(format!("attn.norm_rope: {} ints, want 9", v.len()))
            })?;
        let threads = konyok_ops::cube::rms_norm_threads(ints[8], ints[7] * ints[4]);
        let units = konyok_ops::cube::launch_units(cx.client, threads);
        crate::cube::norm_rope_into(
            [src, w, cos_t, sin_t, pos],
            out,
            ints,
            f32::from_bits(*eps),
            [*neox != 0, *dev_pos != 0],
            [threads, units],
        );
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, L);
