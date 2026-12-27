// SPDX-License-Identifier: Apache-2.0

//! Task M4-L14 (H), template T-L: launcher `attn.norm_rope2` (konyok-m4 §3.2 / §9).
//!
//! Wraps `norm_rope_pair` (`git show 4c1df10:crates/konyok-attn/src/cube.rs` lines 1866–1950).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S2 (`konyok-attn/src/cube.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [a.ints[0..9], b.ints[0..9], dev_pos, eps, neox].
//! Bufs: [a.src, a.w, b.src, b.w, cos_t, sin_t, pos, out_a, out_b].
//!

use konyok_kernel::launch::prelude::*;

/// `attn.norm_rope2`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "attn.norm_rope2"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], _caps: &DevCaps) -> Option<Vec<Disp>> {
        if a.len() != 21 {
            return None;
        }
        let (ia, ib) = (&a[..9], &a[9..18]);
        if (ia[3], ia[4], ia[5], ia[6], ia[8]) != (ib[3], ib[4], ib[5], ib[6], ib[8]) {
            return None;
        }
        let (row0, n_tok, pos0, n_rot) = (
            ia[3] as usize,
            ia[4] as usize,
            ia[5] as usize,
            ia[6] as usize,
        );
        let (heads_a, heads_b, d) = (ia[7] as usize, ib[7] as usize, ia[8] as usize);
        let threads = konyok_ops::cube::rms_norm_threads(d, heads_a * n_tok);
        if threads != konyok_ops::cube::rms_norm_threads(d, heads_b * n_tok) {
            return None;
        }
        let (gx, gy, gz) = konyok_backend::padded_grid((heads_a + heads_b) * n_tok);
        let src = |row_stride: u32| (row0 + n_tok) as u64 * u64::from(row_stride) * 4;
        let w = d as u64 * 4;
        let tbl = (pos0 + n_tok) as u64 * (n_rot as u64 / 2) * 4;
        let out = |heads: usize| heads as u64 * n_tok as u64 * d as u64 * 4;
        Some(vec![Disp {
            name: "norm_rope2_kernel".to_string(),
            grid: [gx, gy, gz],
            sizes: vec![
                src(ia[0]),
                w,
                src(ib[0]),
                w,
                tbl,
                tbl,
                out(heads_a),
                out(heads_b),
                4 * konyok_ops::step::WORDS as u64,
            ],
            info: Vec::new(),
        }])
    }

    /// Unpacks `a` and `bufs` and issues the cited wrapper's launch through `norm_rope2_into`
    /// (M4-S2): nothing is allocated, the trailing outputs are written in place. `threads` and
    /// `units` are picked as the wrapper picks them: `rms_norm_threads` over the a source's row
    /// count, then `launch_units` on `cx`'s device.
    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = konyok_core::Error::not_yet("M4-A16");
        let [src_a, w_a, src_b, w_b, cos_t, sin_t, pos, out_a, out_b] = bufs else {
            return Err(Error::Internal(format!(
                "attn.norm_rope2: bufs must be [a.src, a.w, b.src, b.w, cos_t, sin_t, pos, out_a, out_b], got {} bufs",
                bufs.len()
            )));
        };
        if a.len() != 21 {
            return Err(Error::Internal(format!(
                "attn.norm_rope2: a must be [a.ints[0..9], b.ints[0..9], dev_pos, eps, neox], got {} args",
                a.len()
            )));
        }
        let ints = |s: &[u32]| -> [usize; 9] { std::array::from_fn(|i| s[i] as usize) };
        let (ia, ib) = (ints(&a[..9]), ints(&a[9..18]));
        let (dev_pos, eps, neox) = (a[18], a[19], a[20]);
        let [_, _, _, _, n_tok, _, _, heads_a, d] = ia;
        let threads = konyok_ops::cube::rms_norm_threads(d, heads_a * n_tok);
        let units = konyok_ops::cube::launch_units(cx.client, threads);
        crate::cube::norm_rope2_into(
            [src_a, w_a, src_b, w_b, cos_t, sin_t, pos],
            [out_a, out_b],
            [ia, ib],
            f32::from_bits(eps),
            [neox != 0, dev_pos != 0],
            [threads, units],
        );
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, L);
