// SPDX-License-Identifier: Apache-2.0

//! Task M4-L37 (H), template T-L: launcher `q.add_rms_norm` (konyok-m4 §3.2 / §3.4; stub m4a 12-11).
//!
//! Wraps `add_rms_norm_into` (`crates/konyok-quant/src/cube/kq.rs`, M4-S6d).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim / threads,
//! the bytes of every binding, the info words of hand MSL) over [`DevCaps`] (never
//! `client.properties()`) and the same env statics, with no device; a branch no fixture exercises
//! answers `None`. `launch` unpacks `a` and `bufs` and calls the `_into` (nothing is allocated,
//! outputs are the trailing `bufs`, written in place). Template: `crates/konyok-quant/src/dev/rows.rs`.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): the `a` of its scope line, element for element (M4-A rule).
//! Bufs: the `_into`'s `ins` then `outs`.
//!

use konyok_kernel::launch::prelude::*;

/// `q.add_rms_norm`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.add_rms_norm"
    }
}

impl Launcher for L {
    /// The MSL branch of `add_rms_norm` (`cube/kq.rs`:2289–2305, the launch of
    /// `add_rms_norm_into` at :2683–2706): `Some` where the hand kernel runs. Its checks read
    /// `rows`, `n`, the weight, the dtypes and the `KONYOK_UNFUSED=add_norm` static; the dtype and
    /// weight-shape checks are not in `a` (the launcher's bufs are f32 `[rows, n]` / `[n]` by
    /// contract), the MSL runtime check is `caps.msl` (`tensor_ops::runs_msl`).
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [n, has_b, eps, rows] = a else {
            return None;
        };
        let (rows, n) = (*rows as usize, *n as usize);
        if rows == 0
            || n == 0
            || !n.is_multiple_of(4)
            || konyok_config::section::<konyok_config::fixed::Fusion>()
                .disable
                .iter()
                .any(|p| p == "add_norm")
            || !caps.msl
        {
            return None;
        }
        let (gx, gy) = konyok_backend::exact_grid_split(rows)?;
        let rn = rows.checked_mul(n)?.checked_mul(4)?;
        let wn = n.checked_mul(4)?;
        Some(vec![Disp {
            name: "konyok_add_rms_norm".to_owned(),
            grid: [gx, gy, 1],
            sizes: vec![rn as u64, rn as u64, wn as u64, rn as u64, rn as u64],
            info: vec![n as u32, *has_b, *eps],
        }])
    }

    /// Unpack `a` and `bufs` and call [`add_rms_norm_into`](crate::cube::kq::add_rms_norm_into)
    /// (its ltrace scope lives there, M4-S6d): `[a, b, w, s, y]`, or `[a, w, y]` where `!has_b`
    /// (then `b` = `a`, `s` = `y`, the two unread / unwritten).
    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let [n, has_b, eps, rows] = a else {
            return Err(Error::InvalidInput(format!(
                "q.add_rms_norm: {a:?}, want [n, has_b, eps, rows]"
            )));
        };
        let _ = cx;
        let has_b = *has_b != 0;
        let (a_t, b, w, s, y) = if has_b {
            let [a_t, b, w, s, y] = bufs else {
                return Err(Error::InvalidInput(format!(
                    "q.add_rms_norm: {} buffers, want [a, b, w, s, y]",
                    bufs.len()
                )));
            };
            (a_t, b, w, s, y)
        } else {
            let [a_t, w, y] = bufs else {
                return Err(Error::InvalidInput(format!(
                    "q.add_rms_norm: {} buffers, want [a, w, y]",
                    bufs.len()
                )));
            };
            (a_t, a_t, w, y, y)
        };
        crate::cube::kq::add_rms_norm_into(
            [a_t, b, w],
            [s, y],
            [*rows as usize, *n as usize],
            f32::from_bits(*eps),
            has_b,
        )
    }
}

konyok_core::register!(LaunchRegistry, L);
