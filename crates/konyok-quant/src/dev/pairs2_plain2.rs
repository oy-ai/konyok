// SPDX-License-Identifier: Apache-2.0

//! Task M4-L29 (H), template T-L: launcher `q.pairs2_plain2` (konyok-m4 §3.2 / §3.4; stub m4a 12-11).
//!
//! Wraps `pairs2_plain2_into` (`crates/konyok-quant/src/cube/mod.rs`, M4-S5).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim / threads,
//! the bytes of every binding, the info words of hand MSL) over [`DevCaps`] (never
//! `client.properties()`) and the same env statics, with no device; a branch no fixture exercises
//! answers `None`. `launch` unpacks `a` and `bufs` and calls the `_into` (nothing is allocated,
//! outputs are the trailing `bufs`, written in place). Template: `crates/konyok-quant/src/dev/rows.rs`.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): the `a` of its scope line, element for element (M4-A rule).
//! Bufs: the `_into`'s `ins` then `outs`, in order.
//!

use konyok_kernel::launch::prelude::*;

use crate::cube::plain::{ELEM_BF16, ELEM_F16, ELEM_F32};

/// The grid of the wrapper's `grid` (`cube/mod.rs` — private there, copied): x cubes clamped to
/// 65 535, y the rest, z 1.
fn grid_of(n: u32) -> [u32; 3] {
    let x = n.clamp(1, 65_535);
    [x, n.div_ceil(x).max(1), 1]
}

/// Bytes per element of a plain format's element kind (`plain::elem_of`), `None` for others.
fn elem_bytes(pelem: u32) -> Option<u64> {
    match pelem {
        ELEM_F32 => Some(4),
        ELEM_F16 | ELEM_BF16 => Some(2),
        _ => None,
    }
}

/// `q.pairs2_plain2`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.pairs2_plain2"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let _ = caps;
        let a = <[u32; 14]>::try_from(a).ok()?;
        let [
            rows0,
            rows1,
            cubes0,
            cubes1,
            prows0,
            prows1,
            cols,
            row_words,
            tokens,
            _rpw,
            _ks,
            _planes,
            _pthreads,
            pelem,
        ] = a;
        let elem = elem_bytes(pelem)?;
        let plain_elems = u64::from(prows0.max(prows1)) * u64::from(cols);
        u32::try_from(plain_elems).ok()?;
        let all_cubes = u32::try_from(
            u64::from(cubes0) + u64::from(cubes1) + u64::from(prows0) + u64::from(prows1),
        )
        .ok()?;
        let (rows0, rows1, prows0, prows1) = (
            u64::from(rows0),
            u64::from(rows1),
            u64::from(prows0),
            u64::from(prows1),
        );
        let (cols, tokens, row_words) = (u64::from(cols), u64::from(tokens), u64::from(row_words));
        let sizes = vec![
            rows0 * row_words * 4 + 8,
            rows1 * row_words * 4 + 8,
            tokens * cols * 4,
            tokens * rows0 * 4,
            tokens * rows1 * 4,
            prows0 * cols * elem + 8,
            prows1 * cols * elem + 8,
            tokens * cols * 4,
            tokens * prows0 * 4,
            tokens * prows1 * 4,
        ];
        Some(vec![Disp {
            name: "konyok_quant::cube::kernels::qgemv_pairs2_plain2::QgemvPairs2Plain2".to_owned(),
            grid: grid_of(all_cubes),
            sizes,
            info: vec![u32::MAX; 45],
        }])
    }

    fn launch(&self, _cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let Ok(a) = <[u32; 14]>::try_from(a) else {
            return Err(Error::InvalidInput(
                "q.pairs2_plain2: expected 14 args".into(),
            ));
        };
        let [
            rows0,
            rows1,
            _cubes0,
            _cubes1,
            prows0,
            prows1,
            cols,
            _row_words,
            tokens,
            rpw,
            _ksplit,
            _planes,
            _pthreads,
            pelem,
        ] = a;
        let Ok(bufs) = <&[CubeTensor; 10]>::try_from(bufs) else {
            return Err(Error::InvalidInput(
                "q.pairs2_plain2: expected 10 bufs".into(),
            ));
        };
        let [w0, w1, x, out0, out1, p0, p1, xp, pout0, pout1] = bufs;
        crate::cube::pairs2_plain2_into(
            [w0, w1, x, p0, p1, xp],
            [out0, out1, pout0, pout1],
            [rows0 as usize, rows1 as usize],
            [prows0 as usize, prows1 as usize],
            [cols as usize, tokens as usize],
            rpw,
            pelem,
        )
    }
}

konyok_core::register!(LaunchRegistry, L);
