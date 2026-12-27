// SPDX-License-Identifier: Apache-2.0

//! Task M4-K08 (H), template T-L: launcher `q.sk_gemv` (konyok-m4 §3.2 / §9).
//!
//! Wraps `konyok_quant::sk::gemv::gemv_into` (konyok M4-K01).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-K01..K03 (`konyok-quant/src/sk/{gemv,gemm_x,gemm_cmma}.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [fmt, group, rows, cols, t, exact, then the tuned knobs of K07's candidates].
//! Bufs: [w, tab, x, out].
//!

use crate::sk::gemv::SkArgs;
use konyok_kernel::launch::prelude::*;

/// The fixed args of a `q.sk_gemv` launch: `[fmt, group, rows, cols, t, exact]`; the tuned knobs
/// of K07's candidates follow and this wrapper ignores them.
struct Problem {
    fmt: u32,
    group: u32,
    rows: u32,
    cols: u32,
    t: u32,
    exact: bool,
}

/// The problem of `a`, or `None`: a shape no fixture exercises — an unknown format, an affine
/// format at a group other than 64 / 128, an empty dimension, a row that is not whole blocks of
/// `qk` values, or an `exact` flag other than 0 / 1.
fn problem(a: &[u32]) -> Option<Problem> {
    let [fmt, group, rows, cols, t, exact, ..] = a else {
        return None;
    };
    if *exact > 1 || *rows == 0 || *cols == 0 || *t == 0 {
        return None;
    }
    if !crate::sk::FORMATS.contains(fmt) {
        return None;
    }
    if *fmt == crate::sk::F_AFFINE2 && !matches!(*group, 64 | 128) {
        return None;
    }
    if !(*cols as usize).is_multiple_of(crate::sk::qk_of(*fmt, *group)) {
        return None;
    }
    Some(Problem {
        fmt: *fmt,
        group: *group,
        rows: *rows,
        cols: *cols,
        t: *t,
        exact: *exact == 1,
    })
}

/// `q.sk_gemv`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.sk_gemv"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let p = problem(a)?;
        if !p.exact && !caps.plane_ops {
            return None;
        }
        let (rows, cols, t) = (p.rows as u64, p.cols as u64, p.t as u64);
        let qk = crate::sk::qk_of(p.fmt, p.group) as u64;
        let bb = crate::sk::bb_of(p.fmt, p.group) as u64;
        let blocks = rows * (cols / qk) * bb;
        Some(vec![Disp {
            name: "sk_gemv".to_owned(),
            grid: [p.rows, 1, p.t],
            sizes: vec![
                blocks.div_ceil(4) * 4 + 8,
                crate::sk::tab_of(p.fmt).len() as u64 * 4,
                t * cols * 4,
                t * rows * 4,
            ],
            info: Vec::new(),
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = cx;
        let p =
            problem(a).ok_or_else(|| Error::InvalidInput(format!("q.sk_gemv: bad args {a:?}")))?;
        let [w, tab, x, out] = bufs else {
            return Err(Error::InvalidInput(format!(
                "q.sk_gemv: needs [w, tab, x, out], got {} bufs",
                bufs.len()
            )));
        };
        crate::sk::gemv::gemv_into(
            &SkArgs {
                fmt: p.fmt,
                group: p.group,
                rows: p.rows,
                cols: p.cols,
                t: p.t,
            },
            p.exact,
            w,
            tab,
            x,
            out,
        )
    }
}

konyok_core::register!(LaunchRegistry, L);
