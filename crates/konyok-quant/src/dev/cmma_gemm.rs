// SPDX-License-Identifier: Apache-2.0

//! Task M4-L50 (H), template T-L: launcher `q.cmma_gemm` (konyok-m4 §3.2 / §9).
//!
//! Wraps `gemm` (`git show 4c1df10:crates/konyok-quant/src/cube/universal.rs` lines 1044–1119) over `gemm_with` (955–1043).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S8 (`plain`, `q8f`, `universal`, `kq_gemv_cube`, `kq_cube`, `mmq`, `skinny`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [mma.0, mma.1, mma.2, rows, k, tokens, rb, group, then the tuned shape].
//! Bufs: [w, x, out].
//! Expected on Vulkan (instantiated from M4-J0's fixtures; check the id there before starting).
//!

use konyok_kernel::launch::prelude::*;

use crate::cube::universal::{GemmShape, cmma_gemm_into};

/// `q.cmma_gemm`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.cmma_gemm"
    }
}

/// The unpacked `a`: `[mma.0, mma.1, mma.2, rows, k, tokens, rb, group, shape.t, shape.r,
/// shape.pt, shape.pr, shape.ks, frag.0, frag.1, frag.2]`, `frag` `[0, 0, 0]` when `None`.
struct Args {
    mma: (usize, usize, usize),
    rows: usize,
    k: usize,
    tokens: usize,
    rb: usize,
    group: u32,
    shape: GemmShape,
}

fn args(a: &[u32]) -> Option<Args> {
    let [
        m0,
        m1,
        m2,
        rows,
        k,
        tokens,
        rb,
        group,
        t,
        r,
        pt,
        pr,
        ks,
        f0,
        f1,
        f2,
    ] = <[u32; 16]>::try_from(a).ok()?;
    if t == 0 || r == 0 || pt == 0 || pr == 0 || ks == 0 {
        return None;
    }
    let frag = match (f0, f1, f2) {
        (0, 0, 0) => {
            if m0 == 0 || m1 == 0 || m2 == 0 {
                return None;
            }
            None
        }
        (m, n, kf) if m != 0 && n != 0 && kf != 0 => Some((m as usize, n as usize, kf as usize)),
        _ => return None,
    };
    Some(Args {
        mma: (m0 as usize, m1 as usize, m2 as usize),
        rows: rows as usize,
        k: k as usize,
        tokens: tokens as usize,
        rb: rb as usize,
        group,
        shape: GemmShape {
            t: t as usize,
            r: r as usize,
            pt: pt as usize,
            pr: pr as usize,
            ks: ks as usize,
            frag,
        },
    })
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let ar = args(a)?;
        let max_units = caps.max_units.min(caps.max_cube_dim[0]);
        let l = ar.shape.launch(
            ar.mma,
            caps.plane[0].max(1),
            caps.plane[1].max(1),
            max_units,
            usize::MAX,
        )?;
        if !ar.k.is_multiple_of(ar.shape.ks) || !ar.rows.is_multiple_of(l.n) {
            return None;
        }
        let (tiles_t, tiles_r) = (ar.tokens.div_ceil(ar.shape.t), ar.rows.div_ceil(ar.shape.r));
        if tiles_t > 65_535 || tiles_r > 65_535 {
            return None;
        }
        Some(vec![Disp {
            name: "qgemm_cmma_h".into(),
            grid: [tiles_t as u32, tiles_r as u32, 1],
            sizes: vec![
                ar.rows as u64 * ar.rb as u64 + 8,
                ar.tokens as u64 * ar.k as u64 * 4,
                (tiles_t * ar.shape.t) as u64 * ar.rows as u64 * 4,
                4,
                4,
                4,
                4,
                4,
            ],
            info: vec![],
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = cx;
        let Some(ar) = args(a) else {
            return Err(Error::InvalidInput(format!("q.cmma_gemm: bad args: {a:?}")));
        };
        let [w, x, out] = bufs else {
            return Err(Error::InvalidInput(format!(
                "q.cmma_gemm: {} bufs, want [w, x, out]",
                bufs.len()
            )));
        };
        cmma_gemm_into(
            [w, x],
            [out],
            ar.mma,
            [ar.rows, ar.k, ar.tokens, ar.rb],
            ar.group,
            ar.shape,
        )
    }
}

konyok_core::register!(LaunchRegistry, L);
