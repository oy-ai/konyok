// SPDX-License-Identifier: Apache-2.0

//! Task M4-L57 (H), template T-L: launcher `q.moe_cube_gemm_id` (konyok-m4 §3.2 / §9).
//!
//! Wraps `gemm_id` (`git show 4c1df10:crates/konyok-quant/src/cube/moe_cube.rs` lines 2479–2581) with `gemm_tile`, `gemm_smem`, `gemm_ok` (2434–2478).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S7 (`moe.rs`, `moe_cube.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [bank `[fmt, rows, cols, rb, stride]`, has_xrows, n, n_active, max_count, typical].
//! Bufs: [w, x, (xrows), tab, out].
//! Expected on Vulkan (instantiated from M4-J0's fixtures; check the id there before starting).
//!

use konyok_kernel::launch::prelude::*;

use crate::cube::universal::GemmShape;

/// `q.moe_cube_gemm_id`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.moe_cube_gemm_id"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let &[
            _fmt,
            rows,
            cols,
            _rb,
            stride,
            has_xrows,
            n,
            n_active,
            _max_count,
            typical,
        ] = a
        else {
            return None;
        };
        let (rows, cols, n, n_active, typical) = (
            rows as usize,
            cols as usize,
            n as usize,
            n_active as usize,
            typical as usize,
        );
        let direct = has_xrows == 0 && n_active == 1 && crate::knobs::moe::get().q8_direct;
        let (shape, mma) = gemm_tile(cols, typical, direct, caps)?;
        let max_units = caps.max_units.min(caps.max_cube_dim[0]);
        let l = shape.launch(
            mma,
            caps.plane[0].max(1),
            caps.plane[1].max(1),
            max_units,
            usize::MAX,
        )?;
        if cols % shape.ks != 0 || shape.ks % 16 != 0 || rows % l.n != 0 {
            return None;
        }
        let tunits = n_active.next_power_of_two().clamp(32, 1024);
        if n_active > tunits {
            return None;
        }
        let npad = if direct {
            n.div_ceil(shape.t) * shape.t
        } else {
            n
        };
        let tiles = n.div_ceil(shape.t) + n_active;
        let gx = tiles.min(65_535);
        let gz = tiles.div_ceil(gx);
        let i32s = |e: usize| (4 * e) as u64;
        Some(vec![
            Disp {
                name: "moe_tiles".into(),
                grid: [1, 1, 1],
                sizes: vec![i32s(3 * n_active), i32s(n_active + 1), i32s(tiles)],
                info: Vec::new(),
            },
            Disp {
                name: "moe_gemm_id".into(),
                grid: [gx as u32, rows.div_ceil(shape.r) as u32, gz as u32],
                sizes: vec![
                    stride as u64,
                    (4 * n * cols) as u64,
                    i32s(if has_xrows == 0 { 3 * n_active } else { n }),
                    i32s(3 * n_active),
                    i32s(n_active + 1),
                    i32s(tiles),
                    (4 * npad * rows) as u64,
                ],
                info: Vec::new(),
            },
        ])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = cx;
        let &[
            fmt,
            rows,
            cols,
            rb,
            stride,
            has_xrows,
            n,
            n_active,
            max_count,
            typical,
        ] = a
        else {
            return Err(Error::InvalidInput(format!(
                "q.moe_cube_gemm_id: {} args, want 10",
                a.len()
            )));
        };
        let has_xrows = has_xrows != 0;
        let want = usize::from(has_xrows) + 4;
        if bufs.len() != want {
            return Err(Error::InvalidInput(format!(
                "q.moe_cube_gemm_id: {} bufs, want {want}",
                bufs.len()
            )));
        }
        let w = crate::cube::moe_cube::BankRef {
            words: bufs[0].clone(),
            fmt,
            rb: rb as usize,
            stride: stride as usize,
            rows: rows as usize,
            cols: cols as usize,
        };
        crate::cube::moe_cube::gemm_id_into(
            &w,
            &bufs[1],
            has_xrows.then_some(&bufs[2]),
            if has_xrows { &bufs[3] } else { &bufs[2] },
            [
                n as usize,
                n_active as usize,
                max_count as usize,
                typical as usize,
            ],
            if has_xrows { &bufs[4] } else { &bufs[3] },
        )
    }
}

/// `gemm_tile` of the wrapper (4c1df10 `moe_cube.rs:2434–2466`) over `caps`: the tile and the
/// fragment. The shared-memory fallback (`gemm_smem > smax` → `ks: 32`) is skipped: [`DevCaps`]
/// has no shared-memory field yet (M4-E01).
fn gemm_tile(
    k: usize,
    typical: usize,
    dense: bool,
    caps: &DevCaps,
) -> Option<(GemmShape, (usize, usize, usize))> {
    let knobs = crate::knobs::moe::get();
    let env = if dense {
        GemmShape::parse(knobs.q8_ctile.as_deref()?)
    } else {
        GemmShape::parse(knobs.ctile.as_deref()?)
    };
    let shapes: Vec<(usize, usize, usize)> = caps
        .cmma
        .iter()
        .map(|[m, n, kk]| (*m as usize, *n as usize, *kk as usize))
        .filter(|&(m, n, kk)| {
            m % 8 == 0 && n % 8 == 0 && m <= 64 && n <= 64 && [8, 16, 32].contains(&kk)
        })
        .collect();
    let frag = [16usize, 8]
        .into_iter()
        .map(|q| (q, q, q))
        .find(|f| shapes.contains(f))
        .or_else(|| mma_shape(&shapes))?;
    if let Some(s) = env {
        return Some((s, s.frag.unwrap_or(frag)));
    }
    let ks = if k.is_multiple_of(64) { 64 } else { 32 };
    let s = if dense {
        GemmShape {
            t: 128,
            r: 128,
            pt: 2,
            pr: 4,
            ks: 32,
            frag: None,
        }
    } else if typical <= 32 {
        GemmShape {
            t: 16,
            r: 64,
            pt: 1,
            pr: 4,
            ks,
            frag: None,
        }
    } else {
        GemmShape {
            t: 64,
            r: 64,
            pt: 2,
            pr: 2,
            ks,
            frag: None,
        }
    };
    Some((s, frag))
}

/// `mma_shape` (universal.rs:563–569) over the device's shapes: the Metal 4 tensor-op fragment
/// where `cmma` is flexible (more than two shapes), else the first square 16 / 8 / 32 fragment.
fn mma_shape(shapes: &[(usize, usize, usize)]) -> Option<(usize, usize, usize)> {
    if shapes.len() > 2 && shapes.contains(&(32, 32, 32)) {
        return Some((32, 32, 32));
    }
    [16usize, 8, 32]
        .into_iter()
        .map(|s| (s, s, s))
        .find(|s| shapes.contains(s))
}

konyok_core::register!(LaunchRegistry, L);
