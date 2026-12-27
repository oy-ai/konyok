// SPDX-License-Identifier: Apache-2.0

//! Task M4-L62 (H), template T-L: launcher `q.plain_gemm_cube` (konyok-m4 §3.2 / §9).
//!
//! Wraps the same functions (`git show 4c1df10:crates/konyok-quant/src/cube/plain.rs` lines 1222–1366), the GEMM branch.
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S8 (`plain`, `q8f`, `universal`, `kq_gemv_cube`, `kq_cube`, `mmq`, `skinny`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [elem, round, has_second, second.1, rows1, k, tokens].
//! Bufs: [w, (second.0), x, out, (out2)].
//! Expected on Vulkan (instantiated from M4-J0's fixtures; check the id there before starting).
//!

use konyok_kernel::launch::prelude::*;

use crate::cube::kernels::GEMV_MAX_TOKENS;
use crate::cube::plain::{Accum, TILE, plain_gemm_into};

/// `q.plain_gemm_cube`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.plain_gemm_cube"
    }
}

/// Bytes per weight element of the plain formats (`plain::ELEM_F32` / `_F16` / `_BF16`);
/// `None`: an element type no plain kernel decodes.
fn elem_bytes(elem: u32) -> Option<usize> {
    match elem {
        0 => Some(4),
        1 | 2 => Some(2),
        _ => None,
    }
}

/// The bytes of the `w` binding: [`upload_words`](crate::cube::upload_words) packs the
/// `rows · k · elem_bytes` weight bytes as i32 words plus two words of padding.
fn weight_bytes(elem: u32, rows: usize, k: usize) -> Option<usize> {
    let need = elem_bytes(elem)?.checked_mul(rows)?.checked_mul(k)?;
    Some(need.div_ceil(4) * 4 + 8)
}

/// Tokens per thread of the MSL GEMM (`tensor_ops::plain_tokens_per_thread`): `KONYOK_PLAIN_TPT`,
/// 1 where unset or not 1 / 2 / 4 / 8.
fn plain_tpt() -> usize {
    crate::knobs::gemm::get()
        .plain_tpt
        .map(|t| t as usize)
        .filter(|t| [1usize, 2, 4, 8].contains(t))
        .unwrap_or(1)
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [elem, round, has_second, _rows2, rows1, k, tokens] = a else {
            return None;
        };
        if *has_second != 0 || *tokens <= GEMV_MAX_TOKENS as u32 {
            return None;
        }
        let (rows, k, tokens) = (*rows1 as usize, *k as usize, *tokens as usize);
        if u32::try_from(rows.saturating_mul(k)).is_err()
            || u32::try_from(tokens.saturating_mul(k)).is_err()
        {
            return None;
        }
        let w = weight_bytes(*elem, rows, k)?;
        let x = tokens.checked_mul(k)?.checked_mul(4)?;
        let out = tokens.checked_mul(rows)?.checked_mul(4)?;
        let mode = crate::knobs::plain::get().gemm.as_deref();
        if *round == 0
            && k.is_multiple_of(8)
            && !caps.f64
            && caps.msl
            && !matches!(mode, Some("tiled" | "tiled16" | "reg"))
        {
            let groups = rows.checked_mul(tokens.div_ceil(plain_tpt()))?.div_ceil(64);
            let gx = groups.clamp(1, 65_535);
            return Some(vec![Disp {
                name: "konyok_plain_gemm".into(),
                grid: [gx as u32, groups.div_ceil(gx).max(1) as u32, 1],
                sizes: vec![w as u64, x as u64, out as u64, 24],
                info: vec![rows as u32, k as u32, tokens as u32],
            }]);
        }
        let units = caps.units();
        if units >= 256 && mode != Some("tiled16") {
            let gx = u32::try_from(tokens.div_ceil(64)).ok()?;
            let gy = u32::try_from(rows.div_ceil(64)).ok()?;
            return Some(vec![Disp {
                name: "plain_gemm_reg".into(),
                grid: [gx, gy, 1],
                sizes: vec![w as u64, x as u64, out as u64],
                info: vec![],
            }]);
        }
        let gx = u32::try_from(tokens.div_ceil(TILE)).ok()?;
        let gy = u32::try_from(rows.div_ceil(TILE)).ok()?;
        Some(vec![Disp {
            name: "plain_gemm".into(),
            grid: [gx, gy, 1],
            sizes: vec![w as u64, x as u64, out as u64],
            info: vec![],
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let [elem, round, has_second, _rows2, rows1, k, tokens] = a else {
            return Err(Error::InvalidInput(
                "q.plain_gemm_cube: expected [elem, round, has_second, second.1, rows1, k, tokens]"
                    .into(),
            ));
        };
        let [w, x, out] = bufs else {
            return Err(Error::InvalidInput(
                "q.plain_gemm_cube: expected [w, x, out]".into(),
            ));
        };
        if *has_second != 0 {
            return Err(Error::InvalidInput(
                "q.plain_gemm_cube: two weights (a GEMV of two weights is q.plain_gemv)".into(),
            ));
        }
        let shape = [*rows1 as usize, *k as usize, *tokens as usize];
        match Accum::best_for(cx.client) {
            Accum::F64 => plain_gemm_into::<f64>([w, x], [out], *elem, *round != 0, shape),
            Accum::F32 => plain_gemm_into::<f32>([w, x], [out], *elem, *round != 0, shape),
        }
    }
}

konyok_core::register!(LaunchRegistry, L);
