// SPDX-License-Identifier: Apache-2.0

//! Task M4-L61 (H), template T-L: launcher `q.plain_gemv` (konyok-m4 §3.2 / §9).
//!
//! Wraps `launch_gemv_or_gemm` (`git show 4c1df10:crates/konyok-quant/src/cube/plain.rs` lines 1237–1366) and `launch` (1222–1236), the GEMV branch.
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

use crate::cube::kernels::GEMV_MAX_TOKENS;
use crate::cube::plain::{Accum, ELEM_BF16, ELEM_F16, ELEM_F32, mmvf_block_size, plain_gemv_into};
use konyok_kernel::launch::prelude::*;

/// `q.plain_gemv`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.plain_gemv"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [elem, round, has_second, rows2, rows1, k, tokens] = a else {
            return None;
        };
        let (round, has_second) = (*round != 0, *has_second != 0);
        let es: u64 = match *elem {
            ELEM_F32 => 4,
            ELEM_F16 | ELEM_BF16 => 2,
            _ => return None,
        };
        let (rows1, rows2, k, tokens) = (
            *rows1 as usize,
            *rows2 as usize,
            *k as usize,
            *tokens as usize,
        );
        if tokens == 0 || tokens > GEMV_MAX_TOKENS {
            return None;
        }
        let rows = if has_second {
            rows1.checked_add(rows2)?
        } else {
            rows1
        };
        if rows > u32::MAX as usize
            || k > u32::MAX as usize
            || rows.saturating_mul(k) > u32::MAX as usize
            || tokens.saturating_mul(k) > u32::MAX as usize
        {
            return None;
        }
        let f32_accum = konyok_ops::numerics::plain_decode_f32(&caps.runtime, round) || !caps.f64;
        let nthreads = mmvf_block_size(k);
        let gx = rows.clamp(1, 65_535) as u32;
        let grid = [gx, rows.div_ceil(gx as usize).max(1) as u32, 1];
        let (w, x, out) = (
            (rows1 * k) as u64 * es,
            (tokens * k) as u64 * 4,
            (tokens as u64) * (rows1 as u64) * 4,
        );
        if !has_second
            && f32_accum
            && konyok_ops::knobs::kernels::get().plain_gemv.as_deref() != Some("shared")
            && caps.seg32()
            && nthreads.is_multiple_of(32)
            && caps.units() >= nthreads as u32
        {
            return Some(vec![Disp {
                name: "plain_gemv_seg".into(),
                grid,
                sizes: vec![w, w, x, out, out],
                info: vec![],
            }]);
        }
        let (w2, out2) = if has_second {
            (
                (rows2 * k) as u64 * es,
                (tokens as u64) * (rows2 as u64) * 4,
            )
        } else {
            (w, out)
        };
        Some(vec![Disp {
            name: "plain_gemv".into(),
            grid,
            sizes: vec![w, w2, x, out, out2],
            info: vec![],
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let [elem, round, has_second, rows2, rows1, k, tokens] = a else {
            return Err(Error::InvalidInput(format!(
                "q.plain_gemv: {} args, want 7",
                a.len()
            )));
        };
        let (round, has_second) = (*round != 0, *has_second != 0);
        let (w, w2, x, out, out2) = match (has_second, bufs) {
            (false, [w, x, out]) => (w, w, x, out, out),
            (true, [w, w2, x, out, out2]) => (w, w2, x, out, out2),
            _ => {
                return Err(Error::InvalidInput(format!(
                    "q.plain_gemv: {} bufs with has_second = {has_second} (want {})",
                    bufs.len(),
                    has_second as usize * 2 + 3
                )));
            }
        };
        let second = has_second.then_some(*rows2 as usize);
        let args = [*rows1 as usize, *k as usize, *tokens as usize];
        match Accum::decode_for(cx.client, round) {
            Accum::F32 => {
                plain_gemv_into::<f32>([w, w2, x], [out, out2], *elem, round, second, args)
            }
            Accum::F64 => {
                plain_gemv_into::<f64>([w, w2, x], [out, out2], *elem, round, second, args)
            }
        }
    }
}

konyok_core::register!(LaunchRegistry, L);
