// SPDX-License-Identifier: Apache-2.0

//! Task M4-L75 (H), template T-L: launcher `q.gemm_mma` (konyok-m4 §3.2 / §9).
//!
//! Wraps the tensor-core branch (`git show 4c1df10:crates/konyok-quant/src/cube/mod.rs` lines 1910–1940, `use_tensor_cores`) over `qgemm_q8_mma` (an earlier branch `crates/konyok-quant/src/cube/mmq.rs` line 60; not at 4c1df10).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S8 (`plain`, `q8f`, `universal`, `kq_gemv_cube`, `kq_cube`, `mmq`, `skinny`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [rows, k, tokens, row_words, mt, nt, wr, wt (the comptime tile from `MmqShape`)].
//! Bufs: [w, xq4, xd, out].
//! Expected on CUDA (instantiated from M4-J0's cuda:0 fixtures; check the id there before starting).
//!

use konyok_kernel::launch::prelude::*;

/// `q.gemm_mma`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.gemm_mma"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [rows, k, tokens, row_words, mt, nt, wr, wt] = a else {
            return None;
        };
        let wanted = crate::knobs::plain::get()
            .gemm_q8
            .unwrap_or(caps.runtime == "cuda");
        if !wanted || !caps.mma_i8 {
            return None;
        }
        let (rb, rows, k, tokens) = (
            *row_words as usize * 4,
            *rows as usize,
            *k as usize,
            *tokens as usize,
        );
        if rows == 0 || !crate::cube::mmq::applies(128, k, rb) {
            return None;
        }
        let s = crate::cube::mmq::MmqShape {
            mt: *mt as usize,
            nt: *nt as usize,
            wr: *wr as usize,
            wt: *wt as usize,
        };
        if !s.valid() {
            return None;
        }
        let (tiles_t, tiles_r) = (tokens.div_ceil(s.tokens()), rows.div_ceil(s.rows()));
        if tiles_t > 65_535 || tiles_r > 65_535 {
            return None;
        }
        let n_blocks = tokens * k / 32;
        Some(vec![Disp {
            name: "qgemm_q8_mma".to_string(),
            grid: [tiles_t as u32, tiles_r as u32, 1],
            sizes: vec![
                (rows * rb) as u64,
                (32 * n_blocks) as u64,
                (4 * n_blocks) as u64,
                (4 * tokens * rows) as u64,
            ],
            info: Vec::new(),
        }])
    }

    fn launch(&self, _cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let [rows, k, tokens, row_words, ..] = a else {
            return Err(Error::InvalidInput(format!(
                "q.gemm_mma: {} args, want 8",
                a.len()
            )));
        };
        let [w, xq4, xd, out] = bufs else {
            return Err(Error::InvalidInput(format!(
                "q.gemm_mma: {} bufs, want 4",
                bufs.len()
            )));
        };
        crate::cube::mmq::gemm_into(
            [w, xq4, xd],
            [out],
            [
                *rows as usize,
                *k as usize,
                *tokens as usize,
                *row_words as usize * 4,
            ],
        )
    }
}

konyok_core::register!(LaunchRegistry, L);
