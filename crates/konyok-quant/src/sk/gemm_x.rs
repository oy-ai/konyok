// SPDX-License-Identifier: Apache-2.0

//! Task M4-K02 (H): the exact GEMM ← `q:kernels.rs:2657–2786` (`qgemm_f32`) with `super::dc16`
//! for the weight chunk (cites at `4c1df10`). Accept `cargo test --features konyok-backend/cube-cpu
//! -p konyok-quant --test sk_exact -- gemm_x`.
//!

use super::gemv::SkArgs;
use super::{RAW, bb_of, dc16, ld16, qk_of};
use cubecl::prelude::*;
use konyok_backend::burn_cubecl::tensor::CubeTensor;
use konyok_backend::cubecl;
use konyok_core::Result;

konyok_backend::with_cube! {
    /// One output per unit: `out[ti, r] = Σ_k dec(w)[r, k] · x[ti, k]`, one FMA per element along
    /// K in order (the F32-mode order of `qgemm_f32`; the weight chunk decoded by `super::dc16`).
    /// Unit `u` owns output `u` (`ti = u / rows`, `r = u % rows`); row `r` reads its `bpr` blocks
    /// of `bb` bytes, unit `ku` of the row is block `ku / upb`, 16-value unit `ku % upb` inside it.
    #[cube(launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    pub
    fn gemm_x_kernel(
        w: &Tensor<i32>,
        tab: &Tensor<i32>,
        x: &Tensor<f32>,
        out: &mut Tensor<f32>,
        rows: u32,
        cols: u32,
        total: u32,
        #[comptime] fmt: u32,
        #[comptime] group: u32,
    ) {
        let u = ABSOLUTE_POS;
        if u < total as usize {
            let (rows, cols) = (rows as usize, cols as usize);
            let ti = u / rows;
            let r = u % rows;
            let qk = comptime![qk_of(fmt, group)];
            let upb = comptime![qk_of(fmt, group) / 16];
            let bb = comptime![bb_of(fmt, group)];
            let bpr = cols / qk;
            let nu = cols / 16;
            let mut acc = 0.0f32;
            let mut raw = Array::<u32>::new(RAW);
            let mut v = Array::<f32>::new(16usize);
            let mut ku = 0;
            while ku < nu {
                let b = (r * bpr + ku / upb) * bb;
                let kb = (ku % upb) * 16;
                ld16(w, tab, b, kb, &mut raw, 0, fmt, group);
                dc16(&raw, tab, 0, kb, &mut v, fmt, group);
                #[unroll]
                for i in 0..16usize {
                    acc = fma(v[i], x[ti * cols + ku * 16 + i], acc);
                }
                ku += 1;
            }
            out[u] = acc;
        }
    }
}

/// `out[t, rows] = x[t, cols] · wᵀ`, per output one FMA per element along K in order.
pub fn gemm_x_into(
    a: &SkArgs,
    w: &CubeTensor,
    tab: &CubeTensor,
    x: &CubeTensor,
    out: &CubeTensor,
) -> Result<()> {
    let (fmt, group) = (a.fmt, a.group);
    let (rows, cols, total) = (a.rows, a.cols, a.t.saturating_mul(a.rows));
    let client = out.client.clone();
    let cubes = total.div_ceil(32);
    // SAFETY: unit `u` of the grid writes `out[u]` for `u < t·rows` (the contiguous `[t, rows]`
    unsafe {
        gemm_x_kernel::launch_unchecked(
            &client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(32),
            w.clone().into_tensor_arg(),
            tab.clone().into_tensor_arg(),
            x.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            rows,
            cols,
            total,
            fmt,
            group,
        );
    }
    Ok(())
}
