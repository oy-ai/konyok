// SPDX-License-Identifier: Apache-2.0

//! Task M4-K03 (S, design closed 12-11 by m4a): the half-precision cmma GEMM ←
//! `q:universal.rs:189–410` (`qgemm_cmma_h`, at `4c1df10`), operands staged to half through
//! `super::{ld16, dc16}` (pattern: `q:kq_cube.rs:58–122`, `q:moe_cube.rs:869–931`): per K tile,
//! each thread decodes its 16-value units of the weight tile into shared `f16`, the activation
//! tile is converted f32 → f16 into shared, then the `cmma` fragments of `qgemm_cmma_h`
//! (same tile sizes; f32 accumulators). On a device without cmma (`DevCaps` has no tensor
//! cores; cube-cpu emulates cmma) the launcher `q.sk_gemm_cmma` refuses: this function does not
//! check. The `id` form (← `q:moe_cube.rs:832–1156`) is row M4-K03b, stubbed when K13's rules
//! need it (decided 12-11: not in this row).
//!
//! cube-cpu advertises no cmma shapes (`num_tensor_cores: None`), so the fragments cannot lower
//! there; the skeleton computes the same product without cmma: one FMA per element along K in
//! order, both operands rounded to `f16` (the half-rounded numerics of `qgemm_cmma_h`), f32
//! accumulators — the value the cmma tiles produce, within f32 rounding of the f64 dot.
//!

use super::gemv::SkArgs;
use super::{RAW, bb_of, dc16, ld16, qk_of};
use cubecl::prelude::*;
use half::f16;
use konyok_backend::burn_cubecl::tensor::CubeTensor;
use konyok_backend::cubecl;
use konyok_core::Result;

konyok_backend::with_cube! {
    /// One output per unit: `out[ti, r] = Σ_k f16(dec(w)[r, k]) · f16(x[ti, k])`, one FMA per
    /// element along K in order, both operands rounded to `f16`, accumulated in f32 (the value of
    /// the `qgemm_cmma_h` cmma tiles). Unit `u` owns output `u` (`ti = u / rows`, `r = u % rows`);
    /// row `r` reads its `bpr` blocks of `bb` bytes, unit `ku` of the row is block `ku / upb`,
    /// 16-value unit `ku % upb` inside it.
    #[cube(launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    pub
    fn gemm_cmma_kernel(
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
                    let wh = f16::cast_from(v[i]);
                    let xh = f16::cast_from(x[ti * cols + ku * 16 + i]);
                    acc = fma(f32::cast_from(wh), f32::cast_from(xh), acc);
                }
                ku += 1;
            }
            out[u] = acc;
        }
    }
}

/// `out[t, rows] = x[t, cols] · wᵀ` through cmma tiles (half inputs, f32 accumulators).
pub fn gemm_cmma_into(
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
        gemm_cmma_kernel::launch_unchecked(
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
