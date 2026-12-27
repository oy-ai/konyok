// SPDX-License-Identifier: Apache-2.0

//! The GEMV of many activation rows that reads the weight once: a cube owns one weight row and takes
//! the activations in rounds of [`ROUND`], so the later rounds find the row's blocks in the cache.
//!
//! The schedule is the one of [`gemv_fast_kernel`](super::gemv::gemv_fast_kernel) with one row per
//! cube and [`SPLITS`] planes over its steps. It does not depend on the number of activation rows, and
//! every sum of a step is fused in a fixed order: an output has the same bits whoever shares the call.

use super::Fmt;
use super::gemv::SkArgs;
use crate::for_each_fmt;
use konyok_backend::burn_cubecl::tensor::CubeTensor;
use konyok_core::{Error, Result};

/// Activation rows a cube sums at a time, in private memory.
pub const ROUND: usize = 8;
/// Planes of 32 lanes that share the steps of a weight row.
pub const SPLITS: usize = 4;
/// Units of a cube.
pub const UNITS: usize = 32 * SPLITS;

konyok_backend::with_cube! {
    use super::RAW;
    use crate::cube::kernels::F4;
    use crate::sk::step::dot;
    use konyok_backend::cubecl;
    use cubecl::prelude::*;

    /// The sizes of a launch: weight rows of `columns` values in `row_bytes` bytes, `tokens` activation
    /// rows `stride` vectors apart, output rows `width` values apart. With `activate` an output is
    /// `silu(value * scale)`.
    #[derive(CubeType, Clone, Copy, Debug)]
    pub struct Extent {
        pub columns: usize,
        pub row_bytes: usize,
        pub tokens: usize,
        pub stride: usize,
        pub width: usize,
        pub activate: bool,
        pub scale: f32,
    }

    /// [`Fmt::load`] and [`Fmt::unit_codes`] of a weight and a table bound as slices: a kernel compiled
    /// to text for the Metal plan executor binds no tensor.
    #[cube]
    #[allow(unused_variables, clippy::extra_unused_type_parameters)]
    fn load_unit<F: Fmt>(
        w: &[i32],
        tab: &[i32],
        block: usize,
        kb: usize,
        raw: &mut Array<u32>,
        codes: &mut Array<f32>,
    ) {
        intrinsic!(|scope| {
            let meta = TensorMetaExpand { len: 0usize.into_expand(scope), rank: 1usize.into_expand(scope) };
            let weight = TensorExpand::<i32>::__expand_from_parts(meta, w.expand.into());
            let table = TensorExpand::<i32>::__expand_from_parts(meta, tab.expand.into());
            let first = 0usize.into_expand(scope);
            F::__expand_load(scope, &weight, &table, block, kb, raw, first);
            F::__expand_unit_codes(scope, raw, &table, first, kb, codes);
        })
    }

    /// `sum` plus the unit's codes times the activations from vector `at`, scaled once.
    #[cube]
    fn add_unit<F: Fmt>(codes: &Array<F4>, scale: f32, shift: f32, x: &[F4], at: usize, sum: f32) -> f32 {
        let mut total = dot(x[at], codes[0]);
        #[unroll]
        for q in 1..4usize {
            total += dot(x[at + q], codes[q]);
        }
        let mut out = fma(total, scale, sum);
        if comptime![F::SHIFTED] {
            let ones = F4::new(1.0f32);
            let mut plain = 0.0f32;
            #[unroll]
            for q in 0..4usize {
                plain += dot(x[at + q], ones);
            }
            out = fma(-shift, plain, out);
        }
        out
    }

    /// Unit `u` of the weight row at byte `row`: its raw words, and its codes as four vectors.
    #[cube]
    fn unit_quads<F: Fmt>(
        w: &[i32],
        tab: &[i32],
        row: usize,
        u: usize,
        raw: &mut Array<u32>,
        values: &mut Array<f32>,
        codes: &mut Array<F4>,
    ) {
        let per_block = comptime![F::QK / 16];
        let block = row + u / per_block * comptime![F::BB];
        let kb = u % per_block * 16;
        load_unit::<F>(w, tab, block, kb, raw, values);
        #[unroll]
        for q in 0..4usize {
            let mut four = F4::new(0.0f32);
            #[unroll]
            for e in 0..4usize {
                four.insert(e, values[4 * q + e]);
            }
            codes[q] = four;
        }
    }

    /// The lane's part of the weight row at byte `row` times the `count` activation rows from `first`.
    #[cube]
    #[allow(clippy::too_many_arguments)]
    fn round_sums<F: Fmt>(
        w: &[i32],
        tab: &[i32],
        x: &[F4],
        row: usize,
        first: usize,
        count: usize,
        extent: &Extent,
        sums: &mut Array<f32>,
    ) {
        let units = extent.columns / 16;
        let mut raw = Array::<u32>::new(RAW);
        let mut values = Array::<f32>::new(16usize);
        let mut codes = Array::<F4>::new(4usize);
        let mut u = UNIT_POS as usize;
        while u < units {
            unit_quads::<F>(w, tab, row, u, &mut raw, &mut values, &mut codes);
            let (scale, shift) = F::unit_scale(&raw, 0, u % comptime![F::QK / 16] * 16);
            let at = first * extent.stride + 4 * u;
            if count == ROUND {
                #[unroll]
                for token in 0..ROUND {
                    sums[token] = add_unit::<F>(&codes, scale, shift, x, at + token * extent.stride, sums[token]);
                }
            } else {
                for token in 0..count {
                    sums[token] = add_unit::<F>(&codes, scale, shift, x, at + token * extent.stride, sums[token]);
                }
            }
            u += UNITS;
        }
    }

    /// The sum of the planes' parts of activation row `token` of a round, activated if asked, to
    /// `out[at]`.
    #[cube]
    fn store_total(partials: &mut Shared<[f32]>, out: &mut [f32], token: usize, at: usize, extent: &Extent) {
        let mut value = 0.0f32;
        #[unroll]
        for part in 0..SPLITS {
            value += partials[token * SPLITS + part];
        }
        if extent.activate {
            let scaled = value * extent.scale;
            value = scaled / (1.0f32 + (-scaled).exp());
        }
        out[at] = value;
    }

    /// `out[token * width + place] = Σ_k w[k] * x[token, k]` for every token, `w` the weight row at byte
    /// `row`. `partials` holds [`SPLITS`] sums per row of a round: a barrier before they are read, one
    /// before the next round writes them.
    #[cube]
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_rounds<F: Fmt>(
        w: &[i32],
        tab: &[i32],
        x: &[F4],
        out: &mut [f32],
        partials: &mut Shared<[f32]>,
        row: usize,
        place: usize,
        extent: &Extent,
    ) {
        let unit = UNIT_POS as usize;
        let split = unit / PLANE_DIM as usize;
        let mut first = 0usize;
        while first < extent.tokens {
            let count = clamp_max(extent.tokens - first, ROUND);
            let mut sums = Array::<f32>::new(ROUND);
            #[unroll]
            for token in 0..ROUND {
                sums[token] = 0.0f32;
            }
            round_sums::<F>(w, tab, x, row, first, count, extent, &mut sums);
            #[unroll]
            for token in 0..ROUND {
                let sum = plane_sum(sums[token]);
                if UNIT_POS_PLANE == 0 {
                    partials[token * SPLITS + split] = sum;
                }
            }
            sync_cube();
            if unit < count {
                store_total(partials, out, unit, (first + unit) * extent.width + place, extent);
            }
            sync_cube();
            first += ROUND;
        }
    }

    /// [`gemv_rounds`] for a number of activation rows fixed at compile time, at most [`ROUND`].
    #[cube]
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_tokens<F: Fmt>(
        w: &[i32],
        tab: &[i32],
        x: &[F4],
        out: &mut [f32],
        partials: &mut Shared<[f32]>,
        place: usize,
        extent: &Extent,
        #[comptime] tokens: usize,
    ) {
        let unit = UNIT_POS as usize;
        let split = unit / PLANE_DIM as usize;
        let units = extent.columns / 16;
        let row = place * extent.row_bytes;
        let mut raw = Array::<u32>::new(RAW);
        let mut values = Array::<f32>::new(16usize);
        let mut codes = Array::<F4>::new(4usize);
        let mut sums = Array::<f32>::new(tokens);
        #[unroll]
        for token in 0..tokens {
            sums[token] = 0.0f32;
        }
        let mut u = unit;
        while u < units {
            unit_quads::<F>(w, tab, row, u, &mut raw, &mut values, &mut codes);
            let (scale, shift) = F::unit_scale(&raw, 0, u % comptime![F::QK / 16] * 16);
            #[unroll]
            for token in 0..tokens {
                sums[token] = add_unit::<F>(&codes, scale, shift, x, token * extent.stride + 4 * u, sums[token]);
            }
            u += UNITS;
        }
        #[unroll]
        for token in 0..tokens {
            let sum = plane_sum(sums[token]);
            if UNIT_POS_PLANE == 0 {
                partials[token * SPLITS + split] = sum;
            }
        }
        sync_cube();
        if unit < tokens {
            store_total(partials, out, unit, unit * extent.width + place, extent);
        }
    }

    /// [`gemv_rounds`] over a dense weight, one cube per weight row.
    #[cube(launch)]
    fn gemv_rounds_kernel<F: Fmt>(
        w: &Tensor<i32>,
        tab: &Tensor<i32>,
        x: &Tensor<F4>,
        out: &mut Tensor<f32>,
        rows: u32,
        columns: u32,
        tokens: u32,
    ) {
        let place = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
        let rows = rows as usize;
        if place < rows {
            let columns = columns as usize;
            let row_bytes = columns / comptime![F::QK] * comptime![F::BB];
            let extent = Extent {
                columns,
                row_bytes,
                tokens: tokens as usize,
                stride: columns / 4,
                width: rows,
                activate: false,
                scale: 1.0f32,
            };
            let mut partials = Shared::<[f32]>::new_slice(comptime![ROUND * SPLITS]);
            gemv_rounds::<F>(
                w.as_slice(),
                tab.as_slice(),
                x.as_slice(),
                out.as_mut_slice(),
                &mut partials,
                place * row_bytes,
                place,
                &extent,
            );
        }
    }
}

/// `out[t, rows] = x[t, cols] · wᵀ` with the weight read once per [`ROUND`] rows; the arguments of
/// [`gemv_into`](super::gemv::gemv_into).
pub fn gemv_rounds_into(
    a: &SkArgs,
    w: &CubeTensor,
    tab: &CubeTensor,
    x: &CubeTensor,
    out: &CubeTensor,
) -> Result<()> {
    if a.fmt == super::F_Q8_0 {
        launch::<super::ByteCodes>(a, w, tab, x, out);
        return Ok(());
    }
    for_each_fmt!(a.fmt, a.group, F => launch::<F>(a, w, tab, x, out)).ok_or_else(|| {
        Error::InvalidInput(format!(
            "GEMV rounds: no format {} with group {}",
            a.fmt, a.group
        ))
    })
}

fn launch<F: Fmt>(a: &SkArgs, w: &CubeTensor, tab: &CubeTensor, x: &CubeTensor, out: &CubeTensor) {
    if a.rows == 0 || a.cols == 0 || a.t == 0 {
        return;
    }
    let wide = a.rows.min(1 << 15);
    gemv_rounds_kernel::launch::<F>(
        &out.client,
        CubeCount::Static(wide, a.rows.div_ceil(wide), 1),
        CubeDim::new_1d(UNITS as u32),
        w.clone().into_tensor_arg(),
        tab.clone().into_tensor_arg(),
        x.clone().into_tensor_arg(),
        out.clone().into_tensor_arg(),
        a.rows,
        a.cols,
        a.t,
    );
}
