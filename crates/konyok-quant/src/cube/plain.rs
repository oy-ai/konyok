// SPDX-License-Identifier: Apache-2.0

//! `qmatmul_plain_cube`: CubeCL GEMV (decode, ≤ 8 tokens) and tiled GEMM (prefill) for plain
//! `F32` / `F16` / `BF16` weights (`BlockCodec::Plain`), so plain weights stay on the device under
//! `GgmlCuda`.
//!
//! Why it exists: bonsai's `ssm_alpha` / `ssm_beta` (48 GDN layers × 2, `[48, 5120]` BF16) had no
//! device kernel under `GgmlCuda`. [`super::CubeQMatmul`] decodes block formats only, and
//! [`crate::dense::DenseQMatmul`] does not claim the ggml profiles, so selection fell through to the
//! host kernel. Each call then cost a stream sync, a device-to-host copy of the activation, a host
//! GEMV and an upload: 96 round trips per decode token.
//!
//! Numerics. Weights are widened exactly (BF16: `bits << 16`; F16: exact; F32 as is). Under
//! `GgmlCuda` each activation is first rounded to the weight's own type (BF16 / F16, nearest even;
//! F32 weights read it as is): ggml's CPU `vec_dot_type`, which is the L3 reference, and what
//! llama.cpp-hh CUDA's prefill paths (mmf / cuBLAS `GemmEx`) give the tensor cores; only its decode
//! mmvf reads f32 activations. Unrounded, bonsai's layer-0 `ssm_alpha` sat 6e-4 (relative RMS) off
//! the CPU's while every PQ2_0 matmul agreed to f32 noise (task engine-l3-bisect, 11-07;
//! [`crate::act::round_plain_act`] is the host twin). Under `F32` / `TorchF32` activations stay
//! f32. Every product goes into an FMA. Two accumulator types share one structure
//! ([`Accum`]):
//! * `F64` (default wherever the runtime has f64: CUDA, ROCm, the CubeCL CPU runtime). The
//!   products of two f32 values are exact in f64, so the result is the exact sum up to f64 noise,
//!   rounded once. That is what `qmatmul_ggml_cpu` / `qmatmul_reference` (`dot_f64_acc`) return for
//!   plain weights under GgmlCuda, the path this kernel replaces: the two agree to the last bit
//!   except when the exact sum lies within ~1e-16 of an f32 rounding boundary. This matters on
//!   bonsai: the engine-bf16-plain-taps job (11-06) measured that an f32-accumulated alpha, 1.4e-6
//!   relative off in layer 0, moves `l_out-0` by 5.7e-3 (Q8_1 activation codes flip
//!   downstream) and the logits by up to 0.76, while A/A runs agree to 0.0. Cost: a few
//!   hundred f64 FMAs per output; [48, 5120] is small.
//! * `F32` (runtimes without f64, e.g. Metal): ggml's `mul_mat_vec_f` order (llama.cpp-hh's
//!   CUDA build for these weights, `ggml-cuda/mmvf.cu`; nvcc contracts its `acc += v*u` to FMA).
//!
//! Order (both accumulators):
//! * GEMV (≤ 8 tokens): mmvf's. `block_size` is mmvf's choice for the width
//!   ([`mmvf_block_size`]: the fewest `2·block_size` column sweeps, 32..=256, first best). Thread
//!   `tid` walks column pairs `tid, tid + block_size, …`, two FMAs per pair (`x.x`, then `x.y`),
//!   one accumulator per token. Each warp is reduced by the xor butterfly 16, 8, 4, 2, 1. When there
//!   is more than one warp, the warp sums go into 32 lanes (zeros past the last warp) and the
//!   butterfly runs again. As in [`super::kernels::qgemv`], the threads are virtual: the order
//!   does not depend on how many units a runtime gives a cube.
//! * GEMM (> 8 tokens): per output, `acc = fma(w, x, acc)` along K in order, through 16 × 16 tiles
//!   in shared memory (ggml uses cuBLAS or mmf there; no kernel reproduces cuBLAS' order).
//!
//! [`gemv_row`] and [`gemm_row`] are the host twins of both orders for both accumulators. The
//! cube-cpu tests check the kernels against them bit for bit. The conformance suite checks the
//! kernel against `qmatmul_reference`'s f64-accumulated value under every profile it claims.
//!
//! Profiles: every profile except `GgmlCpu` (that profile rounds activations to bf16/f16 like
//! ggml's CPU `vec_dot`, and the host kernel reproduces it). Under `F32` / `TorchF32`
//! `qmatmul_dense` (priority 60) still wins selection; this kernel (50) claims those profiles only
//! so it can be forced and tested there.

#![allow(clippy::manual_div_ceil)]
use super::kernels::{GEMV_MAX_TOKENS, f16_bits_to_f32, round_to_f16};
use super::{grid, to_cube, to_cube_f, u32_of, units_per_cube, upload_weight_words, upload_words};
use crate::{BlockCodec, QMatmulKernel, QMatmulRegistry, QWeight, QuantFormat, row_bytes};
use burn::tensor::{DType, Tensor as BTensor};
use burn_cubecl::CubeBackend;
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::tensor::CubeTensor;
use cubecl::prelude::*;
use konyok_backend::kernel_output;
use konyok_backend::{burn_cubecl, cubecl};
use konyok_core::{Error, Plugin, Result, register};
use konyok_ops::NumericsProfile;
use konyok_ops::kernel::{KernelCtx, KernelPlugin, PRIORITY_CUBE};

/// Element kinds (comptime).
pub const ELEM_F32: u32 = 0;
pub const ELEM_F16: u32 = 1;
pub const ELEM_BF16: u32 = 2;
/// GEMM tile: rows × tokens per cube.
pub const TILE: usize = 16;
/// mmvf's largest `block_size` on NVIDIA (`max_block_size` in `launch_mul_mat_vec_f_cuda`).
pub const MMVF_MAX_BLOCK: usize = 256;

/// The element kind of a plain format, `None` for anything else.
pub fn elem_of(fmt: &dyn QuantFormat) -> Option<u32> {
    match fmt.codec() {
        BlockCodec::Plain(konyok_core::DType::F32) => Some(ELEM_F32),
        BlockCodec::Plain(konyok_core::DType::F16) => Some(ELEM_F16),
        BlockCodec::Plain(konyok_core::DType::BF16) => Some(ELEM_BF16),
        _ => None,
    }
}

/// mmvf's `block_size` for `cols` columns (warp 32, NVIDIA's limit of 256): the size with the
/// fewest `ceil(cols / (2·block_size))` sweeps; ties keep the smaller one. 5120 columns get 256.
pub fn mmvf_block_size(cols: usize) -> usize {
    let mut best = 32;
    let mut niter_best = cols.div_ceil(64);
    let mut bs = 64;
    while bs <= MMVF_MAX_BLOCK {
        let niter = cols.div_ceil(2 * bs);
        if niter < niter_best {
            niter_best = niter;
            best = bs;
        }
        bs += 32;
    }
    best
}

/// The accumulator type of the kernels (module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Accum {
    F32,
    F64,
}

impl Accum {
    /// `F64` when the runtime of `client` has f64 arithmetic, else `F32`.
    pub fn best_for(client: &cubecl::client::Client) -> Accum {
        use cubecl::ir::{ElemType, FloatKind};
        if client
            .properties()
            .supports_type(ElemType::Float(FloatKind::F64))
        {
            Accum::F64
        } else {
            Accum::F32
        }
    }

    /// The decode GEMV's (≤ [`GEMV_MAX_TOKENS`] tokens) accumulator: `F32` on CUDA for the
    /// `F32` / `TorchF32` activations (`round` false) — the DEFAULT (owner policy: measured wins
    /// are adopted, the exact path stays selectable) — else [`best_for`](Self::best_for).
    /// f64 runs at 1/64 of the f32 rate on GeForce parts: bonsai's 48 `[48, 5120]` BF16
    /// `ssm_alpha` + `ssm_beta` GEMVs per token took ~14.6 µs each (0.70 ms a token, 4.5 % of the
    /// RTX 3090's decode time). The f32 sum leaves the exact path by ~1e-7 relative per output.
    /// `KONYOK_PLAIN_GEMV=exact` (alias `f64`, read once): [`best_for`](Self::best_for) everywhere
    /// (byte-identical to the pre-12-04 default).
    pub fn decode_for(client: &cubecl::client::Client, round: bool) -> Accum {
        if konyok_ops::numerics::plain_decode_f32(client.name(), round) {
            Accum::F32
        } else {
            Accum::best_for(client)
        }
    }
}

impl Accum {
    /// The default accumulator: [`Accum::best_for`], except `F32` under the `F32` / `TorchF32`
    /// profiles on Vulkan (`wgpu<spirv>`), where f64 runs at a fraction of the f32 rate (RDNA:
    /// Qwen3.6's F32 routers and GDN gates were 19 % of prefill and 7 % of decode on Strix
    /// Halo) and no reference order is claimed. `KONYOK_PLAIN_ACC=f32|f64` overrides.
    pub fn for_profile(client: &cubecl::client::Client, profile: NumericsProfile) -> Accum {
        let env = match konyok_ops::knobs::kernels::get().plain_acc.as_deref() {
            Some("f32") => Some(Accum::F32),
            Some("f64") => Some(Accum::F64),
            _ => None,
        };
        if let Some(a) = env {
            return a;
        }
        if matches!(profile, NumericsProfile::F32 | NumericsProfile::TorchF32)
            && client.name() == "wgpu<spirv>"
        {
            return Accum::F32;
        }
        Accum::best_for(client)
    }
}

/// Host arithmetic of one accumulator type (the twins' `F`).
pub trait AccFloat: Copy + std::ops::Add<Output = Self> {
    const ZERO: Self;
    fn widen(v: f32) -> Self;
    fn fma(a: Self, b: Self, c: Self) -> Self;
    fn round(self) -> f32;
}

impl AccFloat for f32 {
    const ZERO: f32 = 0.0;
    fn widen(v: f32) -> f32 {
        v
    }
    fn fma(a: f32, b: f32, c: f32) -> f32 {
        a.mul_add(b, c)
    }
    fn round(self) -> f32 {
        self
    }
}

impl AccFloat for f64 {
    const ZERO: f64 = 0.0;
    fn widen(v: f32) -> f64 {
        f64::from(v)
    }
    fn fma(a: f64, b: f64, c: f64) -> f64 {
        a.mul_add(b, c)
    }
    fn round(self) -> f32 {
        self as f32
    }
}

/// The xor butterfly 16, 8, 4, 2, 1 over 32 lanes (`warp_reduce_sum`); every lane ends with the
/// same sum.
fn butterfly<F: AccFloat>(v: &mut [F; 32]) {
    for off in [16, 8, 4, 2, 1] {
        let s = *v;
        for (l, o) in v.iter_mut().enumerate() {
            *o = s[l] + s[l ^ off];
        }
    }
}

/// Host twin of the GEMV order for one row (`w`, already widened to f32) and one token, with
/// `block_size` virtual threads ([`mmvf_block_size`] of the width in the kernel), accumulating
/// in `F`.
pub fn gemv_row<F: AccFloat>(w: &[f32], x: &[f32], block_size: usize) -> f32 {
    let k = x.len();
    let ncols2 = k.div_ceil(2);
    let mut tmp = vec![F::ZERO; block_size];
    for (tid, acc) in tmp.iter_mut().enumerate() {
        let mut c2 = tid;
        while c2 < ncols2 {
            let c = 2 * c2;
            *acc = F::fma(F::widen(w[c]), F::widen(x[c]), *acc);
            let (w1, x1) = if c + 1 < k {
                (w[c + 1], x[c + 1])
            } else {
                (0.0, 0.0)
            };
            *acc = F::fma(F::widen(w1), F::widen(x1), *acc);
            c2 += block_size;
        }
    }
    let (warps, _) = tmp.as_chunks::<32>();
    let warp_sums: Vec<F> = warps
        .iter()
        .map(|c| {
            let mut v = *c;
            butterfly(&mut v);
            v[0]
        })
        .collect();
    if block_size == 32 {
        return warp_sums[0].round();
    }
    let mut lanes = [F::ZERO; 32];
    lanes[..warp_sums.len()].copy_from_slice(&warp_sums);
    butterfly(&mut lanes);
    lanes[0].round()
}

/// Host twin of the GEMM order: `acc = fma(w, x, acc)` in `F` along K, padded with zero products
/// to a multiple of 32 (as the kernel's last tile chunk).
pub fn gemm_row<F: AccFloat>(w: &[f32], x: &[f32]) -> f32 {
    let mut acc = F::ZERO;
    for (a, b) in w.iter().zip(x) {
        acc = F::fma(F::widen(*a), F::widen(*b), acc);
    }
    for _ in x.len()..x.len().div_ceil(32) * 32 {
        acc = F::fma(F::ZERO, F::ZERO, acc);
    }
    acc.round()
}

/// Element `i` of the plain weight words, widened exactly to f32.
#[cube]
#[allow(unused_assignments)]
pub fn plain_at(w: &Tensor<i32>, i: usize, #[comptime] elem: u32) -> f32 {
    let mut v = 0.0f32;
    if comptime![elem == ELEM_F32] {
        v = f32::reinterpret(u32::reinterpret(w[i]));
    } else {
        let word = u32::reinterpret(w[i / 2]);
        let h = (word >> ((i % 2) * 16) as u32) & 0xFFFF;
        if comptime![elem == ELEM_BF16] {
            v = f32::reinterpret(h << 16);
        } else {
            v = f16_bits_to_f32(h);
        }
    }
    v
}

/// `v` rounded to nearest even BF16, returned as f32 (finite inputs; an overflow becomes ±inf as
/// in `half::bf16::from_f32`).
#[cube]
pub fn round_to_bf16(v: f32) -> f32 {
    let u = u32::reinterpret(v);
    f32::reinterpret((u + 0x7FFFu32 + ((u >> 16) & 1)) & 0xFFFF_0000u32)
}

/// Activation element `i`; with `round` (`GgmlCuda`) rounded to the weight's own type, BF16 or
/// F16, as ggml's CPU `vec_dot_type` (`konyok_quant::act::round_plain_act`, module docs).
#[cube]
#[allow(unused_assignments)]
pub(crate) fn act_at(
    x: &Tensor<f32>,
    i: usize,
    #[comptime] elem: u32,
    #[comptime] round: bool,
) -> f32 {
    let v = x[i];
    let mut out = v;
    if comptime![round && elem == ELEM_BF16] {
        out = round_to_bf16(v);
    } else if comptime![round && elem == ELEM_F16] {
        let r = round_to_f16(f32::abs(v));
        out = r;
        if (u32::reinterpret(v) >> 31) == 1 {
            out = -r;
        }
    }
    out
}

/// GEMV in mmvf order (module docs): one cube per output row, all `tokens` (≤ 8) of the batch,
/// `out[t·rows + r]`; `nthreads` = mmvf's `block_size` (virtual threads, a multiple of 32).
/// With `two`, rows `0..rows1` are the rows of `w` written to `out` (`[tokens, rows1]`), rows
/// `rows1..rows` those of `w2` written to `out2` (`[tokens, rows − rows1]`): two weights on one
/// input in one launch, e.g. a GDN layer's `ssm_beta` and `ssm_alpha`. Without it `w2` / `out2`
/// are not touched and `rows1 = rows`. Each row's arithmetic does not depend on which weight it
/// came from.
///
/// Launched unchecked: the host validates every extent (`launch`); row r < rows1 reads elements
/// `[r·k, (r+1)·k)` of `w`, row r ≥ rows1 elements `[(r−rows1)·k, (r−rows1+1)·k)` of `w2`, and
/// `x[t·k .. (t+1)·k]`; shared memory holds `2·tokens·nthreads` and `64·tokens` floats; every
/// index is below its tensor's length.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
#[allow(unused_assignments)]
pub fn plain_gemv<F: Float>(
    w: &Tensor<i32>,
    w2: &Tensor<i32>,
    x: &Tensor<f32>,
    out: &mut Tensor<f32>,
    out2: &mut Tensor<f32>,
    rows: u32,
    rows1: u32,
    k: u32,
    #[comptime] tokens: usize,
    #[comptime] nthreads: usize,
    #[comptime] elem: u32,
    #[comptime] round: bool,
    #[comptime] two: bool,
) {
    let r = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let k = k as usize;
    let rows = rows as usize;
    let rows1 = rows1 as usize;
    let second = comptime![two] && r >= rows1;
    let ncols2 = (k + 1) / 2;
    let half = comptime![tokens * nthreads];
    let mut buf = Shared::<[F]>::new_slice(comptime![2 * tokens * nthreads]);
    let mut lane = Shared::<[F]>::new_slice(comptime![64 * tokens]);
    let mut row0 = r * k;
    if second {
        row0 = (r - rows1) * k;
    }
    let mut vt = UNIT_POS_X as usize;
    while vt < nthreads {
        let mut acc = Array::<F>::new(tokens);
        #[unroll]
        for t in 0..tokens {
            acc[t] = F::cast_from(0.0f32);
        }
        if r < rows {
            let mut c2 = vt;
            while c2 < ncols2 {
                let c = 2 * c2;
                let has1 = c + 1 < k;
                let mut w0 = 0.0f32;
                let mut w1 = 0.0f32;
                if second {
                    w0 = plain_at(w2, row0 + c, elem);
                    if has1 {
                        w1 = plain_at(w2, row0 + c + 1, elem);
                    }
                } else {
                    w0 = plain_at(w, row0 + c, elem);
                    if has1 {
                        w1 = plain_at(w, row0 + c + 1, elem);
                    }
                }
                #[unroll]
                for t in 0..tokens {
                    let mut x1 = 0.0f32;
                    if has1 {
                        x1 = act_at(x, t * k + c + 1, elem, round);
                    }
                    let a = fma(
                        F::cast_from(w0),
                        F::cast_from(act_at(x, t * k + c, elem, round)),
                        acc[t],
                    );
                    acc[t] = fma(F::cast_from(w1), F::cast_from(x1), a);
                }
                c2 += nthreads;
            }
        }
        #[unroll]
        for t in 0..tokens {
            buf[t * nthreads + vt] = acc[t];
        }
        vt += CUBE_DIM_X as usize;
    }
    sync_cube();
    #[unroll]
    for step in 0..5u32 {
        let off = comptime![16usize] >> step as usize;
        let src = (step % 2) as usize * half;
        let dst = half - src;
        let mut i = UNIT_POS_X as usize;
        while i < half {
            let l = i % 32;
            let base = i - l;
            buf[dst + i] = buf[src + i] + buf[src + base + (l ^ off)];
            i += CUBE_DIM_X as usize;
        }
        sync_cube();
    }
    if comptime![nthreads > 32] {
        let nwarps = comptime![nthreads / 32];
        let nl = comptime![32 * tokens];
        let mut i = UNIT_POS_X as usize;
        while i < nl {
            let t = i / 32;
            let l = i % 32;
            let mut v = F::cast_from(0.0f32);
            if l < nwarps {
                v = buf[half + t * nthreads + 32 * l];
            }
            lane[t * 64 + l] = v;
            i += CUBE_DIM_X as usize;
        }
        sync_cube();
        #[unroll]
        for step in 0..5u32 {
            let off = comptime![16usize] >> step as usize;
            let src = (step % 2) as usize * 32;
            let dst = 32 - src;
            let mut i = UNIT_POS_X as usize;
            while i < nl {
                let t = i / 32;
                let l = i % 32;
                lane[t * 64 + dst + l] = lane[t * 64 + src + l] + lane[t * 64 + src + (l ^ off)];
                i += CUBE_DIM_X as usize;
            }
            sync_cube();
        }
        let mut t = UNIT_POS_X as usize;
        while t < tokens {
            if r < rows {
                let v = f32::cast_from(lane[t * 64 + 32]);
                if second {
                    out2[t * (rows - rows1) + r - rows1] = v;
                } else {
                    out[t * rows1 + r] = v;
                }
            }
            t += CUBE_DIM_X as usize;
        }
    } else {
        let mut t = UNIT_POS_X as usize;
        while t < tokens {
            if r < rows {
                let v = f32::cast_from(buf[half + t * nthreads]);
                if second {
                    out2[t * (rows - rows1) + r - rows1] = v;
                } else {
                    out[t * rows1 + r] = v;
                }
            }
            t += CUBE_DIM_X as usize;
        }
    }
}

/// One row of [`plain_gemv_seg`]: [`plain_gemv`]'s partials (unit `vt` = virtual thread `vt`),
/// then its two butterflies with plane shuffles inside 32-lane segments (`v + v[l ^ off]`, the
/// same additions as the shared-memory ping-pong) and the warp sums through shared memory once.
#[cube]
#[allow(clippy::too_many_arguments)]
fn plain_gemv_row(
    w: &Tensor<i32>,
    x: &Tensor<f32>,
    out: &mut Tensor<f32>,
    r: usize,
    rows: usize,
    k: usize,
    #[comptime] tokens: usize,
    #[comptime] nthreads: usize,
    #[comptime] elem: u32,
    #[comptime] round: bool,
) {
    let vt = UNIT_POS_X as usize;
    let ncols2 = (k + 1) / 2;
    let row0 = r * k;
    let mut acc = Array::<f32>::new(tokens);
    #[unroll]
    for t in 0..tokens {
        acc[t] = 0.0f32;
    }
    if r < rows {
        let mut c2 = vt;
        while c2 < ncols2 {
            let c = 2 * c2;
            let w0 = plain_at(w, row0 + c, elem);
            let has1 = c + 1 < k;
            let mut w1 = 0.0f32;
            if has1 {
                w1 = plain_at(w, row0 + c + 1, elem);
            }
            #[unroll]
            for t in 0..tokens {
                let mut x1 = 0.0f32;
                if has1 {
                    x1 = act_at(x, t * k + c + 1, elem, round);
                }
                let a = fma(w0, act_at(x, t * k + c, elem, round), acc[t]);
                acc[t] = fma(w1, x1, a);
            }
            c2 += nthreads;
        }
    }
    #[unroll]
    for t in 0..tokens {
        let mut v = acc[t];
        #[unroll]
        for step in 0..5u32 {
            v += plane_shuffle_xor(v, 16u32 >> step);
        }
        acc[t] = v;
    }
    let l = vt % 32;
    if comptime![nthreads > 32] {
        let nwarps = comptime![nthreads / 32];
        let mut lane = Shared::<[f32]>::new_slice(comptime![32 * tokens]);
        if l == 0 {
            #[unroll]
            for t in 0..tokens {
                lane[t * 32 + vt / 32] = acc[t];
            }
        }
        sync_cube();
        if vt < 32 {
            #[unroll]
            for t in 0..tokens {
                let mut v = 0.0f32;
                if l < nwarps {
                    v = lane[t * 32 + l];
                }
                #[unroll]
                for step in 0..5u32 {
                    v += plane_shuffle_xor(v, 16u32 >> step);
                }
                if l == 0 && r < rows {
                    out[t * rows + r] = v;
                }
            }
        }
    } else if l == 0 && r < rows {
        #[unroll]
        for t in 0..tokens {
            out[t * rows + r] = acc[t];
        }
    }
}

/// [`plain_gemv`] in f32 on planes of 32-lane segments (any plane ≥ 32 lanes, a multiple of 32:
/// RDNA wave64 too): one cube of `nthreads` units per row, bit-identical to [`plain_gemv`]
/// (f32 accumulation), two barriers instead of twelve. With `two`, cubes past `rows` run rows
/// `r − rows` of a second weight `w2` (`rows2` rows) into `out2`: e.g. a router and the shared
/// expert's gate in one launch.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn plain_gemv_seg(
    w: &Tensor<i32>,
    w2: &Tensor<i32>,
    x: &Tensor<f32>,
    out: &mut Tensor<f32>,
    out2: &mut Tensor<f32>,
    rows: u32,
    rows2: u32,
    k: u32,
    #[comptime] tokens: usize,
    #[comptime] nthreads: usize,
    #[comptime] elem: u32,
    #[comptime] round: bool,
    #[comptime] two: bool,
) {
    let r = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let rows = rows as usize;
    let k = k as usize;
    if comptime![two] {
        if r < rows {
            plain_gemv_row(w, x, out, r, rows, k, tokens, nthreads, elem, round);
        } else {
            plain_gemv_row(
                w2,
                x,
                out2,
                r - rows,
                rows2 as usize,
                k,
                tokens,
                nthreads,
                elem,
                round,
            );
        }
    } else {
        plain_gemv_row(w, x, out, r, rows, k, tokens, nthreads, elem, round);
    }
}

/// Whether [`plain_gemv_seg`] runs here for `nthreads`-unit cubes (`KONYOK_PLAIN_GEMV=shared` keeps
/// the shared-memory [`plain_gemv`]).
fn seg_ok(client: &cubecl::client::Client, nthreads: usize) -> bool {
    konyok_ops::knobs::kernels::get().plain_gemv.as_deref() != Some("shared")
        && super::seg32(client)
        && nthreads.is_multiple_of(32)
        && units_per_cube(client) as usize >= nthreads
}

/// Two plain f32-accumulated GEMVs on the same input in one [`plain_gemv_seg`] launch, or `None`.
#[allow(clippy::too_many_arguments)]
fn launch_two_f32(
    elem: u32,
    round: bool,
    w: &CubeTensor,
    w2: &CubeTensor,
    x: &CubeTensor,
    rows: usize,
    rows2: usize,
    k: usize,
    tokens: usize,
) -> Result<Option<(CubeTensor, CubeTensor)>> {
    let client = x.client.clone();
    let nthreads = mmvf_block_size(k);
    if tokens == 0 || tokens > GEMV_MAX_TOKENS || !seg_ok(&client, nthreads) {
        return Ok(None);
    }
    u32_of((rows + rows2).saturating_mul(k), "weight elements")?;
    let out = kernel_output(
        client.clone(),
        x.device.clone(),
        [tokens, rows].into(),
        DType::F32,
    );
    let out2 = kernel_output(
        client.clone(),
        x.device.clone(),
        [tokens, rows2].into(),
        DType::F32,
    );
    plain_two_into(
        [w, w2, x],
        [&out, &out2],
        elem,
        round,
        [rows, rows2, k, tokens],
    )?;
    Ok(Some((out, out2)))
}

/// Tiled GEMM (> 8 tokens): a 16 × 16 (rows × tokens) output tile per cube, K walked in 32-value
/// chunks through shared memory (zeros past K), `acc = fma(w, x, acc)` element by element.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn plain_gemm<F: Float>(
    w: &Tensor<i32>,
    x: &Tensor<f32>,
    out: &mut Tensor<f32>,
    rows: u32,
    k: u32,
    tokens: u32,
    #[comptime] elem: u32,
    #[comptime] round: bool,
    #[comptime] tile: usize,
) {
    let nu = CUBE_DIM_X as usize;
    let t0 = CUBE_POS_X as usize * tile;
    let r0 = CUBE_POS_Y as usize * tile;
    let (rows, k, tokens) = (rows as usize, k as usize, tokens as usize);
    let mut wsh = Shared::<[F]>::new_slice(comptime![tile * 32]);
    let mut ash = Shared::<[F]>::new_slice(comptime![tile * 32]);
    let mut acc = Shared::<[F]>::new_slice(comptime![tile * tile]);
    let mut e = UNIT_POS_X as usize;
    while e < comptime![tile * tile] {
        acc[e] = F::cast_from(0.0f32);
        e += nu;
    }
    let chunks = (k + 31) / 32;
    for c in 0..chunks {
        let mut idx = UNIT_POS_X as usize;
        while idx < comptime![tile * 32] {
            let rr = idx / 32;
            let col = c * 32 + idx % 32;
            let r = r0 + rr;
            let mut wv = 0.0f32;
            if r < rows && col < k {
                wv = plain_at(w, r * k + col, elem);
            }
            wsh[idx] = F::cast_from(wv);
            let t = t0 + rr;
            let mut av = 0.0f32;
            if t < tokens && col < k {
                av = act_at(x, t * k + col, elem, round);
            }
            ash[idx] = F::cast_from(av);
            idx += nu;
        }
        sync_cube();
        let mut e = UNIT_POS_X as usize;
        while e < comptime![tile * tile] {
            let ty = e / tile;
            let tx = e % tile;
            let mut a = acc[e];
            for j in 0..32usize {
                a = fma(wsh[ty * 32 + j], ash[tx * 32 + j], a);
            }
            acc[e] = a;
            e += nu;
        }
        sync_cube();
    }
    let mut e = UNIT_POS_X as usize;
    while e < comptime![tile * tile] {
        let r = r0 + e / tile;
        let t = t0 + e % tile;
        if r < rows && t < tokens {
            out[t * rows + r] = f32::cast_from(acc[e]);
        }
        e += nu;
    }
}

/// [`plain_gemm`]'s bits on a register tile: a 64 × 64 (rows × tokens) output tile per cube of
/// 256 units, unit `(ty, tx)` = `(UNIT_POS / 16, UNIT_POS % 16)` holding rows `4ty .. 4ty + 4` ×
/// tokens `4tx .. 4tx + 4` in registers. K is walked in the same 32-value chunks through shared
/// memory (zeros past K), and every output is the same `acc = fma(w_j, x_j, acc)` chain over
/// `j = 0, 1, …` in `F` as [`plain_gemm`]'s — only the reuse differs (each shared read feeds four
/// fmas instead of one, no shared accumulator). Shared operands are stored k-major
/// (`[32][64 + 4]`) so a unit's four rows / tokens are adjacent.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn plain_gemm_reg<F: Float>(
    w: &Tensor<i32>,
    x: &Tensor<f32>,
    out: &mut Tensor<f32>,
    rows: u32,
    k: u32,
    tokens: u32,
    #[comptime] elem: u32,
    #[comptime] round: bool,
) {
    let tid = UNIT_POS as usize;
    let ty = tid / 16;
    let tx = tid % 16;
    let t0 = CUBE_POS_X as usize * 64;
    let r0 = CUBE_POS_Y as usize * 64;
    let (rows, k, tokens) = (rows as usize, k as usize, tokens as usize);
    let ld = comptime![68usize];
    let mut wsh = Shared::<[F]>::new_slice(comptime![32usize * 68]);
    let mut ash = Shared::<[F]>::new_slice(comptime![32usize * 68]);
    let mut acc = Array::<F>::new(16usize);
    #[unroll]
    for q in 0..16usize {
        acc[q] = F::cast_from(0.0f32);
    }
    let chunks = (k + 31) / 32;
    let mut wreg = Array::<f32>::new(8usize);
    let mut areg = Array::<f32>::new(8usize);
    #[unroll]
    for i in 0..8usize {
        let idx = tid + 256 * i;
        let rr = idx / 32;
        let col = idx % 32;
        let r = r0 + rr;
        let t = t0 + rr;
        let mut wv = 0.0f32;
        if r < rows && col < k {
            wv = plain_at(w, r * k + col, elem);
        }
        let mut av = 0.0f32;
        if t < tokens && col < k {
            av = act_at(x, t * k + col, elem, round);
        }
        wreg[i] = wv;
        areg[i] = av;
    }
    for c in 0..chunks {
        #[unroll]
        for i in 0..8usize {
            let idx = tid + 256 * i;
            let rr = idx / 32;
            let kk = idx % 32;
            wsh[kk * ld + rr] = F::cast_from(wreg[i]);
            ash[kk * ld + rr] = F::cast_from(areg[i]);
        }
        sync_cube();
        if c + 1 < chunks {
            #[unroll]
            for i in 0..8usize {
                let idx = tid + 256 * i;
                let rr = idx / 32;
                let col = (c + 1) * 32 + idx % 32;
                let r = r0 + rr;
                let t = t0 + rr;
                let mut wv = 0.0f32;
                if r < rows && col < k {
                    wv = plain_at(w, r * k + col, elem);
                }
                let mut av = 0.0f32;
                if t < tokens && col < k {
                    av = act_at(x, t * k + col, elem, round);
                }
                wreg[i] = wv;
                areg[i] = av;
            }
        }
        #[unroll]
        for j in 0..32usize {
            let mut wr = Array::<F>::new(4usize);
            let mut ar = Array::<F>::new(4usize);
            #[unroll]
            for q in 0..4usize {
                wr[q] = wsh[j * ld + 4 * ty + q];
                ar[q] = ash[j * ld + 4 * tx + q];
            }
            #[unroll]
            for a in 0..4usize {
                #[unroll]
                for b in 0..4usize {
                    acc[4 * a + b] = fma(wr[a], ar[b], acc[4 * a + b]);
                }
            }
        }
        sync_cube();
    }
    #[unroll]
    for a in 0..4usize {
        #[unroll]
        for b in 0..4usize {
            let r = r0 + 4 * ty + a;
            let t = t0 + 4 * tx + b;
            if r < rows && t < tokens {
                out[t * rows + r] = f32::cast_from(acc[4 * a + b]);
            }
        }
    }
}

/// The plain-weight CubeCL kernel plugin.
#[derive(Debug)]
pub struct CubePlainQMatmul;

impl CubePlainQMatmul {
    pub const ID: &'static str = "qmatmul_plain_cube";
}

impl Plugin for CubePlainQMatmul {
    fn id(&self) -> &'static str {
        Self::ID
    }
    fn description(&self) -> &'static str {
        "CubeCL GEMV (ggml mmvf order) / tiled GEMM for plain F32/F16/BF16 weights, f32 accumulate"
    }
}

impl KernelPlugin for CubePlainQMatmul {
    fn priority(&self, ctx: &KernelCtx) -> Option<i32> {
        if !ctx.caps.cubecl_kernels {
            return None;
        }
        let p = if ctx.numerics == NumericsProfile::F32 {
            crate::dense::PRIORITY_DENSE + 1
        } else {
            PRIORITY_CUBE
        };
        Some(p)
    }
    fn needs_cubecl(&self) -> bool {
        true
    }
    fn reproduces(&self, profile: NumericsProfile) -> bool {
        profile != NumericsProfile::GgmlCpu
    }
}

impl QMatmulKernel for CubePlainQMatmul {
    fn supports(&self, format: &dyn QuantFormat) -> bool {
        elem_of(format).is_some()
    }

    fn prepare(&self, mut w: QWeight, device: &burn::tensor::Device) -> Result<QWeight> {
        if elem_of(w.format).is_none() {
            return Err(Error::Unsupported(format!(
                "{}: {} does not handle {}",
                w.name,
                Self::ID,
                w.format.id()
            )));
        }
        w.device = Some(upload_weight_words(w.host.as_slice(), device));
        Ok(w)
    }

    fn matmul(&self, w: &QWeight, x: BTensor<2>, ctx: &KernelCtx) -> Result<BTensor<2>> {
        self.matmul_with(w, x, ctx, None)
    }

    /// Prefill: several weights in one MSL launch ([`Self::many_msl`]). Decode, two weights on
    /// one input (a router and a shared-expert gate, a GDN layer's `ssm_beta` + `ssm_alpha`): one
    /// [`plain_gemv_seg`] launch where it runs (≤ 8 tokens, f32 accumulation, the same element
    /// type), else one [`Self::matmul_two`] launch; each output bit-identical to its own
    /// [`matmul`](QMatmulKernel::matmul). `KONYOK_PLAIN_MANY=0` keeps the separate calls (A/B).
    fn matmul_many_prepared(
        &self,
        ws: &[(&QWeight, Option<&BTensor<2>>)],
        x: BTensor<2>,
        ctx: &KernelCtx,
    ) -> Result<Vec<BTensor<2>>> {
        let plain: Vec<&QWeight> = ws.iter().map(|(w, _)| *w).collect();
        if let Some(outs) = self.many_msl(&plain, &x, ctx)? {
            return Ok(outs);
        }
        if let [(a, _), (b, _)] = ws {
            if let Some((ya, yb)) = self.two(a, b, &x, ctx)? {
                return Ok(vec![ya, yb]);
            }
            if crate::knobs::plain::get().many
                && let Some(ys) = self.matmul_two(a, b, x.clone(), ctx)?
            {
                return Ok(ys);
            }
        }
        ws.iter()
            .map(|(w, p)| self.matmul_prepared(w, *p, x.clone(), ctx))
            .collect()
    }
}

impl CubePlainQMatmul {
    fn two(
        &self,
        a: &QWeight,
        b: &QWeight,
        x: &BTensor<2>,
        ctx: &KernelCtx,
    ) -> Result<Option<(BTensor<2>, BTensor<2>)>> {
        let [tokens, cols] = x.dims();
        let device = x.device();
        let (Some(ea), Some(eb)) = (elem_of(a.format), elem_of(b.format)) else {
            return Ok(None);
        };
        let on_dev = |w: &QWeight| matches!(&w.device, Some(t) if t.device() == device);
        if ea != eb
            || a.cols != cols
            || b.cols != cols
            || a.rows == 0
            || b.rows == 0
            || tokens == 0
            || tokens > GEMV_MAX_TOKENS
            || !on_dev(a)
            || !on_dev(b)
            || x.dtype() != DType::F32
        {
            return Ok(None);
        }
        let Ok(xt) = to_cube_f(x.clone(), &a.name) else {
            return Ok(None);
        };
        let xt = into_contiguous(xt);
        if Accum::for_profile(&xt.client, ctx.numerics) != Accum::F32 {
            return Ok(None);
        }
        let words = |w: &QWeight| -> Result<CubeTensor> {
            Ok(into_contiguous(to_cube(
                w.device
                    .clone()
                    .ok_or_else(|| Error::Internal("plain: no words".into()))?,
                &w.name,
            )?))
        };
        let round = ctx.numerics == NumericsProfile::GgmlCuda;
        let Some((ya, yb)) = launch_two_f32(
            ea,
            round,
            &words(a)?,
            &words(b)?,
            &xt,
            a.rows,
            b.rows,
            cols,
            tokens,
        )?
        else {
            return Ok(None);
        };
        Ok(Some((
            BTensor::<2>::from_primitive::<CubeBackend>(ya),
            BTensor::<2>::from_primitive::<CubeBackend>(yb),
        )))
    }
}

register!(QMatmulRegistry, CubePlainQMatmul);

impl CubePlainQMatmul {
    /// Prefill of several plain weights of one input in ONE MSL launch
    /// (`tensor_ops::plain_gemm_many`, each output the bits of the per-weight `tensor_ops::plain_gemm`
    /// that [`launch`] picks for it): Metal, F32 accumulation, unrounded activations (not
    /// GgmlCuda), more than `GEMV_MAX_TOKENS` tokens, K a multiple of 8, one element type, the
    /// weights on the device. `KONYOK_PLAIN_MANY=0` (or `KONYOK_PLAIN_GEMM=tiled`) launches each alone.
    fn many_msl(
        &self,
        ws: &[&QWeight],
        x: &BTensor<2>,
        ctx: &KernelCtx,
    ) -> Result<Option<Vec<BTensor<2>>>> {
        let [tokens, cols] = x.dims();
        let device = x.device();
        let Some(elem) = ws.first().and_then(|w| elem_of(w.format)) else {
            return Ok(None);
        };
        if ws.len() < 2
            || ws.len() > super::tensor_ops::PLAIN_MANY_MAX
            || !crate::knobs::plain::get().many
            || gemm_mode() == Some("tiled")
            || matches!(
                ctx.numerics,
                NumericsProfile::GgmlCuda | NumericsProfile::GgmlCpu
            )
            || tokens <= GEMV_MAX_TOKENS
            || !cols.is_multiple_of(8)
            || x.dtype() != DType::F32
            || !ws.iter().all(|w| {
                elem_of(w.format) == Some(elem)
                    && w.cols == cols
                    && w.rows > 0
                    && matches!(&w.device, Some(t) if t.device() == device)
            })
        {
            return Ok(None);
        }
        let xt = into_contiguous(to_cube_f(x.clone(), "plain_many")?);
        if !super::tensor_ops::runs_msl(&xt.client) || Accum::best_for(&xt.client) != Accum::F32 {
            return Ok(None);
        }
        let mut wts = Vec::with_capacity(ws.len());
        for w in ws {
            let rb = row_bytes(w.format, w.cols)?;
            if w.host.len() < rb * w.rows {
                return Ok(None);
            }
            let t = w
                .device
                .clone()
                .ok_or_else(|| Error::Internal(format!("{}: no device words", w.name)))?;
            wts.push(into_contiguous(to_cube(t, &w.name)?));
        }
        let client = xt.client.clone();
        let outs: Vec<CubeTensor> = ws
            .iter()
            .map(|w| {
                kernel_output(
                    client.clone(),
                    xt.device.clone(),
                    [tokens, w.rows].into(),
                    DType::F32,
                )
            })
            .collect();
        let args: Vec<_> = wts
            .iter()
            .zip(&outs)
            .zip(ws)
            .map(|((w, o), q)| (&w.handle, &o.handle, q.rows))
            .collect();
        super::tensor_ops::plain_gemm_many(&client, elem, &args, &xt.handle, cols, tokens)?;
        Ok(Some(
            outs.into_iter()
                .map(BTensor::<2>::from_primitive::<CubeBackend>)
                .collect(),
        ))
    }
}

impl CubePlainQMatmul {
    /// `a` and `b` on `x` in one GEMV launch, `None` where that does not apply (more than
    /// [`GEMV_MAX_TOKENS`] tokens, different element types or widths, a weight not on `x`'s
    /// device, `GgmlCpu`).
    fn matmul_two(
        &self,
        a: &QWeight,
        b: &QWeight,
        x: BTensor<2>,
        ctx: &KernelCtx,
    ) -> Result<Option<Vec<BTensor<2>>>> {
        let [tokens, cols] = x.dims();
        let device = x.device();
        let (Some(elem), Some(elem_b)) = (elem_of(a.format), elem_of(b.format)) else {
            return Ok(None);
        };
        let on_device = |w: &QWeight| match &w.device {
            Some(t) if t.device() == device => Some(t.clone()),
            _ => None,
        };
        let (Some(wa), Some(wb)) = (on_device(a), on_device(b)) else {
            return Ok(None);
        };
        if elem != elem_b
            || ctx.numerics == NumericsProfile::GgmlCpu
            || tokens == 0
            || tokens > GEMV_MAX_TOKENS
            || cols == 0
            || a.cols != cols
            || b.cols != cols
            || a.rows == 0
            || b.rows == 0
        {
            return Ok(None);
        }
        for w in [a, b] {
            let need = row_bytes(w.format, w.cols)?
                .checked_mul(w.rows)
                .ok_or_else(|| Error::Format(format!("{}: weight size overflows", w.name)))?;
            if w.host.len() < need {
                return Err(Error::Format(format!(
                    "{}: weight needs {need} bytes, have {}",
                    w.name,
                    w.host.len()
                )));
            }
        }
        let x = if x.dtype() == DType::F32 {
            x
        } else {
            x.cast(DType::F32)
        };
        let wa = into_contiguous(to_cube(wa, &a.name)?);
        let wb = into_contiguous(to_cube(wb, &b.name)?);
        let xt = into_contiguous(to_cube_f(x, &a.name)?);
        let round = ctx.numerics == NumericsProfile::GgmlCuda;
        let second = Some((&wb, b.rows));
        let (ya, yb) = match Accum::decode_for(&xt.client, round) {
            Accum::F64 => {
                launch_gemv_or_gemm::<f64>(elem, round, &wa, second, &xt, a.rows, cols, tokens)?
            }
            Accum::F32 => {
                launch_gemv_or_gemm::<f32>(elem, round, &wa, second, &xt, a.rows, cols, tokens)?
            }
        };
        let yb = yb
            .ok_or_else(|| Error::Internal("plain GEMV of two weights: no second output".into()))?;
        Ok(Some(vec![
            BTensor::<2>::from_primitive::<CubeBackend>(ya),
            BTensor::<2>::from_primitive::<CubeBackend>(yb),
        ]))
    }

    /// [`QMatmulKernel::matmul`] with an explicit accumulator (`None`: [`Accum::best_for`] the
    /// input's runtime; tests pin each one).
    pub fn matmul_with(
        &self,
        w: &QWeight,
        x: BTensor<2>,
        ctx: &KernelCtx,
        accum: Option<Accum>,
    ) -> Result<BTensor<2>> {
        let elem = elem_of(w.format).ok_or_else(|| {
            Error::Unsupported(format!(
                "{}: {} does not handle {}",
                w.name,
                Self::ID,
                w.format.id()
            ))
        })?;
        if ctx.numerics == NumericsProfile::GgmlCpu {
            return Err(Error::Unsupported(format!(
                "{} does not reproduce the GgmlCpu profile",
                Self::ID
            )));
        }
        let [tokens, cols] = x.dims();
        if cols != w.cols {
            return Err(Error::InvalidInput(format!(
                "{}: input has {cols} columns, weight has {}",
                w.name, w.cols
            )));
        }
        let rb = row_bytes(w.format, w.cols)?;
        let need = rb
            .checked_mul(w.rows)
            .ok_or_else(|| Error::Format(format!("{}: weight size overflows", w.name)))?;
        if w.host.len() < need {
            return Err(Error::Format(format!(
                "{}: weight needs {need} bytes, have {}",
                w.name,
                w.host.len()
            )));
        }
        let device = x.device();
        if tokens == 0 || w.rows == 0 || cols == 0 {
            return Ok(BTensor::<2>::zeros([tokens, w.rows], &device));
        }
        let words = match &w.device {
            Some(t) if t.device() == device => t.clone(),
            _ => upload_words(&w.host.as_slice()[..need], &device),
        };
        let x = if x.dtype() == DType::F32 {
            x
        } else {
            x.cast(DType::F32)
        };
        let wt = into_contiguous(to_cube(words, &w.name)?);
        let xt = into_contiguous(to_cube_f(x, &w.name)?);
        let round = ctx.numerics == NumericsProfile::GgmlCuda;
        if !round && accum.is_none() && tokens > GEMV_MAX_TOKENS && cubek_gemm(&xt.client) {
            return Ok(BTensor::<2>::from_primitive::<CubeBackend>(launch_cubek(
                elem, &wt, xt, w.rows, cols,
            )?));
        }
        if round
            && accum.is_none()
            && tokens > GEMV_MAX_TOKENS
            && elem != ELEM_F32
            && round_gemm_skinny(&xt.client)
            && let Some(out) = super::skinny::launch_act(elem, true, &wt, &xt, w.rows, cols)
        {
            return Ok(BTensor::<2>::from_primitive::<CubeBackend>(out?));
        }
        let accum = accum.unwrap_or_else(|| {
            if tokens <= GEMV_MAX_TOKENS
                && konyok_ops::numerics::plain_decode_f32(xt.client.name(), round)
            {
                Accum::F32
            } else {
                Accum::for_profile(&xt.client, ctx.numerics)
            }
        });
        let out = match accum {
            Accum::F64 => launch::<f64>(elem, round, &wt, &xt, w.rows, cols, tokens)?,
            Accum::F32 => launch::<f32>(elem, round, &wt, &xt, w.rows, cols, tokens)?,
        };
        Ok(BTensor::<2>::from_primitive::<CubeBackend>(out))
    }
}

thread_local! {
    /// Tests: this thread's plain GEMM path in place of `quant.plain.gemm` ([`with_gemm`]).
    static GEMM: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

/// Run `f` with this thread's plain GEMM path fixed (`tiled16`, `reg`, …; tests compare paths).
pub fn with_gemm<R>(mode: &'static str, f: impl FnOnce() -> R) -> R {
    let old = GEMM.with(|v| v.replace(Some(mode)));
    let r = f();
    GEMM.with(|v| v.set(old));
    r
}

/// The plain GEMM path: this thread's [`with_gemm`], else `quant.plain.gemm` (`KONYOK_PLAIN_GEMM`).
fn gemm_mode() -> Option<&'static str> {
    GEMM.with(std::cell::Cell::get)
        .or_else(|| crate::knobs::plain::get().gemm.as_deref())
}

/// The prefill GEMM (> [`GEMV_MAX_TOKENS`] tokens, `F32` / `TorchF32` activations) through
/// CubeK's autotuned matmul (`cubek-matmul` via burn-cubecl) instead of the f64-accumulated
/// [`plain_gemm`]. The DEFAULT on CUDA (owner policy: measured wins are adopted, the exact path
/// stays selectable); elsewhere opt-in. CubeK reads the f32 operands as tf32 on tensor cores and
/// accumulates in f32, so the outputs leave the exact path (worst error ~1e-4 of `Σ|w·x|` on
/// bonsai's `[48, 5120]` BF16 `ssm_alpha` / `ssm_beta`, inside the 5e-4 half bound, against ~1e-8
/// for f64) and the logits move (bonsai-10 gate: greedy 320/320, top-1 100 %, mean KL 1.5e-7).
/// Measured on the RTX 3090 (`cubek_matmul_bench`, 12-03): 0.18–0.19 ms against 0.9–2.6 ms per
/// call at t256 / t512. Decode stays on the GEMV (CubeK: ≥ 48 µs against 9–15 µs).
///
/// `quant.plain.gemm` (`KONYOK_PLAIN_GEMM`): unset = CubeK on CUDA, the previous path elsewhere; `exact` (alias
/// `f64`) = never CubeK, i.e. the pre-12-04 default (byte-identical logits; the f64-accumulated GEMM
/// on CUDA); `cubek` = CubeK on every runtime; `tiled` = never CubeK and the tiled GEMM on Metal too.
/// [`CubePlainQMatmul::matmul_with`] with an explicit accumulator always runs our own kernel.
fn cubek_gemm(client: &cubecl::client::Client) -> bool {
    let forced = match gemm_mode() {
        Some("cubek") => Some(true),
        Some("exact" | "f64" | "tiled") => Some(false),
        _ => None,
    };
    forced.unwrap_or_else(|| client.name() == "cuda")
}

/// Whether the prefill GEMM (> [`GEMV_MAX_TOKENS`] tokens) of `GgmlCuda`'s rounded activations
/// runs on [`super::skinny`] (few rows, BF16 / F16 weights) with its compensated f32 sum instead
/// of the f64-accumulated [`plain_gemm_reg`]: on CUDA, the DEFAULT (owner policy: measured wins
/// are adopted, the exact path stays selectable). A product of a BF16 (F16) weight and an
/// activation rounded to BF16 (F16) is exact in f32, and the float-float sum keeps the error of
/// each addition, so the result is the exact sum up to ~2⁻⁴⁸ relative, rounded once, like the f64
/// path's. f64 runs at 1/64 of the f32 rate on GeForce parts, and bonsai's 96 `[48, 5120]` BF16
/// `ssm_alpha` / `ssm_beta` GEMMs on 8 cubes held 38 % of a 512-token ubatch. F32 weights and
/// more rows keep the f64 GEMM; `quant.plain.gemm` = `exact` / `f64` / `tiled`
/// (`KONYOK_PLAIN_GEMM`) or `KONYOK_PLAIN_ACC=f32|f64` keep [`plain_gemm_reg`] everywhere.
fn round_gemm_skinny(client: &cubecl::client::Client) -> bool {
    client.name() == "cuda"
        && cubek_gemm(client)
        && konyok_ops::knobs::kernels::get().plain_acc.is_none()
}

/// The widened f32 `Wᵀ` [k, rows] of each weight [`launch_cubek`] has seen, keyed by the weight
/// upload's buffer identity (allocation id — never reused, ids are a process-wide counter — and
/// byte offset) and shape. Built once per weight at its first prefill and reused: the widen +
/// transpose was ~25 µs of the per-call cost. VRAM: `4·rows·k` bytes per plain weight that takes
/// the prefill GEMM — bonsai 27B: 2 × 48 layers × [48, 5120] (`ssm_alpha`, `ssm_beta`) ≈ 94 MB.
/// Entries live for the process (the engine holds one model per process; a dropped model's
/// entries are never hit again, ids being unique).
type CubekKey = (usize, u64, usize, usize, u32);
fn cubek_weight_cache() -> &'static std::sync::Mutex<std::collections::HashMap<CubekKey, CubeTensor>>
{
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<CubekKey, CubeTensor>>,
    > = std::sync::OnceLock::new();
    CACHE.get_or_init(Default::default)
}

/// `x · Wᵀ` by CubeK: the uploaded words read in place as the `[rows, k]` weight of its element
/// type (`plain_at`'s little-endian layout is a plain row-major array of it), widened to f32 and
/// transposed once ([`cubek_weight_cache`]); x `[tokens, k]` f32; returns `[tokens, rows]` f32.
fn launch_cubek(
    elem: u32,
    w: &CubeTensor,
    x: CubeTensor,
    rows: usize,
    k: usize,
) -> Result<CubeTensor> {
    use burn_cubecl::kernel::matmul::{MatmulStrategy, matmul};
    if let Some(out) = super::skinny::launch(elem, w, &x, rows, k) {
        return out;
    }
    let key = (
        w.handle.memory.descriptor().id.value,
        w.handle.offset_start.unwrap_or(0),
        rows,
        k,
        elem,
    );
    let cached = cubek_weight_cache()
        .lock()
        .map_err(|_| Error::Internal("cubek weight cache poisoned".into()))?
        .get(&key)
        .cloned();
    let wt = match cached {
        Some(wt) => wt,
        None => {
            let dtype = match elem {
                ELEM_F32 => DType::F32,
                ELEM_F16 => DType::F16,
                _ => DType::BF16,
            };
            let need = rows * k * dtype.size();
            if (w.handle.size() as usize) < need {
                return Err(Error::Internal(format!(
                    "cubek plain GEMM: weight buffer {} < {need} bytes",
                    w.handle.size()
                )));
            }
            let wv = CubeTensor::new_contiguous(
                w.client.clone(),
                w.device.clone(),
                [rows, k].into(),
                w.handle.clone(),
                dtype,
            );
            let wt = BTensor::<2>::from_primitive::<CubeBackend>(wv)
                .cast(DType::F32)
                .transpose();
            let wt = into_contiguous(to_cube_f(wt, "cubek plain weight")?);
            cubek_weight_cache()
                .lock()
                .map_err(|_| Error::Internal("cubek weight cache poisoned".into()))?
                .insert(key, wt.clone());
            wt
        }
    };
    matmul(x, wt, None, MatmulStrategy::Autotune, DType::F32)
        .map_err(|e| Error::Internal(format!("cubek plain GEMM: {e:?}")))
}

/// Launch the GEMV (≤ 8 tokens) or the GEMM accumulating in `F`; returns `[tokens, rows]` f32.
fn launch<F: Float>(
    elem: u32,
    round: bool,
    w: &CubeTensor,
    x: &CubeTensor,
    rows: usize,
    k: usize,
    tokens: usize,
) -> Result<CubeTensor> {
    launch_gemv_or_gemm::<F>(elem, round, w, None, x, rows, k, tokens).map(|(out, _)| out)
}

/// [`launch`], and with `second = Some((w2, rows2))` (GEMV only, `tokens ≤ 8`) `w2` on the same
/// input in the same launch: returns `([tokens, rows], Some([tokens, rows2]))`.
#[allow(clippy::too_many_arguments)]
fn launch_gemv_or_gemm<F: Float>(
    elem: u32,
    round: bool,
    w: &CubeTensor,
    second: Option<(&CubeTensor, usize)>,
    x: &CubeTensor,
    rows1: usize,
    k: usize,
    tokens: usize,
) -> Result<(CubeTensor, Option<CubeTensor>)> {
    if second.is_some() && tokens > GEMV_MAX_TOKENS {
        return Err(Error::Internal(format!(
            "plain GEMV of two weights for {tokens} tokens (at most {GEMV_MAX_TOKENS})"
        )));
    }
    let (w2, rows) = match second {
        Some((w2, rows2)) => (w2, rows1 + rows2),
        None => (w, rows1),
    };
    let client = x.client.clone();
    u32_of(rows.saturating_mul(k), "weight elements")?;
    u32_of(tokens.saturating_mul(k), "activation elements")?;
    let out = kernel_output(
        client.clone(),
        x.device.clone(),
        [tokens, rows1].into(),
        DType::F32,
    );
    let out2 = second.map(|(_, rows2)| {
        kernel_output(
            client.clone(),
            x.device.clone(),
            [tokens, rows2].into(),
            DType::F32,
        )
    });
    plain_gemv_into::<F>(
        [w, w2, x],
        [&out, out2.as_ref().unwrap_or(&out)],
        elem,
        round,
        second.map(|(_, rows2)| rows2),
        [rows1, k, tokens],
    )?;
    Ok((out, out2))
}

/// M4-S8a, `q.plain_gemv`, a = `[elem, round, has_second, second.1, rows1, k, tokens]`
/// (`second.1` = `rows2`, 0 without a second weight); moved from [`launch_gemv_or_gemm`]
/// (`crates/konyok-quant/src/cube/plain.rs:1256–1385`): its GEMV branches, the
/// `plain_gemv_seg` one (`:1295–1318`, launch `:1300`, only when `second` is `None`, `F` is 4
/// bytes and `seg_ok`) and the `plain_gemv` one (`:1319–1350`, launch `:1332`), plus the `u32_of`
/// checks `:1274–1285` they read (`rows = rows1 + rows2`). `ins = [w, w2, x]` (`w2` = `w` when
/// `second` is `None`), `outs = [out, out2]` (`[tokens, rows1]`, `[tokens, rows2]` f32; `out2` =
/// `out` when `second` is `None`, then never written); `second = Some(rows2)`; `tokens ≤
/// GEMV_MAX_TOKENS` (the wrapper checks it). [`launch_gemv_or_gemm`] keeps its error for two
/// weights above 8 tokens, the allocations, and calls this for `tokens ≤ GEMV_MAX_TOKENS`, else
/// [`plain_gemm_into`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn plain_gemv_into<F: Float>(
    ins: [&CubeTensor; 3],
    outs: [&CubeTensor; 2],
    elem: u32,
    round: bool,
    second: Option<usize>,
    [rows1, k, tokens]: [usize; 3],
) -> Result<()> {
    let _t = konyok_backend::ltrace::scope(
        "q.plain_gemv",
        &[
            elem,
            u32::from(round),
            u32::from(second.is_some()),
            second.unwrap_or(0) as u32,
            rows1 as u32,
            k as u32,
            tokens as u32,
        ],
    );
    let [w, w2, x] = ins;
    let [out, out2] = outs;
    let client = x.client.clone();
    let max_units = units_per_cube(&client);
    let rows = rows1 + second.unwrap_or(0);
    let rows1_u = u32_of(rows1, "rows")?;
    let (rows_u, k_u) = (u32_of(rows, "rows")?, u32_of(k, "k")?);
    u32_of(rows.saturating_mul(k), "weight elements")?;
    u32_of(tokens.saturating_mul(k), "activation elements")?;
    if second.is_none()
        && tokens <= GEMV_MAX_TOKENS
        && std::mem::size_of::<F>() == 4
        && seg_ok(&client, mmvf_block_size(k))
    {
        let nthreads = mmvf_block_size(k);
        // SAFETY: as `plain_gemv` below (one cube of nthreads units per row, `r < rows` guarding
        unsafe {
            plain_gemv_seg::launch_unchecked(
                &client,
                grid(rows)?,
                CubeDim::new_1d(u32_of(nthreads, "units")?),
                w.clone().into_tensor_arg(),
                w.clone().into_tensor_arg(),
                x.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                rows_u,
                0,
                k_u,
                tokens,
                nthreads,
                elem,
                round,
                false,
            );
        }
    } else if tokens <= GEMV_MAX_TOKENS {
        let nthreads = mmvf_block_size(k);
        let units = u32_of(nthreads, "units")?.min(max_units);
        // SAFETY: one cube per row (`r < rows` guards the extra cubes of the 2-D grid); row r < rows1
        unsafe {
            plain_gemv::launch_unchecked::<F>(
                &client,
                grid(rows)?,
                CubeDim::new_1d(units),
                w.clone().into_tensor_arg(),
                w2.clone().into_tensor_arg(),
                x.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                out2.clone().into_tensor_arg(),
                rows_u,
                rows1_u,
                k_u,
                tokens,
                nthreads,
                elem,
                round,
                second.is_some(),
            );
        }
    } else {
        plain_gemm_into::<F>([w, x], [out], elem, round, [rows, k, tokens])?;
    }
    Ok(())
}

/// M4-S8b, `q.plain_gemm_cube`, a = `[elem, round, has_second, second.1, rows1, k, tokens]`
/// (always `has_second = 0`, `second.1 = 0`: the GEMM takes one weight); moved from
/// [`launch_gemv_or_gemm`] (`plain.rs:1256–1385`): its GEMM branches
/// (`tokens > GEMV_MAX_TOKENS`) in their order: `tensor_ops::plain_gemm` (`:1351–1357`,
/// Metal MSL; the call moves as is), `plain_gemm_reg` (`:1358–1360`), `plain_gemm`
/// (`:1361–1383`, `TILE`).
/// `ins = [w, x]`, `outs = [out]` (`[tokens, rows]` f32).
pub(crate) fn plain_gemm_into<F: Float>(
    ins: [&CubeTensor; 2],
    outs: [&CubeTensor; 1],
    elem: u32,
    round: bool,
    [rows, k, tokens]: [usize; 3],
) -> Result<()> {
    let _t = konyok_backend::ltrace::scope(
        "q.plain_gemm_cube",
        &[
            elem,
            u32::from(round),
            0,
            0,
            rows as u32,
            k as u32,
            tokens as u32,
        ],
    );
    let [w, x] = ins;
    let [out] = outs;
    let client = w.client.clone();
    let max_units = units_per_cube(&client);
    let (rows_u, k_u, tokens_u) = (
        u32_of(rows, "rows")?,
        u32_of(k, "k")?,
        u32_of(tokens, "tokens")?,
    );
    if !round
        && k.is_multiple_of(8)
        && std::mem::size_of::<F>() == 4
        && super::tensor_ops::runs_msl(&client)
        && !matches!(gemm_mode(), Some("tiled" | "tiled16" | "reg"))
    {
        super::tensor_ops::plain_gemm(
            &client,
            elem,
            &w.handle,
            &x.handle,
            &out.handle,
            rows,
            k,
            tokens,
        )?;
    } else if max_units >= 256 && gemm_mode() != Some("tiled16") {
        let count = CubeCount::Static(
            u32_of(tokens.div_ceil(64), "token tiles")?,
            u32_of(rows.div_ceil(64), "row tiles")?,
            1,
        );
        plain_gemm_reg::launch::<F>(
            &client,
            count,
            CubeDim::new_1d(256),
            w.clone().into_tensor_arg(),
            x.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            rows_u,
            k_u,
            tokens_u,
            elem,
            round,
        );
    } else {
        let tile = TILE;
        let count = CubeCount::Static(
            u32_of(tokens.div_ceil(tile), "token tiles")?,
            u32_of(rows.div_ceil(tile), "row tiles")?,
            1,
        );
        let dim = CubeDim::new_1d(((tile * tile) as u32).min(max_units));
        plain_gemm::launch::<F>(
            &client,
            count,
            dim,
            w.clone().into_tensor_arg(),
            x.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            rows_u,
            k_u,
            tokens_u,
            elem,
            round,
            tile,
        );
    }
    Ok(())
}

/// M4-S8c, `q.plain_two` (NEW launcher id; M4-J0 confirms: the `plain_gemv_seg` launch with
/// `two = true`, which `q.plain_gemv` with `has_second = 1` does not describe — that one is the
/// `plain_gemv` kernel), a = `[rows, rows2, k, tokens, elem, round]` (the kernel launch's
/// order); moved from [`launch_two_f32`] (`plain.rs:605–641`, launch `:621`;
/// `nthreads = mmvf_block_size(k)` inside). `ins = [w, w2, x]`, `outs = [out, out2]` (`[tokens,
/// rows]`, `[tokens, rows2]` f32). [`launch_two_f32`] keeps its `Ok(None)` checks (`tokens`,
/// `seg_ok`), the weight-size `u32_of`, the allocations, and returns `Some((out, out2))`.
pub(crate) fn plain_two_into(
    ins: [&CubeTensor; 3],
    outs: [&CubeTensor; 2],
    elem: u32,
    round: bool,
    [rows, rows2, k, tokens]: [usize; 4],
) -> Result<()> {
    let _t = konyok_backend::ltrace::scope(
        "q.plain_two",
        &[
            rows as u32,
            rows2 as u32,
            k as u32,
            tokens as u32,
            elem,
            u32::from(round),
        ],
    );
    let client = ins[0].client.clone();
    let nthreads = mmvf_block_size(k);
    // SAFETY: as `plain_gemv` per row: cube r < rows reads w rows r, cube r ≥ rows reads w2 row
    unsafe {
        plain_gemv_seg::launch_unchecked(
            &client,
            grid(rows + rows2)?,
            CubeDim::new_1d(u32_of(nthreads, "units")?),
            ins[0].clone().into_tensor_arg(),
            ins[1].clone().into_tensor_arg(),
            ins[2].clone().into_tensor_arg(),
            outs[0].clone().into_tensor_arg(),
            outs[1].clone().into_tensor_arg(),
            u32_of(rows, "rows")?,
            u32_of(rows2, "rows")?,
            u32_of(k, "k")?,
            tokens,
            nthreads,
            elem,
            round,
            true,
        );
    }
    Ok(())
}

#[cfg(test)]
#[path = "plain_s8_tests.rs"]
mod s8_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::QuantRegistry;
    use crate::matmul::ReferenceQMatmul;
    use burn::tensor::TensorData;
    use konyok_core::SharedBytes;

    fn cube_cpu() -> Option<burn::tensor::Device> {
        match konyok_backend::open(&"cpu".parse().ok()?) {
            Ok(d) => Some(d),
            Err(e) => {
                eprintln!("cube-cpu runtime not available: {e}");
                None
            }
        }
    }

    fn ctx(numerics: NumericsProfile) -> KernelCtx {
        KernelCtx {
            caps: konyok_backend::BackendCaps {
                cubecl_kernels: true,
                ..Default::default()
            },
            numerics,
        }
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn unit(&mut self) -> f32 {
            (self.next() % 20001) as f32 / 10000.0 - 1.0
        }
    }

    /// A random plain weight; values like bonsai's ssm_alpha/beta (|w| up to ~0.1, a few large).
    fn weight(rng: &mut Rng, id: &str, rows: usize, cols: usize) -> QWeight {
        let fmt = QuantRegistry::require(id).unwrap();
        let vals: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let v = 0.05 * rng.unit();
                if i % 97 == 0 { v * 20.0 } else { v }
            })
            .collect();
        let bytes: Vec<u8> = match id {
            "f16" => vals
                .iter()
                .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                .collect(),
            "bf16" => vals
                .iter()
                .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
                .collect(),
            _ => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        QWeight {
            name: format!("{id}-{rows}x{cols}"),
            format: fmt,
            rows,
            cols,
            host: SharedBytes::from_vec(bytes),
            device: None,
            ternary: false,
        }
    }

    fn xs(rng: &mut Rng, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let v = rng.unit();
                if i % 53 == 0 { v * 20.0 } else { v }
            })
            .collect()
    }

    fn run(
        dev: &burn::tensor::Device,
        w: &QWeight,
        x: &[f32],
        tokens: usize,
        accum: Option<Accum>,
    ) -> Vec<f32> {
        run_in(dev, w, x, tokens, accum, NumericsProfile::GgmlCuda)
    }

    fn run_in(
        dev: &burn::tensor::Device,
        w: &QWeight,
        x: &[f32],
        tokens: usize,
        accum: Option<Accum>,
        profile: NumericsProfile,
    ) -> Vec<f32> {
        let wp = CubePlainQMatmul.prepare(w.clone(), dev).unwrap();
        let xt = BTensor::<2>::from_data(TensorData::new(x.to_vec(), [tokens, w.cols]), dev);
        CubePlainQMatmul
            .matmul_with(&wp, xt, &ctx(profile), accum)
            .unwrap()
            .try_to_vec_as::<f32>()
            .unwrap()
    }

    fn dtype_of(id: &str) -> konyok_core::DType {
        match id {
            "bf16" => konyok_core::DType::BF16,
            "f16" => konyok_core::DType::F16,
            _ => konyok_core::DType::F32,
        }
    }

    /// Under GgmlCuda the kernels read the activation rounded to the weight's type (BF16 / F16),
    /// exactly as the host twin `round_plain_act` rounds it; under F32 they read it as is.
    #[test]
    fn activation_rounding_follows_the_profile() {
        let Some(dev) = cube_cpu() else { return };
        let mut rng = Rng(17);
        for id in ["bf16", "f16", "f32"] {
            for tokens in [2usize, 12] {
                let (rows, cols) = (6usize, 300usize);
                let w = weight(&mut rng, id, rows, cols);
                let mut x: Vec<f32> = (0..tokens * cols)
                    .map(|i| (i as f32 * 0.37).sin() * 1.7 + 1e-4)
                    .collect();
                x[3] = f32::from_bits(0x3F80_8000);
                x[5] = -0.0;
                let mut xq = x.clone();
                crate::act::round_plain_act(dtype_of(id), &mut xq);
                let wp = CubePlainQMatmul.prepare(w.clone(), &dev).unwrap();
                let go = |xs: &[f32], p: NumericsProfile| {
                    let xt =
                        BTensor::<2>::from_data(TensorData::new(xs.to_vec(), [tokens, cols]), &dev);
                    CubePlainQMatmul
                        .matmul_with(&wp, xt, &ctx(p), Some(Accum::F64))
                        .unwrap()
                        .try_to_vec_as::<f32>()
                        .unwrap()
                };
                let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
                assert_eq!(
                    bits(go(&x, NumericsProfile::GgmlCuda)),
                    bits(go(&xq, NumericsProfile::F32)),
                    "{id} t{tokens}"
                );
                if id != "f32" {
                    assert_ne!(
                        bits(go(&x, NumericsProfile::F32)),
                        bits(go(&xq, NumericsProfile::F32))
                    );
                }
            }
        }
    }

    #[test]
    fn block_size_is_mmvf_choice() {
        assert_eq!(mmvf_block_size(5120), 256);
        assert_eq!(mmvf_block_size(64), 32);
        assert_eq!(mmvf_block_size(100), 64);
        assert_eq!(mmvf_block_size(320), 160);
        assert_eq!(mmvf_block_size(2), 32);
    }

    /// The GEMV equals its host twin (mmvf order) bit for bit and the GEMM equals its twin, for
    /// both accumulators, on every plain format, 1..=8 and > 8 tokens, the bonsai alpha/beta
    /// shape, odd widths (an unpaired last column) and widths that select every warp count.
    #[test]
    fn kernels_are_exactly_their_documented_order() {
        let Some(dev) = cube_cpu() else { return };
        let mut rng = Rng(11);
        for id in ["bf16", "f16", "f32"] {
            for &(rows, cols, tokens) in &[
                (48usize, 5120usize, 1usize),
                (5, 5120, 3),
                (7, 100, 8),
                (3, 33, 2),
                (4, 320, 5),
                (19, 70, 9),
                (33, 5120, 21),
            ] {
                let w = weight(&mut rng, id, rows, cols);
                let x = xs(&mut rng, tokens * cols);
                let dense = crate::dense::decode_dense(&w).unwrap();
                let mut xq = x.clone();
                crate::act::round_plain_act(dtype_of(id), &mut xq);
                for accum in [Accum::F32, Accum::F64] {
                    let got = run(&dev, &w, &x, tokens, Some(accum));
                    for t in 0..tokens {
                        let xr = &xq[t * cols..(t + 1) * cols];
                        for r in 0..rows {
                            let wr = &dense[r * cols..(r + 1) * cols];
                            let bs = mmvf_block_size(cols);
                            let want = match (tokens <= GEMV_MAX_TOKENS, accum) {
                                (true, Accum::F32) => gemv_row::<f32>(wr, xr, bs),
                                (true, Accum::F64) => gemv_row::<f64>(wr, xr, bs),
                                (false, Accum::F32) => gemm_row::<f32>(wr, xr),
                                (false, Accum::F64) => gemm_row::<f64>(wr, xr),
                            };
                            let g = got[t * rows + r];
                            assert_eq!(
                                g.to_bits(),
                                want.to_bits(),
                                "{} {accum:?} t{t} r{r}: {g} vs {want}",
                                w.name
                            );
                        }
                    }
                }
            }
        }
    }

    /// Two weights on one input in one launch (`matmul_many_prepared`: a GDN layer's
    /// `ssm_beta` + `ssm_alpha`) equal the separate calls bit for bit, for both profiles that run
    /// the GEMV, on cube-cpu and (with the `cuda` feature) cuda:0; more than 8 tokens, three
    /// weights or mixed widths fall back to the separate calls.
    #[test]
    fn two_weights_in_one_launch_equal_separate_calls() {
        #[cfg(feature = "cuda")]
        let _ = konyok_core::link_plugins!(konyok_backend_cuda);
        let mut devs: Vec<burn::tensor::Device> = cube_cpu().into_iter().collect();
        if cfg!(feature = "cuda")
            && let Ok(d) = konyok_backend::open(&"cuda:0".parse().unwrap())
        {
            devs.push(d);
        }
        let mut rng = Rng(23);
        for dev in &devs {
            for id in ["bf16", "f32"] {
                for &(ra, rb, cols, tokens) in &[
                    (48usize, 48usize, 5120usize, 1usize),
                    (5, 9, 300, 3),
                    (7, 2, 33, 8),
                    (4, 6, 70, 12),
                ] {
                    let a = CubePlainQMatmul
                        .prepare(weight(&mut rng, id, ra, cols), dev)
                        .unwrap();
                    let b = CubePlainQMatmul
                        .prepare(weight(&mut rng, id, rb, cols), dev)
                        .unwrap();
                    let x = xs(&mut rng, tokens * cols);
                    for profile in [NumericsProfile::GgmlCuda, NumericsProfile::F32] {
                        let c = ctx(profile);
                        let xt = || {
                            BTensor::<2>::from_data(TensorData::new(x.clone(), [tokens, cols]), dev)
                        };
                        let bits = |t: BTensor<2>| {
                            t.try_to_vec_as::<f32>()
                                .unwrap()
                                .into_iter()
                                .map(f32::to_bits)
                                .collect::<Vec<_>>()
                        };
                        let both = CubePlainQMatmul
                            .matmul_many_prepared(&[(&a, None), (&b, None)], xt(), &c)
                            .unwrap();
                        assert_eq!(both.len(), 2);
                        let mut both = both.into_iter();
                        let (ya, yb) = (both.next().unwrap(), both.next().unwrap());
                        assert_eq!(ya.dims(), [tokens, ra]);
                        assert_eq!(yb.dims(), [tokens, rb]);
                        let what = format!("{dev:?} {id} {ra}+{rb}x{cols} t{tokens} {profile:?}");
                        assert_eq!(
                            bits(ya),
                            bits(CubePlainQMatmul.matmul(&a, xt(), &c).unwrap()),
                            "{what}: first"
                        );
                        assert_eq!(
                            bits(yb),
                            bits(CubePlainQMatmul.matmul(&b, xt(), &c).unwrap()),
                            "{what}: second"
                        );
                    }
                }
            }
        }
    }

    /// The same order check for the prefill GEMMs on a GPU runtime without f64 (`metal:0` when
    /// this build has it): F32 accumulation; GgmlCuda (rounded activations) on the tiled CubeCL
    /// kernel, F32 on the MSL kernel (`tensor_ops::plain_gemm`, K a multiple of 8) or the tiled
    /// one; K multiples of 32 or not — bit for bit `gemm_row::<f32>`.
    #[test]
    fn gpu_gemm_is_exactly_its_documented_order() {
        let Ok(dev) = konyok_backend::open(&"metal:0".parse().unwrap()) else {
            return;
        };
        let mut rng = Rng(13);
        for id in ["bf16", "f16", "f32"] {
            for &(rows, cols, tokens) in &[
                (48usize, 5120usize, 77usize),
                (19, 70, 9),
                (33, 100, 21),
                (300, 640, 40),
                (40, 336, 30),
            ] {
                let w = weight(&mut rng, id, rows, cols);
                let x = xs(&mut rng, tokens * cols);
                let dense = crate::dense::decode_dense(&w).unwrap();
                for profile in [NumericsProfile::GgmlCuda, NumericsProfile::F32] {
                    let mut xq = x.clone();
                    if profile == NumericsProfile::GgmlCuda {
                        crate::act::round_plain_act(dtype_of(id), &mut xq);
                    }
                    let got = run_in(&dev, &w, &x, tokens, Some(Accum::F32), profile);
                    for t in 0..tokens {
                        let xr = &xq[t * cols..(t + 1) * cols];
                        for r in 0..rows {
                            let want = gemm_row::<f32>(&dense[r * cols..(r + 1) * cols], xr);
                            let g = got[t * rows + r];
                            assert_eq!(
                                g.to_bits(),
                                want.to_bits(),
                                "{} {profile:?} t{t} r{r}: {g} vs {want}",
                                w.name
                            );
                        }
                    }
                }
            }
        }
    }

    /// The one-launch prefill GEMM of several plain weights (`tensor_ops::plain_gemm_many`, Metal)
    /// equals `gemm_row::<f32>` (the per-weight MSL kernel's order) bit for bit, per weight.
    #[test]
    fn gpu_gemm_many_is_exactly_its_documented_order() {
        let Ok(dev) = konyok_backend::open(&"metal:0".parse().unwrap()) else {
            return;
        };
        let mut rng = Rng(29);
        for id in ["bf16", "f16", "f32"] {
            for &(rows, cols, tokens) in &[
                (&[48usize, 48][..], 5120usize, 77usize),
                (&[48, 48][..], 5120, 512),
                (&[19, 7, 40][..], 104, 9),
                (&[33, 30][..], 336, 21),
                (&[5, 64, 3, 70][..], 640, 40),
            ] {
                let wsv: Vec<QWeight> = rows
                    .iter()
                    .map(|&r| weight(&mut rng, id, r, cols))
                    .collect();
                let x = xs(&mut rng, tokens * cols);
                let wp: Vec<QWeight> = wsv
                    .iter()
                    .map(|w| CubePlainQMatmul.prepare(w.clone(), &dev).unwrap())
                    .collect();
                let xt = BTensor::<2>::from_data(TensorData::new(x.clone(), [tokens, cols]), &dev);
                let refs: Vec<(&QWeight, Option<&BTensor<2>>)> =
                    wp.iter().map(|w| (w, None)).collect();
                let c = ctx(NumericsProfile::F32);
                assert!(
                    CubePlainQMatmul
                        .many_msl(&wp.iter().collect::<Vec<_>>(), &xt, &c)
                        .unwrap()
                        .is_some(),
                    "{id}: not taken"
                );
                let got = CubePlainQMatmul
                    .matmul_many_prepared(&refs, xt, &c)
                    .unwrap();
                for (w, g) in wsv.iter().zip(got) {
                    let g = g.try_to_vec_as::<f32>().unwrap();
                    let dense = crate::dense::decode_dense(w).unwrap();
                    for t in 0..tokens {
                        for r in 0..w.rows {
                            let want = gemm_row::<f32>(
                                &dense[r * cols..(r + 1) * cols],
                                &x[t * cols..(t + 1) * cols],
                            );
                            let v = g[t * w.rows + r];
                            assert_eq!(
                                v.to_bits(),
                                want.to_bits(),
                                "{} t{t} r{r}: {v} vs {want}",
                                w.name
                            );
                        }
                    }
                }
            }
        }
    }

    /// A vocab-sized prefill GEMM (Dory's 131072-row output projection, 37 tokens): the MSL
    /// kernel's 64-thread groups number 131072·37/64 = 75776, past wgpu's 65535 groups per grid
    /// dimension, so the launch splits them over x·y. Every output still equals `gemm_row`.
    #[test]
    fn gpu_gemm_over_65535_groups_splits_the_grid() {
        let Ok(dev) = konyok_backend::open(&"metal:0".parse().unwrap()) else {
            return;
        };
        let mut rng = Rng(29);
        let (rows, cols, tokens) = (131_072usize, 16usize, 37usize);
        assert!(rows * tokens / 64 > 65_535);
        let w = weight(&mut rng, "bf16", rows, cols);
        let x = xs(&mut rng, tokens * cols);
        let dense = crate::dense::decode_dense(&w).unwrap();
        let got = run_in(&dev, &w, &x, tokens, Some(Accum::F32), NumericsProfile::F32);
        assert_eq!(got.len(), rows * tokens);
        for t in 0..tokens {
            let xr = &x[t * cols..(t + 1) * cols];
            for r in 0..rows {
                let want = gemm_row::<f32>(&dense[r * cols..(r + 1) * cols], xr);
                let g = got[t * rows + r];
                assert_eq!(g.to_bits(), want.to_bits(), "t{t} r{r}: {g} vs {want}");
            }
        }
    }

    /// F64 (the default on cube-cpu and CUDA) equals the f64-accumulated reference, which is what
    /// the host kernel returned for these weights under GgmlCuda before this kernel existed, to
    /// the last bit on (almost) every output and within one ulp on all; F32 is within f32
    /// accumulation noise of it.
    #[test]
    fn close_to_the_reference() {
        let Some(dev) = cube_cpu() else { return };
        let flex = konyok_backend::open(&"flex".parse().unwrap()).unwrap();
        let mut rng = Rng(13);
        let (mut same, mut total) = (0usize, 0usize);
        for id in ["bf16", "f16", "f32"] {
            for &(rows, cols, tokens) in &[(48usize, 5120usize, 1usize), (48, 5120, 17)] {
                let w = weight(&mut rng, id, rows, cols);
                let x = xs(&mut rng, tokens * cols);
                let mut xq = x.clone();
                crate::act::round_plain_act(dtype_of(id), &mut xq);
                let xt = BTensor::<2>::from_data(TensorData::new(x.clone(), [tokens, cols]), &flex);
                let want = ReferenceQMatmul
                    .matmul(&w, xt, &ctx(NumericsProfile::GgmlCuda))
                    .unwrap()
                    .try_to_vec_as::<f32>()
                    .unwrap();
                let got = run(&dev, &w, &x, tokens, None);
                for (g, r) in got.iter().zip(&want) {
                    let ulps = (g.to_bits() as i64 - r.to_bits() as i64).abs();
                    assert!(ulps <= 1, "{id} f64: {g} vs {r}");
                    same += usize::from(ulps == 0);
                    total += 1;
                }
                let got = run(&dev, &w, &x, tokens, Some(Accum::F32));
                let dense = crate::dense::decode_dense(&w).unwrap();
                for (i, (g, r)) in got.iter().zip(&want).enumerate() {
                    let (t, row) = (i / rows, i % rows);
                    let s: f64 = (0..cols)
                        .map(|c| f64::from((dense[row * cols + c] * xq[t * cols + c]).abs()))
                        .sum();
                    let tol = 1e-6 + 1e-5 * f64::from(r.abs()) + 1e-6 * s;
                    assert!(
                        f64::from((g - r).abs()) <= tol,
                        "{id} f32: {g} vs {r} (tol {tol:e})"
                    );
                }
            }
        }
        assert!(
            same * 1000 >= total * 999,
            "f64: {same}/{total} bit-identical"
        );
    }

    /// Under GgmlCuda on a CubeCL device, a BF16/F16/F32 weight now gets this kernel (the
    /// `Linear` factory's choice: kernels that support the format, then `select`), not the host
    /// kernel; under GgmlCpu it never does; under F32 it outranks `qmatmul_dense` on a CubeCL
    /// device (7e6bf9c), and TorchF32 keeps `qmatmul_dense`.
    #[test]
    fn selection_for_plain_weights() {
        let pick = |id: &str, p: NumericsProfile, cubecl: bool| {
            let fmt = QuantRegistry::require(id).unwrap();
            let c = KernelCtx {
                caps: konyok_backend::BackendCaps {
                    cubecl_kernels: cubecl,
                    ..Default::default()
                },
                numerics: p,
            };
            let cands: Vec<&'static dyn QMatmulKernel> = QMatmulRegistry::all()
                .into_iter()
                .filter(|k| k.supports(fmt))
                .collect();
            konyok_ops::select(cands, &c, None).unwrap().id()
        };
        for id in ["bf16", "f16", "f32"] {
            assert_eq!(
                pick(id, NumericsProfile::GgmlCuda, true),
                CubePlainQMatmul::ID
            );
            assert_eq!(
                pick(id, NumericsProfile::GgmlCuda, false),
                "qmatmul_ggml_cpu"
            );
            assert_eq!(pick(id, NumericsProfile::GgmlCpu, true), "qmatmul_ggml_cpu");
            assert_eq!(pick(id, NumericsProfile::F32, true), CubePlainQMatmul::ID);
            assert_eq!(pick(id, NumericsProfile::F32, false), "qmatmul_dense");
            assert_eq!(pick(id, NumericsProfile::TorchF32, true), "qmatmul_dense");
        }
        assert!(!CubePlainQMatmul.supports(QuantRegistry::require("q8_0").unwrap()));
    }

    #[test]
    fn bad_inputs_are_errors() {
        let Some(dev) = cube_cpu() else { return };
        let mut w = weight(&mut Rng(1), "bf16", 2, 64);
        let x = BTensor::<2>::from_data(TensorData::new(vec![0.0f32; 65], [1, 65]), &dev);
        assert!(
            CubePlainQMatmul
                .matmul(&w, x, &ctx(NumericsProfile::GgmlCuda))
                .is_err()
        );
        let x = || BTensor::<2>::from_data(TensorData::new(vec![0.0f32; 64], [1, 64]), &dev);
        assert!(
            CubePlainQMatmul
                .matmul(&w, x(), &ctx(NumericsProfile::GgmlCpu))
                .is_err()
        );
        w.rows = 3;
        assert!(
            CubePlainQMatmul
                .matmul(&w, x(), &ctx(NumericsProfile::GgmlCuda))
                .is_err()
        );
        let q8 = QWeight {
            format: QuantRegistry::require("q8_0").unwrap(),
            ..weight(&mut Rng(2), "f32", 1, 32)
        };
        assert!(CubePlainQMatmul.prepare(q8, &dev).is_err());
    }

    /// `GgmlCuda` on `cuda:0` (skipped without it): the default prefill GEMM of few-row BF16 / F16
    /// weights (the skinny GEMM, compensated sum) stays within the conformance bound for plain
    /// weights of the f64 path, |Δ| ≤ 1e-6 + 1e-5·|ref| + 1e-6·Σ|w·x| with the activation rounded
    /// to the weight's type, and differs from its bits in at most 1 output in 1000; the decode
    /// GEMV, F32 weights, more rows and `quant.plain.gemm = exact` keep the f64 path's bits.
    /// Prints the worst `|Δ| / Σ|w·x|` and the count of outputs off the f64 bits per case.
    #[test]
    fn ggml_cuda_prefill_is_close_to_the_f64_path() {
        #[cfg(feature = "cuda")]
        let _ = konyok_core::link_plugins!(konyok_backend_cuda);
        let Ok(dev) = konyok_backend::open(&"cuda:0".parse().unwrap()) else {
            eprintln!("skipped: no cuda:0");
            return;
        };
        let mut rng = Rng(31);
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        for id in ["bf16", "f16", "f32"] {
            for &(rows, cols, tokens) in &[
                (48usize, 5120usize, 1usize),
                (48, 5120, 8),
                (48, 5120, 9),
                (48, 5120, 119),
                (48, 5120, 512),
                (37, 1000, 130),
                (256, 2048, 17),
                (300, 640, 40),
            ] {
                let w = weight(&mut rng, id, rows, cols);
                let x = xs(&mut rng, tokens * cols);
                let mut rounded = x.clone();
                crate::act::round_plain_act(dtype_of(id), &mut rounded);
                let dense = crate::dense::decode_dense(&w).unwrap();
                let exact = run(&dev, &w, &x, tokens, Some(Accum::F64));
                let got = run(&dev, &w, &x, tokens, None);
                let pinned = with_gemm("exact", || run(&dev, &w, &x, tokens, None));
                assert_eq!(bits(&pinned), bits(&exact), "{} t{tokens}: exact", w.name);
                let fast = id != "f32" && tokens > GEMV_MAX_TOKENS && rows <= crate::cube::skinny::MAX_ROWS;
                if !fast {
                    assert_eq!(bits(&got), bits(&exact), "{} t{tokens}: f64 path", w.name);
                    continue;
                }
                let (mut worst, mut off) = (0.0f64, 0usize);
                for (i, (g, r)) in got.iter().zip(&exact).enumerate() {
                    let (t, row) = (i / rows, i % rows);
                    let mag: f64 = (0..cols)
                        .map(|c| {
                            f64::from((dense[row * cols + c] * rounded[t * cols + c]).abs())
                        })
                        .sum();
                    let d = f64::from((g - r).abs());
                    worst = worst.max(d / mag.max(1e-30));
                    off += usize::from(g.to_bits() != r.to_bits());
                    let tol = 1e-6 + 1e-5 * f64::from(r.abs()) + 1e-6 * mag;
                    assert!(d <= tol, "{} t{tokens}: [{i}] {g} vs {r} (tol {tol:e})", w.name);
                }
                eprintln!(
                    "{} t{tokens}: worst {worst:.2e} of sum |w x|, {off} of {} outputs off the f64 bits",
                    w.name,
                    got.len()
                );
                assert!(off * 1000 <= got.len(), "{} t{tokens}: {off} off", w.name);
            }
        }
    }

    /// `KONYOK_PLAIN_GEMM=cubek` (the fast prefill mode, [`launch_cubek`]) stays within the half bound
    /// of the universal kernels (worst error ≤ 5e-4 of `Σ|w·x|` against the f64 sum) for every
    /// plain element type, on `cuda:0` (skipped without it: the mode is a CUDA measurement).
    #[test]
    fn cubek_gemm_is_within_the_half_bound() {
        #[cfg(feature = "cuda")]
        let _ = konyok_core::link_plugins!(konyok_backend_cuda);
        let Ok(dev) = konyok_backend::open(&"cuda:0".parse().unwrap()) else {
            eprintln!("skipped: no cuda:0");
            return;
        };
        let mut rng = Rng(5);
        for id in ["bf16", "f16", "f32"] {
            for &(rows, cols, tokens) in &[
                (48usize, 5120usize, 9usize),
                (96, 5120, 256),
                (37, 1000, 130),
            ] {
                let w = weight(&mut rng, id, rows, cols);
                let x = xs(&mut rng, tokens * cols);
                let dense = crate::dense::decode_dense(&w).unwrap();
                let wp = CubePlainQMatmul.prepare(w.clone(), &dev).unwrap();
                let words = into_contiguous(to_cube(wp.device.clone().unwrap(), "w").unwrap());
                let xt = BTensor::<2>::from_data(TensorData::new(x.clone(), [tokens, cols]), &dev);
                let xc = into_contiguous(to_cube_f(xt, "x").unwrap());
                let elem = elem_of(w.format).unwrap();
                let got = BTensor::<2>::from_primitive::<CubeBackend>(
                    launch_cubek(elem, &words, xc, rows, cols).unwrap(),
                )
                .try_to_vec_as::<f32>()
                .unwrap();
                let mut worst = 0.0f64;
                for t in 0..tokens {
                    for r in 0..rows {
                        let (mut s, mut a) = (0.0f64, 0.0f64);
                        for c in 0..cols {
                            let p = f64::from(dense[r * cols + c]) * f64::from(x[t * cols + c]);
                            s += p;
                            a += p.abs();
                        }
                        worst = worst.max((f64::from(got[t * rows + r]) - s).abs() / a.max(1e-30));
                    }
                }
                eprintln!("{id} {rows}x{cols} t{tokens}: worst {worst:.2e} of sum |w x|");
                assert!(worst <= 5e-4, "{id} {rows}x{cols} t{tokens}: {worst:e}");
            }
        }
    }

    /// CubeK (`cubek-matmul` through burn-cubecl's autotuned matmul) against this kernel on
    /// bonsai's plain projections (`ssm_alpha` / `ssm_beta`, `[48, 5120]` BF16, one launch of both
    /// = 96 rows at decode) and an lm-head-sized BF16 GEMV, on `KONYOK_BENCH_DEVICE` (default `cuda:0`):
    /// µs per call and the worst error against the f64-accumulated sum, absolute and relative to
    /// `Σ|w·x|` (the half bound of the universal kernels is 5e-4). A measurement, not a check.
    /// `KONYOK_BENCH_LMHEAD=1` adds the `[248320, 5120]` GEMV (5 GB of device memory).
    #[test]
    #[ignore]
    fn cubek_matmul_bench() {
        use burn_cubecl::kernel::matmul::{MatmulStrategy, matmul as cubek_matmul};
        #[cfg(feature = "cuda")]
        let _ = konyok_core::link_plugins!(konyok_backend_cuda);
        let spec = crate::knobs::bench::get()
            .device
            .clone()
            .unwrap_or_else(|| "cuda:0".into());
        let Ok(dev) = konyok_backend::open(&spec.parse().unwrap()) else {
            eprintln!("no {spec}");
            return;
        };
        let mut shapes = vec![
            (96usize, 5120usize, 1usize),
            (48, 5120, 1),
            (48, 5120, 256),
            (96, 5120, 256),
            (48, 5120, 512),
            (96, 5120, 512),
        ];
        if let Some(only) = crate::knobs::bench::get().rows.as_deref() {
            let only: usize = only.parse().unwrap();
            shapes.retain(|s| s.0 == only);
        }
        if crate::knobs::bench::get().lmhead {
            shapes.push((248_320, 5120, 1));
        }
        let iters_for =
            |rows: usize, tokens: usize| if rows * tokens > 1_000_000 { 20 } else { 200 };
        let mut rng = Rng(7);
        eprintln!("| shape (rows x k, t) | path | us/call | max abs err | max err / sum|wx| |");
        for (rows, cols, tokens) in shapes {
            let wb: Vec<half::bf16> = (0..rows * cols)
                .map(|i| {
                    let v = 0.05 * rng.unit();
                    half::bf16::from_f32(if i % 97 == 0 { v * 20.0 } else { v })
                })
                .collect();
            let x = xs(&mut rng, tokens * cols);
            let w = QWeight {
                name: format!("bf16-{rows}x{cols}"),
                format: QuantRegistry::require("bf16").unwrap(),
                rows,
                cols,
                host: SharedBytes::from_vec(wb.iter().flat_map(|v| v.to_le_bytes()).collect()),
                device: None,
                ternary: false,
            };
            let (refv, sabs): (Vec<f64>, Vec<f64>) = {
                use rayon::prelude::*;
                (0..tokens * rows)
                    .into_par_iter()
                    .map(|o| {
                        let (t, r) = (o / rows, o % rows);
                        let (mut s, mut a) = (0.0f64, 0.0f64);
                        for c in 0..cols {
                            let p =
                                f64::from(wb[r * cols + c].to_f32()) * f64::from(x[t * cols + c]);
                            s += p;
                            a += p.abs();
                        }
                        (s, a)
                    })
                    .unzip()
            };
            let err = |got: &[f32]| -> (f64, f64) {
                let mut worst = (0.0f64, 0.0f64);
                for (i, g) in got.iter().enumerate() {
                    let e = (f64::from(*g) - refv[i]).abs();
                    worst.0 = worst.0.max(e);
                    worst.1 = worst.1.max(e / sabs[i].max(1e-30));
                }
                worst
            };
            let iters = iters_for(rows, tokens);
            let time = |f: &dyn Fn() -> BTensor<2>| -> (f64, Vec<f32>) {
                for _ in 0..5 {
                    let _ = f().try_to_vec_as::<f32>().unwrap();
                }
                let t0 = std::time::Instant::now();
                let mut last = None;
                for _ in 0..iters {
                    last = Some(f());
                }
                let v = last.unwrap().try_to_vec_as::<f32>().unwrap();
                (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, v)
            };
            let label = format!("{rows}x{cols}, t{tokens}");
            let report = |path: &str, (us, got): (f64, Vec<f32>)| {
                let (a, r) = err(&got);
                eprintln!("| {label} | {path} | {us:.1} | {a:.2e} | {r:.2e} |");
            };
            let xt = BTensor::<2>::from_data(TensorData::new(x.clone(), [tokens, cols]), &dev);
            let wp = CubePlainQMatmul.prepare(w.clone(), &dev).unwrap();
            let f32ctx = ctx(NumericsProfile::F32);
            report(
                "ours plain f64",
                time(&|| {
                    CubePlainQMatmul
                        .matmul_with(&wp, xt.clone(), &f32ctx, Some(Accum::F64))
                        .unwrap()
                }),
            );
            if rows * tokens <= 1_000_000 {
                report(
                    "ours plain f32-acc",
                    time(&|| {
                        CubePlainQMatmul
                            .matmul_with(&wp, xt.clone(), &f32ctx, Some(Accum::F32))
                            .unwrap()
                    }),
                );
            }
            if tokens > GEMV_MAX_TOKENS {
                let words = into_contiguous(to_cube(wp.device.clone().unwrap(), "w").unwrap());
                report(
                    "default: cubek (f32 x f32, cached widened Wᵀ)",
                    time(&|| {
                        let xc = into_contiguous(to_cube_f(xt.clone(), "x").unwrap());
                        BTensor::<2>::from_primitive::<CubeBackend>(
                            launch_cubek(ELEM_BF16, &words, xc, rows, cols).unwrap(),
                        )
                    }),
                );
            }
            let wt_bf16 = {
                let mut t = vec![half::bf16::ZERO; rows * cols];
                for r in 0..rows {
                    for c in 0..cols {
                        t[c * rows + r] = wb[r * cols + c];
                    }
                }
                BTensor::<2>::from_data(TensorData::new(t, [cols, rows]), &dev)
            };
            let variants: Vec<(&str, DType, DType)> = if rows > 100_000 {
                vec![
                    ("cubek bf16 x bf16 -> f32", DType::BF16, DType::BF16),
                    ("cubek f16 x f16 -> f32", DType::F16, DType::F16),
                ]
            } else {
                vec![
                    ("cubek f32 x f32 -> f32", DType::F32, DType::F32),
                    ("cubek bf16 x bf16 -> f32", DType::BF16, DType::BF16),
                    ("cubek f16 x f16 -> f32", DType::F16, DType::F16),
                    ("cubek f32 x bf16 -> f32", DType::F32, DType::BF16),
                ]
            };
            for (path, xd, wd) in variants {
                let wt = if wd == DType::BF16 {
                    wt_bf16.clone()
                } else {
                    wt_bf16.clone().cast(wd)
                };
                for out_dtype in [DType::F32, xd] {
                    if out_dtype != DType::F32 && xd != wd {
                        continue;
                    }
                    let run = || -> BTensor<2> {
                        let xc = if xd == DType::F32 {
                            xt.clone()
                        } else {
                            xt.clone().cast(xd)
                        };
                        let l = to_cube_f(xc, "x").unwrap();
                        let r = to_cube_f(wt.clone(), "w").unwrap();
                        let out =
                            cubek_matmul(l, r, None, MatmulStrategy::Autotune, out_dtype).unwrap();
                        BTensor::<2>::from_primitive::<CubeBackend>(out).cast(DType::F32)
                    };
                    let path = if out_dtype == DType::F32 {
                        path.to_string()
                    } else {
                        path.replace("-> f32", &format!("-> {out_dtype:?}"))
                    };
                    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| time(&run))) {
                        Ok(r) => report(&path, r),
                        Err(_) => eprintln!("| {label} | {path} | unsupported (panicked) | | |"),
                    }
                    if out_dtype == xd {
                        break;
                    }
                }
            }
        }
    }

    /// CubeK's reductions (`cubek-reduce` through burn-cubecl's autotuned `sum_dim` / `argmax`)
    /// where the engine has the same semantics: the sum of squares of an RMSNorm (ours: the fused
    /// `konyok_ops::tensor::rms_norm`, one launch; CubeK: square, reduce, scale, weight) on bonsai's
    /// `[t, 5120]` rows, and greedy's argmax over the `[1, 248320]` logits (ours: the logits read
    /// back and scanned on the host, as `konyok bench` / the sampler do; CubeK: device argmax,
    /// one index read back). `KONYOK_BENCH_DEVICE` (default `cuda:0`). A measurement, not a check.
    #[test]
    #[ignore]
    fn cubek_reduce_bench() {
        #[cfg(feature = "cuda")]
        let _ = konyok_core::link_plugins!(konyok_backend_cuda);
        let spec = crate::knobs::bench::get()
            .device
            .clone()
            .unwrap_or_else(|| "cuda:0".into());
        let Ok(dev) = konyok_backend::open(&spec.parse().unwrap()) else {
            eprintln!("no {spec}");
            return;
        };
        let mut rng = Rng(11);
        let time = |iters: usize, f: &dyn Fn() -> Vec<f32>| -> (f64, Vec<f32>) {
            for _ in 0..5 {
                let _ = f();
            }
            let t0 = std::time::Instant::now();
            let mut v = Vec::new();
            for _ in 0..iters {
                v = f();
            }
            (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, v)
        };
        eprintln!("| op | shape | path | us/call | max rel err vs f64 |");
        let n = 5120usize;
        let w: Vec<f32> = (0..n).map(|_| 1.0 + 0.5 * rng.unit()).collect();
        let wt = BTensor::<1>::from_data(TensorData::new(w.clone(), [n]), &dev);
        for tokens in [1usize, 256, 512] {
            let x = xs(&mut rng, tokens * n);
            let xt = BTensor::<2>::from_data(TensorData::new(x.clone(), [tokens, n]), &dev);
            let eps = 1e-6f64;
            let reference: Vec<f64> = (0..tokens)
                .flat_map(|t| {
                    let row = &x[t * n..(t + 1) * n];
                    let ss: f64 = row.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
                    let sc = 1.0 / (ss / n as f64 + eps).sqrt();
                    row.iter()
                        .zip(&w)
                        .map(move |(v, wi)| f64::from(*v) * sc * f64::from(*wi))
                        .collect::<Vec<_>>()
                })
                .collect();
            let rel = |got: &[f32]| {
                got.iter()
                    .zip(&reference)
                    .map(|(g, r)| (f64::from(*g) - r).abs() / r.abs().max(1e-3))
                    .fold(0.0f64, f64::max)
            };
            let iters = 500;
            let dtime = |f: &dyn Fn() -> BTensor<2>| -> (f64, Vec<f32>) {
                for _ in 0..5 {
                    let _ = f().try_to_vec_as::<f32>().unwrap();
                }
                let t0 = std::time::Instant::now();
                let mut last = None;
                for _ in 0..iters {
                    last = Some(f());
                }
                let v = last.unwrap().try_to_vec_as::<f32>().unwrap();
                (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, v)
            };
            let (us, got) = dtime(&|| konyok_ops::tensor::rms_norm(xt.clone(), wt.clone(), eps));
            eprintln!(
                "| rms_norm | [{tokens}, {n}] | ours fused | {us:.1} | {:.2e} |",
                rel(&got)
            );
            let (us, got) = dtime(&|| {
                let ss = (xt.clone() * xt.clone()).sum_dim(1);
                let scale = (ss / n as f64 + eps).sqrt().recip();
                xt.clone() * scale * wt.clone().unsqueeze::<2>()
            });
            eprintln!(
                "| rms_norm | [{tokens}, {n}] | cubek sum_dim + burn ops | {us:.1} | {:.2e} |",
                rel(&got)
            );
        }
        let vocab = 248_320usize;
        let logits: Vec<f32> = (0..vocab).map(|_| 8.0 * rng.unit()).collect();
        let lt = BTensor::<2>::from_data(TensorData::new(logits.clone(), [1, vocab]), &dev);
        let host_best = logits
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |b, (i, &v)| {
                if v > b.1 { (i, v) } else { b }
            })
            .0;
        let (us, got) = time(500, &|| {
            let v = lt.clone().try_to_vec_as::<f32>().unwrap();
            let b = v
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |b, (i, &v)| {
                    if v > b.1 { (i, v) } else { b }
                })
                .0;
            vec![b as f32]
        });
        eprintln!(
            "| argmax | [1, {vocab}] | ours: read back + host scan | {us:.1} | idx ok: {} |",
            got[0] as usize == host_best
        );
        let (us, got) = time(500, &|| {
            let i = lt.clone().argmax(1);
            vec![
                i.into_data()
                    .convert::<i64>()
                    .try_into_vec::<i64>()
                    .unwrap()[0] as f32,
            ]
        });
        eprintln!(
            "| argmax | [1, {vocab}] | cubek argmax on device | {us:.1} | idx ok: {} |",
            got[0] as usize == host_best
        );
    }
}
