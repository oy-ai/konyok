// SPDX-License-Identifier: Apache-2.0

//! Fused CubeCL versions of core ops (compiled only with a cube runtime; one source for every GPU
//! and the CPU-LLVM runtime). [`crate::tensor`] routes to them on CubeCL devices (not under
//! autodiff: the composition stays the differentiable path):
//!
//! * [`rms_norm`]: one cube per row — shared-memory sum of squares, then `x·scale·w` in the same
//!   kernel (the composition launches five kernels and two reductions);
//! * [`fwht`]: one cube per Hadamard block — the block in shared memory, `scale` first, then the
//!   `log2(block)` butterfly passes with a barrier between them (ggml's op order, so bit-exact
//!   with [`crate::hadamard::fwht_blocks`]); the composition needs `2·log2(block)` cat/reshape passes.

use burn::backend::tensor::{FloatTensor, IntTensor};
use burn::backend::{Backend, Dispatch, DispatchDevice, backend_extension};
use burn::tensor::{Device, Tensor};
use konyok_backend::burn_cubecl::{self, CubeBackend, tensor::CubeTensor};
use konyok_backend::cubecl;

/// The Hadamard epilogue of the producer kernels (`block = 4 · units`, unit `t` holding elements
/// `4t .. 4t + 4` already signed and scaled), for producer + Hadamard kernels in other crates.
pub use kernel::fwht4;

/// [`fwht4`] for `block = 4 · units · reps` (`reps` virtual units per unit: `t + j · units`), and
/// the SiLU of the SwiGLU kernels, for producer + Hadamard epilogues in other crates (a GEMV cube
/// of 128 units finishing a 1024-block).
pub use kernel::{fwht_runs, fwht4d, round_store, silu_f};

/// Whether `device` runs the CubeCL kernels here (a CubeCL device without autodiff).
pub fn is_cube(device: &Device) -> bool {
    matches!(device.as_dispatch(), DispatchDevice::Cube(_))
}

/// Whether F16 KV pools are stored as f16 on this device (`KONYOK_KV_POOL=f16|f32`; default on
/// Vulkan, `wgpu<spirv>`, and Metal, `wgpu<msl>`, whose MSL attention kernels read half pools):
/// the pools hold f16-representable values either way (the storage
/// rounding is applied on write), so the attention reads the same values at half the bytes.
pub fn half_kv_pool(device: &Device) -> bool {
    if !is_cube(device) {
        return false;
    }
    match konyok_config::section::<konyok_config::fixed::Cache>()
        .kv_pool
        .as_str()
    {
        "f16" => return true,
        "f32" => return false,
        _ => {}
    }
    burn::tensor::Tensor::<1>::zeros([1], device)
        .try_into_primitive::<CubeBackend>()
        .is_ok_and(|t| matches!(t.client.name(), "wgpu<spirv>" | "wgpu<msl>"))
}

#[allow(clippy::collapsible_if, clippy::manual_checked_ops)]
mod kernel {
    use super::cubecl;
    use crate::unit_threads::logical_threads;
    use cubecl::prelude::*;
    use half::{bf16, f16};

    /// One cube per row of `n`; `x`, `w`, `out` contiguous.
    #[konyok_kernel::konyok_kernel(
        problem = super::RmsNormProblem,
        reference = super::rms_norm_reference,
        tol = order(2.0),
        formats = [f32],
        shapes = [(1, 1, 1), (3, 100, 1), (7, 128, 1), (2, 4096, 1), (5, 5120, 1)],
        knobs(threads = [32, 64, 128, 256, 512, 1024]),
        bench = "norm/rms_norm",
        bench_shapes = [
            ("qwen3-8b.decode", 1, 4096, 1),
            ("qwen3-8b.prefill", 512, 4096, 1),
            ("qwen3-8b.head_norm", 4096, 128, 1),
            ("bonsai-27b.prefill", 512, 5120, 1),
        ],
    )]
    #[cube(launch)]
    pub fn rms_norm_kernel(
        x: &Tensor<f32>,
        w: &Tensor<f32>,
        out: &mut Tensor<f32>,
        n_cols: u32,
        inv_n: f32,
        eps: f32,
        cubes: u32,
        #[comptime] threads: usize,
        #[comptime] units: usize,
    ) {
        if CUBE_POS >= cubes as usize {
            terminate!();
        }
        let row = CUBE_POS;
        let t = UNIT_POS as usize;
        let n = n_cols as usize;
        let base = row * n;
        let mut partial = Shared::new_slice(threads);
        for thread in logical_threads(t, threads, units) {
            let mut acc = f32::new(0.0_f32);
            let mut i = thread;
            while i < n {
                let v = x[base + i];
                acc += v * v;
                i += threads;
            }
            partial[thread] = acc;
        }
        sync_cube();
        let mut total = f32::new(0.0_f32);
        #[unroll]
        for k in 0..threads {
            total += partial[k];
        }
        let mean = total * inv_n;
        let scale = f32::new(1.0_f32) / (mean + eps).sqrt();
        let mut i = t;
        while i < n {
            out[base + i] = x[base + i] * scale * w[i];
            i += units;
        }
    }

    /// One cube per row of `n`: torch LayerNorm `(x − mean) · rstd · w (+ b)` with the biased
    /// variance. The mean and the variance are each [`rms_norm_kernel`]'s reduction (`threads`
    /// strided partial sums added in order by every unit; `units` ≤ `threads` run them in turn),
    /// so the bits are the same on every runtime. `b` is unread unless `has_b`.
    #[cube(launch)]
    pub fn layer_norm_kernel(
        x: &Tensor<f32>,
        w: &Tensor<f32>,
        b: &Tensor<f32>,
        out: &mut Tensor<f32>,
        n_cols: u32,
        inv_n: f32,
        eps: f32,
        cubes: u32,
        #[comptime] has_b: bool,
        #[comptime] threads: usize,
        #[comptime] units: usize,
    ) {
        if CUBE_POS >= cubes as usize {
            terminate!();
        }
        let t = UNIT_POS as usize;
        let n = n_cols as usize;
        let base = CUBE_POS * n;
        let mut partial = Shared::new_slice(threads);
        let mut q = t;
        while q < threads {
            let mut acc = f32::new(0.0_f32);
            let mut i = q;
            while i < n {
                acc += x[base + i];
                i += threads;
            }
            partial[q] = acc;
            q += units;
        }
        sync_cube();
        let mut total = f32::new(0.0_f32);
        #[unroll]
        for k in 0..threads {
            total += partial[k];
        }
        let mean = total * inv_n;
        sync_cube();
        let mut q2 = t;
        while q2 < threads {
            let mut acc = f32::new(0.0_f32);
            let mut i = q2;
            while i < n {
                let c = x[base + i] - mean;
                acc += c * c;
                i += threads;
            }
            partial[q2] = acc;
            q2 += units;
        }
        sync_cube();
        let mut sq = f32::new(0.0_f32);
        #[unroll]
        for k in 0..threads {
            sq += partial[k];
        }
        let rstd = f32::new(1.0_f32) / (sq * inv_n + eps).sqrt();
        let mut i = t;
        while i < n {
            let mut y = (x[base + i] - mean) * rstd * w[i];
            if has_b {
                y += b[i];
            }
            out[base + i] = y;
            i += units;
        }
    }

    /// One cube per block of `block` contiguous values.
    #[cube(launch)]
    pub fn fwht_kernel(
        x: &Tensor<f32>,
        out: &mut Tensor<f32>,
        scale: f32,
        cubes: u32,
        #[comptime] block: usize,
        #[comptime] threads: usize,
    ) {
        if CUBE_POS >= cubes as usize {
            terminate!();
        }
        let base = CUBE_POS * block;
        let t = UNIT_POS as usize;
        let mut sh = Shared::new_slice(block);
        let mut i = t;
        while i < block {
            sh[i] = x[base + i] * scale;
            i += threads;
        }
        sync_cube();
        fwht_runs(&mut sh, t, block, block, threads);
        let mut i = t;
        while i < block {
            out[base + i] = sh[i];
            i += threads;
        }
    }

    /// The unnormalised in-place FWHT of every run of `n` values in `sh[..tile]` (`n` a power of
    /// two dividing `tile`), by `threads` units (`t` this one's index): pass `len` = 1, 2, .. `n/2`
    /// pairs `(u, u + len)` with `u = (p / len)·2·len + p % len` for butterfly `p < tile/2`, a
    /// barrier after each pass (also the last: the result is visible to every unit on return).
    #[cube]
    pub fn fwht_runs(
        sh: &mut Shared<[f32]>,
        t: usize,
        #[comptime] n: usize,
        #[comptime] tile: usize,
        #[comptime] threads: usize,
    ) {
        let mut len = 1usize;
        while len < n {
            let mut p = t;
            while p < tile / 2 {
                let u = (p / len) * 2 * len + p % len;
                let a = sh[u];
                let b = sh[u + len];
                sh[u] = a + b;
                sh[u + len] = a - b;
                p += threads;
            }
            sync_cube();
            len *= 2;
        }
    }

    /// ggml CUDA's SiLU: `x / (1 + expf(−x))` (`ggml-cuda/unary.cu` `op_silu`).
    #[cube]
    pub fn silu_f(x: f32) -> f32 {
        x / (f32::new(1.0_f32) + (-x).exp())
    }

    /// `partial_sum` starts over for the next logical thread of a unit that runs several.
    #[cube]
    fn restart_partial_sum(
        partial_sum: &mut f32,
        #[comptime] threads: usize,
        #[comptime] units: usize,
    ) {
        if units < threads {
            *partial_sum = f32::new(0.0_f32);
        }
    }

    /// Stores the `partial_sum` of logical thread `thread` when its unit runs several.
    #[cube]
    fn store_partial_sum(
        partial: &mut Shared<[f32]>,
        thread: usize,
        partial_sum: f32,
        #[comptime] threads: usize,
        #[comptime] units: usize,
    ) {
        if units < threads {
            partial[thread] = partial_sum;
        }
    }

    /// The sum of the partial sums of `threads` logical threads, in their order: from `partial`,
    /// where a unit per thread first stores its `partial_sum`. With `pw` > 0 (a unit per thread
    /// only) the `plane_sum` of each plane of `pw` units, then the plane sums in order.
    #[cube]
    fn thread_total(
        partial: &mut Shared<[f32]>,
        partial_sum: f32,
        unit: usize,
        #[comptime] threads: usize,
        #[comptime] units: usize,
        #[comptime] pw: usize,
    ) -> f32 {
        let mut total = f32::new(0.0_f32);
        if pw > 0 {
            let plane = plane_sum(partial_sum);
            if UNIT_POS_PLANE == 0 {
                partial[unit / pw] = plane;
            }
            sync_cube();
            #[unroll]
            for k in 0..threads / pw {
                total += partial[k];
            }
        } else {
            if units == threads {
                partial[unit] = partial_sum;
            }
            sync_cube();
            #[unroll]
            for k in 0..threads {
                total += partial[k];
            }
        }
        total
    }

    /// One cube per row of `n`: the nGPT residual `y = norm(a + (norm(f) − a) · α)` with
    /// `a = norm(x)`, `norm(v) = v · (1/sqrt(mean(v²) + eps)) · w`, and with `renorm` one more
    /// `norm(y)`. Every norm is [`rms_norm_kernel`]'s reduction (same units, same order), and the
    /// lerp is burn's op order (`b − a`, `· α`, `a +`). With `pw` > 0 (the plane width) each
    /// sum is a `plane_sum` per plane, then the `threads / pw` plane sums in order (the reduction
    /// the unrolled `threads`-term sum spends most of the kernel on: 1.0 → 0.2 ms per Dory row
    /// block on the M6); `pw` 0 is [`rms_norm_kernel`]'s own reduction (bit-identical norms).
    #[cube(launch)]
    pub fn ngpt_residual_kernel(
        x: &Tensor<f32>,
        f: &Tensor<f32>,
        alpha: &Tensor<f32>,
        w: &Tensor<f32>,
        out: &mut Tensor<f32>,
        n_cols: u32,
        inv_n: f32,
        eps: f32,
        cubes: u32,
        #[comptime] renorm: bool,
        #[comptime] threads: usize,
        #[comptime] units: usize,
        #[comptime] pw: usize,
    ) {
        if CUBE_POS >= cubes as usize {
            terminate!();
        }
        let row = CUBE_POS;
        let t = UNIT_POS as usize;
        let n = n_cols as usize;
        let base = row * n;
        let one = f32::new(1.0_f32);
        let mut pa = Shared::new_slice(threads);
        let mut pb = Shared::new_slice(threads);
        let mut sa = f32::new(0.0_f32);
        let mut sb = f32::new(0.0_f32);
        for thread in logical_threads(t, threads, units) {
            restart_partial_sum(&mut sa, threads, units);
            restart_partial_sum(&mut sb, threads, units);
            let mut i = thread;
            while i < n {
                let va = x[base + i];
                sa += va * va;
                let vb = f[base + i];
                sb += vb * vb;
                i += threads;
            }
            store_partial_sum(&mut pa, thread, sa, threads, units);
            store_partial_sum(&mut pb, thread, sb, threads, units);
        }
        let ta = thread_total(&mut pa, sa, t, threads, units, pw);
        let tb = thread_total(&mut pb, sb, t, threads, units, pw);
        let ka = one / (ta * inv_n + eps).sqrt();
        let kb = one / (tb * inv_n + eps).sqrt();
        sync_cube();
        let mut sy = f32::new(0.0_f32);
        for thread in logical_threads(t, threads, units) {
            restart_partial_sum(&mut sy, threads, units);
            let mut i = thread;
            while i < n {
                let a = x[base + i] * ka * w[i];
                let b = f[base + i] * kb * w[i];
                let y = a + (b - a) * alpha[i];
                out[base + i] = y;
                sy += y * y;
                i += threads;
            }
            store_partial_sum(&mut pa, thread, sy, threads, units);
        }
        let ty = thread_total(&mut pa, sy, t, threads, units, pw);
        let ky = one / (ty * inv_n + eps).sqrt();
        if renorm {
            sync_cube();
            let mut sz = f32::new(0.0_f32);
            for thread in logical_threads(t, threads, units) {
                restart_partial_sum(&mut sz, threads, units);
                let mut i = thread;
                while i < n {
                    let z = out[base + i] * ky * w[i];
                    out[base + i] = z;
                    sz += z * z;
                    i += threads;
                }
                store_partial_sum(&mut pa, thread, sz, threads, units);
            }
            let last_total = thread_total(&mut pa, sz, t, threads, units, pw);
            let last_scale = one / (last_total * inv_n + eps).sqrt();
            let mut i = t;
            while i < n {
                out[base + i] = out[base + i] * last_scale * w[i];
                i += units;
            }
        } else {
            let mut i = t;
            while i < n {
                out[base + i] = out[base + i] * ky * w[i];
                i += units;
            }
        }
    }

    /// One cube per row of `n`: `norm(act(g · gs) · (u [· us]))` with `act` SiLU (`act` 0) or
    /// sigmoid (1, `1/(1 + exp(−x))`), `gs`, `us`, `w` per column, and `norm` the
    /// [`rms_norm_kernel`] reduction (nGPT's MLP and gated attention output).
    #[cube(launch)]
    pub fn glu_norm_kernel(
        g: &Tensor<f32>,
        gs: &Tensor<f32>,
        u: &Tensor<f32>,
        us: &Tensor<f32>,
        w: &Tensor<f32>,
        out: &mut Tensor<f32>,
        n_cols: u32,
        inv_n: f32,
        eps: f32,
        cubes: u32,
        #[comptime] act: u32,
        #[comptime] has_us: bool,
        #[comptime] threads: usize,
        #[comptime] units: usize,
        #[comptime] pw: usize,
    ) {
        if CUBE_POS >= cubes as usize {
            terminate!();
        }
        let row = CUBE_POS;
        let t = UNIT_POS as usize;
        let n = n_cols as usize;
        let base = row * n;
        let one = f32::new(1.0_f32);
        let mut partial = Shared::new_slice(threads);
        let mut acc = f32::new(0.0_f32);
        for thread in logical_threads(t, threads, units) {
            restart_partial_sum(&mut acc, threads, units);
            let mut i = thread;
            while i < n {
                let gate = g[base + i] * gs[i];
                let a = if act == 0 {
                    silu_f(gate)
                } else {
                    one / (one + (-gate).exp())
                };
                let mut uv = u[base + i];
                if has_us {
                    uv *= us[i];
                }
                let v = a * uv;
                out[base + i] = v;
                acc += v * v;
                i += threads;
            }
            store_partial_sum(&mut partial, thread, acc, threads, units);
        }
        let total = thread_total(&mut partial, acc, t, threads, units, pw);
        let scale = one / (total * inv_n + eps).sqrt();
        let mut i = t;
        while i < n {
            out[base + i] = out[base + i] * scale * w[i];
            i += units;
        }
    }

    /// `silu(g) · u` element-wise (ggml CUDA `swiglu`: `silu(x) · g`).
    #[cube(launch)]
    pub fn swiglu_kernel(g: &Tensor<f32>, u: &Tensor<f32>, out: &mut Tensor<f32>, n: u32) {
        let i = ABSOLUTE_POS;
        if i >= n as usize {
            terminate!();
        }
        out[i] = silu_f(g[i]) * u[i];
    }

    /// `a · sigmoid(g)` with `sigmoid = 1/(1 + expf(−x))` (ggml CUDA `op_sigmoid`, then `mul`).
    /// Element `i` of `a` (rows of `width`) reads `g[(i / width) · g_stride + g_off + i % width]`,
    /// so a gate interleaved with another tensor is read in place.
    #[cube(launch)]
    pub fn sigmoid_gate_kernel(
        a: &Tensor<f32>,
        g: &Tensor<f32>,
        out: &mut Tensor<f32>,
        n: u32,
        width: u32,
        g_stride: u32,
        g_off: u32,
    ) {
        let i = ABSOLUTE_POS;
        if i >= n as usize {
            terminate!();
        }
        let w = width as usize;
        let gi = (i / w) * g_stride as usize + g_off as usize + i % w;
        let one = f32::new(1.0_f32);
        out[i] = a[i] * (one / (one + (-g[gi]).exp()));
    }

    /// One cube per row of `n`: `silu(z) · (x · scale · w)` — the fused rms_norm (same reduction
    /// as [`rms_norm_kernel`]) followed by `swiglu(z, normed)`.
    #[cube(launch)]
    pub fn rms_norm_gated_kernel(
        x: &Tensor<f32>,
        w: &Tensor<f32>,
        z: &Tensor<f32>,
        out: &mut Tensor<f32>,
        n_cols: u32,
        inv_n: f32,
        eps: f32,
        cubes: u32,
        #[comptime] threads: usize,
        #[comptime] units: usize,
    ) {
        if CUBE_POS >= cubes as usize {
            terminate!();
        }
        let row = CUBE_POS;
        let t = UNIT_POS as usize;
        let n = n_cols as usize;
        let base = row * n;
        let mut partial = Shared::new_slice(threads);
        for thread in logical_threads(t, threads, units) {
            let mut sum = f32::new(0.0_f32);
            let mut i = thread;
            while i < n {
                let v = x[base + i];
                sum += v * v;
                i += threads;
            }
            partial[thread] = sum;
        }
        sync_cube();
        let mut total = f32::new(0.0_f32);
        #[unroll]
        for k in 0..threads {
            total += partial[k];
        }
        let mean = total * inv_n;
        let scale = f32::new(1.0_f32) / (mean + eps).sqrt();
        let mut i = t;
        while i < n {
            let normed = x[base + i] * scale * w[i];
            out[base + i] = silu_f(z[base + i]) * normed;
            i += units;
        }
    }

    /// GDN after the short conv: `conv [tokens, (2·nk + nv)·d]` → SiLU, then q (`nk` heads) and k
    /// (`nk` heads) L2-normalised per head (`x · 1/max(√Σx², eps)`), v (`nv` heads) as is, each into
    /// its own contiguous `[tokens, heads, d]` output. One cube per `(token, head slot)`.
    #[cube(launch)]
    pub fn gdn_qkv_kernel(
        conv: &Tensor<f32>,
        q: &mut Tensor<f32>,
        k: &mut Tensor<f32>,
        v: &mut Tensor<f32>,
        n_k: u32,
        n_v: u32,
        eps: f32,
        cubes: u32,
        #[comptime] d: usize,
        #[comptime] threads: usize,
        #[comptime] units: usize,
    ) {
        if CUBE_POS >= cubes as usize {
            terminate!();
        }
        let nk = n_k as usize;
        let nv = n_v as usize;
        let slots = 2 * nk + nv;
        let tok = CUBE_POS / slots;
        let s = CUBE_POS % slots;
        let t = UNIT_POS as usize;
        let src = (tok * slots + s) * d;
        let mut vals = Shared::new_slice(d);
        let mut partial = Shared::new_slice(threads);
        for thread in logical_threads(t, threads, units) {
            let mut sum = f32::new(0.0_f32);
            let mut i = thread;
            while i < d {
                let y = silu_f(conv[src + i]);
                vals[i] = y;
                sum += y * y;
                i += threads;
            }
            partial[thread] = sum;
        }
        sync_cube();
        if s < 2 * nk {
            let mut total = f32::new(0.0_f32);
            for j in 0..threads {
                total += partial[j];
            }
            let mut norm = total.sqrt();
            if norm < eps {
                norm = eps;
            }
            let inv = f32::new(1.0_f32) / norm;
            let mut i = t;
            if s < nk {
                let dst = (tok * nk + s) * d;
                while i < d {
                    q[dst + i] = vals[i] * inv;
                    i += units;
                }
            } else {
                let dst = (tok * nk + s - nk) * d;
                while i < d {
                    k[dst + i] = vals[i] * inv;
                    i += units;
                }
            }
        } else {
            let dst = (tok * nv + s - 2 * nk) * d;
            let mut i = t;
            while i < d {
                v[dst + i] = vals[i];
                i += units;
            }
        }
    }

    /// The whole Hadamard input transform of one `block` of one row (`x`, `out`: `[rows, n]`), one
    /// cube per block, in `konyok_graph::transform::apply_host`'s order. Forward: the grouped
    /// permutation (`rep > 1`: grouped position `p = i + hd·(j + rep·k)` reads tiled `i + hd·(k + nk·j)`),
    /// the signs (by grouped position), then [`fwht_kernel`]'s scale-first butterflies. Inverse
    /// (after an embedding lookup): the butterflies first, then the signs; no permutation.
    #[cube(launch)]
    pub fn hadamard_kernel(
        x: &Tensor<f32>,
        signs: &Tensor<f32>,
        out: &mut Tensor<f32>,
        n_cols: u32,
        hd: u32,
        nk: u32,
        rep: u32,
        has_signs: u32,
        scale: f32,
        cubes: u32,
        #[comptime] block: usize,
        #[comptime] threads: usize,
        #[comptime] inverse: bool,
    ) {
        if CUBE_POS >= cubes as usize {
            terminate!();
        }
        let n = n_cols as usize;
        let per_row = n / block;
        let row = CUBE_POS / per_row;
        let col0 = (CUBE_POS % per_row) * block;
        let t = UNIT_POS as usize;
        let hd = hd as usize;
        let nk = nk as usize;
        let rep = rep as usize;
        let mut sh = Shared::new_slice(block);
        let mut i = t;
        while i < block {
            let p = col0 + i;
            if inverse {
                sh[i] = x[row * n + p] * scale;
            } else {
                let mut src = p;
                if rep > 1 {
                    let e = p % hd;
                    let jk = p / hd;
                    let j = jk % rep;
                    let kk = jk / rep;
                    src = e + hd * (kk + nk * j);
                }
                let mut v = x[row * n + src];
                if has_signs == 1 {
                    v *= signs[p];
                }
                sh[i] = v * scale;
            }
            i += threads;
        }
        sync_cube();
        fwht_runs(&mut sh, t, block, block, threads);
        let mut i = t;
        while i < block {
            let mut v = sh[i];
            if inverse {
                if has_signs == 1 {
                    v *= signs[col0 + i];
                }
            }
            out[row * n + col0 + i] = v;
            i += threads;
        }
    }

    /// The butterflies of widths `l` and `2l` on the four values at offsets `0, l, 2l, 3l` (a
    /// closed group under both passes, so doing both here equals the two passes of the network).
    #[cube]
    pub fn bfly4(v: &mut Array<f32>) {
        let a0 = v[0] + v[1];
        let a1 = v[0] - v[1];
        let a2 = v[2] + v[3];
        let a3 = v[2] - v[3];
        v[0] = a0 + a2;
        v[2] = a0 - a2;
        v[1] = a1 + a3;
        v[3] = a1 - a3;
    }

    /// The normalised FWHT of one block (`block = 4 · threads`, a power of 4) whose unit `t` holds
    /// the already signed and scaled values of elements `4t + k` in `v`, written to `out[o ..
    /// o + block]`. Rounds of two passes: widths 1, 2 in registers, then `(4, 8), (16, 32), …`
    /// through shared memory `sh` (`block`), two barriers per round.
    #[cube]
    pub fn fwht4(
        sh: &mut Shared<[f32]>,
        v: &mut Array<f32>,
        out: &mut Tensor<f32>,
        o: usize,
        t: usize,
        #[comptime] block: usize,
    ) {
        bfly4(v);
        let mut l = 4usize;
        let mut idx0 = 4 * t;
        let mut step = 1usize;
        while l < block {
            #[unroll]
            for k in 0..4 {
                sh[idx0 + k * step] = v[k];
            }
            sync_cube();
            idx0 = (t / l) * 4 * l + t % l;
            step = l;
            #[unroll]
            for k in 0..4 {
                v[k] = sh[idx0 + k * step];
            }
            bfly4(v);
            sync_cube();
            l *= 4;
        }
        #[unroll]
        for k in 0..4 {
            out[o + idx0 + k * step] = v[k];
        }
    }

    /// [`fwht4`] with two shared buffers (`sh`, `sh2`, `block` each) used in turn by the rounds:
    /// a round writes the buffer the previous round did not read, so one barrier per round
    /// instead of two. The same butterflies on the same values in the same order (same bits).
    #[cube]
    pub fn fwht4d(
        sh: &mut Shared<[f32]>,
        sh2: &mut Shared<[f32]>,
        v: &mut Array<f32>,
        out: &mut Tensor<f32>,
        o: usize,
        t: usize,
        #[comptime] block: usize,
    ) {
        butterfly_store::<f32>(sh, sh2, v, out, o, t, block);
    }

    /// [`fwht4d`] writing the block as `F`: f16 rounds to nearest even (as `konyok_quant`'s
    /// `konyok_to_half`), the producers' transformed output for a half-activation prefill GEMM;
    /// for f32 the cast is the identity.
    #[cube]
    pub fn butterfly_store<F: Float>(
        sh: &mut Shared<[f32]>,
        spare: &mut Shared<[f32]>,
        v: &mut Array<f32>,
        out: &mut Tensor<F>,
        o: usize,
        t: usize,
        #[comptime] block: usize,
    ) {
        bfly4(v);
        let mut l = 4usize;
        let mut idx0 = 4 * t;
        let mut step = 1usize;
        let mut second = false;
        while l < block {
            if second {
                #[unroll]
                for k in 0..4 {
                    spare[idx0 + k * step] = v[k];
                }
            } else {
                #[unroll]
                for k in 0..4 {
                    sh[idx0 + k * step] = v[k];
                }
            }
            sync_cube();
            idx0 = (t / l) * 4 * l + t % l;
            step = l;
            if second {
                #[unroll]
                for k in 0..4 {
                    v[k] = spare[idx0 + k * step];
                }
            } else {
                #[unroll]
                for k in 0..4 {
                    v[k] = sh[idx0 + k * step];
                }
            }
            bfly4(v);
            second = !second;
            l *= 4;
        }
        #[unroll]
        for k in 0..4 {
            out[o + idx0 + k * step] = F::cast_from(v[k]);
        }
    }

    /// `y` times the sign of column `p` (`has_signs == 1`; the sign is read only then) and `scale`:
    /// the producers' input to the forward transform.
    #[cube]
    pub fn scaled_signed(y: f32, signs: &Tensor<f32>, p: usize, has_signs: u32, scale: f32) -> f32 {
        let mut s = y;
        if has_signs == 1 {
            s *= signs[p];
        }
        s * scale
    }

    /// The producers' transform of one block: [`fwht4d`] of the registers `vals` into `out`, or
    /// the same rounds stored as f16 into `out_h` (`half`), at offset `o`.
    #[cube]
    pub fn transform_tail(
        sh: &mut Shared<[f32]>,
        spare: &mut Shared<[f32]>,
        vals: &mut Array<f32>,
        out: &mut Tensor<f32>,
        out_half: &mut Tensor<f16>,
        o: usize,
        t: usize,
        #[comptime] half: bool,
        #[comptime] block: usize,
    ) {
        if half {
            butterfly_store::<f16>(sh, spare, vals, out_half, o, t, block);
        } else {
            fwht4d(sh, spare, vals, out, o, t, block);
        }
    }

    /// [`transform_tail`] of a cube's only block (`block / 4` units) with its own two shared
    /// buffers, then (`q8`) the transformed block's Q8_1 codes (`crate::q8`) from the transform's
    /// registers.
    #[cube]
    pub fn block_tail(
        vals: &mut Array<f32>,
        out: &mut Tensor<f32>,
        out_half: &mut Tensor<f16>,
        codes: &mut Tensor<i32>,
        deltas: &mut Tensor<f32>,
        sums: &mut Tensor<i32>,
        o: usize,
        t: usize,
        #[comptime] half: bool,
        #[comptime] q8: bool,
        #[comptime] block: usize,
    ) {
        let mut sh = Shared::new_slice(block);
        let mut spare = Shared::new_slice(block);
        transform_tail(&mut sh, &mut spare, vals, out, out_half, o, t, half, block);
        if q8 {
            crate::q8::q8_regs(&*vals, o, codes, deltas, sums, block, comptime![block / 4]);
        }
    }

    /// Puts the transform inputs `vals` of thread `thread` where [`shared_transform`] reads them.
    #[cube]
    fn share_values(vals: &Array<f32>, shared: &mut Shared<[f32]>, thread: usize) {
        #[unroll]
        for k in 0..4 {
            shared[4 * thread + k] = vals[k];
        }
    }

    /// The transform of one block whose signed and scaled values are in `sh`, by any number of
    /// units: [`fwht_runs`], the same butterflies on the same values as [`transform_tail`]
    /// (same bits), into `out`, or as f16 into `out_half` (`half`), at offset `o`.
    #[cube]
    pub fn shared_transform(
        sh: &mut Shared<[f32]>,
        out: &mut Tensor<f32>,
        out_half: &mut Tensor<f16>,
        o: usize,
        t: usize,
        #[comptime] half: bool,
        #[comptime] block: usize,
        #[comptime] units: usize,
    ) {
        sync_cube();
        fwht_runs(sh, t, block, block, units);
        let mut i = t;
        while i < block {
            if half {
                out_half[o + i] = f16::cast_from(sh[i]);
            } else {
                out[o + i] = sh[i];
            }
            i += units;
        }
    }

    /// The four transform inputs of thread `t` in [`norm_hadamard_kernel`], into `vals`: block
    /// `block_index` of the cube, at `first_column`. The first block's columns, weights and signs
    /// were prefetched with `cols_pre`, only the columns of `a` and `b` with `cols_ab`.
    #[cube]
    pub fn norm_values(
        a: &Tensor<f32>,
        b: &Tensor<f32>,
        w: &Tensor<f32>,
        signs: &Tensor<f32>,
        sum: &mut Tensor<f32>,
        normed: &mut Tensor<f32>,
        first_values: &Array<f32>,
        second_values: &Array<f32>,
        column_weights: &Array<f32>,
        column_signs: &Array<f32>,
        vals: &mut Array<f32>,
        base: usize,
        first_column: usize,
        block_index: usize,
        t: usize,
        row_scale: f32,
        has_signs: u32,
        scale: f32,
        #[comptime] has_b: bool,
        #[comptime] skip_normed: bool,
        #[comptime] cols_pre: bool,
        #[comptime] cols_ab: bool,
    ) {
        #[unroll]
        for k in 0..4 {
            let p = first_column + 4 * t + k;
            if comptime![cols_pre] && block_index == 0 {
                let mut v = first_values[k];
                if has_b {
                    v += second_values[k];
                    sum[base + p] = v;
                }
                let y = v * row_scale * column_weights[k];
                if !skip_normed {
                    normed[base + p] = y;
                }
                let mut s = y;
                if has_signs == 1 {
                    s *= column_signs[k];
                }
                vals[k] = s * scale;
            } else if comptime![cols_ab] && block_index == 0 {
                let mut v = first_values[k];
                if has_b {
                    v += second_values[k];
                    sum[base + p] = v;
                }
                let y = v * row_scale * w[p];
                if !skip_normed {
                    normed[base + p] = y;
                }
                vals[k] = scaled_signed(y, signs, p, has_signs, scale);
            } else {
                let mut v = a[base + p];
                if has_b {
                    v += b[base + p];
                    sum[base + p] = v;
                }
                let y = v * row_scale * w[p];
                if !skip_normed {
                    normed[base + p] = y;
                }
                vals[k] = scaled_signed(y, signs, p, has_signs, scale);
            }
        }
    }

    /// `a (+ b)` → RMSNorm (`w`) → signs → FWHT. The sum of squares is taken over the whole row in
    /// [`rms_norm_kernel`]'s order (`threads` strided partials, summed in order; every cube of the
    /// row computes the same value). `has_b`: `a + b` is the normed input (the residual add fused;
    /// the sum is written to `sum`).
    #[cube(launch)]
    pub fn norm_hadamard_kernel(
        a: &Tensor<f32>,
        b: &Tensor<f32>,
        w: &Tensor<f32>,
        signs: &Tensor<f32>,
        sum: &mut Tensor<f32>,
        normed: &mut Tensor<f32>,
        out: &mut Tensor<f32>,
        out_h: &mut Tensor<f16>,
        n_cols: u32,
        inv_n: f32,
        eps: f32,
        has_signs: u32,
        scale: f32,
        bpc: u32,
        cubes: u32,
        xq: &mut Tensor<i32>,
        xd: &mut Tensor<f32>,
        xs: &mut Tensor<i32>,
        #[comptime] has_b: bool,
        #[comptime] half: bool,
        #[comptime] skip_normed: bool,
        #[comptime] block: usize,
        #[comptime] threads: usize,
        #[comptime] steps: usize,
        #[comptime] cols_pre: bool,
        #[comptime] cols_ab: bool,
        #[comptime] q8: bool,
        #[comptime] units: usize,
    ) {
        if CUBE_POS >= cubes as usize {
            terminate!();
        }
        let n = n_cols as usize;
        let bpc = bpc as usize;
        let cubes_per_row = n / block / bpc;
        let row = CUBE_POS / cubes_per_row;
        let blk0 = (CUBE_POS % cubes_per_row) * bpc;
        let t = UNIT_POS as usize;
        let base = row * n;
        let mut partial = Shared::new_slice(threads);
        let mut acc = f32::new(0.0_f32);
        let mut pa = Array::<f32>::new(comptime![if steps > 0 { 4 * steps } else { 1 }]);
        let mut pb = Array::<f32>::new(comptime![if steps > 0 && has_b { 4 * steps } else { 1 }]);
        let mut ca = Array::<f32>::new(4usize);
        let mut cb = Array::<f32>::new(4usize);
        let mut cw = Array::<f32>::new(4usize);
        let mut cs = Array::<f32>::new(4usize);
        let mut x4 = Array::<f32>::new(4usize);
        if comptime![steps > 0] {
            #[unroll]
            for q in 0..comptime![4 * steps] {
                pa[q] = a[base + t + q * threads];
                if has_b {
                    pb[q] = b[base + t + q * threads];
                }
            }
            #[unroll]
            for k in 0..4 {
                let p = blk0 * block + 4 * t + k;
                ca[k] = a[base + p];
                if has_b {
                    cb[k] = b[base + p];
                }
                cw[k] = w[p];
                if has_signs == 1 {
                    cs[k] = signs[p];
                }
            }
            #[unroll]
            for st in 0..steps {
                #[unroll]
                for k in 0..4 {
                    let mut v = pa[4 * st + k];
                    if has_b {
                        v += pb[4 * st + k];
                    }
                    x4[k] = v;
                }
                #[unroll]
                for k in 0..4 {
                    acc += x4[k] * x4[k];
                }
            }
        } else {
            if cols_pre || cols_ab {
                #[unroll]
                for k in 0..4 {
                    let p = blk0 * block + 4 * t + k;
                    ca[k] = a[base + p];
                    if has_b {
                        cb[k] = b[base + p];
                    }
                    if cols_pre {
                        cw[k] = w[p];
                        if has_signs == 1 {
                            cs[k] = signs[p];
                        }
                    }
                }
            }
            for thread in logical_threads(t, threads, units) {
                restart_partial_sum(&mut acc, threads, units);
                let mut i = thread;
                while i + 3 * threads < n {
                    #[unroll]
                    for k in 0..4 {
                        let mut v = a[base + i + k * threads];
                        if has_b {
                            v += b[base + i + k * threads];
                        }
                        x4[k] = v;
                    }
                    #[unroll]
                    for k in 0..4 {
                        acc += x4[k] * x4[k];
                    }
                    i += 4 * threads;
                }
                while i < n {
                    let mut v = a[base + i];
                    if has_b {
                        v += b[base + i];
                    }
                    acc += v * v;
                    i += threads;
                }
                store_partial_sum(&mut partial, thread, acc, threads, units);
            }
        }
        if units == threads {
            partial[t] = acc;
        }
        sync_cube();
        let mut total = f32::new(0.0_f32);
        let mut k = 0usize;
        while k < threads {
            let p0 = partial[k];
            let p1 = partial[k + 1];
            let p2 = partial[k + 2];
            let p3 = partial[k + 3];
            total += p0;
            total += p1;
            total += p2;
            total += p3;
            k += 4;
        }
        let mean = total * inv_n;
        let rs = f32::new(1.0_f32) / (mean + eps).sqrt();
        let mut vals = Array::<f32>::new(4usize);
        let mut sh = Shared::new_slice(block);
        let mut sh2 = Shared::new_slice(block);
        for blk in 0..bpc {
            let col0 = (blk0 + blk) * block;
            if blk > 0 {
                sync_cube();
            }
            for thread in logical_threads(t, threads, units) {
                norm_values(
                    a, b, w, signs, sum, normed, &ca, &cb, &cw, &cs, &mut vals, base, col0, blk,
                    thread, rs, has_signs, scale, has_b, skip_normed, steps > 0 || cols_pre,
                    cols_ab,
                );
                if units < threads {
                    share_values(&vals, &mut sh, thread);
                }
            }
            if units == threads {
                transform_tail(
                    &mut sh,
                    &mut sh2,
                    &mut vals,
                    out,
                    out_h,
                    base + col0,
                    t,
                    half,
                    block,
                );
            } else {
                shared_transform(&mut sh, out, out_h, base + col0, t, half, block, units);
            }
            if q8 {
                crate::q8::q8_regs(&vals, base + col0, xq, xd, xs, block, threads);
            }
        }
    }

    /// The four transform inputs of thread `t` in [`swiglu_hadamard_kernel`], into `vals`;
    /// with `half` the consumer reads only the transformed input and nothing else is written.
    #[cube]
    pub fn swiglu_values(
        g: &Tensor<f32>,
        u: &Tensor<f32>,
        signs: &Tensor<f32>,
        mid: &mut Tensor<f32>,
        vals: &mut Array<f32>,
        base: usize,
        first_column: usize,
        t: usize,
        has_signs: u32,
        scale: f32,
        #[comptime] half: bool,
    ) {
        #[unroll]
        for k in 0..4 {
            let p = first_column + 4 * t + k;
            let y = silu_f(g[base + p]) * u[base + p];
            if !half {
                mid[base + p] = y;
            }
            vals[k] = scaled_signed(y, signs, p, has_signs, scale);
        }
    }

    /// `silu(g) · u` ([`swiglu_kernel`]) → signs → FWHT.
    #[cube(launch)]
    pub fn swiglu_hadamard_kernel(
        g: &Tensor<f32>,
        u: &Tensor<f32>,
        signs: &Tensor<f32>,
        mid: &mut Tensor<f32>,
        out: &mut Tensor<f32>,
        out_h: &mut Tensor<f16>,
        n_cols: u32,
        has_signs: u32,
        scale: f32,
        cubes: u32,
        #[comptime] half: bool,
        xq: &mut Tensor<i32>,
        xd: &mut Tensor<f32>,
        xs: &mut Tensor<i32>,
        #[comptime] block: usize,
        #[comptime] q8: bool,
        #[comptime] units: usize,
    ) {
        if CUBE_POS >= cubes as usize {
            terminate!();
        }
        let n = n_cols as usize;
        let per_row = n / block;
        let row = CUBE_POS / per_row;
        let col0 = (CUBE_POS % per_row) * block;
        let t = UNIT_POS as usize;
        let base = row * n;
        let mut vals = Array::<f32>::new(4usize);
        let threads = comptime![block / 4];
        if units < threads {
            let mut sh = Shared::new_slice(block);
            for thread in logical_threads(t, threads, units) {
                swiglu_values(
                    g, u, signs, mid, &mut vals, base, col0, thread, has_signs, scale, half,
                );
                share_values(&vals, &mut sh, thread);
            }
            shared_transform(&mut sh, out, out_h, base + col0, t, half, block, units);
        } else {
            swiglu_values(
                g, u, signs, mid, &mut vals, base, col0, t, has_signs, scale, half,
            );
            block_tail(
                &mut vals,
                out,
                out_h,
                xq,
                xd,
                xs,
                base + col0,
                t,
                half,
                q8,
                block,
            );
        }
    }

    /// The four transform inputs of thread `t` in [`gate_hadamard_kernel`], into `vals`;
    /// with `half` the consumer reads only the transformed input and nothing else is written.
    #[cube]
    pub fn gate_values(
        a: &Tensor<f32>,
        g: &Tensor<f32>,
        signs: &Tensor<f32>,
        gated: &mut Tensor<f32>,
        vals: &mut Array<f32>,
        base: usize,
        first_column: usize,
        t: usize,
        w: usize,
        gate_stride: u32,
        gate_offset: u32,
        has_signs: u32,
        scale: f32,
        #[comptime] half: bool,
    ) {
        let one = f32::new(1.0_f32);
        #[unroll]
        for k in 0..4 {
            let i = 4 * t + k;
            let from = base + first_column + i;
            let gate_index = (from / w) * gate_stride as usize + gate_offset as usize + from % w;
            let y = a[from] * (one / (one + (-g[gate_index]).exp()));
            if !half {
                gated[from] = y;
            }
            vals[k] = scaled_signed(y, signs, first_column + i, has_signs, scale);
        }
    }

    /// `a · sigmoid(g)` with the gate read in place ([`sigmoid_gate_kernel`]) → signs → FWHT.
    #[cube(launch)]
    pub fn gate_hadamard_kernel(
        a: &Tensor<f32>,
        g: &Tensor<f32>,
        signs: &Tensor<f32>,
        gated: &mut Tensor<f32>,
        out: &mut Tensor<f32>,
        out_h: &mut Tensor<f16>,
        n_cols: u32,
        width: u32,
        g_stride: u32,
        g_off: u32,
        has_signs: u32,
        scale: f32,
        cubes: u32,
        #[comptime] half: bool,
        xq: &mut Tensor<i32>,
        xd: &mut Tensor<f32>,
        xs: &mut Tensor<i32>,
        #[comptime] block: usize,
        #[comptime] q8: bool,
        #[comptime] units: usize,
    ) {
        if CUBE_POS >= cubes as usize {
            terminate!();
        }
        let n = n_cols as usize;
        let per_row = n / block;
        let row = CUBE_POS / per_row;
        let col0 = (CUBE_POS % per_row) * block;
        let t = UNIT_POS as usize;
        let base = row * n;
        let w = width as usize;
        let mut vals = Array::<f32>::new(4usize);
        let threads = comptime![block / 4];
        if units < threads {
            let mut sh = Shared::new_slice(block);
            for thread in logical_threads(t, threads, units) {
                gate_values(
                    a, g, signs, gated, &mut vals, base, col0, thread, w, g_stride, g_off,
                    has_signs, scale, half,
                );
                share_values(&vals, &mut sh, thread);
            }
            shared_transform(&mut sh, out, out_h, base + col0, t, half, block, units);
        } else {
            gate_values(
                a, g, signs, gated, &mut vals, base, col0, t, w, g_stride, g_off, has_signs, scale,
                half,
            );
            block_tail(
                &mut vals,
                out,
                out_h,
                xq,
                xd,
                xs,
                base + col0,
                t,
                half,
                q8,
                block,
            );
        }
    }

    /// The four transform inputs of thread `t` in [`norm_gated_hadamard_kernel`], into `vals`;
    /// `sums` holds the sum of squares of every chunk of the block. The scale is formed in
    /// registers, as in the stand-alone kernel (Metal rewrites `x · (1/√m)`), and with `half`
    /// nothing but the transform is written.
    #[cube]
    pub fn norm_gated_values(
        x: &Tensor<f32>,
        w: &Tensor<f32>,
        z: &Tensor<f32>,
        signs: &Tensor<f32>,
        sums: &Shared<[f32]>,
        gated: &mut Tensor<f32>,
        vals: &mut Array<f32>,
        base: usize,
        first_column: usize,
        t: usize,
        groups: usize,
        rep: usize,
        mean_factor: f32,
        eps: f32,
        has_signs: u32,
        scale: f32,
        #[comptime] d: usize,
        #[comptime] half: bool,
    ) {
        #[unroll]
        for k in 0..4 {
            let i = 4 * t + k;
            let chunk = i / d;
            let c = (first_column + i) / d;
            let mut group = c;
            if rep > 1 {
                group = c / rep + groups * (c % rep);
            }
            let e = i % d;
            let src = base + group * d + e;
            let mean = sums[chunk] * mean_factor;
            let group_scale = f32::new(1.0_f32) / (mean + eps).sqrt();
            let normed = x[src] * group_scale * w[e];
            let y = silu_f(z[src]) * normed;
            if !half {
                gated[src] = y;
            }
            vals[k] = scaled_signed(y, signs, first_column + i, has_signs, scale);
        }
    }

    /// `silu(z) · rms_norm(x)·w` over groups of `d` ([`rms_norm_gated_kernel`]) → grouped
    /// permutation (`rep > 1`, groups of `hd == d`) → signs → FWHT. Every `d`-chunk of the block
    /// reads one source group (the permutation moves whole groups), whose sum of squares is taken
    /// in the stand-alone kernel's order (its `threads` strided partials per chunk, summed by the
    /// same loop); the scale is then formed in registers per element as there (Metal's fast math
    /// rewrites `x · (1/√m)`, so a scale stored to memory rounds differently).
    #[cube(launch)]
    pub fn norm_gated_hadamard_kernel(
        x: &Tensor<f32>,
        w: &Tensor<f32>,
        z: &Tensor<f32>,
        signs: &Tensor<f32>,
        y_out: &mut Tensor<f32>,
        out: &mut Tensor<f32>,
        out_h: &mut Tensor<f16>,
        n_cols: u32,
        nk: u32,
        rep: u32,
        inv_d: f32,
        eps: f32,
        has_signs: u32,
        scale: f32,
        cubes: u32,
        #[comptime] d: usize,
        #[comptime] half: bool,
        #[comptime] block: usize,
        #[comptime] threads: usize,
        #[comptime] units: usize,
    ) {
        if CUBE_POS >= cubes as usize {
            terminate!();
        }
        let n = n_cols as usize;
        let per_row = n / block;
        let row = CUBE_POS / per_row;
        let col0 = (CUBE_POS % per_row) * block;
        let t = UNIT_POS as usize;
        let base = row * n;
        let nk = nk as usize;
        let rep = rep as usize;
        let chunks = block / d;
        let mut part = Shared::new_slice(block / d * threads);
        let mut scl = Shared::new_slice(block / d);
        let mut i = t;
        while i < chunks * threads {
            let cl = i / threads;
            let e0 = i % threads;
            let c = col0 / d + cl;
            let mut gsrc = c;
            if rep > 1 {
                gsrc = c / rep + nk * (c % rep);
            }
            let src = base + gsrc * d;
            let mut acc = f32::new(0.0_f32);
            let mut e = e0;
            while e < d {
                let v = x[src + e];
                acc += v * v;
                e += threads;
            }
            part[i] = acc;
            i += units;
        }
        sync_cube();
        let mut c = t;
        while c < chunks {
            let mut total = f32::new(0.0_f32);
            let mut k = c * threads;
            while k < (c + 1) * threads {
                let p0 = part[k];
                let p1 = part[k + 1];
                let p2 = part[k + 2];
                let p3 = part[k + 3];
                total += p0;
                total += p1;
                total += p2;
                total += p3;
                k += 4;
            }
            scl[c] = total;
            c += units;
        }
        sync_cube();
        let mut vals = Array::<f32>::new(4usize);
        if units < threads {
            let mut sh = Shared::new_slice(block);
            for thread in logical_threads(t, threads, units) {
                norm_gated_values(
                    x, w, z, signs, &scl, y_out, &mut vals, base, col0, thread, nk, rep, inv_d,
                    eps, has_signs, scale, d, half,
                );
                share_values(&vals, &mut sh, thread);
            }
            shared_transform(&mut sh, out, out_h, base + col0, t, half, block, units);
        } else {
            norm_gated_values(
                x, w, z, signs, &scl, y_out, &mut vals, base, col0, t, nk, rep, inv_d, eps,
                has_signs, scale, d, half,
            );
            let mut sh = Shared::new_slice(block);
            let mut spare = Shared::new_slice(block);
            transform_tail(
                &mut sh,
                &mut spare,
                &mut vals,
                out,
                out_h,
                base + col0,
                t,
                half,
                block,
            );
        }
    }

    /// Round `x` to the storage dtype (`mode` 1 = F16, 2 = BF16, round-to-nearest-even as
    /// `cast(F16).cast(F32)`; 0 = keep).
    #[cube]
    pub fn round_store(x: f32, #[comptime] mode: u32) -> f32 {
        let mut y = x;
        if mode == 1 {
            y = f32::cast_from(f16::cast_from(x));
        }
        if mode == 2 {
            y = f32::cast_from(bf16::cast_from(x));
        }
        y
    }

    /// KV append in place: rows `t0 .. t0 + m` of `k`, `v` (`[h, n, d]`, read through their
    /// strides: a head-major view of a token-major projection is not copied) rounded to the
    /// storage dtype and written to rows `row .. row + m` of page `page` of the pools
    /// (`[pages, h, pt, d]`, contiguous).
    #[cube(launch)]
    pub fn kv_store_kernel<P: Float>(
        k: &Tensor<f32>,
        v: &Tensor<f32>,
        k_pool: &mut Tensor<P>,
        v_pool: &mut Tensor<P>,
        units: u32,
        heads: u32,
        m: u32,
        t0: u32,
        page: u32,
        row: u32,
        page_tokens: u32,
        step: &Tensor<i32>,
        table: &Tensor<i32>,
        #[comptime] d: usize,
        #[comptime] mode: u32,
        #[comptime] dev_row: bool,
        #[comptime] dev_page: bool,
    ) {
        let pos = ABSOLUTE_POS;
        if pos >= units as usize {
            terminate!();
        }
        let mut row = row;
        let mut page = page;
        if dev_row {
            row = step[2] as u32 % page_tokens;
            if dev_page {
                page = table[(step[2] as u32 / page_tokens) as usize] as u32;
            }
        }
        let m = m as usize;
        let dd = pos % d;
        let r = (pos / d) % m;
        let h = pos / (d * m);
        let tr = t0 as usize + r;
        let ks = h * k.stride(0) + tr * k.stride(1) + dd * k.stride(2);
        let vs = h * v.stride(0) + tr * v.stride(1) + dd * v.stride(2);
        let dst = ((page as usize * heads as usize + h) * page_tokens as usize + row as usize + r)
            * d
            + dd;
        k_pool[dst] = P::cast_from(round_store(k[ks], mode));
        v_pool[dst] = P::cast_from(round_store(v[vs], mode));
    }

    /// Whether `(bv, bi)` beats `(av, ai)` for [`argmax_part_kernel`]: an index of `NONE` is no
    /// candidate; a larger value wins, equal values go to the lower index (the first maximum).
    #[cube]
    fn argmax_better(av: f32, ai: u32, bv: f32, bi: u32) -> bool {
        let none = 0xFFFF_FFFFu32;
        let mut b = bool::new(false);
        if bi != none {
            b = ai == none || bv > av || (bv == av && bi < ai);
        }
        b
    }

    /// The (max, first index) of the `units` per-thread candidates in `sv` / `si` (shared), left in
    /// slot 0: units `0..8` fold 1/8 each in index order, then unit 0 folds those eight (no
    /// barrier inside a loop: see [`rms_norm_kernel`]). Fewer than eight units hold a candidate
    /// each and unit 0 folds them.
    #[cube]
    fn argmax_fold(sv: &mut Shared<[f32]>, si: &mut Shared<[u32]>, #[comptime] units: usize) {
        let t = UNIT_POS as usize;
        let per = comptime![if units < 8 { 1 } else { units / 8 }];
        let last = comptime![if units < 8 { units } else { 8 }];
        sync_cube();
        if t < last {
            let mut bv = sv[t * per];
            let mut bi = si[t * per];
            for j in 1..per {
                let v = sv[t * per + j];
                let i = si[t * per + j];
                if argmax_better(bv, bi, v, i) {
                    bv = v;
                    bi = i;
                }
            }
            sv[t * per] = bv;
            si[t * per] = bi;
        }
        sync_cube();
        if t == 0 {
            let mut bv = sv[0];
            let mut bi = si[0];
            for j in 1..last {
                let v = sv[j * per];
                let i = si[j * per];
                if argmax_better(bv, bi, v, i) {
                    bv = v;
                    bi = i;
                }
            }
            sv[0] = bv;
            si[0] = bi;
        }
    }

    /// Pass 1 of the row argmax: cube `(p, row)` takes columns `[p·chunk, (p+1)·chunk)` of row
    /// `row` of `x` (`[rows, n]` contiguous) and writes its (max, first index) to
    /// `pv` / `pi[row·parts + p]`. NaN is never a candidate; a part without one writes index `NONE`.
    #[allow(clippy::eq_op)]
    #[cube(launch)]
    pub fn argmax_part_kernel(
        x: &Tensor<f32>,
        pv: &mut Tensor<f32>,
        pi: &mut Tensor<u32>,
        n: u32,
        chunk: u32,
        parts: u32,
        #[comptime] units: usize,
    ) {
        let none = 0xFFFF_FFFFu32;
        let p = CUBE_POS_X;
        let row = CUBE_POS_Y;
        let t = UNIT_POS;
        let base = row as usize * n as usize;
        let mut end = (p + 1) * chunk;
        if end > n {
            end = n;
        }
        let mut bv = f32::new(0.0_f32);
        let mut bi = u32::new(0xFFFF_FFFF_i64);
        let mut c = p * chunk + t;
        while c < end {
            let v = x[base + c as usize];
            if v == v && (bi == none || v > bv) {
                bv = v;
                bi = c;
            }
            c += units as u32;
        }
        let mut sv = Shared::<[f32]>::new_slice(units);
        let mut si = Shared::<[u32]>::new_slice(units);
        sv[t as usize] = bv;
        si[t as usize] = bi;
        argmax_fold(&mut sv, &mut si, units);
        if t == 0 {
            let o = (row * parts + p) as usize;
            pv[o] = sv[0];
            pi[o] = si[0];
        }
    }

    /// Pass 2: one cube per row folds its `parts` candidates; `out[row]` = the first maximum's
    /// column, or `NONE` (`u32::MAX`) where the row has no non-NaN value.
    #[cube(launch)]
    pub fn argmax_final_kernel(
        pv: &Tensor<f32>,
        pi: &Tensor<u32>,
        out: &mut Tensor<u32>,
        parts: u32,
        #[comptime] units: usize,
    ) {
        let row = CUBE_POS_X;
        let t = UNIT_POS;
        let mut bv = f32::new(0.0_f32);
        let mut bi = u32::new(0xFFFF_FFFF_i64);
        let mut j = t;
        while j < parts {
            let o = (row * parts + j) as usize;
            let v = pv[o];
            let i = pi[o];
            if argmax_better(bv, bi, v, i) {
                bv = v;
                bi = i;
            }
            j += units as u32;
        }
        let mut sv = Shared::<[f32]>::new_slice(units);
        let mut si = Shared::<[u32]>::new_slice(units);
        sv[t as usize] = bv;
        si[t as usize] = bi;
        argmax_fold(&mut sv, &mut si, units);
        if t == 0 {
            out[row as usize] = si[0];
        }
    }
}

/// CubeCL entry points, reached from `Tensor`s through burn's dispatch.
#[backend_extension(Cube)]
pub trait OpsCube: Backend {
    fn rms_norm_fused(
        x: FloatTensor<Self>,
        w: FloatTensor<Self>,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> FloatTensor<Self>;
    /// `[rows, n]` LayerNorm (`layer_norm_kernel`); `b` unread unless `has_b`.
    #[allow(clippy::too_many_arguments)]
    fn layer_norm_fused(
        x: FloatTensor<Self>,
        w: FloatTensor<Self>,
        b: FloatTensor<Self>,
        has_b: bool,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> FloatTensor<Self>;
    fn fwht_fused(x: FloatTensor<Self>, blocks: usize, block: usize) -> FloatTensor<Self>;
    fn swiglu_fused(g: FloatTensor<Self>, u: FloatTensor<Self>, n: usize) -> FloatTensor<Self>;
    /// `[rows, n]` nGPT residual (`ngpt_residual_kernel`).
    #[allow(clippy::too_many_arguments)]
    fn ngpt_residual_fused(
        x: FloatTensor<Self>,
        f: FloatTensor<Self>,
        alpha: FloatTensor<Self>,
        w: FloatTensor<Self>,
        rows: usize,
        n: usize,
        eps: f32,
        renorm: bool,
    ) -> FloatTensor<Self>;
    /// `[rows, n]` `norm(act(g·gs)·u[·us])` (`glu_norm_kernel`); `us` ignored unless `flags[0]`, `flags[1]` = sigmoid.
    #[allow(clippy::too_many_arguments)]
    fn glu_norm_fused(
        g: FloatTensor<Self>,
        gs: FloatTensor<Self>,
        u: FloatTensor<Self>,
        us: FloatTensor<Self>,
        w: FloatTensor<Self>,
        rows: usize,
        n: usize,
        eps: f32,
        flags: [bool; 2],
    ) -> FloatTensor<Self>;
    fn sigmoid_gate_fused(
        a: FloatTensor<Self>,
        g: FloatTensor<Self>,
        n: usize,
        gate: [usize; 3],
    ) -> FloatTensor<Self>;
    fn rms_norm_gated_fused(
        x: FloatTensor<Self>,
        w: FloatTensor<Self>,
        z: FloatTensor<Self>,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> FloatTensor<Self>;
    fn gdn_qkv_fused(
        conv: FloatTensor<Self>,
        tokens: usize,
        heads: [usize; 3],
        eps: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
    #[allow(clippy::too_many_arguments)]
    fn hadamard_fused(
        x: FloatTensor<Self>,
        signs: FloatTensor<Self>,
        has_signs: bool,
        rows: usize,
        n: usize,
        block: usize,
        perm: [usize; 3],
        inverse: bool,
    ) -> FloatTensor<Self>;
    /// `step`: `crate::step`'s buffer; read for the row when `dev_row`, else unread.
    #[allow(clippy::too_many_arguments)]
    fn kv_store_fused(
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        k_pool: FloatTensor<Self>,
        v_pool: FloatTensor<Self>,
        step: IntTensor<Self>,
        table: IntTensor<Self>,
        at: [usize; 4],
        mode: u32,
        dev_row: bool,
        dev_page: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
    /// `[rows, n]`, `flags = [has_b, has_signs]` → (sum (1 element without `b`), normed, transformed).
    #[allow(clippy::too_many_arguments)]
    fn norm_hadamard_fused(
        a: FloatTensor<Self>,
        b: FloatTensor<Self>,
        w: FloatTensor<Self>,
        signs: FloatTensor<Self>,
        flags: [bool; 4],
        rows: usize,
        n: usize,
        block: usize,
        eps: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
    #[allow(clippy::too_many_arguments)]
    fn swiglu_hadamard_fused(
        g: FloatTensor<Self>,
        u: FloatTensor<Self>,
        signs: FloatTensor<Self>,
        has_signs: [bool; 2],
        rows: usize,
        n: usize,
        block: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
    #[allow(clippy::too_many_arguments)]
    fn gate_hadamard_fused(
        a: FloatTensor<Self>,
        g: FloatTensor<Self>,
        signs: FloatTensor<Self>,
        has_signs: [bool; 2],
        rows: usize,
        n: usize,
        block: usize,
        gate: [usize; 3],
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
    /// `x`, `z`: `[rows, n]` (groups of `d`), `perm = [nk, rep]` (`rep` 1: none).
    #[allow(clippy::too_many_arguments)]
    fn norm_gated_hadamard_fused(
        x: FloatTensor<Self>,
        w: FloatTensor<Self>,
        z: FloatTensor<Self>,
        signs: FloatTensor<Self>,
        has_signs: [bool; 2],
        rows: usize,
        n: usize,
        d: usize,
        block: usize,
        perm: [usize; 2],
        eps: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
    /// `[rows, n]` f32 → `[rows]` u32: each row's first maximum (NaN skipped; `u32::MAX`: none).
    fn argmax_rows_fused(x: FloatTensor<Self>, rows: usize, n: usize) -> IntTensor<Self>;
}

/// Threads per cube of the producer + Hadamard kernels: `block / 4` units, and the RMSNorm
/// reductions' order depends on the count (`rms_norm_kernel`'s and `rms_norm_gated_kernel`'s 256),
/// so the block is `crate::tensor::PROLOGUE_BLOCK` (1024, bonsai's).
const PRO_THREADS: usize = crate::tensor::PROLOGUE_BLOCK / 4;

/// `KONYOK_NORM_PF` for `norm_hadamard_kernel`'s column loads: 3 (the default) = the unit's own 4
/// columns of `a` and `b` loaded before the sum of squares (`cols_ab`; the weights and signs stay
/// where the stand-alone order loads them); 2 = those plus the weights and signs (`cols_pre`; the
/// MSL compiler then multiplies `v · w` before the norm scale: other bits); 0 = none.
/// r4-fuse bonsai tg128, GPU busy per token: 3 saves ~100 us, 2 ~170 us; a barrier pinning the
/// order for 2 (bit-identical) gave back most of it.
fn norm_cols_pre() -> u8 {
    crate::knobs::kernels::get()
        .norm_pf
        .as_deref()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(3)
}

/// `norm_hadamard_kernel`'s `steps`: 0 (the strided loop) by default; with `KONYOK_NORM_PF=1`,
/// `n / (4 · PRO_THREADS)` when that divides `n` and is at most 8 (all loads issued up front).
/// Off by default: with every load up front the MSL compiler orders the arithmetic differently
/// (bonsai's half-mode dumps change bits; r4-fuse bisect, 2026-12-02).
fn norm_steps(n: usize) -> usize {
    let off = crate::knobs::kernels::get().norm_pf.as_deref() != Some("1");
    let q = 4 * PRO_THREADS;
    if off || !n.is_multiple_of(q) || n / q > 8 {
        0
    } else {
        n / q
    }
}
const _: () = assert!(PRO_THREADS == 256);

/// Hadamard blocks per cube of `norm_hadamard_kernel`: every cube reads its whole row for the
/// RMSNorm's sum of squares, so with many rows (prefill) one cube takes the row's `per_row`
/// blocks (the row read once instead of `per_row` times: bonsai t512 64 -> ~30 us); with few rows
/// (decode) each block keeps its own cube (more cubes for a latency-bound launch).
/// `KONYOK_NORM_HAD_BPC=1` keeps one block per cube everywhere (A/B; the bits are the same).
fn norm_hadamard_blocks_per_cube(rows: usize, per_row: usize) -> usize {
    let forced = crate::knobs::kernels::get().norm_had_bpc;
    match forced {
        Some(b) if b >= 1 && per_row.is_multiple_of(b) => b,
        Some(_) => 1,
        None if rows >= 64 => per_row.max(1),
        None => 1,
    }
}

/// The units a producer + Hadamard kernel is launched with on `client`'s device:
/// [`launch_units`] of [`PRO_THREADS`]; all of them with `q8`, whose codes are packed
/// from the units' registers by plane operations.
fn producer_units(client: &cubecl::client::Client, q8: bool) -> usize {
    if q8 {
        PRO_THREADS
    } else {
        launch_units(client, PRO_THREADS)
    }
}

/// The producer + Hadamard kernels' transformed output: `[n]` f32, or with `half` `[n]` f16 (the
/// other one a 1-element placeholder the kernel does not write).
fn transformed_out(x: &CubeTensor, n: usize, half: bool) -> (CubeTensor, CubeTensor) {
    let make = |len: usize, dt| {
        konyok_backend::kernel_output(
            x.client.clone(),
            x.device.clone(),
            burn::tensor::Shape::new([len]),
            dt,
        )
    };
    if half {
        (
            make(1, burn::tensor::DType::F32),
            make(n, burn::tensor::DType::F16),
        )
    } else {
        (
            make(n, burn::tensor::DType::F32),
            make(1, burn::tensor::DType::F16),
        )
    }
}

/// Units of `rms_norm_gated_kernel` for rows of `n` (see `rms_norm_gated_fused`).
fn gated_threads(n: usize) -> usize {
    if n <= 256 && !crate::knobs::kernels::get().norm_gated_256 {
        n.next_power_of_two().clamp(32, 256)
    } else {
        256
    }
}

/// Units per cube of the fused rms_norm (the production launch) for `rows` rows of `n`: `n/4`
/// rounded up to a power of two, in 32..=256 (each unit sums 4 squares, then one unit adds the
/// partials in order); with fewer than 64 rows (decode: one cube per head) up to `n` units, at
/// most 128, since there are too few cubes to hide the per-unit work. Measured on the M6
/// (`norm/rms_norm`, `rope/norm_rope` sweeps): 128-wide heads over 4096 rows run at 32 units
/// (15.3 µs; 19.5 at 64, 209 at the old fixed 256) and 32 decode heads at 128 (7.5 µs; 9.1 at
/// 32), 256-wide heads at 64, 4096/5120-wide rows at 256; more than 256 is slower everywhere.
/// `konyok-attn`'s fused norm + rope uses the same count for the same rows, so both add the same
/// partial sums.
pub fn rms_norm_threads(n: usize, rows: usize) -> usize {
    let t = (n / 4).next_power_of_two().clamp(32, 256);
    if rows < 64 {
        t.max(n.next_power_of_two().min(128))
    } else {
        t
    }
}

/// The units a cube of a row kernel with `threads` partial sums (`rms_norm_kernel`, `konyok-attn`'s
/// norm + rope) is launched with on `client`'s device: [`fit_units`] of its limit. The kernels
/// take `threads` (the sums: their count and order, hence the bits) and `units` separately and
/// run the sums in turn where `units` < `threads`, so every runtime adds the same partial sums.
pub fn launch_units(client: &cubecl::client::Client, threads: usize) -> usize {
    fit_units(threads, max_units(client))
}

/// The units one cube of `client`'s device runs ([`konyok_backend::devcaps::cube_units`]).
pub fn max_units(client: &cubecl::client::Client) -> usize {
    #[cfg(test)]
    if let Some(limit) = unit_tests::LIMIT.get() {
        return limit;
    }
    konyok_backend::devcaps::client_units(client) as usize
}

/// `t` units per cube within a device limit of `max`: `t` itself where it fits (every GPU runtime:
/// the row kernels ask for at most 256 and CUDA / Metal / RADV allow 1024, so their launches do
/// not change); else the largest power of two within `max` while that is still a warp (32 or
/// more); else ONE unit that loops over the row. The CubeCL CPU runtime always comes with a `max`
/// of 1 ([`max_units`]).
pub fn fit_units(t: usize, max: usize) -> usize {
    if t <= max {
        t
    } else if max >= 32 {
        1 << max.ilog2()
    } else {
        1
    }
}

/// One [`kernel::rms_norm_kernel`] launch over `rows` rows of `n` with `threads` partial sums per row
/// (on [`launch_units`] units per cube): the `[rows·n]` output. The
/// kernel indexes `x` linearly, so `x` is made contiguous first (a no-op when it is): an upload
/// (`Tensor::from_data`) is row-PITCHED on CUDA / ROCm where a row's bytes are not a multiple of
/// the pitch (`[3, 100]` f32: 400 → 512 bytes), and every row after the first was read from the
/// padding.
pub fn launch_rms_norm(
    x: &CubeTensor,
    w: &CubeTensor,
    rows: usize,
    n: usize,
    eps: f32,
    threads: usize,
) -> CubeTensor {
    launch_rms_norm_on(
        x,
        w,
        rows,
        n,
        eps,
        threads,
        launch_units(&x.client, threads),
    )
}

/// [`launch_rms_norm`]'s launch: [`rms_norm_into`] derives the units per cube from `threads`;
/// `units` is kept as the explicit-units entry (`rms_norm_fewer_units_same_bits` calls it with
/// 1 / 7 / 33; the kernel adds the same partial sums either way, hence the same bits).
fn launch_rms_norm_on(
    x: &CubeTensor,
    w: &CubeTensor,
    rows: usize,
    n: usize,
    eps: f32,
    threads: usize,
    units: usize,
) -> CubeTensor {
    let x = &burn_cubecl::kernel::into_contiguous(x.clone());
    let w = &burn_cubecl::kernel::into_contiguous(w.clone());
    let out = empty_like(x, rows * n);
    let _ = units;
    rms_norm_into([x, w], [&out], [rows, n], eps, threads);
    out
}

/// [`kernel::layer_norm_kernel`] over `[rows, n]` (`b` unread unless `has_b`) on `units` (≤
/// `threads`) units per cube; the inputs are made contiguous first (see [`launch_rms_norm`]).
#[allow(clippy::too_many_arguments)]
fn launch_layer_norm_on(
    x: &CubeTensor,
    w: &CubeTensor,
    b: &CubeTensor,
    has_b: bool,
    [rows, n]: [usize; 2],
    eps: f32,
    threads: usize,
    units: usize,
) -> CubeTensor {
    let x = burn_cubecl::kernel::into_contiguous(x.clone());
    let w = burn_cubecl::kernel::into_contiguous(w.clone());
    let b = burn_cubecl::kernel::into_contiguous(b.clone());
    let out = empty_like(&x, rows * n);
    kernel::layer_norm_kernel::launch(
        &x.client.clone(),
        konyok_backend::cube_count(rows),
        cubecl::CubeDim::new_1d(units as u32),
        x.into_tensor_arg(),
        w.into_tensor_arg(),
        b.into_tensor_arg(),
        out.clone().into_tensor_arg(),
        n as u32,
        1.0 / n as f32,
        eps,
        rows as u32,
        has_b,
        threads,
        units,
    );
    out
}

/// `#[konyok_kernel]` harness of [`kernel::rms_norm_kernel`]: `rows × n` random activations
/// (`case.rows`, `case.cols`) and weights; production = [`launch_rms_norm`] at
/// [`rms_norm_threads`], a configuration sets `threads`; baseline `konyok-ops` = the public
/// [`rms_norm`] (what the model code calls).
#[derive(Debug)]
pub struct RmsNormProblem {
    rows: usize,
    n: usize,
    x: Vec<f32>,
    w: Vec<f32>,
    xc: CubeTensor,
    wc: CubeTensor,
    xb: Tensor<2>,
    wb: Tensor<1>,
}

const RMS_EPS: f32 = 1e-6;

impl konyok_kernel::Problem for RmsNormProblem {
    fn new(
        dev: &Device,
        case: &konyok_kernel::Case,
        rng: &mut konyok_kernel::Rng,
    ) -> konyok_core::Result<Self> {
        if !is_cube(dev) {
            return Err(konyok_core::Error::Unsupported(
                "rms_norm: not a cube device".into(),
            ));
        }
        let (rows, n) = (case.rows, case.cols);
        let x = rng.activations(rows * n);
        let w: Vec<f32> = (0..n).map(|_| 0.5 + 0.5 * rng.unit()).collect();
        let xb = Tensor::<2>::from_data(burn::tensor::TensorData::new(x.clone(), [rows, n]), dev);
        let wb = Tensor::<1>::from_data(burn::tensor::TensorData::new(w.clone(), [n]), dev);
        let xc = xb
            .clone()
            .try_into_primitive::<CubeBackend>()
            .map_err(|_| konyok_core::Error::Unsupported("rms_norm: not a cube tensor".into()))?;
        let wc = wb
            .clone()
            .try_into_primitive::<CubeBackend>()
            .map_err(|_| konyok_core::Error::Unsupported("rms_norm: not a cube tensor".into()))?;
        Ok(RmsNormProblem {
            rows,
            n,
            x,
            w,
            xc,
            wc,
            xb,
            wb,
        })
    }

    fn launch(&self, config: Option<&konyok_kernel::Config>, _i: u64) -> konyok_core::Result<CubeTensor> {
        let threads = match config {
            Some(c) => c
                .get(kernel::RMS_NORM_KERNEL_KNOBS, "threads")
                .ok_or_else(|| konyok_core::Error::InvalidInput(c.label.clone()))?,
            None => rms_norm_threads(self.n, self.rows),
        };
        Ok(launch_rms_norm(
            &self.xc, &self.wc, self.rows, self.n, RMS_EPS, threads,
        ))
    }

    fn baselines(&self) -> Vec<&'static str> {
        vec!["konyok-ops"]
    }

    fn launch_baseline(&self, _name: &str, _i: u64) -> konyok_core::Result<CubeTensor> {
        rms_norm(self.xb.clone(), self.wb.clone(), f64::from(RMS_EPS))
            .try_into_primitive::<CubeBackend>()
            .map_err(|_| konyok_core::Error::Unsupported("rms_norm: not a cube tensor".into()))
    }

    fn work(&self) -> konyok_kernel::Work {
        konyok_kernel::Work {
            bytes: (4 * (2 * self.rows * self.n + self.n)) as f64,
            flops: 0.0,
        }
    }
}

/// `x · w / sqrt(mean(x²) + eps)` in f64; the scale of each output is its own magnitude.
pub fn rms_norm_reference(p: &RmsNormProblem) -> konyok_kernel::Reference {
    let mut r = konyok_kernel::Reference::default();
    for row in p.x.chunks_exact(p.n.max(1)) {
        let ms = row
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / p.n as f64;
        let s = 1.0 / (ms + f64::from(RMS_EPS)).sqrt();
        for (&v, &w) in row.iter().zip(&p.w) {
            let y = f64::from(v) * s * f64::from(w);
            r.exact.push(y);
            r.mag.push(y.abs().max(1e-30));
        }
    }
    r
}

/// The Q8_1 output arguments of a producer kernel: the views of `q8` (a `crate::q8::scratch`
/// buffer for `n` values), or `out` three times when there is none (unread: `q8` comptime off).
fn q8_args(
    q8: &Option<CubeTensor>,
    out: &CubeTensor,
    n: usize,
) -> (CubeTensor, CubeTensor, CubeTensor) {
    code_views(q8, n).unwrap_or_else(|| (out.clone(), out.clone(), out.clone()))
}

/// The views `(xq, xd, xs)` of a Q8_1 code buffer for `n` values ([`crate::q8::views`]).
fn code_views(q8: &Option<CubeTensor>, n: usize) -> Option<(CubeTensor, CubeTensor, CubeTensor)> {
    q8.as_ref().map(|buf| crate::q8::views(buf, n / 32))
}

/// The Q8_1 code buffer a producer fills from its transform's registers for the `n` values of
/// `out` (f32 output only, `block` over [`PRO_THREADS`] units), when a consumer wants them.
fn wanted_codes(out: &CubeTensor, n: usize, block: usize, half: bool) -> Option<CubeTensor> {
    crate::q8::regs_layout(block, PRO_THREADS)
        .then(|| crate::q8::wanted(out, n))
        .flatten()
        .filter(|_| !half)
}

/// A producer's other transformed output, the one `half` does not select: a 1-element
/// placeholder of the other dtype on `like`'s device, as `transformed_out` makes it.
fn other_placeholder(like: &CubeTensor, half: bool) -> CubeTensor {
    konyok_backend::kernel_output(
        like.client.clone(),
        like.device.clone(),
        burn::tensor::Shape::new([1]),
        if half {
            burn::tensor::DType::F32
        } else {
            burn::tensor::DType::F16
        },
    )
}

/// A producer kernel's `[out, out_h, xq, xd, xs]` arguments for the caller's transformed output
/// `out` (f16 when `half`): the other output is [`other_placeholder`], and without `q8` the code
/// views are the f32 output again.
fn transformed_args(
    out: &CubeTensor,
    half: bool,
    q8: Option<[&CubeTensor; 3]>,
) -> [cubecl::prelude::TensorArg; 5] {
    let ph = other_placeholder(out, half);
    let (out_single, out_half, q8_src) = if half {
        (ph.clone(), out.clone(), ph)
    } else {
        (out.clone(), ph, out.clone())
    };
    let [codes, deltas, sums] = match q8 {
        Some(views) => views.map(CubeTensor::clone),
        None => [q8_src.clone(), q8_src.clone(), q8_src],
    };
    [out_single, out_half, codes, deltas, sums].map(CubeTensor::into_tensor_arg)
}

/// The `norm_hadamard_kernel` launch of [`OpsCube::norm_hadamard_fused`] and
/// [`norm_hadamard_into`]: `ins = [a, b, w, signs]`, `outs = [sum, normed]`, `transformed = [out,
/// out_h, xq, xd, xs]` (the codes written when `q8`), `flags = [has_b, has_signs, half,
/// skip_normed]`.
fn launch_norm_transform(
    ins: [&CubeTensor; 4],
    outs: [&CubeTensor; 2],
    transformed: [cubecl::prelude::TensorArg; 5],
    [rows, n, block]: [usize; 3],
    flags: [bool; 4],
    eps: f32,
    q8: bool,
) {
    let [summed, has_signs, half, skip_normed] = flags;
    let [a, b, w, signs] = ins;
    let [sum, normed] = outs;
    let [out_single, out_half, codes, deltas, sums] = transformed;
    let blocks = norm_hadamard_blocks_per_cube(rows, n / block);
    let cubes = rows * (n / block / blocks);
    let units = producer_units(&a.client, q8);
    let (steps, early) = match units {
        PRO_THREADS => (norm_steps(n), norm_cols_pre()),
        _ => (0, 0),
    };
    kernel::norm_hadamard_kernel::launch(
        &a.client.clone(),
        konyok_backend::cube_count(cubes),
        cubecl::CubeDim::new_1d(units as u32),
        a.clone().into_tensor_arg(),
        b.clone().into_tensor_arg(),
        w.clone().into_tensor_arg(),
        signs.clone().into_tensor_arg(),
        sum.clone().into_tensor_arg(),
        normed.clone().into_tensor_arg(),
        out_single,
        out_half,
        n as u32,
        1.0 / n as f32,
        eps,
        u32::from(has_signs),
        1.0 / (block as f32).sqrt(),
        blocks as u32,
        cubes as u32,
        codes,
        deltas,
        sums,
        summed,
        half,
        skip_normed,
        block,
        PRO_THREADS,
        steps,
        early == 2,
        early == 3,
        q8,
        units,
    );
}

fn empty_like(x: &CubeTensor, n: usize) -> CubeTensor {
    konyok_backend::kernel_output(
        x.client.clone(),
        x.device.clone(),
        burn::tensor::Shape::new([n]),
        x.dtype,
    )
}

impl OpsCube for CubeBackend {
    fn rms_norm_fused(x: CubeTensor, w: CubeTensor, rows: usize, n: usize, eps: f32) -> CubeTensor {
        let x = burn_cubecl::kernel::into_contiguous(x);
        let w = burn_cubecl::kernel::into_contiguous(w);
        launch_rms_norm(&x, &w, rows, n, eps, rms_norm_threads(n, rows))
    }

    fn layer_norm_fused(
        x: CubeTensor,
        w: CubeTensor,
        b: CubeTensor,
        has_b: bool,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> CubeTensor {
        let threads = rms_norm_threads(n, rows);
        launch_layer_norm_on(
            &x,
            &w,
            &b,
            has_b,
            [rows, n],
            eps,
            threads,
            launch_units(&x.client, threads),
        )
    }

    fn fwht_fused(x: CubeTensor, blocks: usize, block: usize) -> CubeTensor {
        let x = burn_cubecl::kernel::into_contiguous(x);
        let out = empty_like(&x, blocks * block);
        let units = launch_units(&x.client, (block / 2).clamp(1, 256));
        kernel::fwht_kernel::launch(
            &x.client.clone(),
            konyok_backend::cube_count(blocks),
            cubecl::CubeDim::new_1d(units as u32),
            x.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            1.0 / (block as f32).sqrt(),
            (blocks) as u32,
            block,
            units,
        );
        out
    }

    fn ngpt_residual_fused(
        x: CubeTensor,
        f: CubeTensor,
        alpha: CubeTensor,
        w: CubeTensor,
        rows: usize,
        n: usize,
        eps: f32,
        renorm: bool,
    ) -> CubeTensor {
        let x = burn_cubecl::kernel::into_contiguous(x);
        let f = burn_cubecl::kernel::into_contiguous(f);
        let alpha = burn_cubecl::kernel::into_contiguous(alpha);
        let w = burn_cubecl::kernel::into_contiguous(w);
        let out = empty_like(&x, rows * n);
        ngpt_residual_into([&x, &f, &alpha, &w], [&out], [rows, n], eps, renorm);
        out
    }

    fn glu_norm_fused(
        g: CubeTensor,
        gs: CubeTensor,
        u: CubeTensor,
        us: CubeTensor,
        w: CubeTensor,
        rows: usize,
        n: usize,
        eps: f32,
        flags: [bool; 2],
    ) -> CubeTensor {
        let g = burn_cubecl::kernel::into_contiguous(g);
        let gs = burn_cubecl::kernel::into_contiguous(gs);
        let u = burn_cubecl::kernel::into_contiguous(u);
        let us = burn_cubecl::kernel::into_contiguous(us);
        let w = burn_cubecl::kernel::into_contiguous(w);
        let out = empty_like(&g, rows * n);
        glu_norm_into([&g, &gs, &u, &us, &w], [&out], [rows, n], eps, flags);
        out
    }

    fn swiglu_fused(g: CubeTensor, u: CubeTensor, n: usize) -> CubeTensor {
        let g = burn_cubecl::kernel::into_contiguous(g);
        let u = burn_cubecl::kernel::into_contiguous(u);
        let out = empty_like(&g, n);
        swiglu_into([&g, &u], [&out], n);
        out
    }

    fn sigmoid_gate_fused(a: CubeTensor, g: CubeTensor, n: usize, gate: [usize; 3]) -> CubeTensor {
        let a = burn_cubecl::kernel::into_contiguous(a);
        let g = burn_cubecl::kernel::into_contiguous(g);
        let out = empty_like(&a, n);
        sigmoid_gate_into([&a, &g], [&out], n, gate);
        out
    }

    fn rms_norm_gated_fused(
        x: CubeTensor,
        w: CubeTensor,
        z: CubeTensor,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> CubeTensor {
        let x = burn_cubecl::kernel::into_contiguous(x);
        let w = burn_cubecl::kernel::into_contiguous(w);
        let z = burn_cubecl::kernel::into_contiguous(z);
        let out = empty_like(&x, rows * n);
        rms_norm_gated_into([&x, &w, &z], [&out], [rows, n], eps);
        out
    }

    fn gdn_qkv_fused(
        conv: CubeTensor,
        tokens: usize,
        heads: [usize; 3],
        eps: f32,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let [nk, nv, d] = heads;
        let conv = burn_cubecl::kernel::into_contiguous(conv);
        let q = empty_like(&conv, tokens * nk * d);
        let k = empty_like(&conv, tokens * nk * d);
        let v = empty_like(&conv, tokens * nv * d);
        let threads = d.next_power_of_two().clamp(32, 256);
        let units = launch_units(&conv.client, threads);
        kernel::gdn_qkv_kernel::launch(
            &conv.client.clone(),
            konyok_backend::cube_count(tokens * (2 * nk + nv)),
            cubecl::CubeDim::new_1d(units as u32),
            conv.into_tensor_arg(),
            q.clone().into_tensor_arg(),
            k.clone().into_tensor_arg(),
            v.clone().into_tensor_arg(),
            nk as u32,
            nv as u32,
            eps,
            (tokens * (2 * nk + nv)) as u32,
            d,
            threads,
            units,
        );
        (q, k, v)
    }

    fn hadamard_fused(
        x: CubeTensor,
        signs: CubeTensor,
        has_signs: bool,
        rows: usize,
        n: usize,
        block: usize,
        perm: [usize; 3],
        inverse: bool,
    ) -> CubeTensor {
        let x = burn_cubecl::kernel::into_contiguous(x);
        let signs = burn_cubecl::kernel::into_contiguous(signs);
        let out = empty_like(&x, rows * n);
        hadamard_into(
            [&x, &signs],
            [&out],
            [rows, n, block],
            perm,
            [has_signs, inverse],
        );
        out
    }

    fn kv_store_fused(
        k: CubeTensor,
        v: CubeTensor,
        k_pool: CubeTensor,
        v_pool: CubeTensor,
        step: CubeTensor,
        table: CubeTensor,
        at: [usize; 4],
        mode: u32,
        dev_row: bool,
        dev_page: bool,
    ) -> (CubeTensor, CubeTensor) {
        let k_pool = burn_cubecl::kernel::into_contiguous(k_pool);
        let v_pool = burn_cubecl::kernel::into_contiguous(v_pool);
        kv_store_launch(
            [&k, &v, &step, &table],
            [&k_pool, &v_pool],
            at,
            mode,
            [dev_row, dev_page],
        );
        (k_pool, v_pool)
    }

    fn argmax_rows_fused(x: CubeTensor, rows: usize, n: usize) -> CubeTensor {
        let x = burn_cubecl::kernel::into_contiguous(x);
        let client = x.client.clone();
        let units = launch_units(&client, 256);
        let parts = n.div_ceil(4096).clamp(1, 256);
        let chunk = n.div_ceil(parts);
        let mk = |len: usize, dtype: burn::tensor::DType| {
            konyok_backend::kernel_output(
                client.clone(),
                x.device.clone(),
                burn::tensor::Shape::new([len]),
                dtype,
            )
        };
        let pv = mk(rows * parts, burn::tensor::DType::F32);
        let pi = mk(rows * parts, burn::tensor::DType::U32);
        let out = mk(rows, burn::tensor::DType::U32);
        kernel::argmax_part_kernel::launch(
            &client,
            cubecl::CubeCount::Static(parts as u32, rows as u32, 1),
            cubecl::CubeDim::new_1d(units as u32),
            x.into_tensor_arg(),
            pv.clone().into_tensor_arg(),
            pi.clone().into_tensor_arg(),
            n as u32,
            chunk as u32,
            parts as u32,
            units,
        );
        let final_units = launch_units(&client, 64);
        kernel::argmax_final_kernel::launch(
            &client,
            cubecl::CubeCount::Static(rows as u32, 1, 1),
            cubecl::CubeDim::new_1d(final_units as u32),
            pv.into_tensor_arg(),
            pi.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            parts as u32,
            final_units,
        );
        out
    }

    fn norm_hadamard_fused(
        a: CubeTensor,
        b: CubeTensor,
        w: CubeTensor,
        signs: CubeTensor,
        flags: [bool; 4],
        rows: usize,
        n: usize,
        block: usize,
        eps: f32,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let [summed, _, half, _] = flags;
        let a = burn_cubecl::kernel::into_contiguous(a);
        let b = burn_cubecl::kernel::into_contiguous(b);
        let w = burn_cubecl::kernel::into_contiguous(w);
        let signs = burn_cubecl::kernel::into_contiguous(signs);
        let sum = empty_like(&a, if summed { rows * n } else { 1 });
        let normed = empty_like(&a, rows * n);
        let (out, out_h) = transformed_out(&a, rows * n, half);
        let q8 = wanted_codes(&out, rows * n, block, half);
        let (xq, xd, xs) = q8_args(&q8, &out, rows * n);
        launch_norm_transform(
            [&a, &b, &w, &signs],
            [&sum, &normed],
            [out.clone(), out_h.clone(), xq, xd, xs].map(CubeTensor::into_tensor_arg),
            [rows, n, block],
            flags,
            eps,
            q8.is_some(),
        );
        if let Some(codes) = &q8 {
            crate::q8::publish(&out, codes);
        }
        (sum, normed, if half { out_h } else { out })
    }

    fn swiglu_hadamard_fused(
        g: CubeTensor,
        u: CubeTensor,
        signs: CubeTensor,
        flags: [bool; 2],
        rows: usize,
        n: usize,
        block: usize,
    ) -> (CubeTensor, CubeTensor) {
        let half = flags[1];
        let g = burn_cubecl::kernel::into_contiguous(g);
        let u = burn_cubecl::kernel::into_contiguous(u);
        let signs = burn_cubecl::kernel::into_contiguous(signs);
        let mid = empty_like(&g, rows * n);
        let (out, out_h) = transformed_out(&g, rows * n, half);
        let q8 = wanted_codes(&out, rows * n, block, half);
        let views = code_views(&q8, rows * n);
        swiglu_hadamard_into(
            [&g, &u, &signs],
            [&mid, if half { &out_h } else { &out }],
            views
                .as_ref()
                .map(|(codes, deltas, sums)| [codes, deltas, sums]),
            [rows, n, block],
            flags,
        );
        if let Some(codes) = &q8 {
            crate::q8::publish(&out, codes);
        }
        (mid, if half { out_h } else { out })
    }

    fn gate_hadamard_fused(
        a: CubeTensor,
        g: CubeTensor,
        signs: CubeTensor,
        flags: [bool; 2],
        rows: usize,
        n: usize,
        block: usize,
        gate: [usize; 3],
    ) -> (CubeTensor, CubeTensor) {
        let half = flags[1];
        let a = burn_cubecl::kernel::into_contiguous(a);
        let g = burn_cubecl::kernel::into_contiguous(g);
        let signs = burn_cubecl::kernel::into_contiguous(signs);
        let gated = empty_like(&a, rows * n);
        let (out, out_h) = transformed_out(&a, rows * n, half);
        let q8 = wanted_codes(&out, rows * n, block, half);
        let views = code_views(&q8, rows * n);
        gate_hadamard_into(
            [&a, &g, &signs],
            [&gated, if half { &out_h } else { &out }],
            views
                .as_ref()
                .map(|(codes, deltas, sums)| [codes, deltas, sums]),
            [rows, n, block],
            gate,
            flags,
        );
        if let Some(codes) = &q8 {
            crate::q8::publish(&out, codes);
        }
        (gated, if half { out_h } else { out })
    }

    fn norm_gated_hadamard_fused(
        x: CubeTensor,
        w: CubeTensor,
        z: CubeTensor,
        signs: CubeTensor,
        flags: [bool; 2],
        rows: usize,
        n: usize,
        d: usize,
        block: usize,
        perm: [usize; 2],
        eps: f32,
    ) -> (CubeTensor, CubeTensor) {
        let [_, half] = flags;
        let x = burn_cubecl::kernel::into_contiguous(x);
        let w = burn_cubecl::kernel::into_contiguous(w);
        let z = burn_cubecl::kernel::into_contiguous(z);
        let signs = burn_cubecl::kernel::into_contiguous(signs);
        let y = empty_like(&x, rows * n);
        let (out, out_h) = transformed_out(&x, rows * n, half);
        norm_gated_hadamard_into(
            [&x, &w, &z, &signs],
            [&y, if half { &out_h } else { &out }],
            [rows, n, d, block],
            perm,
            eps,
            flags,
        );
        (y, if half { out_h } else { out })
    }
}

/// M4-S1a, `ops.rms_norm`, a = `[rows, n, eps]`; moved from [`launch_rms_norm_on`] (its
/// `rms_norm_kernel::launch`; `units = launch_units(client, threads)` inside). `ins = [x, w]`,
/// `outs = [out]` (`rows · n`). `threads`: [`rms_norm_threads`] in production (the wrapper's).
pub(crate) fn rms_norm_into(
    ins: [&CubeTensor; 2],
    outs: [&CubeTensor; 1],
    [rows, n]: [usize; 2],
    eps: f32,
    threads: usize,
) {
    let _t = konyok_backend::ltrace::scope("ops.rms_norm", &[rows as u32, n as u32, eps.to_bits()]);
    let [x, w] = ins;
    let [out] = outs;
    let units = launch_units(&x.client, threads);
    kernel::rms_norm_kernel::launch(
        &x.client.clone(),
        konyok_backend::cube_count(rows),
        cubecl::CubeDim::new_1d(units as u32),
        x.clone().into_tensor_arg(),
        w.clone().into_tensor_arg(),
        out.clone().into_tensor_arg(),
        n as u32,
        1.0 / n as f32,
        eps,
        rows as u32,
        threads,
        units,
    );
}

/// M4-S1a, `ops.swiglu`, a = `[len (elements of g), n]`; moved from `OpsCube::swiglu_fused`
/// (the `elemwise(g, n)` grid inside). `ins = [g, u]`, `outs = [out]` (`n`).
pub(crate) fn swiglu_into(ins: [&CubeTensor; 2], outs: [&CubeTensor; 1], n: usize) {
    let _t = konyok_backend::ltrace::scope(
        "ops.swiglu",
        &[ins[0].meta.shape().num_elements() as u32, n as u32],
    );
    let [g, u] = ins;
    let [out] = outs;
    let (count, dim) = elemwise(g, n);
    kernel::swiglu_kernel::launch(
        &g.client.clone(),
        count,
        dim,
        g.clone().into_tensor_arg(),
        u.clone().into_tensor_arg(),
        out.clone().into_tensor_arg(),
        n as u32,
    );
}

/// M4-S1a, `ops.sigmoid_gate`, a = `[len (elements of a), n, gate[0], gate[1], gate[2]]`; moved
/// from `OpsCube::sigmoid_gate_fused`. `ins = [a, g]`, `outs = [out]` (`n`); `gate = [width,
/// stride, off]`.
pub(crate) fn sigmoid_gate_into(
    ins: [&CubeTensor; 2],
    outs: [&CubeTensor; 1],
    n: usize,
    gate: [usize; 3],
) {
    let _t = konyok_backend::ltrace::scope(
        "ops.sigmoid_gate",
        &[
            ins[0].meta.shape().num_elements() as u32,
            n as u32,
            gate[0] as u32,
            gate[1] as u32,
            gate[2] as u32,
        ],
    );
    let [a, g] = ins;
    let [out] = outs;
    let [width, stride, off] = gate;
    let (count, dim) = elemwise(a, n);
    kernel::sigmoid_gate_kernel::launch(
        &a.client.clone(),
        count,
        dim,
        a.clone().into_tensor_arg(),
        g.clone().into_tensor_arg(),
        out.clone().into_tensor_arg(),
        n as u32,
        width as u32,
        stride as u32,
        off as u32,
    );
}

/// M4-S1a, `ops.hadamard`, a = `[has_signs, rows, n, block, perm[0], perm[1], perm[2],
/// inverse]`; moved from `OpsCube::hadamard_fused`. `ins = [x, signs]` (`signs` unread unless
/// `has_signs`), `outs = [out]` (`rows · n`); `perm = [hd, nk, rep]`.
pub(crate) fn hadamard_into(
    ins: [&CubeTensor; 2],
    outs: [&CubeTensor; 1],
    [rows, n, block]: [usize; 3],
    perm: [usize; 3],
    [has_signs, inverse]: [bool; 2],
) {
    let _t = konyok_backend::ltrace::scope(
        "ops.hadamard",
        &[
            u32::from(has_signs),
            rows as u32,
            n as u32,
            block as u32,
            perm[0] as u32,
            perm[1] as u32,
            perm[2] as u32,
            u32::from(inverse),
        ],
    );
    let [x, signs] = ins;
    let [out] = outs;
    let [hd, nk, rep] = perm;
    let units = launch_units(&x.client, (block / 2).clamp(1, 256));
    kernel::hadamard_kernel::launch(
        &x.client.clone(),
        konyok_backend::cube_count(rows * (n / block)),
        cubecl::CubeDim::new_1d(units as u32),
        x.clone().into_tensor_arg(),
        signs.clone().into_tensor_arg(),
        out.clone().into_tensor_arg(),
        n as u32,
        hd as u32,
        nk as u32,
        rep as u32,
        u32::from(has_signs),
        1.0 / (block as f32).sqrt(),
        (rows * (n / block)) as u32,
        block,
        units,
        inverse,
    );
}

/// M4-S1b, `ops.norm_hadamard`, a = `[flags[0..4], rows, n, block, eps]` (`flags = [has_b,
/// has_signs, half, skip_normed]`); moved from `OpsCube::norm_hadamard_fused` (`bpc`,
/// `norm_steps`, `norm_cols_pre` inside). `ins = [a, b, w, signs]`, `outs = [sum, normed, out]`
/// (`out` f16 when `half`, else f32; the kernel's other transformed output is a 1-element
/// placeholder made inside, as `transformed_out` makes it); `q8`: the Q8_1 views `[xq, xd, xs]`
/// of a `crate::q8` scratch (`None`: `out` three times, unread).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn norm_hadamard_into(
    ins: [&CubeTensor; 4],
    outs: [&CubeTensor; 3],
    q8: Option<[&CubeTensor; 3]>,
    [rows, n, block]: [usize; 3],
    eps: f32,
    flags: [bool; 4],
) {
    let _t = konyok_backend::ltrace::scope(
        "ops.norm_hadamard",
        &[
            u32::from(flags[0]),
            u32::from(flags[1]),
            u32::from(flags[2]),
            u32::from(flags[3]),
            rows as u32,
            n as u32,
            block as u32,
            eps.to_bits(),
        ],
    );
    let [a, b, w, signs] = ins;
    let [sum, normed, out] = outs;
    launch_norm_transform(
        [a, b, w, signs],
        [sum, normed],
        transformed_args(out, flags[2], q8),
        [rows, n, block],
        flags,
        eps,
        q8.is_some(),
    );
}

/// M4-S1c, `ops.swiglu_hadamard`, a = `[flags[0], flags[1], rows, n, block]` (`flags =
/// [has_signs, half]`); moved from `OpsCube::swiglu_hadamard_fused`. `ins = [g, u, signs]`,
/// `outs = [mid, out]` (`out` as in [`norm_hadamard_into`]); `q8` as there.
pub(crate) fn swiglu_hadamard_into(
    ins: [&CubeTensor; 3],
    outs: [&CubeTensor; 2],
    q8: Option<[&CubeTensor; 3]>,
    [rows, n, block]: [usize; 3],
    flags: [bool; 2],
) {
    let _t = konyok_backend::ltrace::scope(
        "ops.swiglu_hadamard",
        &[
            u32::from(flags[0]),
            u32::from(flags[1]),
            rows as u32,
            n as u32,
            block as u32,
        ],
    );
    let [has_signs, half] = flags;
    let [g, u, signs] = ins;
    let [mid, out] = outs;
    let [out_single, out_half, codes, deltas, sums] = transformed_args(out, half, q8);
    let cubes = rows * (n / block);
    let units = producer_units(&g.client, q8.is_some());
    kernel::swiglu_hadamard_kernel::launch(
        &g.client.clone(),
        konyok_backend::cube_count(cubes),
        cubecl::CubeDim::new_1d(units as u32),
        g.clone().into_tensor_arg(),
        u.clone().into_tensor_arg(),
        signs.clone().into_tensor_arg(),
        mid.clone().into_tensor_arg(),
        out_single,
        out_half,
        n as u32,
        u32::from(has_signs),
        1.0 / (block as f32).sqrt(),
        cubes as u32,
        half,
        codes,
        deltas,
        sums,
        block,
        q8.is_some(),
        units,
    );
}

/// M4-S1c, `ops.gate_hadamard`, a = `[flags[0], flags[1], rows, n, block, gate[0], gate[1],
/// gate[2]]`; moved from `OpsCube::gate_hadamard_fused`. `ins = [a, g, signs]`, `outs = [gated,
/// out]`; `q8` as in [`norm_hadamard_into`].
pub(crate) fn gate_hadamard_into(
    ins: [&CubeTensor; 3],
    outs: [&CubeTensor; 2],
    q8: Option<[&CubeTensor; 3]>,
    [rows, n, block]: [usize; 3],
    gate: [usize; 3],
    flags: [bool; 2],
) {
    let _t = konyok_backend::ltrace::scope(
        "ops.gate_hadamard",
        &[
            u32::from(flags[0]),
            u32::from(flags[1]),
            rows as u32,
            n as u32,
            block as u32,
            gate[0] as u32,
            gate[1] as u32,
            gate[2] as u32,
        ],
    );
    let [has_signs, half] = flags;
    let [width, stride, off] = gate;
    let [a, g, signs] = ins;
    let [gated, out] = outs;
    let [out_single, out_half, codes, deltas, sums] = transformed_args(out, half, q8);
    let cubes = rows * (n / block);
    let units = producer_units(&a.client, q8.is_some());
    kernel::gate_hadamard_kernel::launch(
        &a.client.clone(),
        konyok_backend::cube_count(cubes),
        cubecl::CubeDim::new_1d(units as u32),
        a.clone().into_tensor_arg(),
        g.clone().into_tensor_arg(),
        signs.clone().into_tensor_arg(),
        gated.clone().into_tensor_arg(),
        out_single,
        out_half,
        n as u32,
        width as u32,
        stride as u32,
        off as u32,
        u32::from(has_signs),
        1.0 / (block as f32).sqrt(),
        cubes as u32,
        half,
        codes,
        deltas,
        sums,
        block,
        q8.is_some(),
        units,
    );
}

/// M4-S1d, `ops.rms_norm_gated`, a = `[rows, n, eps]`; moved from
/// `OpsCube::rms_norm_gated_fused` (`threads = gated_threads(n)` inside). `ins = [x, w, z]`,
/// `outs = [out]`.
pub(crate) fn rms_norm_gated_into(
    ins: [&CubeTensor; 3],
    outs: [&CubeTensor; 1],
    [rows, n]: [usize; 2],
    eps: f32,
) {
    let _t = konyok_backend::ltrace::scope(
        "ops.rms_norm_gated",
        &[rows as u32, n as u32, eps.to_bits()],
    );
    let [x, w, z] = ins;
    let [out] = outs;
    let threads = gated_threads(n);
    let units = launch_units(&x.client, threads);
    kernel::rms_norm_gated_kernel::launch(
        &x.client.clone(),
        konyok_backend::cube_count(rows),
        cubecl::CubeDim::new_1d(units as u32),
        x.clone().into_tensor_arg(),
        w.clone().into_tensor_arg(),
        z.clone().into_tensor_arg(),
        out.clone().into_tensor_arg(),
        n as u32,
        1.0 / n as f32,
        eps,
        rows as u32,
        threads,
        units,
    );
}

/// M4-S1d, `ops.norm_gated_hadamard`, a = `[flags[0], flags[1], rows, n, d, block, perm[0],
/// perm[1], eps]` (`flags = [has_signs, half]`); moved from `OpsCube::norm_gated_hadamard_fused`.
/// `ins = [x, w, z, signs]`, `outs = [y, out]` (`out` as in [`norm_hadamard_into`]).
pub(crate) fn norm_gated_hadamard_into(
    ins: [&CubeTensor; 4],
    outs: [&CubeTensor; 2],
    [rows, n, d, block]: [usize; 4],
    perm: [usize; 2],
    eps: f32,
    flags: [bool; 2],
) {
    let _t = konyok_backend::ltrace::scope(
        "ops.norm_gated_hadamard",
        &[
            u32::from(flags[0]),
            u32::from(flags[1]),
            rows as u32,
            n as u32,
            d as u32,
            block as u32,
            perm[0] as u32,
            perm[1] as u32,
            eps.to_bits(),
        ],
    );
    let [x, w, z, signs] = ins;
    let [y, out] = outs;
    let [nk, rep] = perm;
    let [has_signs, half] = flags;
    let other = other_placeholder(x, half);
    let units = producer_units(&x.client, false);
    let (out_t, out_h) = if half { (&other, out) } else { (out, &other) };
    kernel::norm_gated_hadamard_kernel::launch(
        &x.client.clone(),
        konyok_backend::cube_count(rows * (n / block)),
        cubecl::CubeDim::new_1d(units as u32),
        x.clone().into_tensor_arg(),
        w.clone().into_tensor_arg(),
        z.clone().into_tensor_arg(),
        signs.clone().into_tensor_arg(),
        y.clone().into_tensor_arg(),
        out_t.clone().into_tensor_arg(),
        out_h.clone().into_tensor_arg(),
        n as u32,
        nk as u32,
        rep as u32,
        1.0 / d as f32,
        eps,
        u32::from(has_signs),
        1.0 / (block as f32).sqrt(),
        (rows * (n / block)) as u32,
        d,
        half,
        block,
        PRO_THREADS,
        units,
    );
}

/// M4-S1e, `ops.kv_store`, a = `[at[0..4], mode, dev_row, dev_page, k's three dims, half]`
/// (`half`: both pools f16 and `mode` 1, the `kv_store_kernel::<f16>` instance); moved from
/// `OpsCube::kv_store_fused` (`heads`, `page_tokens`, `d` from the pool shape, the `elemwise`
/// grid, the `go!` macro and the f16 / f32 choice inside). `ins = [k, v, step, table]`, `outs =
/// [k_pool, v_pool]` (written in place; contiguous). `Err` when `k` or `v` is not rank 3 or a pool
/// not rank 4: the kernel reads `stride(0..3)` of `k` and `v`, and a missing stride is a garbage
/// read index, so a flat buffer would store wrong rows without an error.
pub(crate) fn kv_store_into(
    ins: [&CubeTensor; 4],
    outs: [&CubeTensor; 2],
    at: [usize; 4],
    mode: u32,
    dev: [bool; 2],
) -> konyok_core::Result<()> {
    let ranks = [ins[0], ins[1], outs[0], outs[1]].map(|t| t.meta.shape().num_dims());
    if ranks != [3, 3, 4, 4] {
        return Err(konyok_core::Error::InvalidInput(format!(
            "ops.kv_store: k, v, k_pool, v_pool must have ranks [3, 3, 4, 4], got {ranks:?}"
        )));
    }
    kv_store_launch(ins, outs, at, mode, dev);
    Ok(())
}

/// The launch of [`kv_store_into`]; the caller guarantees the ranks ([`kv_store`] by its types).
fn kv_store_launch(
    ins: [&CubeTensor; 4],
    outs: [&CubeTensor; 2],
    at: [usize; 4],
    mode: u32,
    [dev_row, dev_page]: [bool; 2],
) {
    let ks = ins[0].meta.shape().to_vec();
    let half = outs[0].dtype == burn::tensor::DType::F16
        && outs[1].dtype == burn::tensor::DType::F16
        && mode == 1;
    let a = [
        at[0] as u32,
        at[1] as u32,
        at[2] as u32,
        at[3] as u32,
        mode,
        u32::from(dev_row),
        u32::from(dev_page),
        ks.first().copied().unwrap_or_default() as u32,
        ks.get(1).copied().unwrap_or_default() as u32,
        ks.get(2).copied().unwrap_or_default() as u32,
        u32::from(half),
    ];
    let _t = konyok_backend::ltrace::scope("ops.kv_store", &a);
    let [t0, m, page, row] = at;
    let [k, v, step, table] = ins;
    let [k_pool, v_pool] = outs;
    let shape = k_pool.meta.shape().to_vec();
    let (heads, page_tokens, d) = (shape[1], shape[2], shape[3]);
    let units = heads * m * d;
    let (count, dim) = elemwise(k_pool, units);
    macro_rules! go {
        ($t:ty) => {
            kernel::kv_store_kernel::launch::<$t>(
                &k_pool.client.clone(),
                count,
                dim,
                k.clone().into_tensor_arg(),
                v.clone().into_tensor_arg(),
                k_pool.clone().into_tensor_arg(),
                v_pool.clone().into_tensor_arg(),
                units as u32,
                heads as u32,
                m as u32,
                t0 as u32,
                page as u32,
                row as u32,
                page_tokens as u32,
                step.clone().into_tensor_arg(),
                table.clone().into_tensor_arg(),
                d,
                mode,
                dev_row,
                dev_page,
            )
        };
    }
    if half {
        go!(half::f16);
    } else {
        go!(f32);
    }
}

/// M4-S1f, `ops.ngpt_residual`, a = `[rows, n, eps, renorm]`; moved from
/// `OpsCube::ngpt_residual_fused` (`threads = rms_norm_threads(n, rows)` and `row_plane` inside).
/// `ins = [x, f, alpha, w]`, `outs = [out]`.
pub(crate) fn ngpt_residual_into(
    ins: [&CubeTensor; 4],
    outs: [&CubeTensor; 1],
    [rows, n]: [usize; 2],
    eps: f32,
    renorm: bool,
) {
    let _t = konyok_backend::ltrace::scope(
        "ops.ngpt_residual",
        &[rows as u32, n as u32, eps.to_bits(), u32::from(renorm)],
    );
    let [x, f, alpha, w] = ins;
    let out = outs[0];
    let threads = rms_norm_threads(n, rows);
    let client = x.client.clone();
    let units = launch_units(&client, threads);
    kernel::ngpt_residual_kernel::launch(
        &client,
        konyok_backend::cube_count(rows),
        cubecl::CubeDim::new_1d(units as u32),
        x.clone().into_tensor_arg(),
        f.clone().into_tensor_arg(),
        alpha.clone().into_tensor_arg(),
        w.clone().into_tensor_arg(),
        out.clone().into_tensor_arg(),
        n as u32,
        1.0 / n as f32,
        eps,
        rows as u32,
        renorm,
        threads,
        units,
        row_plane(&client, threads, units),
    );
}

/// M4-S1f, `ops.glu_norm`, a = `[rows, n, eps, flags[0], flags[1]]` (`flags = [has_us,
/// sigmoid]`); moved from `OpsCube::glu_norm_fused` (`threads`, `row_plane` inside). `ins = [g,
/// gs, u, us, w]`, `outs = [out]`.
pub(crate) fn glu_norm_into(
    ins: [&CubeTensor; 5],
    outs: [&CubeTensor; 1],
    [rows, n]: [usize; 2],
    eps: f32,
    flags: [bool; 2],
) {
    let _t = konyok_backend::ltrace::scope(
        "ops.glu_norm",
        &[
            rows as u32,
            n as u32,
            eps.to_bits(),
            u32::from(flags[0]),
            u32::from(flags[1]),
        ],
    );
    let [g, gs, u, us, w] = ins;
    let out = outs[0];
    let threads = rms_norm_threads(n, rows);
    let client = g.client.clone();
    let units = launch_units(&client, threads);
    kernel::glu_norm_kernel::launch(
        &client,
        konyok_backend::cube_count(rows),
        cubecl::CubeDim::new_1d(units as u32),
        g.clone().into_tensor_arg(),
        gs.clone().into_tensor_arg(),
        u.clone().into_tensor_arg(),
        us.clone().into_tensor_arg(),
        w.clone().into_tensor_arg(),
        out.clone().into_tensor_arg(),
        n as u32,
        1.0 / n as f32,
        eps,
        rows as u32,
        u32::from(flags[1]),
        flags[0],
        threads,
        units,
        row_plane(&client, threads, units),
    );
}

/// The nGPT row kernels' plane width: the device's fixed plane width when it has plane ops and
/// it divides `threads`; 0 (the shared-memory reduction) otherwise, with fewer units than threads,
/// or with `KONYOK_NGPT_PLANE=0`.
fn row_plane(client: &cubecl::client::Client, threads: usize, units: usize) -> usize {
    if units < threads || !crate::knobs::kernels::get().ngpt_plane {
        return 0;
    }
    let p = client.properties();
    let hw = &p.hardware;
    let pw = hw.plane_size_min as usize;
    if p.features.plane.contains(cubecl::features::Plane::Ops)
        && hw.plane_size_max == hw.plane_size_min
        && pw > 0
        && threads.is_multiple_of(pw)
    {
        pw
    } else {
        0
    }
}

fn elemwise(x: &CubeTensor, units: usize) -> (cubecl::CubeCount, cubecl::CubeDim) {
    let dim = cubecl::CubeDim::new(&x.client, units.max(1));
    (
        cubecl::calculate_cube_count_elemwise(&x.client, units.max(1), dim),
        dim,
    )
}

/// Fused RMSNorm (shapes checked by the caller: `w.dims() == [last dim]`).
pub fn rms_norm<const D: usize>(x: Tensor<D>, w: Tensor<1>, eps: f64) -> Tensor<D> {
    let dims = x.dims();
    let n = dims[D - 1];
    let rows = dims.iter().product::<usize>() / n.max(1);
    let y = <Dispatch as OpsCube>::rms_norm_fused(
        x.into_dispatch(),
        w.into_dispatch(),
        rows,
        n,
        eps as f32,
    );
    Tensor::<1>::from_dispatch(y).reshape(dims)
}

/// Fused LayerNorm over the last dimension (shapes checked by the caller: `w`, `b`: `[last dim]`).
pub fn layer_norm<const D: usize>(
    x: Tensor<D>,
    w: Tensor<1>,
    b: Option<Tensor<1>>,
    eps: f64,
) -> Tensor<D> {
    let dims = x.dims();
    let n = dims[D - 1];
    let rows = dims.iter().product::<usize>() / n.max(1);
    let has_b = b.is_some();
    let b = b.unwrap_or_else(|| w.clone());
    let y = <Dispatch as OpsCube>::layer_norm_fused(
        x.into_dispatch(),
        w.into_dispatch(),
        b.into_dispatch(),
        has_b,
        rows,
        n,
        eps as f32,
    );
    Tensor::<1>::from_dispatch(y).reshape(dims)
}

/// Fused block FWHT (shapes checked by the caller: `block` a power of two dividing the last dim).
pub fn fwht<const D: usize>(x: Tensor<D>, block: usize) -> Tensor<D> {
    let dims = x.dims();
    let blocks = dims.iter().product::<usize>() / block;
    let y = <Dispatch as OpsCube>::fwht_fused(x.into_dispatch(), blocks, block);
    Tensor::<1>::from_dispatch(y).reshape(dims)
}

/// Fused nGPT residual over rows of `x`, `f` (`[rows, n]`; `alpha`, `w`: `[n]`, checked by the caller).
pub fn ngpt_residual(
    x: Tensor<2>,
    f: Tensor<2>,
    alpha: Tensor<1>,
    w: Tensor<1>,
    eps: f64,
    renorm: bool,
) -> Tensor<2> {
    let dims = x.dims();
    let y = <Dispatch as OpsCube>::ngpt_residual_fused(
        x.into_dispatch(),
        f.into_dispatch(),
        alpha.into_dispatch(),
        w.into_dispatch(),
        dims[0],
        dims[1],
        eps as f32,
        renorm,
    );
    Tensor::<1>::from_dispatch(y).reshape(dims)
}

/// Fused `norm(act(g · gs) · (u [· us]))` over rows (`[rows, n]`; `gs`, `us`, `w`: `[n]`, checked by the caller).
#[allow(clippy::too_many_arguments)]
pub fn glu_norm(
    g: Tensor<2>,
    gs: Tensor<1>,
    u: Tensor<2>,
    us: Option<Tensor<1>>,
    w: Tensor<1>,
    eps: f64,
    sigmoid: bool,
) -> Tensor<2> {
    let dims = g.dims();
    let has_us = us.is_some();
    let us = us.unwrap_or_else(|| gs.clone());
    let y = <Dispatch as OpsCube>::glu_norm_fused(
        g.into_dispatch(),
        gs.into_dispatch(),
        u.into_dispatch(),
        us.into_dispatch(),
        w.into_dispatch(),
        dims[0],
        dims[1],
        eps as f32,
        [has_us, sigmoid],
    );
    Tensor::<1>::from_dispatch(y).reshape(dims)
}

/// Fused `silu(g) · u` (same shapes, checked by the caller).
pub fn swiglu<const D: usize>(g: Tensor<D>, u: Tensor<D>) -> Tensor<D> {
    let dims = g.dims();
    let n = dims.iter().product::<usize>();
    let y = <Dispatch as OpsCube>::swiglu_fused(g.into_dispatch(), u.into_dispatch(), n);
    Tensor::<1>::from_dispatch(y).reshape(dims)
}

/// Fused `a · sigmoid(g)` with the gate read in place (see `sigmoid_gate_kernel`); `a` is
/// `[rows, cols]`, `cols` a multiple of `width`.
pub fn sigmoid_gate(
    a: Tensor<2>,
    g: Tensor<2>,
    width: usize,
    g_stride: usize,
    g_off: usize,
) -> Tensor<2> {
    let dims = a.dims();
    let n = dims[0] * dims[1];
    let y = <Dispatch as OpsCube>::sigmoid_gate_fused(
        a.into_dispatch(),
        g.into_dispatch(),
        n,
        [width, g_stride, g_off],
    );
    Tensor::<1>::from_dispatch(y).reshape(dims)
}

/// Fused `silu(z) · rms_norm(x)·w` over rows of `x`, `z` (`[rows, n]`, `w`: `[n]`).
pub fn rms_norm_gated(x: Tensor<2>, w: Tensor<1>, z: Tensor<2>, eps: f64) -> Tensor<2> {
    let dims = x.dims();
    let y = <Dispatch as OpsCube>::rms_norm_gated_fused(
        x.into_dispatch(),
        w.into_dispatch(),
        z.into_dispatch(),
        dims[0],
        dims[1],
        eps as f32,
    );
    Tensor::<1>::from_dispatch(y).reshape(dims)
}

/// Fused GDN q/k/v preparation (`conv`: `[tokens, (2·nk + nv)·d]`) → the output tuple
/// (`[tokens, nk, d]` q, `[tokens, nk, d]` k, `[tokens, nv, d]` v).
pub fn gdn_qkv(
    conv: Tensor<2>,
    nk: usize,
    nv: usize,
    d: usize,
    eps: f64,
) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
    let tokens = conv.dims()[0];
    let (q, k, v) =
        <Dispatch as OpsCube>::gdn_qkv_fused(conv.into_dispatch(), tokens, [nk, nv, d], eps as f32);
    (
        Tensor::<1>::from_dispatch(q).reshape([tokens, nk, d]),
        Tensor::<1>::from_dispatch(k).reshape([tokens, nk, d]),
        Tensor::<1>::from_dispatch(v).reshape([tokens, nv, d]),
    )
}

/// Fused Hadamard transform of `[rows, n]` (see `hadamard_kernel`; validated by the caller).
pub fn hadamard(
    x: Tensor<2>,
    signs: Option<Tensor<1>>,
    block: usize,
    perm: Option<(usize, usize, usize)>,
    inverse: bool,
) -> Tensor<2> {
    let dims = x.dims();
    let (hd, nk, rep) = perm.filter(|p| p.2 > 1).unwrap_or((1, 1, 1));
    let has = signs.is_some();
    let s = match signs {
        Some(s) => s.into_dispatch(),
        None => x.clone().into_dispatch(),
    };
    let y = <Dispatch as OpsCube>::hadamard_fused(
        x.into_dispatch(),
        s,
        has,
        dims[0],
        dims[1],
        block,
        [hd, nk, rep],
        inverse,
    );
    Tensor::<1>::from_dispatch(y).reshape(dims)
}

/// Fused `a (+ b)` → RMSNorm → Hadamard (see `norm_hadamard_kernel`; validated by the caller:
/// `a`, `b` `[rows, n]`, `w`, `signs` `[n]`, `block` a power of two dividing `n`). Returns
/// `(a + b` when `b` is given`, normed, transformed)`.
pub fn norm_hadamard(
    a: Tensor<2>,
    b: Option<Tensor<2>>,
    w: Tensor<1>,
    signs: Option<Tensor<1>>,
    block: usize,
    eps: f64,
    half: [bool; 2],
) -> (Option<Tensor<2>>, Tensor<2>, Tensor<2>) {
    let [half, skip_normed] = half;
    let dims = a.dims();
    let has_b = b.is_some();
    let has_s = signs.is_some();
    let bb = b.unwrap_or_else(|| a.clone()).into_dispatch();
    let s = signs.unwrap_or_else(|| w.clone()).into_dispatch();
    let (sum, normed, out) = <Dispatch as OpsCube>::norm_hadamard_fused(
        a.into_dispatch(),
        bb,
        w.into_dispatch(),
        s,
        [has_b, has_s, half, skip_normed],
        dims[0],
        dims[1],
        block,
        eps as f32,
    );
    let sum = has_b.then(|| Tensor::<1>::from_dispatch(sum).reshape(dims));
    (
        sum,
        Tensor::<1>::from_dispatch(normed).reshape(dims),
        Tensor::<1>::from_dispatch(out).reshape(dims),
    )
}

/// Fused `silu(g) · u` → Hadamard (`[rows, n]`, validated by the caller). Returns `(mid,
/// transformed)`.
pub fn swiglu_hadamard(
    g: Tensor<2>,
    u: Tensor<2>,
    signs: Option<Tensor<1>>,
    block: usize,
    half: bool,
) -> (Tensor<2>, Tensor<2>) {
    let dims = g.dims();
    let has_s = signs.is_some();
    let s = signs
        .unwrap_or_else(|| g.clone().reshape([dims[0] * dims[1]]))
        .into_dispatch();
    let (mid, out) = <Dispatch as OpsCube>::swiglu_hadamard_fused(
        g.into_dispatch(),
        u.into_dispatch(),
        s,
        [has_s, half],
        dims[0],
        dims[1],
        block,
    );
    (
        Tensor::<1>::from_dispatch(mid).reshape(dims),
        Tensor::<1>::from_dispatch(out).reshape(dims),
    )
}

/// Fused `a · sigmoid(g)` (gate read in place, see [`sigmoid_gate`]) → Hadamard. Returns
/// `(gated, transformed)`.
pub fn gate_hadamard(
    a: Tensor<2>,
    g: Tensor<2>,
    gate: [usize; 3],
    signs: Option<Tensor<1>>,
    block: usize,
    half: bool,
) -> (Tensor<2>, Tensor<2>) {
    let dims = a.dims();
    let has_s = signs.is_some();
    let s = signs
        .unwrap_or_else(|| a.clone().reshape([dims[0] * dims[1]]))
        .into_dispatch();
    let (gated, out) = <Dispatch as OpsCube>::gate_hadamard_fused(
        a.into_dispatch(),
        g.into_dispatch(),
        s,
        [has_s, half],
        dims[0],
        dims[1],
        block,
        gate,
    );
    (
        Tensor::<1>::from_dispatch(gated).reshape(dims),
        Tensor::<1>::from_dispatch(out).reshape(dims),
    )
}

/// Fused `silu(z) · rms_norm(x)·w` over groups of `d` → grouped permutation (`[nk, rep]`) →
/// Hadamard (`x`, `z` `[rows, n]`, validated by the caller). Returns `(y, transformed)`.
#[allow(clippy::too_many_arguments)]
pub fn norm_gated_hadamard(
    x: Tensor<2>,
    w: Tensor<1>,
    z: Tensor<2>,
    d: usize,
    perm: [usize; 2],
    signs: Option<Tensor<1>>,
    block: usize,
    eps: f64,
    half: bool,
) -> (Tensor<2>, Tensor<2>) {
    let dims = x.dims();
    let has_s = signs.is_some();
    let s = signs.unwrap_or_else(|| w.clone()).into_dispatch();
    let (y, out) = <Dispatch as OpsCube>::norm_gated_hadamard_fused(
        x.into_dispatch(),
        w.into_dispatch(),
        z.into_dispatch(),
        s,
        [has_s, half],
        dims[0],
        dims[1],
        d,
        block,
        perm,
        eps as f32,
    );
    (
        Tensor::<1>::from_dispatch(y).reshape(dims),
        Tensor::<1>::from_dispatch(out).reshape(dims),
    )
}

/// Fused KV append (see `kv_store_kernel`): rows `t0 .. t0 + m` of `k`, `v` (`[h, n, d]`, any
/// strides) rounded by `mode` into page `page`, rows `row ..` of the pools (`[pages, h, pt, d]`).
/// Returns the pools (the same buffers, written in place, when they were contiguous).
#[allow(clippy::too_many_arguments)]
pub fn kv_store(
    k: Tensor<3>,
    v: Tensor<3>,
    k_pool: Tensor<4>,
    v_pool: Tensor<4>,
    t0: usize,
    m: usize,
    page: usize,
    row: usize,
    mode: u32,
    table: Option<&Tensor<1, burn::tensor::Int>>,
) -> (Tensor<4>, Tensor<4>) {
    let dims = k_pool.dims();
    let pt = dims[2];
    let device = k.device();
    let step = crate::step::buffer(&device);
    let dev_row = crate::step::active_pos(&device).is_some_and(|p| m == 1 && p % pt == row);
    let dev_page = dev_row && table.is_some();
    let table = table.cloned().unwrap_or_else(|| step.clone());
    let (kp, vp) = <Dispatch as OpsCube>::kv_store_fused(
        k.into_dispatch(),
        v.into_dispatch(),
        k_pool.into_dispatch(),
        v_pool.into_dispatch(),
        step.into_dispatch(),
        table.into_dispatch(),
        [t0, m, page, row],
        mode,
        dev_row,
        dev_page,
    );
    (
        Tensor::<4>::from_dispatch(kp).reshape(dims),
        Tensor::<4>::from_dispatch(vp).reshape(dims),
    )
}

/// Each row's first maximum (lowest column on ties, NaN skipped) of `x` (`[rows, n]`, `n < 2³²`),
/// computed on the device; only the `rows` indices are read back. `None` for a row with no
/// non-NaN value. Two launches (≤ 256 parts per row, then one cube per row).
pub fn argmax_rows(x: Tensor<2>) -> konyok_core::Result<Vec<Option<u32>>> {
    let [rows, n] = x.dims();
    if rows == 0 || n == 0 {
        return Ok(vec![None; rows]);
    }
    let out = <Dispatch as OpsCube>::argmax_rows_fused(x.into_dispatch(), rows, n);
    let ids = Tensor::<1, burn::tensor::Int>::from_dispatch(out)
        .into_data()
        .convert::<u32>()
        .try_into_vec::<u32>()
        .map_err(|e| konyok_core::Error::Backend(format!("argmax download: {e:?}")))?;
    Ok(ids
        .into_iter()
        .map(|i| (i != u32::MAX).then_some(i))
        .collect())
}

#[cfg(test)]
#[path = "cube_s1_tests.rs"]
mod s1_tests;

#[cfg(test)]
#[path = "cube_ir_pins.rs"]
mod ir_pins;

#[cfg(test)]
#[path = "cube_unit_tests.rs"]
mod unit_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    fn cube_device() -> Option<Device> {
        konyok_backend::BackendRegistry::require("cpu")
            .ok()
            .and_then(|_| konyok_backend::open(&"cpu".parse().ok()?).ok())
    }

    fn data(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 7919 % 1013) as f32) / 300.0 - 1.7)
            .collect()
    }

    /// The row kernels' launch units on a device: unchanged where they fit (every GPU runtime's
    /// cube holds 256+ units), a warp-multiple power of two where only that fits, one unit on a
    /// runtime whose cubes are smaller than a warp (cube-cpu: its core count).
    #[test]
    fn row_kernel_units_fit_the_device() {
        for (n, rows) in [
            (1, 1),
            (100, 3),
            (128, 7),
            (4096, 2),
            (5120, 5),
            (128, 4096),
            (4096, 512),
            (80, 8),
            (256, 6),
        ] {
            let t = rms_norm_threads(n, rows);
            assert!((32..=256).contains(&t), "{n}x{rows}: {t}");
            for max in [256, 1024] {
                assert_eq!(fit_units(t, max), t, "{n}x{rows} on {max}");
            }
            for max in [1, 6, 16, 31] {
                assert_eq!(fit_units(t, max), 1, "{n}x{rows} on {max}");
            }
            let f = fit_units(t, 96);
            assert!(
                f <= 96 && f.is_power_of_two() && f >= 32.min(t),
                "{n}x{rows} on 96: {f}"
            );
        }
        assert_eq!(fit_units(256, 128), 128);
        assert_eq!(fit_units(128, 48), 32);
        if let Some(dev) = cube_device() {
            let x = Tensor::<2>::from_data(TensorData::new(data(3 * 100), [3, 100]), &dev);
            let c = x.try_into_primitive::<CubeBackend>().unwrap();
            let u = launch_units(&c.client, rms_norm_threads(100, 3));
            assert_eq!((u, max_units(&c.client)), (1, 1), "cpu");
        }
    }

    /// Fewer units per cube than partial sums (`launch_units` on a small-cube runtime) add the
    /// same sums in the same order: the same bits as one unit per sum. Rows of 1, 80, 100 (odd
    /// widths), 4096; 1, 7, 33 units and all of them, on every cube device of the build.
    #[test]
    fn rms_norm_fewer_units_same_bits() {
        let _ = konyok_core::link_plugins!(konyok_backend_cuda);
        for (spec, dev) in konyok_kernel::devices() {
            for (rows, n) in [(1usize, 1usize), (3, 100), (5, 80), (2, 4096)] {
                let x = Tensor::<2>::from_data(TensorData::new(data(rows * n), [rows, n]), &dev)
                    .try_into_primitive::<CubeBackend>()
                    .unwrap();
                let wv: Vec<f32> = data(n).iter().map(|v| v * 0.5 + 1.0).collect();
                let w = Tensor::<1>::from_data(TensorData::new(wv, [n]), &dev)
                    .try_into_primitive::<CubeBackend>()
                    .unwrap();
                let threads = rms_norm_threads(n, rows);
                let bits = |units: usize| -> Vec<u32> {
                    let y = launch_rms_norm_on(&x, &w, rows, n, 1e-6, threads, units);
                    konyok_kernel::read_f32(y)
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect()
                };
                let all = bits(threads);
                for units in [1usize, 7, 33] {
                    assert!(
                        bits(units) == all,
                        "{spec} {rows}x{n}: {units} of {threads} units"
                    );
                }
                assert!(
                    bits(launch_units(&x.client, threads)) == all,
                    "{spec} {rows}x{n}: launch_units"
                );
            }
        }
    }

    /// The fused LayerNorm against the host `layer_norm_rows` (f64 moments) within f32 rounding,
    /// with and without bias, through `tensor::layer_norm`; fewer units than partial sums give
    /// the same bits. Rows of 1, 80, 100 (odd widths), 1152 (siglip), 4096, on every cube device.
    #[test]
    fn layer_norm_matches_the_host_and_fewer_units_same_bits() {
        let _ = konyok_core::link_plugins!(konyok_backend_cuda);
        for (spec, dev) in konyok_kernel::devices() {
            for (rows, n) in [(1usize, 1usize), (3, 100), (5, 80), (4, 1152), (2, 4096)] {
                let xv: Vec<f32> = data(rows * n).iter().map(|v| v * 3.0 + 0.7).collect();
                let wv: Vec<f32> = data(n).iter().map(|v| v * 0.5 + 1.0).collect();
                let bv: Vec<f32> = data(n).iter().rev().map(|v| v * 0.25).collect();
                for bias in [false, true] {
                    let mut want = vec![0.0f32; rows * n];
                    crate::host::layer_norm_rows(
                        &xv,
                        &mut want,
                        n,
                        &wv,
                        bias.then_some(&bv[..]),
                        1e-5,
                    )
                    .unwrap();
                    let x = Tensor::<2>::from_data(TensorData::new(xv.clone(), [rows, n]), &dev);
                    let w = Tensor::<1>::from_data(TensorData::new(wv.clone(), [n]), &dev);
                    let b = bias
                        .then(|| Tensor::<1>::from_data(TensorData::new(bv.clone(), [n]), &dev));
                    let y =
                        crate::tensor::layer_norm(x.clone(), w.clone(), b.clone(), 1e-5).unwrap();
                    let got =
                        konyok_kernel::read_f32(y.try_into_primitive::<CubeBackend>().unwrap())
                            .unwrap();
                    for (i, (g, h)) in got.iter().zip(&want).enumerate() {
                        assert!(
                            (g - h).abs() <= 1e-5 * h.abs().max(1.0),
                            "{spec} {rows}x{n} b={bias} [{i}]: {g} vs {h}"
                        );
                    }
                    let prim = |t: Tensor<1>| t.try_into_primitive::<CubeBackend>().unwrap();
                    let (xc, wc) = (
                        x.try_into_primitive::<CubeBackend>().unwrap(),
                        prim(w.clone()),
                    );
                    let bc = prim(b.unwrap_or(w));
                    let threads = rms_norm_threads(n, rows);
                    let bits = |units: usize| -> Vec<u32> {
                        let y = launch_layer_norm_on(
                            &xc,
                            &wc,
                            &bc,
                            bias,
                            [rows, n],
                            1e-5,
                            threads,
                            units,
                        );
                        konyok_kernel::read_f32(y)
                            .unwrap()
                            .into_iter()
                            .map(f32::to_bits)
                            .collect()
                    };
                    let all = bits(threads);
                    assert!(
                        all == got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "{spec} {rows}x{n}: launch_units"
                    );
                    for units in [1usize, 7, 33] {
                        assert!(
                            bits(units) == all,
                            "{spec} {rows}x{n} b={bias}: {units} of {threads} units"
                        );
                    }
                }
            }
        }
    }

    /// `#[konyok_kernel]` tests run on `cuda:0` with the `cuda` feature: the plugin must be linked
    /// into the test binary (`konyok_kernel::devices` opens it by name).
    #[test]
    fn cube_devices_include_the_linked_plugins() {
        let _ = konyok_core::link_plugins!(konyok_backend_cuda);
        let devs = konyok_kernel::devices();
        eprintln!(
            "cube devices: {:?}",
            devs.iter().map(|d| d.0.as_str()).collect::<Vec<_>>()
        );
    }

    /// The nGPT row kernels against their composition (the fused RMSNorm + burn ops), on the
    /// cube CPU runtime and, where present, Metal; rows of Dory's widths and an odd one.
    #[test]
    fn ngpt_kernels_match_the_composition() {
        let mut devs: Vec<Device> = cube_device().into_iter().collect();
        if let Ok(d) = konyok_backend::open(&"metal:0".parse().unwrap()) {
            devs.push(d);
        }
        for dev in devs {
            for (rows, n) in [(5, 2560), (3, 7168), (2, 1000)] {
                let t2 = |v: Vec<f32>| Tensor::<2>::from_data(TensorData::new(v, [rows, n]), &dev);
                let t1 = |v: Vec<f32>| Tensor::<1>::from_data(TensorData::new(v, [n]), &dev);
                let x = data(rows * n);
                let f: Vec<f32> = x.iter().rev().map(|v| v * 3.0 + 0.25).collect();
                let alpha: Vec<f32> = data(n).iter().map(|v| v.abs() * 0.1).collect();
                let w = vec![1.0 / (n as f32).sqrt(); n];
                let eps = 1e-6 / n as f64;
                for renorm in [false, true] {
                    let got = crate::tensor::to_host(ngpt_residual(
                        t2(x.clone()),
                        t2(f.clone()),
                        t1(alpha.clone()),
                        t1(w.clone()),
                        eps,
                        renorm,
                    ))
                    .unwrap();
                    let a = rms_norm(t2(x.clone()), t1(w.clone()), eps);
                    let b = rms_norm(t2(f.clone()), t1(w.clone()), eps);
                    let mut y = rms_norm(
                        a.clone() + (b - a) * t1(alpha.clone()).unsqueeze::<2>(),
                        t1(w.clone()),
                        eps,
                    );
                    if renorm {
                        y = rms_norm(y, t1(w.clone()), eps);
                    }
                    let want = crate::tensor::to_host(y).unwrap();
                    close(
                        &got,
                        &want,
                        1e-6,
                        &format!("ngpt_residual {rows}x{n} renorm {renorm}"),
                    );
                }
                let gs: Vec<f32> = data(n).iter().map(|v| v * 0.7 + 1.1).collect();
                let us: Vec<f32> = data(n).iter().rev().map(|v| v * 0.3 + 0.9).collect();
                for sig in [false, true] {
                    for has_us in [false, true] {
                        let got = crate::tensor::to_host(glu_norm(
                            t2(x.clone()),
                            t1(gs.clone()),
                            t2(f.clone()),
                            has_us.then(|| t1(us.clone())),
                            t1(w.clone()),
                            eps,
                            sig,
                        ))
                        .unwrap();
                        let gv = t2(x.clone()) * t1(gs.clone()).unsqueeze::<2>();
                        let act = if sig {
                            crate::tensor::sigmoid(gv)
                        } else {
                            burn::tensor::activation::silu(gv)
                        };
                        let uv = if has_us {
                            t2(f.clone()) * t1(us.clone()).unsqueeze::<2>()
                        } else {
                            t2(f.clone())
                        };
                        let want =
                            crate::tensor::to_host(rms_norm(act * uv, t1(w.clone()), eps)).unwrap();
                        close(
                            &got,
                            &want,
                            2e-6,
                            &format!("glu_norm {rows}x{n} sigmoid {sig} us {has_us}"),
                        );
                    }
                }
            }
        }
    }

    /// The device argmax is the host's first maximum: ties to the lowest column across parts and
    /// units, NaN skipped, an all-NaN row `None`, a single-column row, and a row whose maximum is
    /// `-inf` (every value `-inf`: column 0); up to 70 000 columns (18 parts; the CPU runtime is
    /// slow, the engine gate covers bonsai's 248 320).
    #[test]
    fn argmax_rows_is_the_first_maximum() {
        let Some(dev) = cube_device() else { return };
        let host = |row: &[f32]| {
            let mut best: Option<(usize, f32)> = None;
            for (i, &x) in row.iter().enumerate() {
                if !x.is_nan() && best.is_none_or(|(_, b)| x > b) {
                    best = Some((i, x));
                }
            }
            best.map(|(i, _)| i as u32)
        };
        for n in [1usize, 7, 255, 4096, 4097, 20_000, 70_000] {
            let mut rows: Vec<Vec<f32>> = Vec::new();
            let base = data(n);
            rows.push(base.clone());
            let mut tie = base.clone();
            for &c in &[n - 1, n / 2, n / 3] {
                tie[c] = 9.0;
            }
            rows.push(tie);
            let mut nan = base.clone();
            for v in nan.iter_mut().step_by(3) {
                *v = f32::NAN;
            }
            rows.push(nan);
            rows.push(vec![f32::NAN; n]);
            rows.push(vec![f32::NEG_INFINITY; n]);
            let flat: Vec<f32> = rows.concat();
            let x = Tensor::<2>::from_data(TensorData::new(flat, [rows.len(), n]), &dev);
            let got = argmax_rows(x).unwrap();
            let want: Vec<Option<u32>> = rows.iter().map(|r| host(r)).collect();
            assert_eq!(got, want, "n = {n}");
        }
    }

    #[test]
    fn fused_rms_norm_matches_reference() {
        let Some(dev) = cube_device() else { return };
        let (rows, n) = (3, 5120);
        let x = data(rows * n);
        let w: Vec<f32> = data(n).iter().map(|v| v * 0.5 + 1.0).collect();
        let mut want = vec![0.0; x.len()];
        crate::reference::rms_norm(&x, &w, 1e-6, &mut want).unwrap();
        let xt = Tensor::<2>::from_data(TensorData::new(x, [rows, n]), &dev);
        let wt = Tensor::<1>::from_data(TensorData::new(w, [n]), &dev);
        let got = crate::tensor::to_host(rms_norm(xt, wt, 1e-6)).unwrap();
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() <= 1e-6 * w.abs().max(1.0), "{g} vs {w}");
        }
    }

    /// Cube counts with a prime factor above 65535 have no exact x·y split: the grid is padded
    /// and the spare cubes stop at the kernels' `CUBE_POS < cubes` guard (round 10). Metal only.
    #[test]
    fn gpu_prime_cube_counts_over_65535_run_on_a_padded_grid() {
        let Ok(dev) = konyok_backend::open(&"metal:0".parse().unwrap()) else {
            return;
        };
        for rows in [65_537usize, 1_000_003] {
            assert!(konyok_backend::exact_grid_split(rows).is_none());
            let n = 8;
            let x = data(rows * n);
            let w: Vec<f32> = data(n).iter().map(|v| v * 0.5 + 1.0).collect();
            let mut want = vec![0.0; x.len()];
            crate::reference::rms_norm(&x, &w, 1e-6, &mut want).unwrap();
            let xt = Tensor::<2>::from_data(TensorData::new(x, [rows, n]), &dev);
            let wt = Tensor::<1>::from_data(TensorData::new(w, [n]), &dev);
            let got = crate::tensor::to_host(rms_norm(xt, wt, 1e-6)).unwrap();
            close(&got, &want, 1e-6, &format!("rms_norm {rows} rows"));
        }
        for blocks in [65_537usize, 131_071] {
            let block = 128;
            let x = data(blocks * block);
            let mut want = x.clone();
            crate::hadamard::fwht_blocks(&mut want, block).unwrap();
            let xt = Tensor::<2>::from_data(TensorData::new(x, [blocks, block]), &dev);
            assert_eq!(
                crate::tensor::to_host(fwht(xt, block)).unwrap(),
                want,
                "fwht {blocks} blocks"
            );
        }
    }

    #[test]
    fn fused_fwht_is_bit_exact() {
        let Some(dev) = cube_device() else { return };
        for block in [128usize, 1024] {
            let x = data(4 * block);
            let mut want = x.clone();
            crate::hadamard::fwht_blocks(&mut want, block).unwrap();
            let xt = Tensor::<2>::from_data(TensorData::new(x, [4, block]), &dev);
            assert_eq!(
                crate::tensor::to_host(fwht(xt, block)).unwrap(),
                want,
                "block {block}"
            );
        }
    }

    fn close(got: &[f32], want: &[f32], rel: f32, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= rel * w.abs().max(1.0),
                "{what} [{i}]: {g} vs {w}"
            );
        }
    }

    fn t2(v: Vec<f32>, s: [usize; 2], dev: &Device) -> Tensor<2> {
        Tensor::<2>::from_data(TensorData::new(v, s), dev)
    }

    #[test]
    fn fused_elementwise_ops_match_the_references() {
        let Some(dev) = cube_device() else { return };
        let (rows, n) = (3, 384);
        let g = data(rows * n);
        let u: Vec<f32> = data(rows * n).iter().rev().map(|v| v * 1.3).collect();
        let mut want = vec![0.0; g.len()];
        crate::reference::swiglu(&g, &u, &mut want).unwrap();
        let got = crate::tensor::to_host(swiglu(
            t2(g.clone(), [rows, n], &dev),
            t2(u.clone(), [rows, n], &dev),
        ))
        .unwrap();
        close(&got, &want, 1e-6, "swiglu");
        let a = data(rows * 128);
        let src = data(rows * 256);
        let mut want = vec![0.0; a.len()];
        for (i, w) in want.iter_mut().enumerate() {
            let gi = (i / 64) * 128 + 64 + i % 64;
            *w = a[i] * crate::reference::sigmoid_one(src[gi]);
        }
        let got = crate::tensor::to_host(sigmoid_gate(
            t2(a, [rows, 128], &dev),
            t2(src, [rows, 256], &dev),
            64,
            128,
            64,
        ))
        .unwrap();
        close(&got, &want, 1e-6, "sigmoid_gate");
        let x = data(rows * 128);
        let w: Vec<f32> = data(128).iter().map(|v| v * 0.5 + 1.0).collect();
        let mut normed = vec![0.0; x.len()];
        crate::reference::rms_norm(&x, &w, 1e-6, &mut normed).unwrap();
        let z = u[..rows * 128].to_vec();
        let mut want = vec![0.0; x.len()];
        crate::reference::swiglu(&z, &normed, &mut want).unwrap();
        let wt = Tensor::<1>::from_data(TensorData::new(w, [128]), &dev);
        let got = crate::tensor::to_host(rms_norm_gated(
            t2(x, [rows, 128], &dev),
            wt,
            t2(z, [rows, 128], &dev),
            1e-6,
        ))
        .unwrap();
        close(&got, &want, 1e-6, "rms_norm_gated");
    }

    #[test]
    fn fused_gdn_qkv_matches_silu_l2_and_the_split() {
        let Some(dev) = cube_device() else { return };
        let (tokens, nk, nv, d) = (3, 2, 4, 128);
        let ch = (2 * nk + nv) * d;
        let conv: Vec<f32> = data(tokens * ch);
        let mut act = conv.clone();
        crate::reference::silu(&mut act);
        let (mut q, mut k, mut v) = (Vec::new(), Vec::new(), Vec::new());
        for row in act.chunks_exact(ch) {
            q.extend_from_slice(&row[..nk * d]);
            k.extend_from_slice(&row[nk * d..2 * nk * d]);
            v.extend_from_slice(&row[2 * nk * d..]);
        }
        crate::reference::l2_norm_rows(&mut q, d, 1e-6).unwrap();
        crate::reference::l2_norm_rows(&mut k, d, 1e-6).unwrap();
        let (gq, gk, gv) = gdn_qkv(t2(conv, [tokens, ch], &dev), nk, nv, d, 1e-6);
        assert_eq!(gq.dims(), [tokens, nk, d]);
        assert_eq!(gv.dims(), [tokens, nv, d]);
        close(&crate::tensor::to_host(gq).unwrap(), &q, 1e-6, "q");
        close(&crate::tensor::to_host(gk).unwrap(), &k, 1e-6, "k");
        close(&crate::tensor::to_host(gv).unwrap(), &v, 1e-6, "v");
    }

    #[test]
    fn fused_hadamard_is_bit_exact_with_the_host_order() {
        let Some(dev) = cube_device() else { return };
        for (n, block, perm) in [
            (256usize, 64usize, Some((8usize, 4usize, 8usize))),
            (1024, 1024, None),
            (128, 128, Some((8, 16, 1))),
        ] {
            let rows = 2;
            let x = data(rows * n);
            let signs: Vec<f32> = (0..n)
                .map(|i| if i % 3 == 1 { -1.0 } else { 1.0 })
                .collect();
            let st = Tensor::<1>::from_data(TensorData::new(signs.clone(), [n]), &dev);
            let mut want = x.clone();
            crate::hadamard::hadamard_input(&mut want, n, block, Some(&signs), perm).unwrap();
            let got = hadamard(
                t2(x.clone(), [rows, n], &dev),
                Some(st.clone()),
                block,
                perm,
                false,
            );
            assert_eq!(
                crate::tensor::to_host(got).unwrap(),
                want,
                "forward n {n} block {block}"
            );
            let mut want = x.clone();
            crate::hadamard::hadamard_input(&mut want, n, block, None, None).unwrap();
            let got = hadamard(t2(x.clone(), [rows, n], &dev), None, block, None, false);
            assert_eq!(crate::tensor::to_host(got).unwrap(), want, "unsigned n {n}");
            let mut want = x.clone();
            crate::hadamard::hadamard_after_lookup(&mut want, n, block, Some(&signs)).unwrap();
            let got = hadamard(t2(x, [rows, n], &dev), Some(st), block, None, true);
            assert_eq!(crate::tensor::to_host(got).unwrap(), want, "inverse n {n}");
        }
    }

    #[test]
    fn fused_kv_store_equals_cast_pair_and_slice_assign() {
        let Some(dev) = cube_device() else { return };
        let (h, n, d, pages, pt) = (2, 5, 8, 3, 4);
        let tok: Vec<f32> = data(n * h * d).iter().map(|v| v * 1.37 + 0.001).collect();
        let k =
            Tensor::<3>::from_data(TensorData::new(tok.clone(), [n, h, d]), &dev).swap_dims(0, 1);
        let v = k.clone() * 0.5;
        let pool = Tensor::<4>::zeros([pages, h, pt, d], &dev);
        for (dtype, fd) in [
            (konyok_core::DType::F16, Some(burn::tensor::FloatDType::F16)),
            (konyok_core::DType::F32, None),
        ] {
            let round = |t: Tensor<3>| match fd {
                Some(f) => t.cast(f).cast(burn::tensor::FloatDType::F32),
                None => t,
            };
            let want_k = pool.clone().slice_assign(
                [2..3, 0..h, 1..4, 0..d],
                round(k.clone())
                    .slice([0..h, 1..4, 0..d])
                    .unsqueeze_dim::<4>(0),
            );
            let want_v = pool.clone().slice_assign(
                [2..3, 0..h, 1..4, 0..d],
                round(v.clone())
                    .slice([0..h, 1..4, 0..d])
                    .unsqueeze_dim::<4>(0),
            );
            let (gk, gv) = kv_store(
                k.clone(),
                v.clone(),
                Tensor::<4>::zeros([pages, h, pt, d], &dev),
                Tensor::<4>::zeros([pages, h, pt, d], &dev),
                1,
                3,
                2,
                1,
                match dtype {
                    konyok_core::DType::F16 => 1,
                    konyok_core::DType::BF16 => 2,
                    _ => 0,
                },
                None,
            );
            assert_eq!(
                crate::tensor::to_host(gk).unwrap(),
                crate::tensor::to_host(want_k).unwrap(),
                "{dtype:?} k"
            );
            assert_eq!(
                crate::tensor::to_host(gv).unwrap(),
                crate::tensor::to_host(want_v).unwrap(),
                "{dtype:?} v"
            );
        }
    }

    /// A flat `k`, `v` or pool is refused, and the pools stay as they were.
    #[test]
    fn kv_store_into_refuses_wrong_ranks() {
        let Some(dev) = cube_device() else { return };
        let (h, m, d, pt, pages) = (2usize, 3usize, 4usize, 8usize, 2usize);
        let flat = |n: usize, x: f32| Tensor::<1>::full([n], x, &dev);
        let as_flat = |t: Tensor<1>| t.try_into_primitive::<CubeBackend>().unwrap();
        let as_rows = |t: Tensor<3>| t.try_into_primitive::<CubeBackend>().unwrap();
        let as_pool = |t: Tensor<4>| t.try_into_primitive::<CubeBackend>().unwrap();
        let (n, pool_len) = (h * m * d, pages * h * pt * d);
        let good = as_rows(flat(n, 1.0).reshape([h, m, d]));
        let bad = as_flat(flat(n, 1.0));
        let pool = Tensor::<4>::full([pages, h, pt, d], 7.5, &dev);
        let (good_pool, bad_pool) = (as_pool(pool.clone()), as_flat(flat(pool_len, 7.5)));
        let step = Tensor::<1, burn::tensor::Int>::zeros([4], &dev)
            .try_into_primitive::<CubeBackend>()
            .unwrap();
        for (k, v, keys, values) in [
            (&bad, &good, &good_pool, &good_pool),
            (&good, &bad, &good_pool, &good_pool),
            (&good, &good, &bad_pool, &good_pool),
            (&good, &good, &good_pool, &bad_pool),
        ] {
            let got = kv_store_into(
                [k, v, &step, &step],
                [keys, values],
                [0, m, 1, 2],
                0,
                [false; 2],
            );
            assert!(
                matches!(got, Err(konyok_core::Error::InvalidInput(_))),
                "{got:?}"
            );
        }
        let left = crate::tensor::to_host(pool).unwrap();
        assert_eq!(left, vec![7.5; pool_len]);
    }

    /// One token of an active decode step (`crate::step`) with the sequence's device block
    /// table: the row and the page come from the device (`table[pos / pt]`), not the arguments.
    #[test]
    fn kv_store_reads_the_page_from_the_device_table() {
        let Some(dev) = cube_device() else { return };
        let (h, d, pt, pages) = (2usize, 4usize, 4usize, 3usize);
        let k = Tensor::<3>::from_data(
            TensorData::new(
                (0..h * d).map(|i| i as f32 + 0.5).collect::<Vec<f32>>(),
                [h, 1, d],
            ),
            &dev,
        );
        let table = Tensor::<1, burn::tensor::Int>::from_data(
            TensorData::new(vec![2i32, 1, 0, 0], [4]),
            &dev,
        );
        let pos = 6;
        crate::step::force_all_devices(true);
        assert!(crate::step::begin(&dev, pos));
        let pool = || Tensor::<4>::zeros([pages, h, pt, d], &dev);
        let (gk, _) = kv_store(
            k.clone(),
            k.clone(),
            pool(),
            pool(),
            0,
            1,
            0,
            2,
            0,
            Some(&table),
        );
        crate::step::end();
        let want = pool().slice_assign([1..2, 0..h, 2..3, 0..d], k.unsqueeze_dim::<4>(0));
        assert_eq!(
            crate::tensor::to_host(gk).unwrap(),
            crate::tensor::to_host(want).unwrap()
        );
    }
}
