// SPDX-License-Identifier: Apache-2.0

//! `attn_flash_cube`: flash-style attention as one CubeCL kernel (compiled only with a cube runtime;
//! one source for CUDA / ROCm / Metal / Vulkan / CPU-LLVM).
//!
//! **Algorithm.** One unit owns one `(batch, head, query, split)`: it walks its slice of the query's
//! visible key range with an online softmax (running max `m`, running sum `l`, an unnormalised
//! `head_dim`-wide accumulator in registers) and writes the partial `(acc, m, l)`. A second pass
//! (burn ops, any backend) merges the splits: `w_s = exp(m_s − max m)`, `o = Σ w_s·acc_s / Σ w_s·l_s`.
//! Prefill uses one split per query; decode (few queries) splits the keys ("split-K flash-decode")
//! so the GPU has enough units.
//!
//! **Vec path** (32-lane planes: Metal, CUDA): `flash_vec_kernel` replaces the one-unit-per-row
//! kernel with one plane per `(batch, head, query block, split)`, lanes across `head_dim`,
//! `plane_sum` dots, the GQA heads of one KV head in one cube, 4 queries per plane in prefill and
//! splits sized for ~2048 planes in decode (metal-perf r1-H2: bonsai decode attention 924 -> 27
//! us/call, prefill 9.1 -> 0.6 ms/layer). The CPU runtime keeps `flash_partials_kernel`.
//!
//! **KV layout.** Keys are always read through a block table: dense `[b, n_kv, s, d]` KV is the
//! one-page-per-sequence special case (`page_tokens = s`, `table[b] = [b]`), and a [`PagedKv`] pool
//! `[n_pages, n_kv, page_tokens, d]` is read **in place** — no gather, no concatenation. Only the
//! visible rows are read (the unwritten tail of a last page is never touched).
//!
//! **Masks** are evaluated on the host into one `[lo, hi)` key interval per `(batch, query)` (every
//! [`MaskSpec`] is an interval, see [`MaskSpec::key_range`]) and passed as a small int tensor.
//!
//! Rounding: f32 throughout (scores, exponentials, accumulation); reproduces `F32` / `TorchF32`
//! within the family tolerance (1e-5 vs the f64 reference) and is the M1 kernel for `GgmlCuda`
//! (llama.cpp's CUDA FA accumulates in f32 for head 256 with F16 K/V; the L3 job measures it).
//! Parity work (M3): tile K/V through shared memory, vectorised loads, F16 KV in the pool.

use crate::split_plan::{self, SplitMode, SplitTarget};
use crate::{AttentionKernel, AttnInputs, AttnParams, AttnShape, MaskSpec, PagedKv};
use crate::{validate_inputs, validate_paged};
use burn::backend::tensor::{FloatTensor, IntTensor};
use burn::backend::{Backend, Dispatch, backend_extension};
use burn::tensor::{Int, Tensor, TensorData};
use konyok_backend::burn_cubecl::{self, CubeBackend, tensor::CubeTensor};
use konyok_backend::cubecl;
use konyok_core::{Error, Plugin, Result};
use konyok_ops::kernel::{KernelCtx, KernelPlugin, PRIORITY_CUBE};
use konyok_ops::numerics::NumericsProfile;

/// The shared lazy rescale rule, re-exported for the host reference of `dev/lazy_rescale.rs`,
/// which calls its host body so the decision is written once.
#[cfg(test)]
pub(crate) use kernel::lazy_rescale_step;

#[allow(clippy::manual_is_multiple_of)]
mod kernel {
    use super::cubecl;
    use cubecl::prelude::cmma::MatrixIdent;
    use cubecl::prelude::*;
    use half::f16;

    /// The one lazy rescale rule of the attention kernels: folds `score` into the running state
    /// and returns the updated max and row sum, the weight `exp(score - kept_max)` of the score,
    /// and whether the running max grew past `threshold` and this step rescaled. Scores and
    /// threshold are in the score's log units (the flash kernels score in natural log, passing the
    /// log2-unit knob converted by ln 2). Both flash kernels share it through [`flash_row_step`];
    /// the host reference `lazy_row_totals` (`dev/lazy_rescale.rs`, log2 units) shares the
    /// decision through this function's host body.
    #[cube]
    pub(crate) fn lazy_rescale_step(
        kept_max: f32,
        row_sum: f32,
        score: f32,
        threshold: f32,
    ) -> (f32, f32, f32, bool) {
        let new_max = if score > kept_max { score } else { kept_max };
        if threshold <= 0.0 || new_max - kept_max > threshold {
            let correction = (kept_max - new_max).exp();
            let weight = (score - new_max).exp();
            (new_max, row_sum * correction + weight, weight, true)
        } else {
            let weight = (score - kept_max).exp();
            (kept_max, row_sum + weight, weight, false)
        }
    }

    /// One key's step of a row's online softmax: folds `score` into the running max `m` and row
    /// sum `l`, adds `weight` times `value_row[value_base ..]` to
    /// `accumulator[accumulator_base ..]`, returns the updated `(m, l)`. The rescale decision
    /// comes from [`lazy_rescale_step`]: with `lazy_rescale` on a kept max computes no correction
    /// factor, a jumped max the full step; off (exact mode, threshold 0) the classic online
    /// softmax runs bit for bit. `threshold` is the log2-unit knob, converted by ln 2 inside the
    /// lazy branch.
    #[cube]
    fn flash_row_step(
        m: f32,
        l: f32,
        score: f32,
        accumulator: &mut Array<f32>,
        accumulator_base: usize,
        value_row: &Array<f32>,
        value_base: usize,
        threshold: f32,
        #[comptime] count: usize,
        #[comptime] lazy_rescale: bool,
    ) -> (f32, f32) {
        if lazy_rescale {
            let natural_log_two = f32::new(std::f32::consts::LN_2);
            let (new_max, new_sum, weight, rescaled) =
                lazy_rescale_step(m, l, score, threshold * natural_log_two);
            if rescaled {
                let corr = (m - new_max).exp();
                #[unroll]
                for element in 0..count {
                    accumulator[accumulator_base + element] = accumulator[accumulator_base + element]
                        * corr
                        + weight * value_row[value_base + element];
                }
            } else {
                #[unroll]
                for element in 0..count {
                    accumulator[accumulator_base + element] +=
                        weight * value_row[value_base + element];
                }
            }
            (new_max, new_sum)
        } else {
            let mut kept = m;
            if score > kept {
                kept = score;
            }
            let corr = (m - kept).exp();
            let weight = (score - kept).exp();
            let row_sum = l * corr + weight;
            #[unroll]
            for element in 0..count {
                accumulator[accumulator_base + element] =
                    accumulator[accumulator_base + element] * corr
                        + weight * value_row[value_base + element];
            }
            (kept, row_sum)
        }
    }

    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn flash_partials_kernel(
        q: &Tensor<f32>,
        k_pool: &Tensor<f32>,
        v_pool: &Tensor<f32>,
        table: &Tensor<i32>,
        ranges: &Tensor<i32>,
        out: &mut Tensor<f32>,
        scale: f32,
        rescale_threshold: f32,
        n_head: u32,
        group: u32,
        seq_q: u32,
        n_head_kv: u32,
        page_tokens: u32,
        max_pages: u32,
        splits: u32,
        split_len: u32,
        #[comptime] head_dim: usize,
        #[comptime] lazy_rescale: bool,
    ) {
        let unit = ABSOLUTE_POS;
        let n_units = out.len() / (head_dim + 2);
        if unit >= n_units {
            terminate!();
        }
        let split = (unit % splits as usize) as u32;
        let row = unit / splits as usize;
        let i = (row % seq_q as usize) as u32;
        let h = ((row / seq_q as usize) % n_head as usize) as u32;
        let b = (row / (seq_q as usize * n_head as usize)) as u32;
        let hk = h / group;

        let r = ((b * seq_q + i) * 2) as usize;
        let lo0 = ranges[r] as u32;
        let hi0 = ranges[r + 1] as u32;
        let s0 = split * split_len;
        let mut lo = lo0;
        if s0 > lo {
            lo = s0;
        }
        let mut hi = hi0;
        if s0 + split_len < hi {
            hi = s0 + split_len;
        }

        let q_base = row * head_dim;
        let mut acc = Array::<f32>::new(head_dim);
        for dd in 0..head_dim {
            acc[dd] = 0.0;
        }
        let mut value_row = Array::<f32>::new(head_dim);
        let mut m = f32::new(-3.0e38_f32);
        let mut l = f32::new(0.0_f32);

        let mut j = lo;
        while j < hi {
            let page = table[(b * max_pages + j / page_tokens) as usize] as u32;
            let kv_row =
                (((page * n_head_kv + hk) * page_tokens + j % page_tokens) as usize) * head_dim;
            let mut dot = f32::new(0.0_f32);
            for dd in 0..head_dim {
                dot += q[q_base + dd] * k_pool[kv_row + dd];
                value_row[dd] = v_pool[kv_row + dd];
            }
            let s = dot * scale;
            let (kept_max, new_sum) = flash_row_step(
                m,
                l,
                s,
                &mut acc,
                0,
                &value_row,
                0,
                rescale_threshold,
                head_dim,
                lazy_rescale,
            );
            m = kept_max;
            l = new_sum;
            j += 1;
        }

        let o_base = unit * (head_dim + 2);
        for dd in 0..head_dim {
            out[o_base + dd] = acc[dd];
        }
        out[o_base + head_dim] = m;
        out[o_base + head_dim + 1] = l;
    }

    /// The "vec" flash kernel (llama.cpp's `flash_attn_ext_vec` shape) for runtimes whose plane is
    /// exactly 32 lanes: **one plane per `(batch, head, query block, split)`**, lane `l` owning dims
    /// `32·c + l` (`chunks = head_dim / 32`), so every key costs one coalesced K row and V row load, a
    /// lane FMA chain and one `plane_sum` per query. A plane carries `qpp` consecutive queries (prefill:
    /// each K/V row is loaded once for all of them; decode: `qpp = 1`). Planes are ordered
    /// `(b, kv head, query block, split, head in group)`, the group's heads in the same cube, so the
    /// GQA heads sharing a KV head read the same rows together. Same partial layout as
    /// [`flash_partials_kernel`] (`[b, hq, sq, splits, d + 2]`, merged by [`flash_combine_kernel`]).
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn flash_vec_kernel<KV: Float>(
        q: &Tensor<f32>,
        k_pool: &Tensor<KV>,
        v_pool: &Tensor<KV>,
        table: &Tensor<i32>,
        ranges: &Tensor<i32>,
        out: &mut Tensor<f32>,
        scale: f32,
        rescale_threshold: f32,
        n_head: u32,
        group: u32,
        seq_q: u32,
        n_head_kv: u32,
        page_tokens: u32,
        max_pages: u32,
        splits: u32,
        split_len: u32,
        q_blocks: u32,
        n_planes: u32,
        want: u32,
        min_len: u32,
        #[comptime] head_dim: usize,
        #[comptime] chunks: usize,
        #[comptime] qpp: usize,
        #[comptime] kdepth: usize,
        #[comptime] seg32: bool,
        #[comptime] dev: bool,
        #[comptime] lazy_rescale: bool,
    ) {
        let mut splits = splits;
        let mut split_len = split_len;
        let mut n_planes = n_planes;
        if dev {
            splits = dev_splits(ranges, want, min_len);
            split_len = dev_split_len(ranges, splits);
            n_planes *= splits;
        }
        let plane = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_Y + UNIT_POS_Y) as usize;
        if plane >= n_planes as usize {
            terminate!();
        }
        let lane = UNIT_POS_X as usize;
        let grp = group as usize;
        let ns = splits as usize;
        let nqb = q_blocks as usize;
        let nkv = n_head_kv as usize;
        let g = plane % grp;
        let r1 = plane / grp;
        let split = r1 % ns;
        let r2 = r1 / ns;
        let qb = r2 % nqb;
        let r3 = r2 / nqb;
        let hk = r3 % nkv;
        let b = r3 / nkv;
        let h = hk * grp + g;
        let sq = seq_q as usize;
        let nh = n_head as usize;
        let i0 = qb * qpp;
        let s0 = split as u32 * split_len;
        let s1 = s0 + split_len;

        let mut lo = Array::<u32>::new(qpp);
        let mut hi = Array::<u32>::new(qpp);
        let mut jlo = s1;
        let mut jhi = s0;
        let mut qv = Array::<f32>::new(qpp * chunks);
        let mut acc = Array::<f32>::new(qpp * chunks);
        let mut m = Array::<f32>::new(qpp);
        let mut l = Array::<f32>::new(qpp);
        #[unroll]
        for qq in 0..qpp {
            let i = i0 + qq;
            let mut a = s0;
            let mut e = s0;
            if i < sq {
                let r = (b * sq + i) * 2;
                a = ranges[r] as u32;
                e = ranges[r + 1] as u32;
                if a < s0 {
                    a = s0;
                }
                if e > s1 {
                    e = s1;
                }
                if e < a {
                    e = a;
                }
                let q_base = ((b * nh + h) * sq + i) * head_dim + lane;
                #[unroll]
                for c in 0..chunks {
                    qv[qq * chunks + c] = q[q_base + c * 32];
                }
            } else {
                #[unroll]
                for c in 0..chunks {
                    qv[qq * chunks + c] = f32::new(0.0_f32);
                }
            }
            lo[qq] = a;
            hi[qq] = e;
            if a < e {
                if a < jlo {
                    jlo = a;
                }
                if e > jhi {
                    jhi = e;
                }
            }
            #[unroll]
            for c in 0..chunks {
                acc[qq * chunks + c] = f32::new(0.0_f32);
            }
            m[qq] = f32::new(-3.0e38_f32);
            l[qq] = f32::new(0.0_f32);
        }

        let mut kk = Array::<f32>::new(comptime![chunks * kdepth]);
        let mut vv = Array::<f32>::new(comptime![chunks * kdepth]);
        let mut pg = Array::<u32>::new(kdepth);
        let pt = page_tokens;
        let mut j = jlo;
        while j < jhi {
            #[unroll]
            for d in 0..kdepth {
                let mut jd = j + comptime![d as u32];
                if jd >= jhi {
                    jd = j;
                }
                pg[d] = table[(b as u32 * max_pages + jd / pt) as usize] as u32;
            }
            #[unroll]
            for d in 0..kdepth {
                let mut jd = j + comptime![d as u32];
                if jd >= jhi {
                    jd = j;
                }
                let kv_row =
                    (((pg[d] * n_head_kv + hk as u32) * pt + jd % pt) as usize) * head_dim + lane;
                #[unroll]
                for c in 0..chunks {
                    kk[d * chunks + c] = f32::cast_from(k_pool[kv_row + c * 32]);
                    vv[d * chunks + c] = f32::cast_from(v_pool[kv_row + c * 32]);
                }
            }
            #[unroll]
            for d in 0..kdepth {
                let jd = j + comptime![d as u32];
                #[unroll]
                for qq in 0..qpp {
                    if jd < jhi && jd >= lo[qq] && jd < hi[qq] {
                        let mut part = f32::new(0.0_f32);
                        #[unroll]
                        for c in 0..chunks {
                            part += qv[qq * chunks + c] * kk[d * chunks + c];
                        }
                        let mut dsum = part;
                        if comptime![seg32] {
                            dsum += plane_shuffle_xor(dsum, 16u32);
                            dsum += plane_shuffle_xor(dsum, 8u32);
                            dsum += plane_shuffle_xor(dsum, 4u32);
                            dsum += plane_shuffle_xor(dsum, 2u32);
                            dsum += plane_shuffle_xor(dsum, 1u32);
                        } else {
                            dsum = plane_sum(part);
                        }
                        let s = dsum * scale;
                        let (kept_max, new_sum) = flash_row_step(
                            m[qq],
                            l[qq],
                            s,
                            &mut acc,
                            qq * chunks,
                            &vv,
                            d * chunks,
                            rescale_threshold,
                            chunks,
                            lazy_rescale,
                        );
                        m[qq] = kept_max;
                        l[qq] = new_sum;
                    }
                }
            }
            j += comptime![kdepth as u32];
        }

        #[unroll]
        for qq in 0..qpp {
            let i = i0 + qq;
            if i < sq {
                let unit = ((b * nh + h) * sq + i) * ns + split;
                let o_base = unit * (head_dim + 2);
                #[unroll]
                for c in 0..chunks {
                    out[o_base + c * 32 + lane] = acc[qq * chunks + c];
                }
                if lane == 0 {
                    out[o_base + head_dim] = m[qq];
                    out[o_base + head_dim + 1] = l[qq];
                }
            }
        }
    }

    /// Two f32 rounded to an f16 pair.
    #[cube]
    fn h2(a: f32, b: f32) -> Vector<half::f16, Const<2>> {
        let mut v = Vector::<half::f16, Const<2>>::empty();
        v.insert(0usize, half::f16::cast_from(a));
        v.insert(1usize, half::f16::cast_from(b));
        v
    }

    /// Keys per shared-memory tile of [`flash_mma_tc_kernel`].
    pub const MMA_KT: usize = 32;

    /// Tensor-core flash attention for prefill (FA2 shape, CUDA `mma.m16n8k16` f16 × f16 → f32 through
    /// CubeCL's manual MMA): one cube per `(batch, kv head, head part, 16-query block, key split)`, one warp per
    /// `warps` GQA heads of that kv head (a `group / warps`-th of the group). Per [`MMA_KT`]-key tile the cube stages K
    /// (`[key][dim]`) and Vᵀ (`[dim][key]`) in shared memory as f16 (the f32 pool rounded to nearest);
    /// each warp keeps its 16 queries' Q as f16 A fragments in registers, computes the 16 × KT scores
    /// `S = Q·Kᵀ` in f32, scales and masks them (the per-query key interval of `ranges`, cut to the
    /// split), runs the online softmax per query row in f32 (row max and the correction over the quad
    /// of lanes holding a row), and adds `P·V` with P rounded to f16 into the f32 accumulator
    /// (16 × head_dim per warp, in registers). Same partial layout as [`flash_vec_kernel`]
    /// (`[b, hq, sq, splits, d + 2]`: unnormalised acc, m, l), merged by [`flash_combine_kernel`].
    ///
    /// Launched unchecked: `head_dim % 16 == 0`, CUBE_DIM = (32, warps), PLANE_DIM = 32,
    /// `group % warps == 0`, `warps · 32 ≥ MMA_KT`, K / V rows 16-byte aligned.
    #[cube(launch_unchecked)]
    #[allow(clippy::too_many_arguments, unused_assignments)]
    pub fn flash_mma_tc_kernel(
        q: &Tensor<f32>,
        k_pool: &Tensor<Vector<f32, Const<4>>>,
        v_pool: &Tensor<Vector<f32, Const<4>>>,
        table: &Tensor<i32>,
        ranges: &Tensor<i32>,
        out: &mut Tensor<f32>,
        scale: f32,
        n_head: u32,
        group: u32,
        seq_q: u32,
        n_head_kv: u32,
        page_tokens: u32,
        max_pages: u32,
        splits: u32,
        split_len: u32,
        q_blocks: u32,
        n_cubes: u32,
        #[comptime] head_dim: usize,
        #[comptime] warps: usize,
    ) {
        let kt = comptime![MMA_KT];
        let ks_stride = comptime![head_dim / 2 + 4];
        let vs_stride = comptime![MMA_KT / 2 + 4];
        let nks = comptime![head_dim / 16];
        let nkn = comptime![MMA_KT / 8];
        let ndn = comptime![head_dim / 8];
        let nthr = comptime![32 * warps];
        let dq = comptime![head_dim / 4];
        let k_iters = comptime![(MMA_KT * head_dim / 4).div_ceil(32 * warps)];
        let v_iters = comptime![(MMA_KT / 2 * head_dim / 4).div_ceil(32 * warps)];

        let cube = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
        if cube >= n_cubes as usize {
            terminate!();
        }
        let lane = UNIT_POS_X as usize;
        let wp = UNIT_POS_Y as usize;
        let tid = wp * 32 + lane;
        let g = lane / 4;
        let tq = lane % 4;
        let ns = splits as usize;
        let split = cube % ns;
        let r1 = cube / ns;
        let qb = r1 % q_blocks as usize;
        let r2 = r1 / q_blocks as usize;
        let nparts = group as usize / warps;
        let part = r2 % nparts;
        let r3 = r2 / nparts;
        let nkv = n_head_kv as usize;
        let hk = r3 % nkv;
        let b = r3 / nkv;
        let h = hk * group as usize + part * warps + wp;
        let sq = seq_q as usize;
        let nh = n_head as usize;
        let s0 = split as u32 * split_len;
        let s1 = s0 + split_len;
        let ia = qb * 16 + g;
        let ib = ia + 8;

        let mut lo_a = s1;
        let mut hi_a = s0;
        let mut lo_b = s1;
        let mut hi_b = s0;
        if ia < sq {
            let r = (b * sq + ia) * 2;
            lo_a = max(ranges[r] as u32, s0);
            hi_a = min(ranges[r + 1] as u32, s1);
        }
        if ib < sq {
            let r = (b * sq + ib) * 2;
            lo_b = max(ranges[r] as u32, s0);
            hi_b = min(ranges[r + 1] as u32, s1);
        }
        let mut l_lo = s1;
        let mut l_hi = s0;
        if lo_a < hi_a {
            l_lo = lo_a;
            l_hi = hi_a;
        }
        if lo_b < hi_b {
            l_lo = min(l_lo, lo_b);
            l_hi = max(l_hi, hi_b);
        }
        let jlo = plane_min(l_lo);
        let jhi = plane_max(l_hi);

        let def = cmma::MmaDefinition::<half::f16, half::f16, f32>::new(16usize, 8usize, 16usize);

        let mut qa = Array::<Vector<half::f16, Const<2>>>::new(comptime![head_dim / 16 * 4]);
        let qa_base = ((b * nh + h) * sq + ia) * head_dim + 2 * tq;
        let qb_base = qa_base + 8 * head_dim;
        #[unroll]
        for ks in 0..nks {
            #[unroll]
            for r in 0..4usize {
                let off = comptime![ks * 16 + (r / 2) * 8];
                let mut x0 = 0.0f32;
                let mut x1 = 0.0f32;
                if comptime![r % 2 == 0] {
                    if ia < sq {
                        x0 = q[qa_base + off];
                        x1 = q[qa_base + off + 1];
                    }
                } else if ib < sq {
                    x0 = q[qb_base + off];
                    x1 = q[qb_base + off + 1];
                }
                qa[ks * 4 + r] = h2(x0, x1);
            }
        }

        let mut acc = Array::<Vector<f32, Const<2>>>::new(comptime![head_dim / 8 * 2]);
        #[unroll]
        for i in 0..comptime![head_dim / 8 * 2] {
            acc[i] = Vector::new(0.0f32);
        }
        let neg = f32::new(-3.0e38_f32);
        let mut m_a = neg;
        let mut m_b = neg;
        let mut l_a = 0.0f32;
        let mut l_b = 0.0f32;

        let mut ksm = Shared::<[Vector<half::f16, Const<2>>]>::new_slice(comptime![
            MMA_KT * (head_dim / 2 + 4)
        ]);
        let mut vsm = Shared::<[Vector<half::f16, Const<2>>]>::new_slice(comptime![
            head_dim * (MMA_KT / 2 + 4)
        ]);
        let mut rsm = Shared::<[usize]>::new_slice(comptime![MMA_KT]);

        let pt = page_tokens;
        let hk32 = hk as u32;
        let mut j0 = jlo;
        while j0 < jhi {
            sync_cube();
            if tid < kt {
                let mut j = j0 + tid as u32;
                if j >= jhi {
                    j = jhi - 1;
                }
                let page = table[(b as u32 * max_pages + j / pt) as usize] as u32;
                rsm[tid] = (((page * n_head_kv + hk32) * pt + j % pt) as usize) * dq;
            }
            sync_cube();
            #[unroll]
            for it in 0..k_iters {
                let u = tid + it * nthr;
                if u < comptime![MMA_KT * head_dim / 4] {
                    let key = u / dq;
                    let c = u % dq;
                    let mut x = k_pool[rsm[key] + c];
                    if j0 + key as u32 >= jhi {
                        x = Vector::new(0.0f32);
                    }
                    ksm[key * ks_stride + 2 * c] = h2(x.extract(0usize), x.extract(1usize));
                    ksm[key * ks_stride + 2 * c + 1] = h2(x.extract(2usize), x.extract(3usize));
                }
            }
            #[unroll]
            for it in 0..v_iters {
                let u = tid + it * nthr;
                if u < comptime![MMA_KT / 2 * head_dim / 4] {
                    let c = u % dq;
                    let kp = u / dq;
                    let mut x0 = v_pool[rsm[2 * kp] + c];
                    let mut x1 = v_pool[rsm[2 * kp + 1] + c];
                    if j0 + 2 * kp as u32 >= jhi {
                        x0 = Vector::new(0.0f32);
                    }
                    if j0 + 2 * kp as u32 + 1 >= jhi {
                        x1 = Vector::new(0.0f32);
                    }
                    #[unroll]
                    for e in 0..4usize {
                        vsm[(4 * c + e) * vs_stride + kp] = h2(x0.extract(e), x1.extract(e));
                    }
                }
            }
            sync_cube();

            let mut sv = Array::<f32>::new(comptime![MMA_KT / 8 * 4]);
            let mut mx_a = neg;
            let mut mx_b = neg;
            #[unroll]
            for nt in 0..nkn {
                let mut c = Array::<Vector<f32, Const<2>>>::new(2usize);
                c[0] = Vector::new(0.0f32);
                c[1] = Vector::new(0.0f32);
                let kb = (nt * 8 + g) * ks_stride + tq;
                #[unroll]
                for ks in 0..nks {
                    let mut af = Array::<Vector<half::f16, Const<2>>>::new(4usize);
                    af[0] = qa[ks * 4];
                    af[1] = qa[ks * 4 + 1];
                    af[2] = qa[ks * 4 + 2];
                    af[3] = qa[ks * 4 + 3];
                    let mut bf = Array::<Vector<half::f16, Const<2>>>::new(2usize);
                    bf[0] = ksm[kb + ks * 8];
                    bf[1] = ksm[kb + ks * 8 + 4];
                    c = def.execute(&af, &bf, &c);
                }
                #[unroll]
                for e in 0..4usize {
                    let j = j0 + comptime![nt * 8 + e % 2] as u32 + 2 * tq as u32;
                    let mut s = c[e / 2].extract(e % 2) * scale;
                    let mut ok = false;
                    if comptime![e < 2] {
                        ok = j >= lo_a && j < hi_a;
                    } else {
                        ok = j >= lo_b && j < hi_b;
                    }
                    if !ok {
                        s = neg;
                    }
                    sv[nt * 4 + e] = s;
                    if comptime![e < 2] {
                        mx_a = max(mx_a, s);
                    } else {
                        mx_b = max(mx_b, s);
                    }
                }
            }
            mx_a = max(mx_a, plane_shuffle_xor(mx_a, 1u32));
            mx_a = max(mx_a, plane_shuffle_xor(mx_a, 2u32));
            mx_b = max(mx_b, plane_shuffle_xor(mx_b, 1u32));
            mx_b = max(mx_b, plane_shuffle_xor(mx_b, 2u32));
            let mn_a = max(m_a, mx_a);
            let mn_b = max(m_b, mx_b);
            let corr_a = (m_a - mn_a).exp();
            let corr_b = (m_b - mn_b).exp();
            m_a = mn_a;
            m_b = mn_b;
            let mut ps_a = 0.0f32;
            let mut ps_b = 0.0f32;
            let mut pa = Array::<Vector<half::f16, Const<2>>>::new(comptime![MMA_KT / 16 * 4]);
            #[unroll]
            for nt in 0..nkn {
                let mut p = Array::<f32>::new(4usize);
                #[unroll]
                for e in 0..4usize {
                    let s = sv[nt * 4 + e];
                    let mut x = 0.0f32;
                    if s > neg {
                        if comptime![e < 2] {
                            x = (s - mn_a).exp();
                        } else {
                            x = (s - mn_b).exp();
                        }
                    }
                    p[e] = x;
                }
                ps_a += p[0] + p[1];
                ps_b += p[2] + p[3];
                let va = h2(p[0], p[1]);
                let vb = h2(p[2], p[3]);
                let at = comptime![(nt / 2) * 4 + (nt % 2) * 2];
                pa[at] = va;
                pa[at + 1] = vb;
            }
            l_a = l_a * corr_a + ps_a;
            l_b = l_b * corr_b + ps_b;
            #[unroll]
            for dn in 0..ndn {
                let mut c = Array::<Vector<f32, Const<2>>>::new(2usize);
                let mut c0 = acc[dn * 2];
                let mut c1 = acc[dn * 2 + 1];
                c0.insert(0usize, c0.extract(0usize) * corr_a);
                c0.insert(1usize, c0.extract(1usize) * corr_a);
                c1.insert(0usize, c1.extract(0usize) * corr_b);
                c1.insert(1usize, c1.extract(1usize) * corr_b);
                c[0] = c0;
                c[1] = c1;
                let vb = (dn * 8 + g) * vs_stride + tq;
                #[unroll]
                for kk in 0..comptime![MMA_KT / 16] {
                    let mut af = Array::<Vector<half::f16, Const<2>>>::new(4usize);
                    af[0] = pa[kk * 4];
                    af[1] = pa[kk * 4 + 1];
                    af[2] = pa[kk * 4 + 2];
                    af[3] = pa[kk * 4 + 3];
                    let mut bf = Array::<Vector<half::f16, Const<2>>>::new(2usize);
                    bf[0] = vsm[vb + kk * 8];
                    bf[1] = vsm[vb + kk * 8 + 4];
                    c = def.execute(&af, &bf, &c);
                }
                acc[dn * 2] = c[0];
                acc[dn * 2 + 1] = c[1];
            }
            j0 += kt as u32;
        }

        l_a += plane_shuffle_xor(l_a, 1u32);
        l_a += plane_shuffle_xor(l_a, 2u32);
        l_b += plane_shuffle_xor(l_b, 1u32);
        l_b += plane_shuffle_xor(l_b, 2u32);
        let stride = comptime![head_dim + 2];
        let oa = (((b * nh + h) * sq + ia) * ns + split) * stride;
        let ob = (((b * nh + h) * sq + ib) * ns + split) * stride;
        #[unroll]
        for dn in 0..ndn {
            let d = dn * 8 + 2 * tq;
            if ia < sq {
                let c0 = acc[dn * 2];
                out[oa + d] = c0.extract(0usize);
                out[oa + d + 1] = c0.extract(1usize);
            }
            if ib < sq {
                let c1 = acc[dn * 2 + 1];
                out[ob + d] = c1.extract(0usize);
                out[ob + d + 1] = c1.extract(1usize);
            }
        }
        if tq == 0 {
            if ia < sq {
                out[oa + head_dim] = m_a;
                out[oa + head_dim + 1] = l_a;
            }
            if ib < sq {
                out[ob + head_dim] = m_b;
                out[ob + head_dim + 1] = l_b;
            }
        }
    }

    /// The vec kernel's split count for the key interval's end `hi` in `ranges` row 0 (`konyok_ops::step`):
    /// the host sizes the split by `seq_k` = `hi` (`run`), so a full window splits exactly as its
    /// eager launch (the keys before `lo` are skipped per query); the host's `choose_splits_vec`
    /// (`min(want, ⌈keys / min_len⌉)` clamped to 1..=256) on the device.
    #[allow(clippy::manual_clamp, clippy::manual_div_ceil)]
    #[cube]
    fn dev_splits(ranges: &Tensor<i32>, want: u32, min_len: u32) -> u32 {
        let mut keys = ranges[1] as u32;
        if keys < 1 {
            keys = 1;
        }
        let mut s = (keys + min_len - 1) / min_len;
        if want < s {
            s = want;
        }
        if s < 1 {
            s = 1;
        }
        if s > 256 {
            s = 256;
        }
        s
    }

    /// `⌈keys / splits⌉` of the key interval's end `hi` in `ranges` row 0.
    #[allow(clippy::manual_div_ceil)]
    #[cube]
    fn dev_split_len(ranges: &Tensor<i32>, splits: u32) -> u32 {
        let mut keys = ranges[1] as u32;
        if keys < 1 {
            keys = 1;
        }
        (keys + splits - 1) / splits
    }

    /// Prefill flash attention on cooperative matrices (`cmma` f16 16×16×16 → f32: Vulkan
    /// `KHR_cooperative_matrix` on RDNA, llama.cpp's `flash_attn_cm1` class). One cube of `64·nrb`
    /// units per `(batch, kv head, query block, key split)`: the `16·nrb` rows of the cube (64 or 128,
    /// `KONYOK_FA_MMA_ROWS`) are the `16·nrb / group` queries of the block times the `group` heads sharing
    /// the kv head (row `r` = query `r / group`,
    /// head `r % group`), so every K / V tile is staged once for the whole GQA group. Per tile of 32
    /// keys: K → shared (f16), `S = Q·Kᵀ` (Q as f16 A fragments held in registers, S in f32), V →
    /// shared while one thread per (row, 8 keys) runs the online softmax (running max / sum per row,
    /// `P` rounded to f16, the row sum over the rounded values), then each plane rescales its O
    /// fragments (only when a row max moved: through a 1 KB scratch per plane) and adds `P·V`. Rows
    /// of a 16-row block live in one plane (planes of 32 or 64 lanes). Output: the partial layout of
    /// [`flash_partials_kernel`] (`[b, hq, sq, splits, d + 2]`, unnormalised O, m, l) for
    /// [`flash_combine_kernel`]. Not bit-identical to the vec kernel (f16 Q and P): `KONYOK_FA_MMA=0`
    /// keeps the vec kernel.
    #[allow(clippy::assign_op_pattern, clippy::needless_borrow)]
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn flash_mma_kernel<KV: Float>(
        q: &Tensor<f32>,
        k_pool: &Tensor<Vector<KV, Const<4>>>,
        v_pool: &Tensor<Vector<KV, Const<4>>>,
        table: &Tensor<i32>,
        ranges: &Tensor<i32>,
        out: &mut Tensor<f32>,
        scale: f32,
        n_head: u32,
        seq_q: u32,
        n_head_kv: u32,
        page_tokens: u32,
        max_pages: u32,
        splits: u32,
        split_len: u32,
        q_blocks: u32,
        n_cubes: u32,
        dbg: u32,
        #[comptime] head_dim: usize,
        #[comptime] group: usize,
        #[comptime] fo: usize,
        #[comptime] fs: usize,
        #[comptime] nrb: usize,
    ) {
        let c = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
        if c >= n_cubes as usize {
            terminate!();
        }
        let sk = comptime![head_dim + 8];
        let dsteps = comptime![head_dim / 16];
        let units = comptime![64 * nrb];
        let rows = comptime![16 * nrb];
        let qpc = comptime![16 * nrb / group];
        let tile_vals = comptime![32 * head_dim];
        let tid = UNIT_POS as usize;
        let pdim = PLANE_DIM as usize;
        let pid = tid / pdim;
        let lane = tid % pdim;
        let npl = units / pdim;
        let rb = pid % nrb;
        let pq = pid / nrb;
        let pst = npl / nrb;
        let nqb = q_blocks as usize;
        let ns = splits as usize;
        let nkv = n_head_kv as usize;
        let qb = c % nqb;
        let r1 = c / nqb;
        let split = r1 % ns;
        let r2 = r1 / ns;
        let hk = r2 % nkv;
        let b = r2 / nkv;
        let sq = seq_q as usize;
        let nh = n_head as usize;
        let s0 = split as u32 * split_len;
        let s1 = s0 + split_len;
        let pt = page_tokens;

        let mut ksm = Shared::<[f16]>::new_slice(comptime![32 * (head_dim + 8)]);
        let mut ssm = Shared::<[f32]>::new_slice(comptime![rows * 36]);
        let mut psm = Shared::<[f16]>::new_slice(comptime![rows * 40]);
        let mut csm = Shared::<[f32]>::new_slice(rows);

        let srow = tid / 4usize;
        let ssub = tid % 4usize;
        let si = qb * qpc + srow / group;
        let sh = hk * group + srow % group;
        let mut slo = s0;
        let mut shi = s0;
        if si < sq {
            let r = (b * sq + si) * 2usize;
            slo = ranges[r] as u32;
            shi = ranges[r + 1] as u32;
            if slo < s0 {
                slo = s0;
            }
            if shi > s1 {
                shi = s1;
            }
        }
        let mut m_run = f32::new(-3.0e38_f32);
        let mut l_run = f32::new(0.0_f32);

        let mut jlo = s1;
        let mut jhi = s0;
        for qq in 0..qpc {
            let i = qb * qpc + qq;
            if i < sq {
                let r = (b * sq + i) * 2usize;
                let mut a = ranges[r] as u32;
                let mut e = ranges[r + 1] as u32;
                if a < s0 {
                    a = s0;
                }
                if e > s1 {
                    e = s1;
                }
                if a < e {
                    if a < jlo {
                        jlo = a;
                    }
                    if e > jhi {
                        jhi = e;
                    }
                }
            }
        }

        let mut qa = Sequence::<cmma::Matrix<f16>>::new();
        #[unroll]
        for _ds in 0..dsteps {
            // SAFETY: every fragment is loaded below before any use.
            qa.push(unsafe {
                cmma::Matrix::<f16>::uninitialized(
                    MatrixIdent::A,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::RowMajor,
                )
            });
        }
        #[unroll]
        for round in 0..comptime![nrb / 2] {
            let mut e = tid;
            while e < tile_vals {
                let rr = e / head_dim;
                let d = e % head_dim;
                let r = round * 32usize + rr;
                let i = qb * qpc + r / group;
                let h = hk * group + r % group;
                let mut v = f32::new(0.0_f32);
                if i < sq {
                    v = q[((b * nh + h) * sq + i) * head_dim + d];
                }
                ksm[rr * sk + d] = f16::cast_from(v);
                e += units;
            }
            sync_cube();
            if rb / 2usize == round {
                let base = (rb % 2usize) * 16usize * sk;
                #[unroll]
                for ds in 0..dsteps {
                    let off = base + ds * 16usize;
                    cmma::load(
                        qa.index_mut(ds),
                        ksm.slice(off, off + 15usize * sk + 16usize),
                        sk as u32,
                    );
                }
            }
            sync_cube();
        }

        let mut oacc = Sequence::<cmma::Matrix<f32>>::new();
        #[unroll]
        for _f in 0..fo {
            oacc.push(cmma::Matrix::<f32>::from_value(
                MatrixIdent::Accumulator,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::Undefined,
                0.0f32,
            ));
        }
        let ob = pid * 256usize;
        let mut sv = Array::<f32>::new(8usize);

        let dv = comptime![head_dim / 4];
        let vpt = comptime![32 * head_dim / 4 / (64 * nrb)];
        let mut kreg = Array::<Vector<KV, Const<4>>>::new(vpt);
        let mut vreg = Array::<Vector<KV, Const<4>>>::new(vpt);
        let mut ro = Array::<u32>::new(vpt);
        let mut okey = Array::<bool>::new(vpt);
        let zero4 = Vector::<KV, Const<4>>::new(KV::new(0.0_f32));
        #[unroll]
        for t in 0..vpt {
            let x = tid + units * t;
            let j = jlo + (x / dv) as u32;
            okey[t] = j < jhi && (dbg & 1u32) == 0u32;
            ro[t] = 0u32;
            kreg[t] = zero4;
            if okey[t] {
                let page = table[(b as u32 * max_pages + j / pt) as usize] as u32;
                ro[t] =
                    ((page * n_head_kv + hk as u32) * pt + j % pt) * dv as u32 + (x % dv) as u32;
                kreg[t] = k_pool[ro[t] as usize];
            }
        }

        let mut j0 = jlo;
        while j0 < jhi {
            #[unroll]
            for t in 0..vpt {
                let x = tid + units * t;
                let o = (x / dv) * sk + 4usize * (x % dv);
                let kv = kreg[t];
                #[unroll]
                for u in 0..4usize {
                    ksm[o + u] = f16::cast_from(kv.extract(u));
                }
                vreg[t] = zero4;
                if okey[t] {
                    vreg[t] = v_pool[ro[t] as usize];
                }
            }
            sync_cube();
            #[unroll]
            for t in 0..fs {
                let kb = pq + pst * t;
                if kb < 2usize && (dbg & 2u32) == 0u32 {
                    let sacc = cmma::Matrix::<f32>::from_value(
                        MatrixIdent::Accumulator,
                        16usize,
                        16usize,
                        16usize,
                        cmma::MatrixLayout::Undefined,
                        0.0f32,
                    );
                    #[unroll]
                    for ds in 0..dsteps {
                        // SAFETY: loaded from shared memory right below, before any use.
                        let mut kf = unsafe {
                            cmma::Matrix::<f16>::uninitialized(
                                MatrixIdent::B,
                                16usize,
                                16usize,
                                16usize,
                                cmma::MatrixLayout::ColMajor,
                            )
                        };
                        let off = kb * 16usize * sk + ds * 16usize;
                        cmma::load(
                            &mut kf,
                            ksm.slice(off, off + 15usize * sk + 16usize),
                            sk as u32,
                        );
                        cmma::execute::<f16, f16, f32, f32, cmma::Plane>(
                            qa.index(ds),
                            &kf,
                            &sacc,
                            &sacc,
                        );
                    }
                    let so = rb * 16usize * 36usize + kb * 16usize;
                    cmma::store(
                        &mut ssm.slice_mut(so, so + 15usize * 36usize + 16usize),
                        &sacc,
                        36u32,
                        cmma::MatrixLayout::RowMajor,
                    );
                }
            }
            sync_cube();
            let jn = j0 + 32u32;
            #[unroll]
            for t in 0..vpt {
                let x = tid + units * t;
                let o = (x / dv) * sk + 4usize * (x % dv);
                let vv = vreg[t];
                #[unroll]
                for u in 0..4usize {
                    ksm[o + u] = f16::cast_from(vv.extract(u));
                }
                let j = jn + (x / dv) as u32;
                okey[t] = j < jhi && (dbg & 1u32) == 0u32;
                kreg[t] = zero4;
                if okey[t] {
                    let page = table[(b as u32 * max_pages + j / pt) as usize] as u32;
                    ro[t] = ((page * n_head_kv + hk as u32) * pt + j % pt) * dv as u32
                        + (x % dv) as u32;
                    kreg[t] = k_pool[ro[t] as usize];
                }
            }
            let mut mx = f32::new(-3.0e38_f32);
            #[unroll]
            for kk in 0..8usize {
                let jj = ssub * 8usize + kk;
                let j = j0 + jj as u32;
                let s = ssm[srow * 36usize + jj] * scale;
                sv[kk] = s;
                if j >= slo && j < shi && s > mx {
                    mx = s;
                }
            }
            let o1 = plane_shuffle_xor(mx, 1u32);
            if o1 > mx {
                mx = o1;
            }
            let o2 = plane_shuffle_xor(mx, 2u32);
            if o2 > mx {
                mx = o2;
            }
            let mut m_new = m_run;
            if mx > m_new {
                m_new = mx;
            }
            let corr = (m_run - m_new).exp();
            let mut ps = f32::new(0.0_f32);
            #[unroll]
            for kk in 0..8usize {
                let jj = ssub * 8usize + kk;
                let j = j0 + jj as u32;
                let mut p = f16::cast_from(0.0f32);
                if j >= slo && j < shi {
                    p = f16::cast_from((sv[kk] - m_new).exp());
                }
                ps += f32::cast_from(p);
                psm[srow * 40usize + jj] = p;
            }
            ps += plane_shuffle_xor(ps, 1u32);
            ps += plane_shuffle_xor(ps, 2u32);
            l_run = l_run * corr + ps;
            m_run = m_new;
            if ssub == 0usize {
                csm[srow] = corr;
            }
            sync_cube();
            let mut cl = f32::new(1.0_f32);
            if lane < 16usize {
                cl = csm[rb * 16usize + lane];
            }
            let moved = plane_any(cl != f32::new(1.0_f32)) && (dbg & 4u32) == 0u32;
            if moved {
                #[unroll]
                for f in 0..fo {
                    let db = pq + pst * f;
                    if db < dsteps {
                        cmma::store(
                            &mut ssm.slice_mut(ob, ob + 256usize),
                            oacc.index(f),
                            16u32,
                            cmma::MatrixLayout::RowMajor,
                        );
                        sync_plane();
                        let mut x = lane;
                        while x < 256usize {
                            ssm[ob + x] = ssm[ob + x] * csm[rb * 16usize + x / 16usize];
                            x += pdim;
                        }
                        sync_plane();
                        cmma::load_with_layout(
                            oacc.index_mut(f),
                            ssm.slice(ob, ob + 256usize),
                            16u32,
                            cmma::MatrixLayout::RowMajor,
                        );
                        sync_plane();
                    }
                }
            }
            let mut pa = Sequence::<cmma::Matrix<f16>>::new();
            #[unroll]
            for kh in 0..2usize {
                // SAFETY: loaded from shared memory right below, before any use.
                let mut a = unsafe {
                    cmma::Matrix::<f16>::uninitialized(
                        MatrixIdent::A,
                        16usize,
                        16usize,
                        16usize,
                        cmma::MatrixLayout::RowMajor,
                    )
                };
                let off = rb * 16usize * 40usize + kh * 16usize;
                cmma::load(
                    &mut a,
                    psm.slice(off, off + 15usize * 40usize + 16usize),
                    40u32,
                );
                pa.push(a);
            }
            #[unroll]
            for f in 0..fo {
                let db = pq + pst * f;
                if db < dsteps && (dbg & 8u32) == 0u32 {
                    #[unroll]
                    for kh in 0..2usize {
                        // SAFETY: loaded from shared memory right below, before any use.
                        let mut vf = unsafe {
                            cmma::Matrix::<f16>::uninitialized(
                                MatrixIdent::B,
                                16usize,
                                16usize,
                                16usize,
                                cmma::MatrixLayout::RowMajor,
                            )
                        };
                        let off = kh * 16usize * sk + db * 16usize;
                        cmma::load(
                            &mut vf,
                            ksm.slice(off, off + 15usize * sk + 16usize),
                            sk as u32,
                        );
                        cmma::execute::<f16, f16, f32, f32, cmma::Plane>(
                            pa.index(kh),
                            &vf,
                            oacc.index(f),
                            oacc.index(f),
                        );
                    }
                }
            }
            sync_cube();
            j0 += 32;
        }

        #[unroll]
        for f in 0..fo {
            let db = pq + pst * f;
            if db < dsteps {
                cmma::store(
                    &mut ssm.slice_mut(ob, ob + 256usize),
                    oacc.index(f),
                    16u32,
                    cmma::MatrixLayout::RowMajor,
                );
                sync_plane();
                let mut x = lane;
                while x < 256usize {
                    let r = rb * 16usize + x / 16usize;
                    let i = qb * qpc + r / group;
                    let h = hk * group + r % group;
                    if i < sq {
                        let unit = ((b * nh + h) * sq + i) * ns + split;
                        out[unit * (head_dim + 2usize) + db * 16usize + x % 16usize] = ssm[ob + x];
                    }
                    x += pdim;
                }
                sync_plane();
            }
        }
        if ssub == 0usize && si < sq {
            let unit = ((b * nh + sh) * sq + si) * ns + split;
            out[unit * (head_dim + 2usize) + head_dim] = m_run;
            out[unit * (head_dim + 2usize) + head_dim + 1usize] = l_run;
        }
    }

    /// Split-K merge, one cube per `(batch, head, query)` row, unit = output dim: `w_s = exp(m_s − max
    /// m)`, `o = Σ w_s·acc_s / max(Σ w_s·l_s, MIN_POSITIVE)` (the burn composition's formula), written
    /// token-major (`[b, sq, n_head, d]`).
    #[cube(launch)]
    pub fn flash_combine_kernel(
        part: &Tensor<f32>,
        out: &mut Tensor<f32>,
        ranges: &Tensor<i32>,
        n_head: u32,
        seq_q: u32,
        splits: u32,
        cubes: u32,
        want: u32,
        min_len: u32,
        #[comptime] head_dim: usize,
        #[comptime] threads: usize,
        #[comptime] dev: bool,
    ) {
        if CUBE_POS >= cubes as usize {
            terminate!();
        }
        let row = CUBE_POS;
        let sq = seq_q as usize;
        let nh = n_head as usize;
        let i = row % sq;
        let h = (row / sq) % nh;
        let b = row / (sq * nh);
        let mut splits = splits;
        if dev {
            splits = dev_splits(ranges, want, min_len);
        }
        let ns = splits as usize;
        let stride = head_dim + 2;
        let base = row * ns * stride;
        let mut m_max = f32::new(-3.0e38_f32);
        for s in 0..ns {
            let m = part[base + s * stride + head_dim];
            if m > m_max {
                m_max = m;
            }
        }
        let o_base = ((b * sq + i) * nh + h) * head_dim;
        let mut dd = UNIT_POS as usize;
        while dd < head_dim {
            let mut num = f32::new(0.0_f32);
            let mut den = f32::new(0.0_f32);
            for s in 0..ns {
                let at = base + s * stride;
                let w = (part[at + head_dim] - m_max).exp();
                num += part[at + dd] * w;
                den += part[at + head_dim + 1] * w;
            }
            if den < f32::new(1.175_494_4e-38_f32) {
                den = f32::new(1.175_494_4e-38_f32);
            }
            out[o_base + dd] = num / den;
            dd += threads;
        }
    }

    /// Decode epilogue of gated attention in one launch (one query, one sequence): the split merge of
    /// [`flash_combine_kernel`] → `· sigmoid(gate)` read in place ([`konyok_ops`] `gate_hadamard_kernel`)
    /// → signs → the normalised FWHT of the `block` (= 4 · units) the cube owns. Every element is
    /// computed with the stand-alone kernels' expressions in their order (the merge per output dim,
    /// the gate per element), so `gated` and `out` are the bits of the three-kernel chain.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn combine_gate_hadamard_kernel(
        part: &Tensor<f32>,
        g: &Tensor<f32>,
        signs: &Tensor<f32>,
        gated: &mut Tensor<f32>,
        out: &mut Tensor<f32>,
        ranges: &Tensor<i32>,
        splits: u32,
        g_stride: u32,
        g_off: u32,
        has_signs: u32,
        scale: f32,
        cubes: u32,
        want: u32,
        min_len: u32,
        xq: &mut Tensor<i32>,
        xd: &mut Tensor<f32>,
        xs: &mut Tensor<i32>,
        #[comptime] head_dim: usize,
        #[comptime] block: usize,
        #[comptime] dev: bool,
        #[comptime] q8: bool,
    ) {
        if CUBE_POS >= cubes as usize {
            terminate!();
        }
        let col0 = CUBE_POS * block;
        let t = UNIT_POS as usize;
        let mut splits = splits;
        if dev {
            splits = dev_splits(ranges, want, min_len);
        }
        let ns = splits as usize;
        let stride = head_dim + 2;
        let one = f32::new(1.0_f32);
        let mut vals = Array::<f32>::new(4usize);
        let mut so = Shared::new_slice(block);
        #[unroll]
        for k in 0..4 {
            let fi = col0 + 4 * t + k;
            let h = fi / head_dim;
            let dd = fi % head_dim;
            let base = h * ns * stride;
            let mut m_max = f32::new(-3.0e38_f32);
            for s in 0..ns {
                let m = part[base + s * stride + head_dim];
                if m > m_max {
                    m_max = m;
                }
            }
            let mut num = f32::new(0.0_f32);
            let mut den = f32::new(0.0_f32);
            for s in 0..ns {
                let at = base + s * stride;
                let w = (part[at + head_dim] - m_max).exp();
                num += part[at + dd] * w;
                den += part[at + head_dim + 1] * w;
            }
            if den < f32::new(1.175_494_4e-38_f32) {
                den = f32::new(1.175_494_4e-38_f32);
            }
            so[4 * t + k] = num / den;
        }
        sync_cube();
        #[unroll]
        for k in 0..4 {
            let fi = col0 + 4 * t + k;
            let h = fi / head_dim;
            let dd = fi % head_dim;
            let o = so[4 * t + k];
            let gi = h * g_stride as usize + g_off as usize + dd;
            let y = o * (one / (one + (-g[gi]).exp()));
            gated[fi] = y;
            let mut sv = y;
            if has_signs == 1 {
                sv *= signs[fi];
            }
            vals[k] = sv * scale;
        }
        let mut sh = Shared::new_slice(block);
        let mut sh2 = Shared::new_slice(block);
        konyok_ops::cube::fwht4d(&mut sh, &mut sh2, &mut vals, out, col0, t, block);
        if q8 {
            konyok_ops::q8::q8_regs(&vals, col0, xq, xd, xs, block, comptime![block / 4]);
        }
    }

    /// qwen35-style q/k head preparation in one launch, one cube per `(head, token)` of one
    /// sequence: the head is read in place from the projection output `src` (`[tokens, row_stride]`,
    /// head `h` of token `r` at `r·row_stride + h·head_stride + head_off`), RMS-normalised with `w`
    /// (the fused rms_norm's reduction: `threads` partial sums added in order), rotated (`n_rot` dims,
    /// NeoX pairs `(i, i + n_rot/2)` or normal pairs `(2i, 2i + 1)`) with the angles of position
    /// `pos0 + j` from the device table (`[positions, n_rot/2]`), and written head-major
    /// (`[heads, n, d]`).
    #[konyok_kernel::konyok_kernel(
    problem = super::NormRopeProblem,
    reference = super::norm_rope_reference,
    tol = order(1.0),
    formats = [neox, norm],
    shapes = [(1, 64, 1), (3, 64, 4), (2, 128, 3), (8, 128, 5), (3, 256, 2), (4, 80, 2), (5, 96, 2)],
    knobs(threads = [32, 64, 128, 256]),
    bench = "rope/norm_rope",
    bench_shapes = [
        ("qwen3-8b.q_decode", 32, 128, 1),
        ("qwen3-8b.k_decode", 8, 128, 1),
        ("qwen3-8b.q_prefill", 32, 128, 512),
        ("qwen3-8b.k_prefill", 8, 128, 512),
        ("qwen35-27b.q_prefill", 24, 256, 512),
    ],
)]
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn norm_rope_kernel(
        src: &Tensor<f32>,
        w: &Tensor<f32>,
        cos_t: &Tensor<f32>,
        sin_t: &Tensor<f32>,
        out: &mut Tensor<f32>,
        pos_buf: &Tensor<i32>,
        row_stride: u32,
        head_stride: u32,
        head_off: u32,
        row0: u32,
        n_tok: u32,
        pos0: u32,
        n_rot: u32,
        inv_n: f32,
        eps: f32,
        cubes: u32,
        #[comptime] head_dim: usize,
        #[comptime] threads: usize,
        #[comptime] units: usize,
        #[comptime] neox: bool,
        #[comptime] dev_pos: bool,
    ) {
        if CUBE_POS >= cubes as usize {
            terminate!();
        }
        let p0 = step_pos(pos_buf, pos0, dev_pos);
        norm_rope_body(
            src,
            w,
            cos_t,
            sin_t,
            out,
            CUBE_POS,
            row_stride,
            head_stride,
            head_off,
            row0,
            n_tok,
            p0,
            n_rot,
            inv_n,
            eps,
            head_dim,
            threads,
            units,
            neox,
        );
    }

    /// The step position: `pos_buf[POS]` (`konyok_ops::step`, written per step) when `dev`, else the
    /// launch argument.
    #[cube]
    fn step_pos(pos_buf: &Tensor<i32>, pos0: u32, #[comptime] dev: bool) -> u32 {
        let mut p = pos0;
        if dev {
            p = pos_buf[2] as u32;
        }
        p
    }

    /// [`norm_rope_kernel`] for two sources in one launch (q and k of one attention layer): cubes
    /// `0 .. cubes_a` run source `a`, the rest source `b`, each exactly as its own launch would.
    /// `head_off` / `row_stride` / `head_stride` per source; rows, positions and the table shared.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn norm_rope2_kernel(
        src_a: &Tensor<f32>,
        w_a: &Tensor<f32>,
        src_b: &Tensor<f32>,
        w_b: &Tensor<f32>,
        cos_t: &Tensor<f32>,
        sin_t: &Tensor<f32>,
        out_a: &mut Tensor<f32>,
        out_b: &mut Tensor<f32>,
        pos_buf: &Tensor<i32>,
        cubes_a: u32,
        row_stride_a: u32,
        head_stride_a: u32,
        head_off_a: u32,
        row_stride_b: u32,
        head_stride_b: u32,
        head_off_b: u32,
        row0: u32,
        n_tok: u32,
        pos0: u32,
        n_rot: u32,
        inv_n: f32,
        eps: f32,
        cubes: u32,
        #[comptime] head_dim: usize,
        #[comptime] threads: usize,
        #[comptime] units: usize,
        #[comptime] neox: bool,
        #[comptime] dev_pos: bool,
    ) {
        if CUBE_POS >= cubes as usize {
            terminate!();
        }
        let p0 = step_pos(pos_buf, pos0, dev_pos);
        if CUBE_POS < cubes_a as usize {
            norm_rope_body(
                src_a,
                w_a,
                cos_t,
                sin_t,
                out_a,
                CUBE_POS,
                row_stride_a,
                head_stride_a,
                head_off_a,
                row0,
                n_tok,
                p0,
                n_rot,
                inv_n,
                eps,
                head_dim,
                threads,
                units,
                neox,
            );
        } else {
            norm_rope_body(
                src_b,
                w_b,
                cos_t,
                sin_t,
                out_b,
                CUBE_POS - cubes_a as usize,
                row_stride_b,
                head_stride_b,
                head_off_b,
                row0,
                n_tok,
                p0,
                n_rot,
                inv_n,
                eps,
                head_dim,
                threads,
                units,
                neox,
            );
        }
    }

    /// [`norm_rope2_kernel`] with the layer's KV append in the same launch (decode; replaces
    /// `konyok_ops`' `kv_store_kernel`): the `b` cubes (k) also store each rotated value, rounded to the
    /// storage dtype (`mode`), at rows `row ..` of page `page` of `k_pool` (`kv_at = page · heads_b ·
    /// page_tokens + row`), and `heads_b · n_tok` more cubes copy `v` (`[heads_b, n, d]`, read through
    /// its strides) to `v_pool` the same way. Every value is the one the two launches write.
    /// `dev_pos` (a one-token step of `konyok_ops::step`): the position from `pos_buf`, the row from it
    /// (`pos % page_tokens`) and, with `dev_page`, the page through the device block table `table`,
    /// so a recorded launch serves every position (as `kv_store_kernel`'s `dev_row` / `dev_page`).
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn norm_rope2_kv_kernel<P: Float>(
        src_a: &Tensor<f32>,
        w_a: &Tensor<f32>,
        src_b: &Tensor<f32>,
        w_b: &Tensor<f32>,
        cos_t: &Tensor<f32>,
        sin_t: &Tensor<f32>,
        v: &Tensor<f32>,
        out_a: &mut Tensor<f32>,
        out_b: &mut Tensor<f32>,
        k_pool: &mut Tensor<P>,
        v_pool: &mut Tensor<P>,
        pos_buf: &Tensor<i32>,
        table: &Tensor<i32>,
        cubes_a: u32,
        cubes_b: u32,
        row_stride_a: u32,
        head_stride_a: u32,
        head_off_a: u32,
        row_stride_b: u32,
        head_stride_b: u32,
        head_off_b: u32,
        row0: u32,
        n_tok: u32,
        pos0: u32,
        n_rot: u32,
        inv_n: f32,
        eps: f32,
        kv_page: u32,
        kv_row: u32,
        heads_b: u32,
        page_tokens: u32,
        #[comptime] head_dim: usize,
        #[comptime] threads: usize,
        #[comptime] units: usize,
        #[comptime] neox: bool,
        #[comptime] mode: u32,
        #[comptime] dev_pos: bool,
        #[comptime] dev_page: bool,
    ) {
        let ca = cubes_a as usize;
        let cb = cubes_b as usize;
        let pos0 = step_pos(pos_buf, pos0, dev_pos);
        let mut row = kv_row;
        let mut page = kv_page;
        if dev_pos {
            row = pos0 % page_tokens;
            if dev_page {
                page = table[(pos0 / page_tokens) as usize] as u32;
            }
        }
        let kv_at = page * heads_b * page_tokens + row;
        if CUBE_POS < ca {
            norm_rope_body(
                src_a,
                w_a,
                cos_t,
                sin_t,
                out_a,
                CUBE_POS,
                row_stride_a,
                head_stride_a,
                head_off_a,
                row0,
                n_tok,
                pos0,
                n_rot,
                inv_n,
                eps,
                head_dim,
                threads,
                units,
                neox,
            );
        } else if CUBE_POS < ca + cb {
            norm_rope_body_kv::<P>(
                src_b,
                w_b,
                cos_t,
                sin_t,
                out_b,
                k_pool,
                kv_at,
                page_tokens,
                CUBE_POS - ca,
                row_stride_b,
                head_stride_b,
                head_off_b,
                row0,
                n_tok,
                pos0,
                n_rot,
                inv_n,
                eps,
                head_dim,
                threads,
                units,
                neox,
                mode,
            );
        } else {
            let c = CUBE_POS - ca - cb;
            let n = n_tok as usize;
            let h = c / n;
            let j = c % n;
            let mut i = UNIT_POS as usize;
            while i < head_dim {
                let vs = h * v.stride(0) + j * v.stride(1) + i * v.stride(2);
                let dst = ((kv_at as usize + h * page_tokens as usize) + j) * head_dim + i;
                v_pool[dst] = P::cast_from(konyok_ops::cube::round_store(v[vs], mode));
                i += units;
            }
        }
    }

    /// llama.cpp's quantised-KV rotation, one cube per `8 · units` values (8 per unit): every run
    /// of `n` values is multiplied by the orthonormal Walsh-Hadamard matrix (the in-place FWHT in
    /// shared memory, f32, then `· sc` = `1/sqrt(n)`); with `quant` rounded through q8_0 the way a
    /// `--cache-type-k/v q8_0` llama-server stores and reads it (per 32 values `d = amax / 127`,
    /// `q = round(x / d)` ties away from zero, the value read `half(q · half(d))`); with `back`
    /// rotated back after that (`H = H^T = H^-1`: the cache holds `H · half(q8(H · x))`, so Q and
    /// the output need no rotation). `len` values in `x`; past it the tile reads zeros.
    #[cube(launch)]
    pub fn kv_rot_kernel(
        x: &Tensor<f32>,
        y: &mut Tensor<f32>,
        len: u32,
        sc: f32,
        #[comptime] n: usize,
        #[comptime] units: usize,
        #[comptime] quant: bool,
        #[comptime] back: bool,
    ) {
        let tile = comptime![8 * units];
        let t = UNIT_POS as usize;
        let base = CUBE_POS * tile;
        let len = len as usize;
        let mut buf = Shared::new_slice(tile);
        let mut e = t;
        while e < tile {
            let mut v = f32::new(0.0_f32);
            if base + e < len {
                v = x[base + e];
            }
            buf[e] = v;
            e += units;
        }
        sync_cube();
        konyok_ops::cube::fwht_runs(&mut buf, t, n, tile, units);
        if quant {
            let first = 8 * t;
            let mut vals = Array::<f32>::new(8usize);
            let mut max_abs = f32::new(0.0_f32);
            #[unroll]
            for k in 0..8 {
                let v = buf[first + k] * sc;
                vals[k] = v;
                max_abs = f32::max(max_abs, f32::abs(v));
            }
            let mut part = Shared::new_slice(units);
            part[t] = max_abs;
            sync_cube();
            let g = t / 4 * 4;
            let max_abs = f32::max(
                f32::max(part[g], part[g + 1]),
                f32::max(part[g + 2], part[g + 3]),
            );
            let d = div_rn(max_abs, f32::new(127.0_f32));
            let mut id = f32::new(0.0_f32);
            if d != f32::new(0.0_f32) {
                id = div_rn(f32::new(1.0_f32), d);
            }
            let dh = konyok_ops::cube::round_store(d, 1u32);
            #[unroll]
            for k in 0..8 {
                let x = vals[k] * id;
                let r = f32::cast_from(konyok_ops::q8::roundf_i32(f32::abs(x)));
                let q =
                    f32::reinterpret(u32::reinterpret(r) | (u32::reinterpret(x) & 0x8000_0000u32));
                buf[first + k] = konyok_ops::cube::round_store(q * dh, 1u32);
            }
            sync_cube();
            if back {
                konyok_ops::cube::fwht_runs(&mut buf, t, n, tile, units);
            }
        }
        let mut e = t;
        while e < tile {
            if base + e < len {
                let mut o = buf[e];
                if !quant || back {
                    o *= sc;
                }
                y[base + e] = o;
            }
            e += units;
        }
    }

    /// `x / y` correctly rounded (to nearest, ties to even) by integer long division of the
    /// significands, so the MSL compiler's fast math cannot replace it with a reciprocal product:
    /// `x` zero or positive normal, `y` positive normal, the quotient normal.
    #[cube]
    fn div_rn(x: f32, y: f32) -> f32 {
        let bx = u32::reinterpret(x);
        let by = u32::reinterpret(y);
        let my = (by & 0x7F_FFFFu32) | 0x80_0000u32;
        let mut r = (bx & 0x7F_FFFFu32) | 0x80_0000u32;
        let mut e = ((bx >> 23) & 0xFF) as i32 - ((by >> 23) & 0xFF) as i32 + 127;
        if r < my {
            r <<= 1u32;
            e -= 1;
        }
        let mut q = 0u32;
        for _ in 0..25u32 {
            q <<= 1u32;
            if r >= my {
                r -= my;
                q |= 1u32;
            }
            r <<= 1u32;
        }
        let guard = q & 1u32;
        q >>= 1u32;
        if guard == 1u32 && (r != 0u32 || (q & 1u32) == 1u32) {
            q += 1u32;
        }
        if q == 0x100_0000u32 {
            q >>= 1u32;
            e += 1;
        }
        let mut out = f32::reinterpret((u32::cast_from(e) << 23) | (q & 0x7F_FFFFu32));
        if bx == 0u32 {
            out = f32::new(0.0_f32);
        }
        out
    }

    #[cube]
    #[allow(clippy::too_many_arguments)]
    fn norm_rope_body(
        src: &Tensor<f32>,
        w: &Tensor<f32>,
        cos_t: &Tensor<f32>,
        sin_t: &Tensor<f32>,
        out: &mut Tensor<f32>,
        cube: usize,
        row_stride: u32,
        head_stride: u32,
        head_off: u32,
        row0: u32,
        n_tok: u32,
        pos0: u32,
        n_rot: u32,
        inv_n: f32,
        eps: f32,
        #[comptime] head_dim: usize,
        #[comptime] threads: usize,
        #[comptime] units: usize,
        #[comptime] neox: bool,
    ) {
        let n = n_tok as usize;
        let h = cube / n;
        let j = cube % n;
        let t = UNIT_POS as usize;
        let base = (row0 as usize + j) * row_stride as usize
            + h * head_stride as usize
            + head_off as usize;
        let mut partial = Shared::new_slice(threads);
        let mut y = Shared::new_slice(head_dim);
        if units == threads {
            let mut acc = f32::new(0.0_f32);
            let mut i = t;
            while i < head_dim {
                let v = src[base + i];
                acc += v * v;
                i += threads;
            }
            partial[t] = acc;
        } else {
            let mut q = t;
            while q < threads {
                let mut acc = f32::new(0.0_f32);
                let mut i = q;
                while i < head_dim {
                    let v = src[base + i];
                    acc += v * v;
                    i += threads;
                }
                partial[q] = acc;
                q += units;
            }
        }
        sync_cube();
        let mut total = f32::new(0.0_f32);
        for k in 0..threads {
            total += partial[k];
        }
        let mean = total * inv_n;
        let scale = f32::new(1.0_f32) / (mean + eps).sqrt();
        let mut i = t;
        while i < head_dim {
            y[i] = src[base + i] * scale * w[i];
            i += units;
        }
        sync_cube();
        let rot = n_rot as usize;
        let half = rot / 2;
        let trow = (pos0 as usize + j) * half;
        let o_base = (h * n + j) * head_dim;
        let mut i = t;
        while i < head_dim {
            let mut o = y[i];
            if i < rot {
                if neox {
                    if i < half {
                        let c = cos_t[trow + i];
                        let s = sin_t[trow + i];
                        o = y[i] * c - y[i + half] * s;
                    } else {
                        let c = cos_t[trow + i - half];
                        let s = sin_t[trow + i - half];
                        o = y[i - half] * s + y[i] * c;
                    }
                } else {
                    let p = i / 2;
                    let c = cos_t[trow + p];
                    let s = sin_t[trow + p];
                    if i % 2 == 0 {
                        o = y[i] * c - y[i + 1] * s;
                    } else {
                        o = y[i - 1] * s + y[i] * c;
                    }
                }
            }
            out[o_base + i] = o;
            i += units;
        }
    }

    #[cube]
    #[allow(clippy::too_many_arguments)]
    fn norm_rope_body_kv<P: Float>(
        src: &Tensor<f32>,
        w: &Tensor<f32>,
        cos_t: &Tensor<f32>,
        sin_t: &Tensor<f32>,
        out: &mut Tensor<f32>,
        k_pool: &mut Tensor<P>,
        kv_at: u32,
        page_tokens: u32,
        cube: usize,
        row_stride: u32,
        head_stride: u32,
        head_off: u32,
        row0: u32,
        n_tok: u32,
        pos0: u32,
        n_rot: u32,
        inv_n: f32,
        eps: f32,
        #[comptime] head_dim: usize,
        #[comptime] threads: usize,
        #[comptime] units: usize,
        #[comptime] neox: bool,
        #[comptime] mode: u32,
    ) {
        let n = n_tok as usize;
        let h = cube / n;
        let j = cube % n;
        let t = UNIT_POS as usize;
        let base = (row0 as usize + j) * row_stride as usize
            + h * head_stride as usize
            + head_off as usize;
        let mut partial = Shared::new_slice(threads);
        let mut y = Shared::new_slice(head_dim);
        if units == threads {
            let mut acc = f32::new(0.0_f32);
            let mut i = t;
            while i < head_dim {
                let v = src[base + i];
                acc += v * v;
                i += threads;
            }
            partial[t] = acc;
        } else {
            let mut q = t;
            while q < threads {
                let mut acc = f32::new(0.0_f32);
                let mut i = q;
                while i < head_dim {
                    let v = src[base + i];
                    acc += v * v;
                    i += threads;
                }
                partial[q] = acc;
                q += units;
            }
        }
        sync_cube();
        let mut total = f32::new(0.0_f32);
        for k in 0..threads {
            total += partial[k];
        }
        let mean = total * inv_n;
        let scale = f32::new(1.0_f32) / (mean + eps).sqrt();
        let mut i = t;
        while i < head_dim {
            y[i] = src[base + i] * scale * w[i];
            i += units;
        }
        sync_cube();
        let rot = n_rot as usize;
        let half = rot / 2;
        let trow = (pos0 as usize + j) * half;
        let o_base = (h * n + j) * head_dim;
        let mut i = t;
        while i < head_dim {
            let mut o = y[i];
            if i < rot {
                if neox {
                    if i < half {
                        let c = cos_t[trow + i];
                        let s = sin_t[trow + i];
                        o = y[i] * c - y[i + half] * s;
                    } else {
                        let c = cos_t[trow + i - half];
                        let s = sin_t[trow + i - half];
                        o = y[i - half] * s + y[i] * c;
                    }
                } else {
                    let p = i / 2;
                    let c = cos_t[trow + p];
                    let s = sin_t[trow + p];
                    if i % 2 == 0 {
                        o = y[i] * c - y[i + 1] * s;
                    } else {
                        o = y[i - 1] * s + y[i] * c;
                    }
                }
            }
            out[o_base + i] = o;
            let dst = ((kv_at as usize + h * page_tokens as usize) + j) * head_dim + i;
            k_pool[dst] = P::cast_from(konyok_ops::cube::round_store(o, mode));
            i += units;
        }
    }
}

/// The CubeCL entry point, reached from `Tensor`s through burn's dispatch.
#[backend_extension(Cube)]
pub trait FlashCubeOps: Backend {
    /// `causal`: the mask's, for the choice of the kernel (`ranges` holds what each query sees).
    #[allow(clippy::too_many_arguments)]
    fn flash_partials(
        q: FloatTensor<Self>,
        k_pool: FloatTensor<Self>,
        v_pool: FloatTensor<Self>,
        table: IntTensor<Self>,
        ranges: IntTensor<Self>,
        scale: f32,
        dims: [u32; 9],
        causal: bool,
    ) -> FloatTensor<Self>;

    /// Split-K merge into `[b, sq, n_head, d]` (see `flash_combine_kernel`).
    /// `ranges` / `want`: the step's key interval and the vec kernel's split target when the
    /// partials were split on the device (`want > 0`, see `flash_vec_kernel`), else unread / 0.
    fn flash_combine(
        part: FloatTensor<Self>,
        ranges: IntTensor<Self>,
        want: u32,
        dims: [usize; 5],
    ) -> FloatTensor<Self>;

    /// The attention output `[b·sq·n_head·d]` (token-major, normalised) in one pass, where the
    /// Metal 4 tensor-op kernel applies (`crate::msl_fa_mma`); an empty tensor otherwise (the
    /// caller then runs `flash_partials` + `flash_combine`). Arguments as `flash_partials`.
    #[allow(clippy::too_many_arguments)]
    fn flash_direct(
        q: FloatTensor<Self>,
        k_pool: FloatTensor<Self>,
        v_pool: FloatTensor<Self>,
        table: IntTensor<Self>,
        ranges: IntTensor<Self>,
        scale: f32,
        dims: [u32; 9],
        causal: bool,
    ) -> FloatTensor<Self>;

    /// See `norm_rope_kernel`; `ints = [row_stride, head_stride, head_off, row0, n_tok, pos0,
    /// n_rot, heads, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    fn norm_rope(
        src: FloatTensor<Self>,
        w: FloatTensor<Self>,
        cos_t: FloatTensor<Self>,
        sin_t: FloatTensor<Self>,
        pos: IntTensor<Self>,
        ints: [usize; 9],
        eps: f32,
        neox: bool,
        dev_pos: bool,
    ) -> FloatTensor<Self>;
}

/// The lazy rescale threshold the flash kernels run with: 0 under exact numerics
/// (`numerics = "exact"`), the `attn` knob otherwise.
fn rescale_threshold() -> f32 {
    if konyok_kernel::tune::exact() {
        0.0
    } else {
        crate::knobs::attn::get().rescale_threshold as f32
    }
}

impl FlashCubeOps for CubeBackend {
    fn flash_partials(
        q: CubeTensor,
        k_pool: CubeTensor,
        v_pool: CubeTensor,
        table: CubeTensor,
        ranges: CubeTensor,
        scale: f32,
        dims: [u32; 9],
        causal: bool,
    ) -> CubeTensor {
        let [
            n_head,
            group,
            seq_q,
            n_head_kv,
            page_tokens,
            max_pages,
            dev_want,
            key_extent,
            head_dim,
        ] = dims;
        let q = burn_cubecl::kernel::into_contiguous(q);
        let mut k_pool = burn_cubecl::kernel::into_contiguous(k_pool);
        let mut v_pool = burn_cubecl::kernel::into_contiguous(v_pool);
        let half_pool =
            k_pool.dtype == burn::tensor::DType::F16 && v_pool.dtype == burn::tensor::DType::F16;
        let vec = vec_plan(&q.client, head_dim as usize, group as usize);
        if let Some(plan) = mma_plan(&q.client, seq_q as usize, head_dim as usize, group as usize)
            && (half_pool
                || k_pool.dtype == burn::tensor::DType::F32
                    && v_pool.dtype == burn::tensor::DType::F32)
        {
            let table = burn_cubecl::kernel::into_contiguous(table);
            let ranges = burn_cubecl::kernel::into_contiguous(ranges);
            return flash_mma(q, k_pool, v_pool, table, ranges, scale, dims, plan);
        }
        let (sq, hd, gr) = (seq_q as usize, head_dim as usize, group as usize);
        let msl = crate::msl_fa_mma::applies(&q.client, dims, causal, false, &k_pool)
            || crate::msl_fa_tile::applies(&q.client, sq, hd, gr)
            || crate::msl_fa_dec::applies(&q.client, sq, hd, gr, half_pool)
            || crate::msl_fa::applies(&q.client, sq, hd, gr, page_tokens as usize);
        if k_pool.dtype != burn::tensor::DType::F32 && !(half_pool && (vec.is_some() || msl)) {
            k_pool = burn_cubecl::kernel::cast(k_pool, burn::tensor::DType::F32);
            v_pool = burn_cubecl::kernel::cast(v_pool, burn::tensor::DType::F32);
        }
        let table = burn_cubecl::kernel::into_contiguous(table);
        let ranges = burn_cubecl::kernel::into_contiguous(ranges);
        let batch = q.meta.shape()[0];
        let client = q.client.clone();
        let rows = batch * (n_head * seq_q) as usize;
        if dev_want == 0
            && k_pool.dtype == burn::tensor::DType::F32
            && v_pool.dtype == burn::tensor::DType::F32
            && let Some(warps) =
                mma_tc_plan(&client, head_dim as usize, group as usize, seq_q as usize)
        {
            let q_blocks = (seq_q as usize).div_ceil(16);
            let base = batch * n_head as usize / warps * q_blocks;
            let (splits, split_len) = choose_splits_mma(base, key_extent as usize);
            let n_cubes = base * splits as usize;
            if vec_tune().trace {
                eprintln!(
                    "flash_mma: sq {seq_q} keys {key_extent} splits {splits}x{split_len} cubes {n_cubes} warps {warps}"
                );
            }
            let out = konyok_backend::kernel_output(
                q.client.clone(),
                q.device.clone(),
                burn::tensor::Shape::new([rows, splits as usize, head_dim as usize + 2]),
                q.dtype,
            );
            let cx = n_cubes.min(65_535);
            let cy = n_cubes.div_ceil(cx);
            /* SAFETY: q, the pools, table and ranges hold the extents `dims` indexes (checked by
            `flash_inputs_fit` / `require_len` in `run` and `run_gate_hadamard`, this trait's only
            callers, before the dispatch); `out` is `[rows, splits, d + 2]` as allocated above and
            the grid's `n_cubes` units write only inside it; page ids in the table are below the
            pool's page count (`PagedKv::validate` for host tables, the KV cache for its device
            table); rows past seq_q and keys past the visible range are neither read nor written;
            `head_dim % 16 == 0`, `group % warps == 0` and 32-lane planes hold by `mma_tc_plan` */
            unsafe {
                kernel::flash_mma_tc_kernel::launch_unchecked(
                    &client,
                    cubecl::CubeCount::Static(cx as u32, cy as u32, 1),
                    cubecl::CubeDim::new_2d(32, warps as u32),
                    q.into_tensor_arg(),
                    k_pool.into_tensor_arg(),
                    v_pool.into_tensor_arg(),
                    table.into_tensor_arg(),
                    ranges.into_tensor_arg(),
                    out.clone().into_tensor_arg(),
                    scale,
                    n_head,
                    group,
                    seq_q,
                    n_head_kv,
                    page_tokens,
                    max_pages,
                    splits,
                    split_len,
                    q_blocks as u32,
                    n_cubes as u32,
                    head_dim as usize,
                    warps,
                );
            }
            return out;
        }
        if crate::msl_fa_mma::applies(&client, dims, causal, false, &k_pool) {
            return crate::msl_fa_mma::partials(
                q, k_pool, v_pool, table, ranges, scale, dims, batch,
            );
        }
        if crate::msl_fa_tile::applies(&client, seq_q as usize, head_dim as usize, group as usize) {
            return crate::msl_fa_tile::partials(
                q, k_pool, v_pool, table, ranges, scale, dims, batch,
            );
        }
        if crate::msl_fa_dec::applies(
            &client,
            seq_q as usize,
            head_dim as usize,
            group as usize,
            k_pool.dtype == burn::tensor::DType::F16,
        ) {
            return crate::msl_fa_dec::partials(
                q, k_pool, v_pool, table, ranges, scale, dims, batch,
            );
        }
        if crate::msl_fa::applies(
            &client,
            seq_q as usize,
            head_dim as usize,
            group as usize,
            page_tokens as usize,
        ) {
            return crate::msl_fa::partials(q, k_pool, v_pool, table, ranges, scale, dims, batch);
        }
        if let Some((pg, seg32)) = vec {
            let g = vec_geom(&client, dims, batch);
            if vec_tune().trace {
                let (qpp, splits, split_len, n_planes, dev) =
                    (g.qpp, g.splits, g.split_len, g.n_planes, dev_want > 0);
                eprintln!(
                    "flash_vec: sq {seq_q} keys {key_extent} qpp {qpp} splits {splits}x{split_len} planes {n_planes} pg {pg} dev {dev}"
                );
            }
            let out = konyok_backend::kernel_output(
                q.client.clone(),
                q.device.clone(),
                burn::tensor::Shape::new([rows, g.max_splits as usize, head_dim as usize + 2]),
                q.dtype,
            );
            flash_vec_into(
                [&q, &k_pool, &v_pool, &table, &ranges],
                &out,
                scale,
                dims,
                batch,
                (pg, seg32),
            );
            return out;
        }
        let (splits, split_len) = choose_splits(rows, key_extent as usize);
        let units = rows * splits as usize;
        let out = konyok_backend::kernel_output(
            q.client.clone(),
            q.device.clone(),
            burn::tensor::Shape::new([rows, splits as usize, head_dim as usize + 2]),
            q.dtype,
        );
        let threshold = rescale_threshold();
        let cube_dim = cubecl::CubeDim::new(&client, units);
        let cube_count = cubecl::calculate_cube_count_elemwise(&client, units, cube_dim);
        kernel::flash_partials_kernel::launch(
            &client,
            cube_count,
            cube_dim,
            q.into_tensor_arg(),
            k_pool.into_tensor_arg(),
            v_pool.into_tensor_arg(),
            table.into_tensor_arg(),
            ranges.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            scale,
            threshold,
            n_head,
            group,
            seq_q,
            n_head_kv,
            page_tokens,
            max_pages,
            splits,
            split_len,
            head_dim as usize,
            threshold > 0.0,
        );
        out
    }

    fn flash_direct(
        q: CubeTensor,
        k_pool: CubeTensor,
        v_pool: CubeTensor,
        table: CubeTensor,
        ranges: CubeTensor,
        scale: f32,
        dims: [u32; 9],
        causal: bool,
    ) -> CubeTensor {
        if !crate::msl_fa_mma::applies(&q.client, dims, causal, true, &k_pool) {
            return konyok_backend::kernel_output(
                q.client.clone(),
                q.device.clone(),
                burn::tensor::Shape::new([0]),
                q.dtype,
            );
        }
        let q = burn_cubecl::kernel::into_contiguous(q);
        let k_pool = burn_cubecl::kernel::into_contiguous(k_pool);
        let v_pool = burn_cubecl::kernel::into_contiguous(v_pool);
        let table = burn_cubecl::kernel::into_contiguous(table);
        let ranges = burn_cubecl::kernel::into_contiguous(ranges);
        let batch = q.meta.shape()[0];
        crate::msl_fa_mma::output(q, k_pool, v_pool, table, ranges, scale, dims, batch)
    }

    fn flash_combine(
        part: CubeTensor,
        ranges: CubeTensor,
        want: u32,
        dims: [usize; 5],
    ) -> CubeTensor {
        let [batch, n_head, seq_q, _, d] = dims;
        let part = burn_cubecl::kernel::into_contiguous(part);
        let ranges = burn_cubecl::kernel::into_contiguous(ranges);
        let rows = batch * n_head * seq_q;
        let out = konyok_backend::kernel_output(
            part.client.clone(),
            part.device.clone(),
            burn::tensor::Shape::new([rows * d]),
            part.dtype,
        );
        flash_combine_into(&part, &ranges, &out, want, dims);
        out
    }

    fn norm_rope(
        src: CubeTensor,
        w: CubeTensor,
        cos_t: CubeTensor,
        sin_t: CubeTensor,
        pos: CubeTensor,
        ints: [usize; 9],
        eps: f32,
        neox: bool,
        dev_pos: bool,
    ) -> CubeTensor {
        let src = burn_cubecl::kernel::into_contiguous(src);
        let w = burn_cubecl::kernel::into_contiguous(w);
        let threads = konyok_ops::cube::rms_norm_threads(ints[8], ints[7] * ints[4]);
        launch_norm_rope(
            &src,
            &w,
            &cos_t,
            &sin_t,
            dev_pos.then_some(&pos),
            ints,
            eps,
            neox,
            threads,
        )
    }
}

/// The launch of [`FlashCubeOps::flash_combine`] (launcher `attn.flash_combine`, args `[batch,
/// n_head, seq_q, splits, d, want]`): `part`, `ranges` contiguous, `out` `[batch · n_head · seq_q
/// · d]` written.
pub(crate) fn flash_combine_into(
    part: &CubeTensor,
    ranges: &CubeTensor,
    out: &CubeTensor,
    want: u32,
    dims: [usize; 5],
) {
    let [batch, n_head, seq_q, splits, d] = dims;
    let _t = konyok_backend::ltrace::scope(
        "attn.flash_combine",
        &[
            batch as u32,
            n_head as u32,
            seq_q as u32,
            splits as u32,
            d as u32,
            want,
        ],
    );
    let rows = batch * n_head * seq_q;
    let threads = d.next_power_of_two().clamp(32, 256);
    kernel::flash_combine_kernel::launch(
        &part.client.clone(),
        konyok_backend::cube_count(rows),
        cubecl::CubeDim::new_1d(threads as u32),
        part.clone().into_tensor_arg(),
        out.clone().into_tensor_arg(),
        ranges.clone().into_tensor_arg(),
        n_head as u32,
        seq_q as u32,
        splits as u32,
        rows as u32,
        want,
        vec_split_keys(d) as u32,
        d,
        threads,
        want > 0,
    );
}

/// One [`kernel::norm_rope_kernel`] launch (`src`, `w` made contiguous; `ints` as [`norm_rope`]) with
/// `threads` partial sums per head (as many units per cube, or fewer where the device's cubes are
/// smaller: [`konyok_ops::cube::launch_units`]): the `[heads · n_tok · d]` output.
#[allow(clippy::too_many_arguments)]
pub fn launch_norm_rope(
    src: &CubeTensor,
    w: &CubeTensor,
    cos_t: &CubeTensor,
    sin_t: &CubeTensor,
    pos: Option<&CubeTensor>,
    ints: [usize; 9],
    eps: f32,
    neox: bool,
    threads: usize,
) -> CubeTensor {
    let [_, _, _, _, n_tok, _, _, heads, d] = ints;
    let src = &burn_cubecl::kernel::into_contiguous(src.clone());
    let w = &burn_cubecl::kernel::into_contiguous(w.clone());
    let units = konyok_ops::cube::launch_units(&src.client, threads);
    let out = konyok_backend::kernel_output(
        src.client.clone(),
        src.device.clone(),
        burn::tensor::Shape::new([heads * n_tok * d]),
        src.dtype,
    );
    let dev_pos = pos.is_some();
    let pos = match pos {
        Some(p) => p.clone(),
        None => konyok_backend::kernel_output(
            src.client.clone(),
            src.device.clone(),
            burn::tensor::Shape::new([4]),
            burn::tensor::DType::I32,
        ),
    };
    norm_rope_into(
        [src, w, cos_t, sin_t, &pos],
        &out,
        ints,
        eps,
        [neox, dev_pos],
        [threads, units],
    );
    out
}

/// The launch of [`launch_norm_rope`] (launcher `attn.norm_rope`, args `ints ++ [eps bits, neox,
/// dev_pos, threads, units]`): `ins = [src, w, cos_t, sin_t, pos]` (`src`, `w` contiguous; `pos`
/// unread unless `dev_pos`), `out` `[heads · n_tok · d]` written.
pub(crate) fn norm_rope_into(
    ins: [&CubeTensor; 5],
    out: &CubeTensor,
    ints: [usize; 9],
    eps: f32,
    [neox, dev_pos]: [bool; 2],
    [threads, units]: [usize; 2],
) {
    let mut a: Vec<u32> = ints.iter().map(|&v| v as u32).collect();
    a.extend([
        eps.to_bits(),
        u32::from(neox),
        u32::from(dev_pos),
        threads as u32,
        units as u32,
    ]);
    let _t = konyok_backend::ltrace::scope("attn.norm_rope", &a);
    let [
        row_stride,
        head_stride,
        head_off,
        row0,
        n_tok,
        pos0,
        n_rot,
        heads,
        d,
    ] = ints;
    let [src, w, cos_t, sin_t, pos] = ins;
    kernel::norm_rope_kernel::launch(
        &src.client.clone(),
        konyok_backend::cube_count(heads * n_tok),
        cubecl::CubeDim::new_1d(units as u32),
        src.clone().into_tensor_arg(),
        w.clone().into_tensor_arg(),
        cos_t.clone().into_tensor_arg(),
        sin_t.clone().into_tensor_arg(),
        out.clone().into_tensor_arg(),
        pos.clone().into_tensor_arg(),
        row_stride as u32,
        head_stride as u32,
        head_off as u32,
        row0 as u32,
        n_tok as u32,
        pos0 as u32,
        n_rot as u32,
        1.0 / d as f32,
        eps,
        (heads * n_tok) as u32,
        d,
        threads,
        units,
        neox,
        dev_pos,
    );
}

/// `#[konyok_kernel]` harness of [`kernel::norm_rope_kernel`]: `case.rows` heads of `case.cols`
/// (`d`) for `case.tokens` tokens, read from a `[tokens, heads · d]` projection; format `neox`
/// rotates all `d` dims in NeoX pairs, `norm` the first `d/2` in adjacent pairs (the rest pass
/// through). Production = the fused rms_norm's units ([`konyok_ops::cube::rms_norm_threads`]), a
/// configuration sets `threads`; baseline `konyok-attn` = [`norm_rope`] (what the layers call).
#[derive(Debug)]
pub struct NormRopeProblem {
    ints: [usize; 9],
    neox: bool,
    src: Vec<f32>,
    w: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    dev: (CubeTensor, CubeTensor, CubeTensor, CubeTensor),
    burn: (Tensor<2>, Tensor<1>, Tensor<1>, Tensor<1>),
}

const NORM_ROPE_EPS: f32 = 1e-6;

impl konyok_kernel::Problem for NormRopeProblem {
    fn new(
        dev: &burn::tensor::Device,
        case: &konyok_kernel::Case,
        rng: &mut konyok_kernel::Rng,
    ) -> Result<Self> {
        if !konyok_ops::cube::is_cube(dev) {
            return Err(Error::Unsupported("norm_rope: not a cube device".into()));
        }
        let neox = match case.fmt {
            "neox" => true,
            "norm" => false,
            f => return Err(Error::Unsupported(format!("norm_rope: format {f}"))),
        };
        let (heads, d, n_tok) = (case.rows, case.cols, case.tokens);
        let n_rot = if neox { d } else { d / 2 };
        let half = n_rot / 2;
        let pos0 = 5usize;
        let positions = pos0 + n_tok;
        let src = rng.activations(n_tok * heads * d);
        let w: Vec<f32> = (0..d).map(|_| 0.5 + 0.5 * rng.unit()).collect();
        let (mut cos, mut sin) = (
            Vec::with_capacity(positions * half),
            Vec::with_capacity(positions * half),
        );
        for p in 0..positions {
            for i in 0..half {
                let a = p as f64 * 10_000f64.powf(-2.0 * i as f64 / n_rot as f64);
                cos.push(a.cos() as f32);
                sin.push(a.sin() as f32);
            }
        }
        let t1 = |v: &[f32]| Tensor::<1>::from_data(TensorData::new(v.to_vec(), [v.len()]), dev);
        let srcb = Tensor::<2>::from_data(TensorData::new(src.clone(), [n_tok, heads * d]), dev);
        let (wb, cb, sb) = (t1(&w), t1(&cos), t1(&sin));
        let prim2 = |t: &Tensor<2>| t.clone().try_into_primitive::<CubeBackend>();
        let prim1 = |t: &Tensor<1>| t.clone().try_into_primitive::<CubeBackend>();
        let bad = |_| Error::Unsupported("norm_rope: not a cube tensor".into());
        let devt = (
            prim2(&srcb).map_err(bad)?,
            prim1(&wb).map_err(bad)?,
            prim1(&cb).map_err(bad)?,
            prim1(&sb).map_err(bad)?,
        );
        Ok(NormRopeProblem {
            ints: [heads * d, d, 0, 0, n_tok, pos0, n_rot, heads, d],
            neox,
            src,
            w,
            cos,
            sin,
            dev: devt,
            burn: (srcb, wb, cb, sb),
        })
    }

    fn launch(&self, config: Option<&konyok_kernel::Config>, _i: u64) -> Result<CubeTensor> {
        let threads = match config {
            Some(c) => c
                .get(kernel::NORM_ROPE_KERNEL_KNOBS, "threads")
                .ok_or_else(|| Error::InvalidInput(c.label.clone()))?,
            None => konyok_ops::cube::rms_norm_threads(self.ints[8], self.ints[7] * self.ints[4]),
        };
        let (s, w, c, sn) = &self.dev;
        Ok(launch_norm_rope(
            s,
            w,
            c,
            sn,
            None,
            self.ints,
            NORM_ROPE_EPS,
            self.neox,
            threads,
        ))
    }

    fn baselines(&self) -> Vec<&'static str> {
        vec!["konyok-attn"]
    }

    fn launch_baseline(&self, _name: &str, _i: u64) -> Result<CubeTensor> {
        let (s, w, c, sn) = self.burn.clone();
        let dev = s.device();
        let y = norm_rope(
            s,
            w,
            c,
            sn,
            (konyok_ops::step::buffer(&dev), false),
            self.ints,
            NORM_ROPE_EPS,
            self.neox,
        );
        let n: usize = y.shape().num_elements();
        y.reshape([n])
            .try_into_primitive::<CubeBackend>()
            .map_err(|_| Error::Unsupported("norm_rope: not a cube tensor".into()))
    }

    fn work(&self) -> konyok_kernel::Work {
        let [_, _, _, _, n_tok, _, n_rot, heads, d] = self.ints;
        konyok_kernel::Work {
            bytes: (4 * (2 * heads * n_tok * d + d + n_tok * n_rot)) as f64,
            flops: 0.0,
        }
    }
}

/// `rope(w · x / sqrt(mean(x²) + eps))` per head in f64 (the angles: the f32 table); the scale of
/// a rotated output is `|y_a·cos| + |y_b·sin|`, of a passed-through one `|y|`.
pub fn norm_rope_reference(p: &NormRopeProblem) -> konyok_kernel::Reference {
    let [row_stride, _, _, _, n_tok, pos0, n_rot, heads, d] = p.ints;
    let half = n_rot / 2;
    let mut r = konyok_kernel::Reference::default();
    for h in 0..heads {
        for j in 0..n_tok {
            let x = &p.src[j * row_stride + h * d..][..d];
            let ms = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / d as f64;
            let s = 1.0 / (ms + f64::from(NORM_ROPE_EPS)).sqrt();
            let y: Vec<f64> = x
                .iter()
                .zip(&p.w)
                .map(|(&v, &w)| f64::from(v) * s * f64::from(w))
                .collect();
            let t = (pos0 + j) * half;
            for i in 0..d {
                let (o, m) = if i >= n_rot {
                    (y[i], y[i].abs())
                } else {
                    let (a, b, k, sign) = if p.neox {
                        if i < half {
                            (i, i + half, i, -1.0)
                        } else {
                            (i, i - half, i - half, 1.0)
                        }
                    } else if i % 2 == 0 {
                        (i, i + 1, i / 2, -1.0)
                    } else {
                        (i, i - 1, i / 2, 1.0)
                    };
                    let (c, sn) = (f64::from(p.cos[t + k]), f64::from(p.sin[t + k]));
                    (
                        y[a] * c + sign * y[b] * sn,
                        (y[a] * c).abs() + (y[b] * sn).abs(),
                    )
                };
                r.exact.push(o);
                r.mag.push(m.max(1e-30));
            }
        }
    }
    r
}

/// [`FlashCubeOps::norm_rope`] on `Tensor`s: `[1, heads, n_tok, d]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn norm_rope(
    src: Tensor<2>,
    w: Tensor<1>,
    cos_t: Tensor<1>,
    sin_t: Tensor<1>,
    pos: (Tensor<1, Int>, bool),
    ints: [usize; 9],
    eps: f32,
    neox: bool,
) -> Tensor<4> {
    let [_, _, _, _, n_tok, _, _, heads, d] = ints;
    let y = <Dispatch as FlashCubeOps>::norm_rope(
        src.into_dispatch(),
        w.into_dispatch(),
        cos_t.into_dispatch(),
        sin_t.into_dispatch(),
        pos.0.into_dispatch(),
        ints,
        eps,
        neox,
        pos.1,
    );
    Tensor::<1>::from_dispatch(y).reshape([1, heads, n_tok, d])
}

/// Two [`norm_rope`]s (same rows, positions, table, eps and rotation; `ints` as there, per
/// source) in ONE launch (`norm_rope2_kernel`); each output is what its own launch gives.
/// `None` off CubeCL.
#[allow(clippy::too_many_arguments)]
pub(crate) fn norm_rope_pair(
    a: (Tensor<2>, Tensor<1>, [usize; 9]),
    b: (Tensor<2>, Tensor<1>, [usize; 9]),
    cos_t: Tensor<1>,
    sin_t: Tensor<1>,
    pos: (Tensor<1, Int>, bool),
    eps: f32,
    neox: bool,
) -> Option<(Tensor<4>, Tensor<4>)> {
    let (pos, dev_pos) = (pos.0.try_into_primitive::<CubeBackend>().ok()?, pos.1);
    let f2 = |t: Tensor<2>| t.try_into_primitive::<CubeBackend>().ok();
    let f1 = |t: Tensor<1>| t.try_into_primitive::<CubeBackend>().ok();
    let (src_a, w_a, ia) = a;
    let (src_b, w_b, ib) = b;
    let [_, _, _, row0, n_tok, pos0, n_rot, heads_a, d] = ia;
    let [_, _, _, row0_b, n_tok_b, pos0_b, n_rot_b, heads_b, d_b] = ib;
    if (row0_b, n_tok_b, pos0_b, n_rot_b, d_b) != (row0, n_tok, pos0, n_rot, d) {
        return None;
    }
    let src_a = burn_cubecl::kernel::into_contiguous(f2(src_a)?);
    let src_b = burn_cubecl::kernel::into_contiguous(f2(src_b)?);
    let w_a = burn_cubecl::kernel::into_contiguous(f1(w_a)?);
    let w_b = burn_cubecl::kernel::into_contiguous(f1(w_b)?);
    let (cos_t, sin_t) = (f1(cos_t)?, f1(sin_t)?);
    let out = |heads: usize| {
        konyok_backend::kernel_output(
            src_a.client.clone(),
            src_a.device.clone(),
            burn::tensor::Shape::new([heads * n_tok * d]),
            src_a.dtype,
        )
    };
    let threads = konyok_ops::cube::rms_norm_threads(d, heads_a * n_tok);
    if threads != konyok_ops::cube::rms_norm_threads(d, heads_b * n_tok) {
        return None;
    }
    let units = konyok_ops::cube::launch_units(&src_a.client, threads);
    let (out_a, out_b) = (out(heads_a), out(heads_b));
    norm_rope2_into(
        [&src_a, &w_a, &src_b, &w_b, &cos_t, &sin_t, &pos],
        [&out_a, &out_b],
        [ia, ib],
        eps,
        [neox, dev_pos],
        [threads, units],
    );
    let t = |o: CubeTensor, heads: usize| {
        Tensor::<1>::from_primitive::<CubeBackend>(o).reshape([1, heads, n_tok, d])
    };
    Some((t(out_a, heads_a), t(out_b, heads_b)))
}

/// The launch of [`norm_rope_pair`] (launcher `attn.norm_rope2`, args `ia ++ ib ++ [eps bits,
/// neox, dev_pos, threads, units]`, the sources' rows, positions, rotation and width equal):
/// `ins = [src_a, w_a, src_b, w_b, cos_t, sin_t, pos]` (contiguous), `outs` `[heads · n_tok · d]`
/// each, written.
pub(crate) fn norm_rope2_into(
    ins: [&CubeTensor; 7],
    outs: [&CubeTensor; 2],
    [ia, ib]: [[usize; 9]; 2],
    eps: f32,
    [neox, dev_pos]: [bool; 2],
    [threads, units]: [usize; 2],
) {
    let mut a: Vec<u32> = ia.iter().chain(&ib).map(|&v| v as u32).collect();
    a.extend([
        eps.to_bits(),
        u32::from(neox),
        u32::from(dev_pos),
        threads as u32,
        units as u32,
    ]);
    let _t = konyok_backend::ltrace::scope("attn.norm_rope2", &a);
    let [rs_a, hs_a, ho_a, row0, n_tok, pos0, n_rot, heads_a, d] = ia;
    let [rs_b, hs_b, ho_b, _, _, _, _, heads_b, _] = ib;
    let [src_a, w_a, src_b, w_b, cos_t, sin_t, pos] = ins;
    let [out_a, out_b] = outs;
    kernel::norm_rope2_kernel::launch(
        &src_a.client.clone(),
        konyok_backend::cube_count((heads_a + heads_b) * n_tok),
        cubecl::CubeDim::new_1d(units as u32),
        src_a.clone().into_tensor_arg(),
        w_a.clone().into_tensor_arg(),
        src_b.clone().into_tensor_arg(),
        w_b.clone().into_tensor_arg(),
        cos_t.clone().into_tensor_arg(),
        sin_t.clone().into_tensor_arg(),
        out_a.clone().into_tensor_arg(),
        out_b.clone().into_tensor_arg(),
        pos.clone().into_tensor_arg(),
        (heads_a * n_tok) as u32,
        rs_a as u32,
        hs_a as u32,
        ho_a as u32,
        rs_b as u32,
        hs_b as u32,
        ho_b as u32,
        row0 as u32,
        n_tok as u32,
        pos0 as u32,
        n_rot as u32,
        1.0 / d as f32,
        eps,
        ((heads_a + heads_b) * n_tok) as u32,
        d,
        threads,
        units,
        neox,
        dev_pos,
    );
}

/// [`norm_rope_pair`] with the KV append (`norm_rope2_kv_kernel`): `b` is k, `v` `[heads_b, n_tok,
/// d]` (any strides), the pools `[pages, heads_b, pt, d]` written in place at rows `row ..` of
/// page `page`, rounded by `mode` (0 F32, 1 F16, 2 BF16). Returns `(q, k, k_pool, v_pool)`;
/// `None` off CubeCL or for a non-contiguous pool.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn norm_rope_pair_kv(
    a: (Tensor<2>, Tensor<1>, [usize; 9]),
    b: (Tensor<2>, Tensor<1>, [usize; 9]),
    cos_t: Tensor<1>,
    sin_t: Tensor<1>,
    eps: f32,
    neox: bool,
    v: Tensor<3>,
    pools: (Tensor<4>, Tensor<4>),
    at: [usize; 3],
    table: Option<Tensor<1, Int>>,
) -> Option<(Tensor<4>, Tensor<4>, Tensor<4>, Tensor<4>)> {
    let device = a.0.device();
    let f2 = |t: Tensor<2>| t.try_into_primitive::<CubeBackend>().ok();
    let f1 = |t: Tensor<1>| t.try_into_primitive::<CubeBackend>().ok();
    let [page, row, mode] = at;
    let (src_a, w_a, ia) = a;
    let (src_b, w_b, ib) = b;
    let [_, _, _, row0, n_tok, pos0, n_rot, heads_a, d] = ia;
    let [_, _, _, row0_b, n_tok_b, pos0_b, n_rot_b, heads_b, d_b] = ib;
    if (row0_b, n_tok_b, pos0_b, n_rot_b, d_b) != (row0, n_tok, pos0, n_rot, d) {
        return None;
    }
    let pd = pools.0.dims();
    if pd != pools.1.dims()
        || pd[1] != heads_b
        || pd[3] != d
        || page >= pd[0]
        || row + n_tok > pd[2]
        || v.dims() != [heads_b, n_tok, d]
    {
        return None;
    }
    let page_tokens = pd[2];
    let v = v.try_into_primitive::<CubeBackend>().ok()?;
    let k_pool = pools.0.try_into_primitive::<CubeBackend>().ok()?;
    let v_pool = pools.1.try_into_primitive::<CubeBackend>().ok()?;
    if !k_pool.is_contiguous() || !v_pool.is_contiguous() {
        return None;
    }
    let is_half = match (k_pool.dtype, v_pool.dtype) {
        (burn::tensor::DType::F32, burn::tensor::DType::F32) => false,
        (burn::tensor::DType::F16, burn::tensor::DType::F16) => true,
        _ => return None,
    };
    let src_a = burn_cubecl::kernel::into_contiguous(f2(src_a)?);
    let src_b = burn_cubecl::kernel::into_contiguous(f2(src_b)?);
    let w_a = burn_cubecl::kernel::into_contiguous(f1(w_a)?);
    let w_b = burn_cubecl::kernel::into_contiguous(f1(w_b)?);
    let (cos_t, sin_t) = (f1(cos_t)?, f1(sin_t)?);
    let out = |heads: usize| {
        konyok_backend::kernel_output(
            src_a.client.clone(),
            src_a.device.clone(),
            burn::tensor::Shape::new([heads * n_tok * d]),
            src_a.dtype,
        )
    };
    let threads = konyok_ops::cube::rms_norm_threads(d, heads_a * n_tok);
    if threads != konyok_ops::cube::rms_norm_threads(d, heads_b * n_tok) {
        return None;
    }
    let units = konyok_ops::cube::launch_units(&src_a.client, threads);
    let (out_a, out_b) = (out(heads_a), out(heads_b));
    let dev_pos = n_tok == 1 && konyok_ops::step::active(&device, pos0).is_some();
    if dev_pos && pos0 % page_tokens != row {
        return None;
    }
    let dev_page = dev_pos && table.is_some();
    let pos_buf = konyok_ops::step::buffer(&device)
        .try_into_primitive::<CubeBackend>()
        .ok()?;
    let table = match table {
        Some(t) => t.try_into_primitive::<CubeBackend>().ok()?,
        None => pos_buf.clone(),
    };
    let table = burn_cubecl::kernel::into_contiguous(table);
    norm_rope2_kv_into(
        [
            &src_a, &w_a, &src_b, &w_b, &cos_t, &sin_t, &v, &pos_buf, &table,
        ],
        [&out_a, &out_b, &k_pool, &v_pool],
        [ia, ib],
        eps,
        [page, row, mode, page_tokens, threads, units],
        [neox, dev_pos, dev_page, is_half],
    )
    .ok()?;
    let t = |o: CubeTensor, heads: usize| {
        Tensor::<1>::from_primitive::<CubeBackend>(o).reshape([1, heads, n_tok, d])
    };
    Some((
        t(out_a, heads_a),
        t(out_b, heads_b),
        Tensor::<4>::from_primitive::<CubeBackend>(k_pool),
        Tensor::<4>::from_primitive::<CubeBackend>(v_pool),
    ))
}

/// The launch of [`norm_rope_pair_kv`] (launcher `attn.norm_rope2_kv`, args `ia ++ ib ++ [eps
/// bits, page, row, mode, page_tokens, threads, units, neox, dev_pos, dev_page, half]`):
/// `ins = [src_a, w_a, src_b, w_b, cos_t, sin_t, v, pos_buf, table]` (contiguous), `outs = [q,
/// k, k_pool, v_pool]`: q, k `[heads · n_tok · d]` written, the pools written in place. `Err` when
/// `v` is not rank 3: the kernel reads its three strides, and a missing one is a garbage read index
/// (as `konyok_ops`' `kv_store_into`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn norm_rope2_kv_into(
    ins: [&CubeTensor; 9],
    outs: [&CubeTensor; 4],
    [ia, ib]: [[usize; 9]; 2],
    eps: f32,
    [page, row, mode, page_tokens, threads, units]: [usize; 6],
    [neox, dev_pos, dev_page, is_half]: [bool; 4],
) -> konyok_core::Result<()> {
    let rank = ins[6].meta.shape().num_dims();
    if rank != 3 {
        return Err(konyok_core::Error::InvalidInput(format!(
            "attn.norm_rope2_kv: v must have rank 3, got {rank}"
        )));
    }
    let mut a: Vec<u32> = ia.iter().chain(&ib).map(|&v| v as u32).collect();
    a.push(eps.to_bits());
    a.extend([page, row, mode, page_tokens, threads, units].map(|v| v as u32));
    a.extend([neox, dev_pos, dev_page, is_half].map(u32::from));
    let _t = konyok_backend::ltrace::scope("attn.norm_rope2_kv", &a);
    let [rs_a, hs_a, ho_a, row0, n_tok, pos0, n_rot, heads_a, d] = ia;
    let [rs_b, hs_b, ho_b, _, _, _, _, heads_b, _] = ib;
    let [src_a, w_a, src_b, w_b, cos_t, sin_t, v, pos_buf, table] = ins;
    let [out_a, out_b, k_pool, v_pool] = outs;
    macro_rules! go {
        ($t:ty) => {
            kernel::norm_rope2_kv_kernel::launch::<$t>(
                &src_a.client.clone(),
                cubecl::CubeCount::Static(((heads_a + 2 * heads_b) * n_tok) as u32, 1, 1),
                cubecl::CubeDim::new_1d(units as u32),
                src_a.clone().into_tensor_arg(),
                w_a.clone().into_tensor_arg(),
                src_b.clone().into_tensor_arg(),
                w_b.clone().into_tensor_arg(),
                cos_t.clone().into_tensor_arg(),
                sin_t.clone().into_tensor_arg(),
                v.clone().into_tensor_arg(),
                out_a.clone().into_tensor_arg(),
                out_b.clone().into_tensor_arg(),
                k_pool.clone().into_tensor_arg(),
                v_pool.clone().into_tensor_arg(),
                pos_buf.clone().into_tensor_arg(),
                table.clone().into_tensor_arg(),
                (heads_a * n_tok) as u32,
                (heads_b * n_tok) as u32,
                rs_a as u32,
                hs_a as u32,
                ho_a as u32,
                rs_b as u32,
                hs_b as u32,
                ho_b as u32,
                row0 as u32,
                n_tok as u32,
                pos0 as u32,
                n_rot as u32,
                1.0 / d as f32,
                eps,
                page as u32,
                row as u32,
                heads_b as u32,
                page_tokens as u32,
                d,
                threads,
                units,
                neox,
                mode as u32,
                dev_pos,
                dev_page,
            )
        };
    }
    if is_half {
        go!(half::f16);
    } else {
        go!(f32);
    }
    Ok(())
}

/// Units per [`kernel::kv_rot_kernel`] cube (8 values each: 2048 values per cube).
const KV_ROT_UNITS: usize = 256;

/// `x` (any shape whose element count is a multiple of `n`, values along the last dim) with each
/// run of `n` values rotated by the orthonormal Walsh-Hadamard matrix and, with `quant`, rounded
/// through q8_0; with `quant` and `back`, the dequantised values rotated back
/// (`H · half(q8(H · x))`, see [`kernel::kv_rot_kernel`]). `n` a power of two, 32 ..= 2048.
/// `None`: not a Metal device or not an f32 tensor (the caller composes from tensor ops). One
/// launch, launcher `attn.kvrot`, args `[len, n, quant, back]`.
pub fn kv_rotate_q8<const D: usize>(
    x: Tensor<D>,
    n: usize,
    quant: bool,
    back: bool,
) -> Option<Tensor<D>> {
    if !n.is_power_of_two() || !(32..=8 * KV_ROT_UNITS).contains(&n) {
        return None;
    }
    let dims = x.dims();
    let len: usize = dims.iter().product();
    if !len.is_multiple_of(n) {
        return None;
    }
    let t = x.reshape([len]).try_into_primitive::<CubeBackend>().ok()?;
    if t.client.name() != "wgpu<msl>" || t.dtype != burn::tensor::DType::F32 {
        return None;
    }
    let x = burn_cubecl::kernel::into_contiguous(t);
    let out = konyok_backend::kernel_output(
        x.client.clone(),
        x.device.clone(),
        burn::tensor::Shape::new([len]),
        x.dtype,
    );
    let a = [len as u32, n as u32, u32::from(quant), u32::from(back)];
    let _t = konyok_backend::ltrace::scope("attn.kvrot", &a);
    kernel::kv_rot_kernel::launch(
        &x.client.clone(),
        cubecl::CubeCount::Static(len.div_ceil(8 * KV_ROT_UNITS) as u32, 1, 1),
        cubecl::CubeDim::new_1d(KV_ROT_UNITS as u32),
        x.into_tensor_arg(),
        out.clone().into_tensor_arg(),
        len as u32,
        1.0 / (n as f32).sqrt(),
        n,
        KV_ROT_UNITS,
        quant,
        quant && back,
    );
    Some(Tensor::<1>::from_primitive::<CubeBackend>(out).reshape(dims))
}

/// The launch shape of [`kernel::flash_vec_kernel`] for `dims` (as [`FlashCubeOps::flash_partials`])
/// and `batch` on `client`: queries per plane, keys per step, query blocks, planes before the
/// split, the host split, the splits the partials hold, the planes launched.
#[derive(Debug, Clone, Copy)]
pub(crate) struct VecGeom {
    pub(crate) qpp: usize,
    pub(crate) kdepth: usize,
    pub(crate) q_blocks: usize,
    pub(crate) base_planes: usize,
    pub(crate) splits: u32,
    pub(crate) split_len: u32,
    pub(crate) max_splits: u32,
    pub(crate) n_planes: usize,
}

/// [`VecGeom`] of a launch (the vec branch of [`FlashCubeOps::flash_partials`]).
pub(crate) fn vec_geom(client: &cubecl::client::Client, dims: [u32; 9], batch: usize) -> VecGeom {
    let [n_head, _, seq_q, _, _, _, dev_want, key_extent, head_dim] = dims;
    let qpp = vec_qpp(seq_q as usize);
    let kdepth = if qpp == 1 {
        vec_tune()
            .kdepth
            .unwrap_or(if client.name() == "wgpu<msl>" { 4 } else { 1 })
    } else {
        1
    };
    let q_blocks = (seq_q as usize).div_ceil(qpp);
    let base_planes = batch * n_head as usize * q_blocks;
    let (splits, split_len) = choose_splits_vec(
        base_planes,
        key_extent as usize,
        head_dim as usize,
        vec_cus(client),
    );
    let max_splits = if dev_want > 0 {
        dev_want.clamp(1, 256)
    } else {
        splits
    };
    let n_planes = base_planes * max_splits as usize;
    VecGeom {
        qpp,
        kdepth,
        q_blocks,
        base_planes,
        splits,
        split_len,
        max_splits,
        n_planes,
    }
}

/// The launch of the vec branch of [`FlashCubeOps::flash_partials`] (launcher `attn.flash_vec`,
/// args `dims ++ [batch, scale bits, pg, seg32, half pools]`): `ins = [q, k_pool, v_pool, table,
/// ranges]` (contiguous; f16 or f32 pools), `out` `[rows, max_splits, head_dim + 2]` written.
pub(crate) fn flash_vec_into(
    ins: [&CubeTensor; 5],
    out: &CubeTensor,
    scale: f32,
    dims: [u32; 9],
    batch: usize,
    (pg, seg32): (usize, bool),
) {
    let [q, k_pool, v_pool, table, ranges] = ins;
    let kv_half = k_pool.dtype == burn::tensor::DType::F16;
    let threshold = rescale_threshold();
    let mut a = dims.to_vec();
    a.extend([
        batch as u32,
        scale.to_bits(),
        pg as u32,
        u32::from(seg32),
        u32::from(kv_half),
    ]);
    let _t = konyok_backend::ltrace::scope("attn.flash_vec", &a);
    let [
        n_head,
        group,
        seq_q,
        n_head_kv,
        page_tokens,
        max_pages,
        dev_want,
        _,
        head_dim,
    ] = dims;
    let client = q.client.clone();
    let g = vec_geom(&client, dims, batch);
    let dev = dev_want > 0;
    let cubes = g.n_planes.div_ceil(pg);
    let cx = cubes.min(65_535);
    let cy = cubes.div_ceil(cx);
    macro_rules! go {
        ($t:ty) => {
            kernel::flash_vec_kernel::launch::<$t>(
                &client,
                cubecl::CubeCount::Static(cx as u32, cy as u32, 1),
                cubecl::CubeDim::new_2d(32, pg as u32),
                q.clone().into_tensor_arg(),
                k_pool.clone().into_tensor_arg(),
                v_pool.clone().into_tensor_arg(),
                table.clone().into_tensor_arg(),
                ranges.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                scale,
                threshold,
                n_head,
                group,
                seq_q,
                n_head_kv,
                page_tokens,
                max_pages,
                g.splits,
                g.split_len,
                g.q_blocks as u32,
                if dev {
                    g.base_planes as u32
                } else {
                    g.n_planes as u32
                },
                dev_want,
                vec_split_keys(head_dim as usize) as u32,
                head_dim as usize,
                head_dim as usize / 32,
                g.qpp,
                g.kdepth,
                seg32,
                dev,
                threshold > 0.0,
            );
        };
    }
    if kv_half {
        go!(half::f16);
    } else {
        go!(f32);
    }
}

/// Launch geometry of [`kernel::flash_mma_kernel`] on this client (see [`mma_plan`]).
#[derive(Clone, Copy, Debug)]
struct MmaPlan {
    /// O fragments / S tasks per plane at the fewest planes (planes of `plane_size_max` lanes).
    fo: usize,
    fs: usize,
    /// 16-row blocks per cube (`KONYOK_FA_MMA_ROWS / 16`: 8 by default, or 4; 64 units per block).
    nrb: usize,
}

/// Test override of `KONYOK_FA_MMA`: 0 = the environment, 1 = off, 2 = on.
static MMA_FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether prefill attention runs [`kernel::flash_mma_kernel`] here: `KONYOK_FA_MMA=1|0` (default on
/// `wgpu<spirv>`, i.e. Vulkan; off elsewhere: Metal has `msl_fa`, CUDA [`kernel::flash_mma_tc_kernel`]
/// under the same variable, see [`mma_tc_plan`]; the tests' force still reaches it on CUDA), at least `KONYOK_FA_MMA_MIN`
/// queries (default 16), head_dim a multiple of 16 up to 256, the GQA group dividing 64, planes
/// of 16..=64 lanes, `64·nrb` units per cube and f16 16×16×16 → f32 `cmma`. `KONYOK_FA_MMA_DBG`
/// (timing only, wrong results): bit 1 skips the K/V global loads, 2 the S product, 4 the O
/// rescale, 8 the P·V product.
fn mma_plan(
    client: &cubecl::client::Client,
    seq_q: usize,
    head_dim: usize,
    group: usize,
) -> Option<MmaPlan> {
    use cubecl::ir::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    static ENV: std::sync::OnceLock<(Option<bool>, usize, usize)> = std::sync::OnceLock::new();
    let (env, min_q, nrb) = *ENV.get_or_init(|| {
        let on = match crate::knobs::fa::get().mma.as_deref() {
            Some("1") => Some(true),
            Some("0") => Some(false),
            _ => None,
        };
        let nrb: usize = if crate::knobs::fa::get().mma_rows == 64 {
            4
        } else {
            8
        };
        (on, crate::knobs::fa::get().mma_min.max(1), nrb)
    });
    let on = match MMA_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ if client.name() == "cuda" => false,
        _ => env.unwrap_or_else(|| client.name() == "wgpu<spirv>"),
    };
    if !on || seq_q < min_q {
        return None;
    }
    let p = client.properties();
    let hw = &p.hardware;
    let f16t = ElemType::Float(FloatKind::F16);
    let cfg = MmaConfig {
        a_type: f16t,
        b_type: f16t,
        cd_type: ElemType::Float(FloatKind::F32),
        m: 16,
        n: 16,
        k: 16,
    };
    let fits = head_dim.is_multiple_of(16)
        && (16..=256).contains(&head_dim)
        && 64 * nrb / hw.plane_size_min as usize * 256 <= 16 * nrb * 36
        && (1..=16 * nrb).contains(&group)
        && (16 * nrb) % group == 0
        && hw.plane_size_min >= 16
        && hw.plane_size_max <= 64
        && hw.max_units_per_cube >= 64 * nrb as u32
        && p.features.plane.contains(cubecl::features::Plane::Ops)
        && client.features().matmul.cmma.contains(&cfg);
    if !fits {
        return None;
    }
    let npl_min = 64 * nrb / hw.plane_size_max as usize;
    Some(MmaPlan {
        fo: (head_dim / 16 * nrb).div_ceil(npl_min),
        fs: (2 * nrb).div_ceil(npl_min),
        nrb,
    })
}

/// [`kernel::flash_mma_kernel`]: partials `[rows, splits, d + 2]` for the merge. Key splits only
/// when the query blocks alone give fewer than `KONYOK_FA_MMA_CUBES` cubes (default 80, two per CU on
/// a 40-CU part; prefill of a few tokens behind a long context).
#[allow(clippy::too_many_arguments)]
fn flash_mma(
    q: CubeTensor,
    k_pool: CubeTensor,
    v_pool: CubeTensor,
    table: CubeTensor,
    ranges: CubeTensor,
    scale: f32,
    dims: [u32; 9],
    plan: MmaPlan,
) -> CubeTensor {
    let [
        n_head,
        group,
        seq_q,
        n_head_kv,
        page_tokens,
        max_pages,
        _,
        key_extent,
        head_dim,
    ] = dims;
    let batch = q.meta.shape()[0];
    let client = q.client.clone();
    let rows = batch * (n_head * seq_q) as usize;
    let qpc = 16 * plan.nrb / group as usize;
    let q_blocks = (seq_q as usize).div_ceil(qpc);
    let base = batch * n_head_kv as usize * q_blocks;
    let want = crate::knobs::fa::get().mma_cubes.unwrap_or(80).max(1);
    let splits = want
        .div_ceil(base)
        .min((key_extent as usize).div_ceil(512))
        .clamp(1, 64);
    let split_len = (key_extent as usize).div_ceil(splits).next_multiple_of(32);
    let n_cubes = base * splits;
    if vec_tune().trace {
        eprintln!(
            "flash_mma: sq {seq_q} keys {key_extent} qblocks {q_blocks} splits {splits}x{split_len} cubes {n_cubes} {plan:?}"
        );
    }
    let out = konyok_backend::kernel_output(
        client.clone(),
        q.device.clone(),
        burn::tensor::Shape::new([rows, splits, head_dim as usize + 2]),
        q.dtype,
    );
    let cx = n_cubes.min(65_535);
    let cy = n_cubes.div_ceil(cx);
    macro_rules! go {
        ($t:ty) => {
            kernel::flash_mma_kernel::launch::<$t>(
                &client,
                cubecl::CubeCount::Static(cx as u32, cy as u32, 1),
                cubecl::CubeDim::new_1d(64 * plan.nrb as u32),
                q.into_tensor_arg(),
                k_pool.into_tensor_arg(),
                v_pool.into_tensor_arg(),
                table.into_tensor_arg(),
                ranges.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                scale,
                n_head,
                seq_q,
                n_head_kv,
                page_tokens,
                max_pages,
                splits as u32,
                split_len as u32,
                q_blocks as u32,
                n_cubes as u32,
                crate::knobs::fa::get().mma_dbg as u32,
                head_dim as usize,
                group as usize,
                plan.fo,
                plan.fs,
                plan.nrb,
            )
        };
    }
    if k_pool.dtype == burn::tensor::DType::F16 {
        go!(half::f16);
    } else {
        go!(f32);
    }
    out
}

/// Key splits per query: one for prefill-sized batches, more for decode so ~4k units run.
fn choose_splits(rows: usize, max_keys: usize) -> (u32, u32) {
    let max_keys = max_keys.max(1);
    let want = if rows >= 4096 {
        1
    } else {
        4096usize.div_ceil(rows.max(1))
    };
    let splits = want.min(max_keys.div_ceil(64)).clamp(1, 256);
    let split_len = max_keys.div_ceil(splits);
    (splits as u32, split_len as u32)
}

/// Tunables of the vec kernel (`attn.fa`, benches): `KONYOK_FA_VEC=0` disables it, `KONYOK_FA_PLANES`
/// (target planes in flight, default 2048), `KONYOK_FA_MINLEN` (shortest split, default 32 keys),
/// `KONYOK_FA_QPP` (queries per plane for prefill, default 4), `KONYOK_FA_KDEPTH` / `KONYOK_FA_KPI` (keys whose
/// rows are loaded per step of a decode plane: 1, 2, 4 or 8; same arithmetic).
struct VecTune {
    on: bool,
    planes: usize,
    min_len: usize,
    /// Keys loaded per step by the decode (`qpp` 1) vec kernel (`KONYOK_FA_KDEPTH`, or `KONYOK_FA_KPI`:
    /// 1, 2, 4, 8); `None` = the backend default (4 on Metal, 1 elsewhere).
    kdepth: Option<usize>,
    qpp: usize,
    trace: bool,
    seg32: bool,
}

fn vec_tune() -> &'static VecTune {
    static T: std::sync::OnceLock<VecTune> = std::sync::OnceLock::new();
    T.get_or_init(|| VecTune {
        on: crate::knobs::fa::get().vec != 0,
        planes: crate::knobs::fa::get().planes.max(1),
        min_len: crate::knobs::fa::get().minlen,
        kdepth: match crate::knobs::fa::get()
            .kdepth
            .unwrap_or(crate::knobs::fa::get().kpi)
        {
            d @ (1 | 2 | 4 | 8) => Some(d),
            _ => None,
        },
        qpp: match crate::knobs::fa::get().qpp {
            q @ (1 | 2 | 4 | 8) => q,
            _ => 4,
        },
        trace: crate::knobs::fa::get().trace,
        seg32: crate::knobs::fa::get().seg32 != 0,
    })
}

/// Planes per cube of `flash_vec_kernel` (the GQA group when it fits, else 1) and whether a
/// "plane" is a 32-lane segment of a wider (or variable) plane, or `None` where it cannot run:
/// plane ops on planes of at least 32 lanes (Metal, CUDA: exactly 32, `plane_sum`; Vulkan on
/// RDNA: 32 or 64 picked by the driver, the dot summed by an xor butterfly inside each aligned
/// 32-lane segment; not the CPU runtime's one-unit planes) and `head_dim % 32 == 0`.
/// `KONYOK_FA_SEG32=1` takes the butterfly on 32-lane planes too (tests).
fn vec_plan(
    client: &cubecl::client::Client,
    head_dim: usize,
    group: usize,
) -> Option<(usize, bool)> {
    let p = client.properties();
    let hw = &p.hardware;
    let exact32 = hw.plane_size_min == 32 && hw.plane_size_max == 32;
    let seg32 = !exact32 || vec_tune().seg32;
    let fits = vec_tune().on
        && p.features.plane.contains(cubecl::features::Plane::Ops)
        && hw.plane_size_min >= 32
        && head_dim.is_multiple_of(32)
        && head_dim <= 512
        && hw.max_units_per_cube >= 32;
    if !fits {
        return None;
    }
    let g = group as u32;
    let pg =
        if (1..=16).contains(&group) && 32 * g <= hw.max_units_per_cube && g <= hw.max_cube_dim.1 {
            group
        } else {
            1
        };
    Some((pg, seg32))
}

/// Tensor-core prefill attention ([`kernel::flash_mma_tc_kernel`]): `KONYOK_FA_MMA` (`0` off, `1` on;
/// default on CUDA outside unit tests), `KONYOK_FA_MMA_HEADS` (most GQA heads = warps per cube,
/// default 3: two cubes fit an SM), `KONYOK_FA_MMA_CUBES` (target cubes, default 328 = four per SM of
/// a 3090), `KONYOK_FA_MMA_MINLEN` (shortest key split, default 256), `KONYOK_FA_MMA_MINQ`
/// (fewest queries, default 16).
struct MmaTune {
    on: Option<bool>,
    heads: usize,
    cubes: usize,
    min_len: usize,
    min_q: usize,
}

fn mma_tune() -> &'static MmaTune {
    static T: std::sync::OnceLock<MmaTune> = std::sync::OnceLock::new();
    T.get_or_init(|| MmaTune {
        on: match crate::knobs::fa::get().mma.as_deref() {
            Some("1" | "on") => Some(true),
            Some("0" | "off") => Some(false),
            _ => None,
        },
        heads: crate::knobs::fa::get().mma_heads.clamp(1, 8),
        cubes: crate::knobs::fa::get().mma_cubes.unwrap_or(328).max(1),
        min_len: crate::knobs::fa::get().mma_minlen.max(kernel::MMA_KT),
        min_q: crate::knobs::fa::get().mma_minq.max(1),
    })
}

thread_local! {
    /// Test override of `KONYOK_FA_MMA` for [`mma_tc_plan`] on this thread (tests run in parallel and
    /// launch on their own thread): 0 = the environment, 1 = off, 2 = on.
    static MMA_TC_FORCE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// Warps per cube of `flash_mma_tc_kernel` (GQA heads per cube, dividing the group), or `None` where it does not run:
/// prefill-sized query batches on a runtime with `mma.m16n8k16` f16 → f32 and 32-lane planes,
/// `head_dim` a multiple of 16 up to 256 (the accumulator lives in registers), a group of 1..=8.
fn mma_tc_plan(
    client: &cubecl::client::Client,
    head_dim: usize,
    group: usize,
    seq_q: usize,
) -> Option<usize> {
    use cubecl::ir::{ElemType, FloatKind};
    let t = mma_tune();
    let off = MMA_FORCE.load(std::sync::atomic::Ordering::Relaxed) == 1;
    let wanted = match MMA_TC_FORCE.with(std::cell::Cell::get) {
        _ if off => false,
        1 => false,
        2 => true,
        _ => {
            t.on.unwrap_or_else(|| client.name() == "cuda" && !cfg!(test))
        }
    };
    if !wanted
        || seq_q < t.min_q
        || !head_dim.is_multiple_of(16)
        || head_dim > 256
        || !(1..=8).contains(&group)
    {
        return None;
    }
    let p = client.properties();
    let hw = &p.hardware;
    let f16 = ElemType::Float(FloatKind::F16);
    let mma = p.features.matmul.mma.iter().any(|c| {
        c.a_type == f16
            && c.b_type == f16
            && c.cd_type == ElemType::Float(FloatKind::F32)
            && (c.m, c.n, c.k) == (16, 8, 16)
    });
    let fits = mma
        && p.features.plane.contains(cubecl::features::Plane::Ops)
        && hw.plane_size_min == 32
        && hw.plane_size_max == 32
        && 32 * group as u32 <= hw.max_units_per_cube;
    let warps = (1..=t.heads.min(group))
        .rev()
        .find(|w| group.is_multiple_of(*w))
        .unwrap_or(1);
    fits.then_some(warps)
}

/// Key splits of the mma kernel: about `KONYOK_FA_MMA_CUBES` cubes, no split shorter than
/// `KONYOK_FA_MMA_MINLEN` keys; split boundaries on whole key tiles.
fn choose_splits_mma(base_cubes: usize, key_extent: usize) -> (u32, u32) {
    let t = mma_tune();
    let key_extent = key_extent.max(1);
    let want = t.cubes.div_ceil(base_cubes.max(1));
    let splits = want.min(key_extent.div_ceil(t.min_len)).clamp(1, 256);
    let split_len = key_extent.div_ceil(splits).next_multiple_of(kernel::MMA_KT);
    let splits = key_extent.div_ceil(split_len);
    (splits as u32, split_len as u32)
}

/// Queries per plane: 1 for decode-sized batches, `KONYOK_FA_QPP` (4) from 8 queries.
fn vec_qpp(seq_q: usize) -> usize {
    if seq_q >= 8 { vec_tune().qpp } else { 1 }
}

/// Key splits of the vec kernel: enough planes in flight (`KONYOK_FA_PLANES`) but no split shorter
/// than `KONYOK_FA_MINLEN` keys (default 32; 16 for heads of <= 128: Qwen3-4B decode tg128 132.8 ->
/// 135.4 t/s, 8 is slower; the 256-wide heads of qwen35 keep 32).
/// Shortest key split of the vec kernel: `KONYOK_FA_MINLEN`, or by default 16 keys for heads of up
/// to 128 dims, 32 above. The device split (`dev_splits`) divides by it, so the kernels get this
/// resolved value, never the raw 0 of "default".
fn vec_min_len(head_dim: usize) -> usize {
    match vec_tune().min_len {
        0 if head_dim <= 128 => 16,
        0 => 32,
        n => n,
    }
}

/// The fewest keys per split of the vec kernel under [`split_plan::mode`]: [`vec_min_len`] for
/// `legacy`, [`split_plan::TARGET_SPLIT_KEYS`] for `auto`, one key for a fixed count. The device
/// split (`dev_splits`) and both combine kernels take this value.
fn vec_split_keys(head_dim: usize) -> usize {
    match split_plan::mode() {
        SplitMode::Legacy => vec_min_len(head_dim),
        SplitMode::Auto => split_plan::TARGET_SPLIT_KEYS,
        SplitMode::Exact(_) => 1,
    }
}

/// The split rule of the vec kernel for `base_planes` planes before the split on `cus` compute
/// units ([`split_plan::mode`], `KONYOK_FA_SPLITS`): `legacy` = `KONYOK_FA_PLANES` planes in
/// flight (the exact preset's rule), `auto` = [`split_plan::SplitTarget::auto`], or a fixed count.
pub(crate) fn vec_target(base_planes: usize, head_dim: usize, cus: usize) -> SplitTarget {
    let want = match split_plan::mode() {
        SplitMode::Legacy => vec_tune().planes.div_ceil(base_planes.max(1)),
        SplitMode::Auto => SplitTarget::auto(base_planes, cus, split_plan::PLANE_LANES).want,
        SplitMode::Exact(count) => count,
    };
    SplitTarget {
        want: want.max(1),
        min_len: vec_split_keys(head_dim),
    }
}

/// Compute units of the client's device for [`vec_target`]: the count the runtime reports (CUDA,
/// HIP), else [`split_plan::DEFAULT_CUS`] (wgpu reports none).
fn vec_cus(client: &cubecl::client::Client) -> usize {
    client
        .properties()
        .hardware
        .num_streaming_multiprocessors
        .map_or(split_plan::DEFAULT_CUS, |count| count as usize)
}

fn choose_splits_vec(
    base_planes: usize,
    key_extent: usize,
    head_dim: usize,
    cus: usize,
) -> (u32, u32) {
    let plan = vec_target(base_planes, head_dim, cus).plan(key_extent);
    (plan.splits as u32, plan.split_len as u32)
}

fn u32_of(what: &str, v: usize) -> Result<u32> {
    u32::try_from(v)
        .map_err(|_| Error::InvalidInput(format!("flash attention: {what} {v} exceeds u32")))
}

/// `Err(InvalidInput)` unless the buffer `name` holds at least `need` elements (`have`); the
/// message is built on the failure path only.
fn require_len(name: &'static str, have: usize, need: usize) -> Result<()> {
    if have >= need {
        return Ok(());
    }
    Err(Error::InvalidInput(format!(
        "flash attention: {name} holds {have} elements, the launch indexes {need}"
    )))
}

/// [`flash_extents`] of the tensors a `flash_partials` / `flash_direct` dispatch takes: q, the
/// K / V pools, the block table and the key ranges.
fn flash_inputs_fit(
    query: &Tensor<4>,
    [keys, values]: [&Tensor<4>; 2],
    [table, ranges]: [&Tensor<1, Int>; 2],
    dims: [u32; 9],
) -> Result<()> {
    let elems = |t: &Tensor<4>| t.dims().iter().product();
    let lens = [
        elems(query),
        elems(keys),
        elems(values),
        table.dims()[0],
        ranges.dims()[0],
    ];
    flash_extents(lens, dims, query.dims()[0])
}

/// The extents every `flash_partials` / `flash_direct` kernel indexes through `dims` (the launch
/// contract of `flash_mma_tc_kernel` and its siblings): q `[b, hq, sq, d]`, the K / V pools at least
/// one `[hkv, pt, d]` page per sequence, table `[b, max_pages]`, ranges `[b, sq, 2]`. `lens` = the
/// element counts of `[q, k_pool, v_pool, table, ranges]`. O(1) integer compares; a product that
/// overflows saturates and fails the check.
fn flash_extents(lens: [usize; 5], dims: [u32; 9], batch: usize) -> Result<()> {
    let [
        heads,
        _,
        queries,
        kv_heads,
        page_tokens,
        max_pages,
        _,
        _,
        head_dim,
    ] = dims.map(|v| v as usize);
    let [query, keys, values, table, ranges] = lens;
    let pages = batch
        .saturating_mul(kv_heads)
        .saturating_mul(page_tokens)
        .saturating_mul(head_dim);
    let rows = batch.saturating_mul(queries);
    require_len(
        "q",
        query,
        rows.saturating_mul(heads).saturating_mul(head_dim),
    )?;
    require_len("k_pool", keys, pages)?;
    require_len("v_pool", values, pages)?;
    require_len("table", table, batch.saturating_mul(max_pages))?;
    require_len("ranges", ranges, rows.saturating_mul(2))
}

/// Device copies of the small int tensors `run` passes (key ranges, block tables), memoised by
/// content. A decode step asks for the same ranges in every attention layer and for the same
/// block table until a page is added; each fresh upload is a device allocation plus a host write
/// that ends the current command submission (metal-perf r3-1: 2 uploads x 16 layers per bonsai
/// token). Burn tensors are immutable, so handing out a shared copy is safe. At most
/// [`SMALL_INTS_CAP`] entries per process; the oldest goes first.
const SMALL_INTS_CAP: usize = 64;
/// Longer vectors (prefill ranges of long prompts) are uploaded every time.
const SMALL_INTS_MAX_LEN: usize = 4096;

type SmallInts = Vec<(burn::tensor::Device, Vec<i32>, Tensor<1, Int>)>;

fn small_ints(v: Vec<i32>, device: &burn::tensor::Device) -> Tensor<1, Int> {
    static CACHE: std::sync::Mutex<SmallInts> = std::sync::Mutex::new(Vec::new());
    let n = v.len();
    if n > SMALL_INTS_MAX_LEN || crate::knobs::fa::get().no_int_cache {
        return Tensor::<1, Int>::from_data(TensorData::new(v, [n]), device);
    }
    let mut cache = CACHE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(i) = cache.iter().position(|(d, k, _)| d == device && *k == v) {
        let e = cache.remove(i);
        let t = e.2.clone();
        cache.push(e);
        return t;
    }
    let t = Tensor::<1, Int>::from_data(TensorData::new(v.clone(), [n]), device);
    if cache.len() >= SMALL_INTS_CAP {
        cache.remove(0);
    }
    cache.push((device.clone(), v, t.clone()));
    t
}

/// R03-pos: the key range of the active decode step's query uploaded from the host (a span, or
/// no vec split): a recorded step would keep it ([`konyok_ops::graph::note_baked`]).
fn baked_ranges(device: &burn::tensor::Device, s: &AttnShape) {
    if s.batch == 1 && s.seq_q == 1 && konyok_ops::step::active(device, s.q_offset).is_some() {
        konyok_ops::graph::note_baked("the attention key range");
    }
}

/// The device split of a decode step (`konyok_ops::step`): `Some((step buffer, want))` when the
/// buffer holds this query's step (one sequence, one query at `q_offset`, keys up to
/// `q_offset + 1` = the whole cache) and the vec kernel runs; `want` = the split target the host
/// would use (`choose_splits_vec`'s, for `n_head` base planes), passed to the kernels that then
/// pick the split count from the buffer. The buffer's row 0 is `[lo, hi]`, so it is also the
/// `ranges`. `window`: the mask's causal sliding window ([`dev_window`]); its steps read the
/// window's own buffer (`konyok_ops::step::window`), whose row 0 moves with the window.
fn dev_split(
    q: &Tensor<4>,
    params: &AttnParams,
    s: &AttnShape,
    window: Option<usize>,
    lo: i32,
    hi: i32,
) -> Option<(Tensor<1, Int>, u32)> {
    let hi_u = usize::try_from(hi).ok()?;
    let lo_u = usize::try_from(lo).ok()?;
    if s.batch != 1 || s.seq_q != 1 || hi_u != s.q_offset + 1 || s.seq_k != hi_u {
        return None;
    }
    let buf = match window {
        None if lo_u == 0 => konyok_ops::step::active(&q.device(), s.q_offset)?,
        None => return None,
        Some(w) if lo_u == hi_u.saturating_sub(w) => {
            match konyok_ops::step::window(&q.device(), s.q_offset, w) {
                Ok(b) => b?,
                Err(_) if lo_u == 0 => konyok_ops::step::active(&q.device(), s.q_offset)?,
                Err(_) => return None,
            }
        }
        Some(_) => return None,
    };
    let prim = q.clone().try_into_primitive::<CubeBackend>().ok()?;
    vec_plan(&prim.client, s.head_dim, params.group())?;
    let want = vec_target(s.n_head, s.head_dim, vec_cus(&prim.client)).want;
    Some((buf, u32::try_from(want).ok()?.max(1)))
}

/// The causal sliding window of `mask` that a decode step's device split may follow (the step
/// buffer of `konyok_ops::step::window`): a causal mask with a window and nothing else that moves its
/// key interval (no spans, no per-sequence key lengths). `None` otherwise.
fn dev_window(mask: &MaskSpec) -> Option<usize> {
    if mask.causal && mask.until.is_empty() && mask.key_lengths.is_none() {
        mask.sliding_window
    } else {
        None
    }
}

/// The block table a launch reads: the host's (uploaded through [`small_ints`], `max_pages` =
/// its length) or the cache's device table (`PagedKv::device_table`, read as is: one buffer per
/// layer, so a recorded step keeps reading the live table; `max_pages` = its capacity), or the
/// dense KV's table: one page per sequence, `[batch, 1]` (`max_pages` = 1).
#[allow(clippy::large_enum_variant)]
enum Table {
    Host(Vec<i32>),
    Device(Tensor<1, Int>),
    Dense(usize),
}

impl Table {
    fn of(kv: &PagedKv) -> (Table, usize) {
        let need = kv.len.div_ceil(kv.page_tokens);
        match &kv.device_table {
            Some(t) if t.dims()[0] >= need => (Table::Device(t.clone()), need),
            _ => (
                Table::Host(kv.block_table[..need].iter().map(|&p| p as i32).collect()),
                need,
            ),
        }
    }

    fn on(self, device: &burn::tensor::Device) -> (Tensor<1, Int>, usize) {
        match self {
            Table::Host(v) => {
                let n = v.len();
                (small_ints(v, device), n)
            }
            Table::Device(t) => {
                let n = t.dims()[0];
                (t, n)
            }
            Table::Dense(batch) => (small_ints((0..batch as i32).collect(), device), 1),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run(
    params: &AttnParams,
    mask: &MaskSpec,
    s: &AttnShape,
    q: Tensor<4>,
    k_pool: Tensor<4>,
    v_pool: Tensor<4>,
    table: Table,
    page_tokens: usize,
) -> Result<Tensor<4>> {
    let (table_t, max_pages) = table.on(&q.device());
    let device = q.device();
    let mut ranges = Vec::with_capacity(s.batch * s.seq_q * 2);
    let mut max_keys = 0usize;
    for b in 0..s.batch {
        for i in 0..s.seq_q {
            let (lo, hi) = mask.key_range(b, s.q_offset + i, s.seq_k);
            max_keys = max_keys.max(hi.saturating_sub(lo));
            ranges.push(
                i32::try_from(lo).map_err(|_| Error::InvalidInput("key index overflow".into()))?,
            );
            ranges.push(
                i32::try_from(hi).map_err(|_| Error::InvalidInput("key index overflow".into()))?,
            );
        }
    }
    let key_extent = u32_of("seq_k", s.seq_k.max(max_keys))?;
    let dev = match ranges.as_slice() {
        [lo, hi] if konyok_ops::tensor::fusion_on(konyok_ops::tensor::Fusion::Combine) => {
            dev_split(&q, params, s, dev_window(mask), *lo, *hi)
        }
        _ => None,
    };
    let (ranges_t, want) = match dev {
        Some((t, want)) => (t, want),
        None => {
            baked_ranges(&device, s);
            (small_ints(ranges, &device), 0)
        }
    };
    let dims = [
        u32_of("n_head", s.n_head)?,
        u32_of("group", params.group())?,
        u32_of("seq_q", s.seq_q)?,
        u32_of("n_head_kv", s.n_head_kv)?,
        u32_of("page_tokens", page_tokens)?,
        u32_of("max_pages", max_pages)?,
        want,
        key_extent,
        u32_of("head_dim", s.head_dim)?,
    ];
    flash_inputs_fit(&q, [&k_pool, &v_pool], [&table_t, &ranges_t], dims)?;
    let d = s.head_dim;
    if konyok_ops::tensor::fusion_on(konyok_ops::tensor::Fusion::Combine) {
        let o = Tensor::<1>::from_dispatch(<Dispatch as FlashCubeOps>::flash_direct(
            q.clone().into_dispatch(),
            k_pool.clone().into_dispatch(),
            v_pool.clone().into_dispatch(),
            table_t.clone().into_dispatch(),
            ranges_t.clone().into_dispatch(),
            params.scale,
            dims,
            mask.causal,
        ));
        if o.dims()[0] > 0 {
            return Ok(o.reshape([s.batch, s.seq_q, s.n_head, d]).swap_dims(1, 2));
        }
    }
    let part = <Dispatch as FlashCubeOps>::flash_partials(
        q.into_dispatch(),
        k_pool.into_dispatch(),
        v_pool.into_dispatch(),
        table_t.into_dispatch(),
        ranges_t.clone().into_dispatch(),
        params.scale,
        dims,
        mask.causal,
    );
    let part = Tensor::<3>::from_dispatch(part);
    let splits = part.dims()[1];
    let part = part.into_dispatch();
    if konyok_ops::tensor::fusion_on(konyok_ops::tensor::Fusion::Combine) {
        let o = <Dispatch as FlashCubeOps>::flash_combine(
            part,
            ranges_t.into_dispatch(),
            want,
            [s.batch, s.n_head, s.seq_q, splits, d],
        );
        return Ok(Tensor::<1>::from_dispatch(o)
            .reshape([s.batch, s.seq_q, s.n_head, d])
            .swap_dims(1, 2));
    }
    let part =
        Tensor::<3>::from_dispatch(part).reshape([s.batch, s.n_head, s.seq_q, splits, d + 2]);
    let acc = part.clone().narrow(4, 0, d);
    let m = part.clone().narrow(4, d, 1);
    let l = part.narrow(4, d + 1, 1);
    let m_max = m.clone().max_dim(3);
    let w = (m - m_max).exp();
    let num = (acc * w.clone()).sum_dim(3);
    let den = (l * w).sum_dim(3).clamp_min(f32::MIN_POSITIVE);
    Ok((num / den).reshape([s.batch, s.n_head, s.seq_q, d]))
}

/// [`crate::AttentionKernel::forward_paged_gate_hadamard`] for this kernel: the partials as
/// [`run`] computes them, then `combine_gate_hadamard_kernel` instead of the merge, the gate and
/// the Hadamard kernels. `None` where that does not apply (more than one query, a block other than
/// 4 · 256, fusions off).
fn run_gate_hadamard(
    params: &AttnParams,
    mask: &MaskSpec,
    s: &AttnShape,
    q: Tensor<4>,
    kv: &PagedKv,
    epi: &crate::GateHadamardEpilogue,
) -> Result<Option<(Tensor<2>, Tensor<2>)>> {
    use konyok_ops::tensor::{Fusion, fusion_on, use_fused};
    let d = s.head_dim;
    let n = s.n_head * d;
    let device = q.device();
    let fused = fusion_on(Fusion::Combine)
        && use_fused(&device, Fusion::Gate)
        && use_fused(&device, Fusion::Hadamard)
        && use_fused(&device, Fusion::Prologue)
        && !konyok_config::section::<konyok_config::fixed::Fusion>().disable_combine_gate;
    if !fused
        || s.batch != 1
        || s.seq_q != 1
        || epi.block != 1024
        || !n.is_multiple_of(epi.block)
        || epi.g_off + d > epi.g_stride
        || epi.gate.dims() != [1, s.n_head * epi.g_stride]
        || epi.signs.as_ref().is_some_and(|t| t.dims() != [n])
    {
        return Ok(None);
    }
    let (table, _) = Table::of(kv);
    let (lo, hi) = mask.key_range(0, s.q_offset, s.seq_k);
    let to_i32 =
        |v: usize| i32::try_from(v).map_err(|_| Error::InvalidInput("key index overflow".into()));
    let (lo32, hi32) = (to_i32(lo)?, to_i32(hi)?);
    let (ranges_t, want) = match dev_split(&q, params, s, dev_window(mask), lo32, hi32) {
        Some((t, want)) => (t, want),
        None => {
            baked_ranges(&device, s);
            (small_ints(vec![lo32, hi32], &device), 0)
        }
    };
    let (table_t, max_pages) = table.on(&device);
    let key_extent = u32_of("seq_k", s.seq_k.max(hi.saturating_sub(lo)))?;
    let dims = [
        u32_of("n_head", s.n_head)?,
        u32_of("group", params.group())?,
        1,
        u32_of("n_head_kv", s.n_head_kv)?,
        u32_of("page_tokens", kv.page_tokens)?,
        u32_of("max_pages", max_pages)?,
        want,
        key_extent,
        u32_of("head_dim", d)?,
    ];
    flash_inputs_fit(&q, [&kv.k_pool, &kv.v_pool], [&table_t, &ranges_t], dims)?;
    let Some(rng) = ranges_t.clone().try_into_primitive::<CubeBackend>().ok() else {
        return Ok(None);
    };
    let part = <Dispatch as FlashCubeOps>::flash_partials(
        q.into_dispatch(),
        kv.k_pool.clone().into_dispatch(),
        kv.v_pool.clone().into_dispatch(),
        table_t.into_dispatch(),
        ranges_t.into_dispatch(),
        params.scale,
        dims,
        mask.causal,
    );
    let part = Tensor::<3>::from_dispatch(part);
    let splits = part.dims()[1];
    let cube = |t: Tensor<1>| t.try_into_primitive::<CubeBackend>().ok();
    let part_n = part.dims().iter().product::<usize>();
    let (Some(part), Some(g)) = (
        cube(part.reshape([part_n])),
        cube(epi.gate.clone().reshape([s.n_head * epi.g_stride])),
    ) else {
        return Ok(None);
    };
    let has_signs = epi.signs.is_some();
    let Some(signs) = cube(
        epi.signs
            .clone()
            .unwrap_or_else(|| epi.gate.clone().reshape([s.n_head * epi.g_stride])),
    ) else {
        return Ok(None);
    };
    let part = burn_cubecl::kernel::into_contiguous(part);
    let g = burn_cubecl::kernel::into_contiguous(g);
    let signs = burn_cubecl::kernel::into_contiguous(signs);
    let mk = || {
        konyok_backend::kernel_output(
            part.client.clone(),
            part.device.clone(),
            burn::tensor::Shape::new([n]),
            part.dtype,
        )
    };
    let (gated, out) = (mk(), mk());
    let q8 = konyok_ops::q8::wanted(&out, n)
        .filter(|_| konyok_ops::q8::regs_layout(epi.block, epi.block / 4));
    let (xq, xd, xs) = match &q8 {
        Some(buf) => konyok_ops::q8::views(buf, n / 32),
        None => (out.clone(), out.clone(), out.clone()),
    };
    let rng = burn_cubecl::kernel::into_contiguous(rng);
    for (what, v) in [
        ("splits", splits),
        ("g_stride", epi.g_stride),
        ("g_off", epi.g_off),
    ] {
        u32_of(what, v)?;
    }
    combine_gate_hadamard_into(
        [&part, &g, &rng, &signs],
        [&gated, &out, &xq, &xd, &xs],
        [
            n,
            d,
            epi.block,
            splits,
            epi.g_stride,
            epi.g_off,
            want as usize,
        ],
        [has_signs, q8.is_some()],
    );
    if let Some(codes) = &q8 {
        konyok_ops::q8::publish(&out, codes);
    }
    let t = |o: CubeTensor| Tensor::<1>::from_primitive::<CubeBackend>(o).reshape([1, n]);
    Ok(Some((t(gated), t(out))))
}

/// The combine + gate + Hadamard launch of [`run_gate_hadamard`] (launcher
/// `attn.combine_gate_hadamard`, args `[n, d, block, splits, g_stride, g_off, want, has_signs,
/// q8]`): `ins = [part, gate, ranges, signs]` (contiguous; `signs` unread unless `has_signs`),
/// `outs = [gated, out, xq, xd, xs]` written (the Q8_1 views unread unless `q8`).
pub(crate) fn combine_gate_hadamard_into(
    ins: [&CubeTensor; 4],
    outs: [&CubeTensor; 5],
    dims: [usize; 7],
    [has_signs, q8]: [bool; 2],
) {
    let mut a: Vec<u32> = dims.iter().map(|&v| v as u32).collect();
    a.extend([u32::from(has_signs), u32::from(q8)]);
    let _t = konyok_backend::ltrace::scope("attn.combine_gate_hadamard", &a);
    let [n, d, block, splits, g_stride, g_off, want] = dims;
    let [part, g, rng, signs] = ins;
    let [gated, out, xq, xd, xs] = outs;
    kernel::combine_gate_hadamard_kernel::launch(
        &part.client.clone(),
        konyok_backend::cube_count(n / block),
        cubecl::CubeDim::new_1d((block / 4) as u32),
        part.clone().into_tensor_arg(),
        g.clone().into_tensor_arg(),
        signs.clone().into_tensor_arg(),
        gated.clone().into_tensor_arg(),
        out.clone().into_tensor_arg(),
        rng.clone().into_tensor_arg(),
        splits as u32,
        g_stride as u32,
        g_off as u32,
        u32::from(has_signs),
        1.0 / (block as f32).sqrt(),
        (n / block) as u32,
        want as u32,
        vec_split_keys(d) as u32,
        xq.clone().into_tensor_arg(),
        xd.clone().into_tensor_arg(),
        xs.clone().into_tensor_arg(),
        d,
        block,
        want > 0,
        q8,
    );
}

/// The CubeCL flash attention kernel plugin.
#[derive(Debug, Clone, Copy)]
pub struct FlashCubeAttention;

impl Plugin for FlashCubeAttention {
    fn id(&self) -> &'static str {
        "attn_flash_cube"
    }
    fn description(&self) -> &'static str {
        "CubeCL flash attention: online softmax per query, split-K decode, paged KV read in place"
    }
}

impl KernelPlugin for FlashCubeAttention {
    fn priority(&self, ctx: &KernelCtx) -> Option<i32> {
        ctx.caps.cubecl_kernels.then_some(PRIORITY_CUBE)
    }
    fn needs_cubecl(&self) -> bool {
        true
    }
    fn reproduces(&self, profile: NumericsProfile) -> bool {
        profile != NumericsProfile::GgmlCpu
    }
}

impl AttentionKernel for FlashCubeAttention {
    fn supports(&self, params: &AttnParams, _mask: &MaskSpec) -> bool {
        params.head_dim <= 512
    }

    fn forward(
        &self,
        params: &AttnParams,
        mask: &MaskSpec,
        inputs: AttnInputs,
        _ctx: &KernelCtx,
    ) -> Result<Tensor<4>> {
        let s = validate_inputs(params, mask, &inputs)?;
        if !self.supports(params, mask) {
            return Err(Error::Unsupported(format!(
                "attn_flash_cube: head_dim {}",
                params.head_dim
            )));
        }
        let table = Table::Dense(s.batch);
        konyok_core::guard::catch("attn_flash_cube", || {
            run(
                params, mask, &s, inputs.q, inputs.k, inputs.v, table, s.seq_k,
            )
        })
    }

    fn forward_paged(
        &self,
        params: &AttnParams,
        mask: &MaskSpec,
        q: Tensor<4>,
        kv: &PagedKv,
        q_offset: usize,
        _ctx: &KernelCtx,
    ) -> Result<Tensor<4>> {
        let s = validate_paged(params, mask, &q, kv, q_offset)?;
        if !self.supports(params, mask) {
            return Err(Error::Unsupported(format!(
                "attn_flash_cube: head_dim {}",
                params.head_dim
            )));
        }
        let (table, _) = Table::of(kv);
        let (kp, vp) = (kv.k_pool.clone(), kv.v_pool.clone());
        konyok_core::guard::catch("attn_flash_cube paged", || {
            run(params, mask, &s, q, kp, vp, table, kv.page_tokens)
        })
    }

    fn forward_paged_gate_hadamard(
        &self,
        params: &AttnParams,
        mask: &MaskSpec,
        q: Tensor<4>,
        kv: &PagedKv,
        q_offset: usize,
        epi: &crate::GateHadamardEpilogue,
        _ctx: &KernelCtx,
    ) -> Result<Option<(Tensor<2>, Tensor<2>)>> {
        let s = validate_paged(params, mask, &q, kv, q_offset)?;
        if !self.supports(params, mask) {
            return Ok(None);
        }
        konyok_core::guard::catch("attn_flash_cube paged gate hadamard", || {
            run_gate_hadamard(params, mask, &s, q, kv, epi)
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::rope::{self, FreqConvention, HeadLayout, RopeKind, RopeParams};
    use burn::tensor::{Int, Tensor, TensorData};

    /// The device of a kernel test: `KONYOK_ATTN_PAIR_DEVICE`, else the first CubeCL device this
    /// build can open (cube-cpu, else the GPU), so a Metal build checks the kernels on Metal.
    fn pair_device() -> (burn::tensor::Device, konyok_backend::BackendCaps) {
        let _ = konyok_core::link_plugins!(konyok_backend_cuda);
        let name = crate::knobs::bench::get()
            .pair_device
            .clone()
            .or_else(|| konyok_kernel::devices().into_iter().next().map(|(name, _)| name))
            .expect("a CubeCL device");
        konyok_backend::open_with_caps(&name.parse().unwrap()).unwrap()
    }

    fn data(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (((i + seed) * 7919 % 1013) as f32) / 300.0 - 1.7)
            .collect()
    }

    /// The lazy rescale tests' shape: batch 1, GQA 2:1, 8 queries, 256 keys on one page, dim 64.
    const RESCALE_SHAPE: (usize, usize, usize, usize, usize, usize) = (1, 2, 1, 8, 256, 64);

    /// A flat `[count]` i32 tensor on `dev` (the block table / key ranges of a launch).
    fn ints(values: Vec<i32>, dev: &burn::tensor::Device) -> super::CubeTensor {
        let count = values.len();
        Tensor::<1, Int>::from_data(TensorData::new(values, [count]), dev)
            .try_into_primitive::<super::CubeBackend>()
            .unwrap()
    }

    /// One `flash_partials_kernel` launch on `dev` at [`RESCALE_SHAPE`]: the partials it writes
    /// and their host values.
    #[allow(clippy::too_many_arguments)]
    fn flash_partials_launch(
        dev: &burn::tensor::Device,
        queries: &super::CubeTensor,
        keys: &super::CubeTensor,
        values: &super::CubeTensor,
        table: &super::CubeTensor,
        ranges: &super::CubeTensor,
        scale: f32,
        splits: u32,
        split_len: u32,
        threshold: f32,
        lazy: bool,
    ) -> (super::CubeTensor, Vec<f32>) {
        let (batch, heads, heads_kv, seq_queries, seq_keys, head_dim) = RESCALE_SHAPE;
        let rows = batch * heads * seq_queries;
        let client = queries.client.clone();
        let units = rows * splits as usize;
        let cols = splits as usize * (head_dim + 2);
        let out = konyok_kernel::upload_f32(dev, vec![0.0; rows * cols], rows, cols).unwrap();
        let cube_dim = super::cubecl::CubeDim::new(&client, units);
        let cube_count = super::cubecl::calculate_cube_count_elemwise(&client, units, cube_dim);
        super::kernel::flash_partials_kernel::launch(
            &client,
            cube_count,
            cube_dim,
            queries.clone().into_tensor_arg(),
            keys.clone().into_tensor_arg(),
            values.clone().into_tensor_arg(),
            table.clone().into_tensor_arg(),
            ranges.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            scale,
            threshold,
            heads as u32,
            (heads / heads_kv) as u32,
            seq_queries as u32,
            heads_kv as u32,
            seq_keys as u32,
            1,
            splits,
            split_len,
            head_dim,
            lazy,
        );
        let partials = konyok_kernel::read_f32(out.clone()).unwrap();
        (out, partials)
    }

    /// The uploaded inputs on `dev` at [`RESCALE_SHAPE`]: queries / keys / values as given, the
    /// table dense on page 0, every query's key range `[0, 256)`.
    fn rescale_inputs(
        dev: &burn::tensor::Device,
        query_data: Vec<f32>,
        key_data: Vec<f32>,
        value_data: Vec<f32>,
    ) -> (
        super::CubeTensor,
        super::CubeTensor,
        super::CubeTensor,
        super::CubeTensor,
        super::CubeTensor,
    ) {
        let (batch, heads, heads_kv, seq_queries, seq_keys, head_dim) = RESCALE_SHAPE;
        let rows = batch * heads * seq_queries;
        let kv_rows = batch * heads_kv * seq_keys;
        let queries = konyok_kernel::upload_f32(dev, query_data, rows, head_dim).unwrap();
        let keys = konyok_kernel::upload_f32(dev, key_data, kv_rows, head_dim).unwrap();
        let values = konyok_kernel::upload_f32(dev, value_data, kv_rows, head_dim).unwrap();
        let table = ints(vec![0; batch], dev);
        let range_pair = [0, seq_keys as i32];
        let ranges = ints(range_pair.repeat(batch * seq_queries), dev);
        (queries, keys, values, table, ranges)
    }

    /// Threshold 0 with the lazy branch compiled in is the classic online softmax bit for bit:
    /// the same launch with `lazy_rescale` off and on at threshold 0 agree element for element.
    #[test]
    fn lazy_rescale_kernel_exact_bitwise() {
        let (dev, _) = pair_device();
        let (batch, heads, heads_kv, seq_queries, seq_keys, head_dim) = RESCALE_SHAPE;
        let (queries, keys, values, table, ranges) = rescale_inputs(
            &dev,
            data(batch * heads * seq_queries * head_dim, 1),
            data(batch * heads_kv * seq_keys * head_dim, 2),
            data(batch * heads_kv * seq_keys * head_dim, 3),
        );
        let scale = 1.0 / (head_dim as f32).sqrt();
        for (splits, split_len) in [(1usize, 256usize), (4, 64)] {
            let (_, exact) = flash_partials_launch(
                &dev,
                &queries,
                &keys,
                &values,
                &table,
                &ranges,
                scale,
                splits as u32,
                split_len as u32,
                0.0,
                false,
            );
            let (_, lazy) = flash_partials_launch(
                &dev,
                &queries,
                &keys,
                &values,
                &table,
                &ranges,
                scale,
                splits as u32,
                split_len as u32,
                0.0,
                true,
            );
            assert_eq!(exact.len(), lazy.len());
            for (index, (exact_bits, lazy_bits)) in exact.iter().zip(&lazy).enumerate() {
                assert_eq!(
                    exact_bits.to_bits(),
                    lazy_bits.to_bits(),
                    "element {index} at splits {splits} differs"
                );
            }
        }
    }

    /// Threshold 8 on a 16-nat score ramp: every split keeps its first score (growth within a
    /// 64-key split stays under 8·ln 2 nats), and the merged fast and exact outputs agree.
    #[test]
    fn lazy_rescale_kernel_fast_close() {
        let (dev, _) = pair_device();
        let (batch, heads, heads_kv, seq_queries, seq_keys, head_dim) = RESCALE_SHAPE;
        let rows = batch * heads * seq_queries;
        let (splits, split_len) = (4usize, 64usize);
        let mut query_data = vec![0.0f32; rows * head_dim];
        for row in 0..rows {
            query_data[row * head_dim] = 8.0;
        }
        let mut key_data = vec![0.0f32; batch * heads_kv * seq_keys * head_dim];
        for key in 0..seq_keys {
            key_data[key * head_dim] = -1.0 + 2.0 * (key as f32) / (seq_keys as f32 - 1.0);
        }
        let value_data = data(batch * heads_kv * seq_keys * head_dim, 3);
        let (queries, keys, values, table, ranges) =
            rescale_inputs(&dev, query_data, key_data, value_data);
        let (exact_part, exact) = flash_partials_launch(
            &dev,
            &queries,
            &keys,
            &values,
            &table,
            &ranges,
            1.0,
            splits as u32,
            split_len as u32,
            0.0,
            false,
        );
        let (fast_part, fast) = flash_partials_launch(
            &dev,
            &queries,
            &keys,
            &values,
            &table,
            &ranges,
            1.0,
            splits as u32,
            split_len as u32,
            8.0,
            true,
        );
        let stride = head_dim + 2;
        for row in 0..rows {
            for split in 0..splits {
                let at = (row * splits + split) * stride + head_dim;
                assert!(
                    fast[at] < exact[at],
                    "row {row} split {split}: fast kept max {} not below exact {}",
                    fast[at],
                    exact[at]
                );
            }
        }
        let shape = [batch, heads, seq_queries, splits, head_dim];
        let exact_out =
            konyok_kernel::upload_f32(&dev, vec![0.0; rows * head_dim], rows, head_dim).unwrap();
        let fast_out =
            konyok_kernel::upload_f32(&dev, vec![0.0; rows * head_dim], rows, head_dim).unwrap();
        super::flash_combine_into(&exact_part, &ranges, &exact_out, 0, shape);
        super::flash_combine_into(&fast_part, &ranges, &fast_out, 0, shape);
        let merged_exact = konyok_kernel::read_f32(exact_out).unwrap();
        let merged_fast = konyok_kernel::read_f32(fast_out).unwrap();
        assert_eq!(merged_exact.len(), merged_fast.len());
        let worst = merged_exact
            .iter()
            .zip(&merged_fast)
            .map(|(exact_value, fast_value)| (exact_value - fast_value).abs())
            .fold(0.0f32, f32::max);
        assert!(worst <= 1e-3, "max |fast − exact| {worst} above 1e-3");
    }

    /// Prefill attention on `KONYOK_ATTN_PAIR_DEVICE` against the f64 reference: GQA
    /// 6:1 with d 256 (bonsai's shape), a cached prefix (causal, q_offset 260), 40 queries (a
    /// partial 16-query block), 300 keys (two key splits, a partial key tile), a short block,
    /// and a bidirectional block; then batches of 2 and 3 sequences (dense K / V: sequence `b` is
    /// page `b`), with uneven key lengths (`MaskSpec::with_key_lengths`) and a decode-sized query.
    /// On CUDA each case runs the vec kernel and `flash_mma_tc_kernel` (f16 tensor-core products:
    /// the tolerance is the f16 one); elsewhere the vec / partials kernels.
    #[test]
    fn prefill_attention_matches_the_reference() {
        use crate::{AttentionKernel, AttnInputs, AttnParams, MaskSpec};
        use konyok_ops::kernel::KernelCtx;
        let (dev, _) = pair_device();
        let (nh, nkv, d) = (12usize, 2usize, 256usize);
        let p = AttnParams {
            n_head: nh,
            n_head_kv: nkv,
            head_dim: d,
            scale: 1.0 / 16.0,
        };
        let ctx = KernelCtx {
            caps: Default::default(),
            numerics: konyok_ops::numerics::NumericsProfile::F32,
        };
        let cases = [
            (MaskSpec::causal(), 1usize, 40usize, 300usize, 260usize),
            (MaskSpec::causal(), 1, 33, 100, 67),
            (MaskSpec::bidirectional(), 1, 16, 64, 0),
            (MaskSpec::causal(), 2, 40, 300, 260),
            (
                MaskSpec::causal().with_key_lengths(vec![300, 171]),
                2,
                40,
                300,
                260,
            ),
            (
                MaskSpec::bidirectional().with_key_lengths(vec![64, 23, 50]),
                3,
                16,
                64,
                0,
            ),
            (
                MaskSpec::causal().with_key_lengths(vec![1500, 700, 1100]),
                3,
                33,
                1500,
                1467,
            ),
            (
                MaskSpec::causal().with_key_lengths(vec![300, 5, 129]),
                3,
                1,
                300,
                299,
            ),
        ];
        for ((mask, b, sq, sk, off), tc) in
            cases.into_iter().flat_map(|c| [(c.clone(), 1u8), (c, 2)])
        {
            super::MMA_TC_FORCE.with(|f| f.set(tc));
            let t4 =
                |v: Vec<f32>, s: [usize; 4]| Tensor::<4>::from_data(TensorData::new(v, s), &dev);
            let inp = AttnInputs {
                q: t4(data(b * nh * sq * d, 1), [b, nh, sq, d]),
                k: t4(data(b * nkv * sk * d, 2), [b, nkv, sk, d]),
                v: t4(data(b * nkv * sk * d, 3), [b, nkv, sk, d]),
                q_offset: off,
            };
            let want = crate::reference::ReferenceAttention
                .forward(&p, &mask, inp.clone(), &ctx)
                .unwrap();
            let want = konyok_ops::tensor::to_host(want).unwrap();
            let got = super::FlashCubeAttention
                .forward(&p, &mask, inp, &ctx)
                .unwrap();
            let got = konyok_ops::tensor::to_host(got).unwrap();
            assert_eq!(got.len(), want.len());
            let worst = got
                .iter()
                .zip(&want)
                .map(|(g, w)| (g - w).abs())
                .fold(0.0f32, f32::max);
            eprintln!("prefill attention b {b} sq {sq} sk {sk} tc {tc}: max |err| {worst}");
            assert!(
                worst < 2e-2,
                "{mask:?} b {b} sq {sq} tc {tc}: max |err| {worst}"
            );
        }
        super::MMA_TC_FORCE.with(|f| f.set(0));
    }

    /// `norm_rope_kernel` on every cube device of the build (`konyok_kernel::devices`: `cpu`, and
    /// `cuda:0` with the `cuda` feature) against the f64 reference, for head dims 64, 80, 96, 128
    /// and 256, both rotations, at the production units and at unit counts that neither divide nor
    /// cover the head (7, 33, 100: fewer units than dims, a partial last plane, more units than
    /// some dims; each count is a kernel compile, slow on cube-cpu). Several tokens of `heads · d` f32 rows: uploads CUDA row-pitches
    /// (`[2, 4·80]`: 1280 → 1536 bytes), which `launch_norm_rope` must read contiguously.
    #[test]
    fn norm_rope_any_head_dim_and_unit_count() {
        use konyok_kernel::Problem;
        let _ = konyok_core::link_plugins!(konyok_backend_cuda);
        let units = [None, Some(7usize), Some(33), Some(100)];
        for (spec, dev) in konyok_kernel::devices() {
            for fmt in ["neox", "norm"] {
                for d in [64usize, 80, 96, 128, 256] {
                    for (heads, tokens) in [(4usize, 2usize), (5, 3)] {
                        let case = konyok_kernel::Case {
                            fmt,
                            rows: heads,
                            cols: d,
                            tokens,
                            cold_mb: 0,
                        };
                        let tag = format!("norm_rope {fmt} {heads}x{d} t{tokens} on {spec}");
                        let mut rng = konyok_kernel::Rng::from_label(&tag);
                        let p = match super::NormRopeProblem::new(&dev, &case, &mut rng) {
                            Ok(p) => p,
                            Err(e) => {
                                eprintln!("{tag}: skipped ({e})");
                                continue;
                            }
                        };
                        let r = super::norm_rope_reference(&p);
                        let bound = konyok_kernel::Tol::Order(1.0).bound(d);
                        for u in units {
                            let cfg = u.map(|t| konyok_kernel::Config {
                                label: format!("threads{t}"),
                                values: vec![t],
                            });
                            let got = konyok_kernel::read_f32(p.launch(cfg.as_ref(), 0).unwrap())
                                .unwrap();
                            assert_eq!(got.len(), r.exact.len(), "{tag} {u:?}");
                            for (i, (&g, (&e, &m))) in
                                got.iter().zip(r.exact.iter().zip(&r.mag)).enumerate()
                            {
                                let w = (f64::from(g) - e).abs() / m;
                                assert!(
                                    w <= bound,
                                    "{tag} units {u:?}: [{i}] = {g} vs {e} ({w:.2e} > {bound:.2e})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// The fused decode epilogue (merge + gate + Hadamard, one launch) is bit-identical to the
    /// paged attention followed by `konyok_ops::tensor::gate_hadamard` (bonsai's attention shape:
    /// 24 q heads, 4 kv heads, d 256, block 1024). Device `KONYOK_ATTN_PAIR_DEVICE`.
    #[test]
    fn gate_hadamard_epilogue_equals_the_chain() {
        use crate::{AttentionKernel, AttnParams, GateHadamardEpilogue, MaskSpec, PagedKv};
        let (dev, caps) = pair_device();
        let ctx = konyok_ops::kernel::KernelCtx {
            caps,
            numerics: konyok_ops::numerics::NumericsProfile::F32,
        };
        let (nh, nkv, d, pt, pages) = (24usize, 4usize, 256usize, 16usize, 5usize);
        let params = AttnParams {
            n_head: nh,
            n_head_kv: nkv,
            head_dim: d,
            scale: 1.0 / 16.0,
        };
        let block = 1024usize;
        for len in [1usize, 7, 37, 70] {
            let kp = data(pages * nkv * pt * d, 11 + len);
            let vp = data(pages * nkv * pt * d, 13 + len);
            let t4 = |v: Vec<f32>, dims: [usize; 4]| {
                Tensor::<4>::from_data(TensorData::new(v, dims), &dev)
            };
            let kv = PagedKv {
                page_tokens: pt,
                len,
                block_table: vec![3, 0, 4, 1, 2],
                k_pool: t4(kp, [pages, nkv, pt, d]),
                v_pool: t4(vp, [pages, nkv, pt, d]),
                device_table: None,
            };
            let dkv = PagedKv {
                device_table: Some(Tensor::<1, burn::tensor::Int>::from_data(
                    TensorData::new(vec![3i32, 0, 4, 1, 2, 77, -1, 9], [8]),
                    &dev,
                )),
                ..kv.clone()
            };
            let q = t4(data(nh * d, 17 + len), [1, nh, 1, d]);
            let qg = Tensor::<2>::from_data(
                TensorData::new(data(nh * 2 * d, 19 + len), [1, nh * 2 * d]),
                &dev,
            );
            let signs: Vec<f32> = (0..nh * d)
                .map(|i| if (i * 37 + len) % 3 == 0 { -1.0 } else { 1.0 })
                .collect();
            let signs = Tensor::<1>::from_data(TensorData::new(signs, [nh * d]), &dev);
            let epi = GateHadamardEpilogue {
                gate: qg.clone(),
                g_stride: 2 * d,
                g_off: d,
                signs: Some(signs.clone()),
                block,
            };
            let k = super::FlashCubeAttention;
            let mask = MaskSpec::causal();
            let Some((g1, x1)) = k
                .forward_paged_gate_hadamard(&params, &mask, q.clone(), &kv, len - 1, &epi, &ctx)
                .unwrap()
            else {
                return;
            };
            let (g2, x2) = k
                .forward_paged_gate_hadamard(&params, &mask, q.clone(), &dkv, len - 1, &epi, &ctx)
                .unwrap()
                .unwrap();
            let od = k
                .forward_paged(&params, &mask, q.clone(), &dkv, len - 1, &ctx)
                .unwrap();
            let o = k
                .forward_paged(&params, &mask, q, &kv, len - 1, &ctx)
                .unwrap();
            let h4 = |t: Tensor<4>| konyok_ops::tensor::to_host(t).unwrap();
            assert_eq!(h4(od), h4(o.clone()), "device table, len {len}");
            let attn = o.swap_dims(1, 2).reshape([1, nh * d]);
            let h = konyok_ops::tensor::HadamardArgs {
                block,
                signs: Some(signs),
                perm: None,
                half: false,
                skip_normed: false,
            };
            let (g0, x0) = konyok_ops::tensor::gate_hadamard(&attn, &qg, d, 2 * d, d, &h)
                .unwrap()
                .unwrap();
            let host = |t: Tensor<2>| konyok_ops::tensor::to_host(t).unwrap();
            assert_eq!(
                host(g2),
                host(g0.clone()),
                "gated (device table), len {len}"
            );
            assert_eq!(
                host(x2),
                host(x0.clone()),
                "transformed (device table), len {len}"
            );
            assert_eq!(host(g1), host(g0), "gated, len {len}");
            assert_eq!(host(x1), host(x0), "transformed, len {len}");
        }
    }

    /// The cooperative-matrix prefill kernel (`flash_mma_kernel`, f16 Q / P) against the vec
    /// kernel (f32) on qwen35's attention shape (16 q heads, 2 kv heads, d 256), paged f16 and
    /// f32 pools with a reversed block table, prompts of 16..512 tokens behind 0..1500 cached
    /// ones (key splits included). Device `KONYOK_ATTN_PAIR_DEVICE` (on cube-cpu the vec
    /// kernel twice).
    #[test]
    fn mma_prefill_matches_vec() {
        use crate::{AttentionKernel, AttnParams, MaskSpec, PagedKv};
        use std::sync::atomic::Ordering;
        let (dev, caps) = pair_device();
        let ctx = konyok_ops::kernel::KernelCtx {
            caps,
            numerics: konyok_ops::numerics::NumericsProfile::F32,
        };
        let (nh, nkv, d, pt) = (16usize, 2usize, 256usize, 64usize);
        let params = AttnParams {
            n_head: nh,
            n_head_kv: nkv,
            head_dim: d,
            scale: 1.0 / 16.0,
        };
        let k = super::FlashCubeAttention;
        let mask = MaskSpec::causal();
        for (sq, past, half) in [
            (16usize, 0usize, true),
            (37, 70, true),
            (100, 600, true),
            (64, 300, false),
            (512, 1500, true),
        ] {
            let len = past + sq;
            let pages = len.div_ceil(pt) + 2;
            let r = |v: Vec<f32>| -> Vec<f32> {
                v.iter().map(|x| half::f16::from_f32(*x).to_f32()).collect()
            };
            let kp = r(data(pages * nkv * pt * d, 11 + len));
            let vp = r(data(pages * nkv * pt * d, 13 + len));
            let t4 = |v: Vec<f32>, dims: [usize; 4]| {
                let t = Tensor::<4>::from_data(TensorData::new(v, dims), &dev);
                if half {
                    t.cast(burn::tensor::DType::F16)
                } else {
                    t
                }
            };
            let mut table: Vec<u32> = (0..pages as u32).collect();
            table.reverse();
            let kv = PagedKv {
                device_table: None,
                page_tokens: pt,
                len,
                block_table: table,
                k_pool: t4(kp, [pages, nkv, pt, d]),
                v_pool: t4(vp, [pages, nkv, pt, d]),
            };
            let q = Tensor::<4>::from_data(
                TensorData::new(data(nh * sq * d, 17 + len), [1, nh, sq, d]),
                &dev,
            );
            super::MMA_FORCE.store(1, Ordering::Relaxed);
            let o0 = k
                .forward_paged(&params, &mask, q.clone(), &kv, past, &ctx)
                .unwrap();
            super::MMA_FORCE.store(2, Ordering::Relaxed);
            let o1 = k.forward_paged(&params, &mask, q, &kv, past, &ctx).unwrap();
            super::MMA_FORCE.store(0, Ordering::Relaxed);
            let a = konyok_ops::tensor::to_host(o0).unwrap();
            let b = konyok_ops::tensor::to_host(o1).unwrap();
            let worst = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            let big = a.iter().map(|x| x.abs()).fold(0f32, f32::max);
            eprintln!(
                "mma vs vec: sq {sq} past {past} half {half}: max |d| {worst:.3e} (max |o| {big:.3})"
            );
            assert!(worst <= 2e-2 * big.max(1.0), "sq {sq} past {past}: {worst}");
        }
    }

    /// The vec kernel on f16 pools and on f32 pools holding the same f16-rounded values: the f16
    /// instantiation only widens its loads, so the outputs must be bit-identical (prefill and
    /// decode shapes, key splits, qwen35's attention shape). Device `KONYOK_ATTN_PAIR_DEVICE`.
    #[test]
    fn vec_f16_pool_equals_f32_pool() {
        use crate::{AttentionKernel, AttnParams, MaskSpec, PagedKv};
        use std::sync::atomic::Ordering;
        let (dev, caps) = pair_device();
        let ctx = konyok_ops::kernel::KernelCtx {
            caps,
            numerics: konyok_ops::numerics::NumericsProfile::F32,
        };
        let (nh, nkv, d, pt) = (16usize, 2usize, 256usize, 64usize);
        let params = AttnParams {
            n_head: nh,
            n_head_kv: nkv,
            head_dim: d,
            scale: 1.0 / 16.0,
        };
        let k = super::FlashCubeAttention;
        let mask = MaskSpec::causal();
        for (sq, past) in [(5usize, 0usize), (1, 5), (1, 3000), (37, 70), (16, 1500)] {
            let len = past + sq;
            let pages = len.div_ceil(pt) + 1;
            let r = |v: Vec<f32>| -> Vec<f32> {
                v.iter().map(|x| half::f16::from_f32(*x).to_f32()).collect()
            };
            let sub = |v: Vec<f32>| -> Vec<f32> {
                v.into_iter()
                    .enumerate()
                    .map(|(i, x)| if i % 7 == 3 { x * 2e-5 } else { x })
                    .collect()
            };
            let kp = r(sub(data(pages * nkv * pt * d, 11 + len)));
            let vp = r(sub(data(pages * nkv * pt * d, 13 + len)));
            let run = |half: bool| {
                let t4 = |v: Vec<f32>| {
                    let t = Tensor::<4>::from_data(TensorData::new(v, [pages, nkv, pt, d]), &dev);
                    if half {
                        t.cast(burn::tensor::DType::F16)
                    } else {
                        t
                    }
                };
                let kv = PagedKv {
                    device_table: None,
                    page_tokens: pt,
                    len,
                    block_table: (0..pages as u32).collect(),
                    k_pool: t4(kp.clone()),
                    v_pool: t4(vp.clone()),
                };
                let q = Tensor::<4>::from_data(
                    TensorData::new(data(nh * sq * d, 17 + len), [1, nh, sq, d]),
                    &dev,
                );
                super::MMA_FORCE.store(1, Ordering::Relaxed);
                let o = k.forward_paged(&params, &mask, q, &kv, past, &ctx).unwrap();
                super::MMA_FORCE.store(0, Ordering::Relaxed);
                konyok_ops::tensor::to_host(o).unwrap()
            };
            let (a, b) = crate::msl_fa_dec::with_dec(false, || (run(true), run(false)));
            let diff = a
                .iter()
                .zip(&b)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            let worst = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            eprintln!(
                "vec f16 vs f32 pool: sq {sq} past {past}: {diff} of {} differ, max |d| {worst:.3e}",
                a.len()
            );
            assert_eq!(diff, 0, "sq {sq} past {past}");
        }
    }

    /// F16 storage on the device keeps f16 subnormals: the device cast f32 → f16 → f32 and
    /// `konyok_ops::tensor::kv_store` into an f16 pool against the host's `half` rounding, bit for
    /// bit. The f32 pool is only reported: on Linux x86_64 + Vulkan (AMD) RADV (2026-12-04)
    /// `kv_store` into an f32 pool stored the values unrounded (4063 of 4096 differ from the
    /// f16 rounding, the in-kernel f32 → f16 → f32 round trip of `round_store` does not survive
    /// compilation), so `KONYOK_KV_POOL=f32` holds f32 KV, not f16 values in f32. Device
    /// `KONYOK_ATTN_PAIR_DEVICE`.
    #[test]
    fn f16_storage_keeps_subnormals() {
        let (dev, _) = pair_device();
        let (h, n, d) = (2usize, 8usize, 256usize);
        let x: Vec<f32> = data(h * n * d, 5)
            .into_iter()
            .enumerate()
            .map(|(i, v)| if i % 3 == 0 { v * 3e-5 } else { v })
            .collect();
        let want: Vec<f32> = x.iter().map(|v| half::f16::from_f32(*v).to_f32()).collect();
        let nsub = want
            .iter()
            .filter(|v| **v != 0.0 && v.abs() < 6.1e-5)
            .count();
        let cmp = |name: &str, got: Vec<f32>| {
            let bad = got
                .iter()
                .zip(&want)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let zeroed = got
                .iter()
                .zip(&want)
                .filter(|(a, b)| **a == 0.0 && **b != 0.0)
                .count();
            eprintln!(
                "{name}: {bad} of {} differ from host rounding ({zeroed} flushed to 0; {nsub} subnormals)",
                got.len()
            );
            bad
        };
        let t = Tensor::<3>::from_data(TensorData::new(x.clone(), [h, n, d]), &dev);
        let c = cmp(
            "device cast",
            konyok_ops::tensor::to_host(
                t.clone()
                    .cast(burn::tensor::DType::F16)
                    .cast(burn::tensor::DType::F32),
            )
            .unwrap(),
        );
        let mut bad = c;
        for half in [false, true] {
            let z = Tensor::<4>::zeros([1, h, 16, d], &dev);
            let z = if half {
                z.cast(burn::tensor::DType::F16)
            } else {
                z
            };
            let Some((kp, _)) =
                konyok_ops::tensor::kv_store(&t, &t, &z, &z, 0, n, 0, 0, konyok_core::DType::F16)
                    .unwrap()
            else {
                return;
            };
            let got = konyok_ops::tensor::to_host(
                kp.cast(burn::tensor::DType::F32)
                    .narrow(2, 0, n)
                    .reshape([h, n, d]),
            )
            .unwrap();
            let b = cmp(
                if half {
                    "kv_store f16 pool"
                } else {
                    "kv_store f32 pool (reported only)"
                },
                got,
            );
            if half {
                bad += b;
            }
        }
        assert_eq!(bad, 0);
    }

    /// q and k in one `norm_rope2_kernel` launch are bit-identical to one launch each (qwen35
    /// layout: q interleaved with its gate). Device `KONYOK_ATTN_PAIR_DEVICE`.
    #[test]
    fn norm_rope_pair_equals_two_launches() {
        let (dev, _) = pair_device();
        let p = RopeParams::qwen35(64, 1.0e7, [11, 11, 10, 0]);
        let (hd, nh, nkv) = (256usize, 3usize, 2usize);
        let (tokens, rows, pos0) = (2usize, 1..2usize, 41usize);
        let qg = data(tokens * nh * 2 * hd, 5);
        let k = data(tokens * nkv * hd, 9);
        let wq: Vec<f32> = data(hd, 3).iter().map(|v| v * 0.3 + 1.0).collect();
        let wk: Vec<f32> = data(hd, 4).iter().map(|v| v * 0.2 + 1.0).collect();
        let t2 = |v: &[f32], c: usize| {
            Tensor::<2>::from_data(TensorData::new(v.to_vec(), [tokens, c]), &dev)
        };
        let t1 = |v: &[f32]| Tensor::<1>::from_data(TensorData::new(v.to_vec(), [hd]), &dev);
        let (qt, kt, wqt, wkt) = (t2(&qg, nh * 2 * hd), t2(&k, nkv * hd), t1(&wq), t1(&wk));
        let lq = HeadLayout {
            heads: nh,
            head_dim: hd,
            head_stride: 2 * hd,
            head_off: 0,
        };
        let lk = HeadLayout {
            heads: nkv,
            head_dim: hd,
            head_stride: hd,
            head_off: 0,
        };
        let conv = FreqConvention::Ggml;
        let one = |s: &Tensor<2>, l, w: &Tensor<1>| {
            rope::norm_rope_heads(&p, conv, s, l, rows.clone(), pos0, w, 1e-6)
                .unwrap()
                .unwrap()
        };
        let (q1, k1) = (one(&qt, lq, &wqt), one(&kt, lk, &wkt));
        let (q2, k2) = rope::norm_rope_heads_pair(
            &p,
            conv,
            (&qt, lq, &wqt),
            (&kt, lk, &wkt),
            rows.clone(),
            pos0,
            1e-6,
        )
        .unwrap()
        .expect("pair kernel on a cube device");
        let h = |t: Tensor<4>| konyok_ops::tensor::to_host(t).unwrap();
        assert_eq!(h(q2), h(q1), "q");
        assert_eq!(h(k2), h(k1), "k");
    }

    /// A flat `v` is refused before the launch: the pools stay as they were.
    #[test]
    fn rope_kv_store_refuses_flat_values() {
        use super::{CubeBackend, norm_rope2_kv_into};
        use burn::tensor::Int;
        let (dev, _) = pair_device();
        let (heads, tokens, d, pages, pt) = (2usize, 3usize, 8usize, 2usize, 4usize);
        let flat = |n: usize, x: f32| {
            Tensor::<1>::full([n], x, &dev).try_into_primitive::<CubeBackend>().unwrap()
        };
        let n = heads * tokens * d;
        let pool = Tensor::<4>::full([pages, heads, pt, d], 7.5, &dev);
        let p = pool.clone().try_into_primitive::<CubeBackend>().unwrap();
        let (src, w, angles, out, v) = (flat(n, 1.0), flat(d, 1.0), flat(n, 1.0), flat(n, 0.0), flat(n, 1.0));
        let step = Tensor::<1, Int>::zeros([4], &dev).try_into_primitive::<CubeBackend>().unwrap();
        let i = [heads * d, d, 0, 0, tokens, 0, d / 2, heads, d];
        let got = norm_rope2_kv_into(
            [&src, &w, &src, &w, &angles, &angles, &v, &step, &step],
            [&out, &out, &p, &p],
            [i, i],
            1e-6,
            [1, 0, 0, pt, d, d],
            [false; 4],
        );
        assert!(matches!(got, Err(konyok_core::Error::InvalidInput(_))), "{got:?}");
        let left = konyok_ops::tensor::to_host(pool).unwrap();
        assert_eq!(left, vec![7.5; pages * heads * pt * d]);
    }

    /// The pair kernel with the KV append (`norm_rope2_kv_kernel`) writes the same q, k and the
    /// same pool rows (F16 and F32 storage) as the pair launch followed by `kv_store` on k and a
    /// strided v view. Device `KONYOK_ATTN_PAIR_DEVICE`.
    #[test]
    fn norm_rope_pair_kv_equals_pair_and_store() {
        let (dev, _) = pair_device();
        let p = RopeParams::qwen35(64, 1.0e7, [11, 11, 10, 0]);
        let (hd, nh, nkv) = (256usize, 3usize, 2usize);
        let (tokens, rows, pos0) = (2usize, 1..2usize, 41usize);
        let qg = data(tokens * nh * 2 * hd, 5);
        let k = data(tokens * nkv * hd, 9);
        let v = data(tokens * nkv * hd, 13);
        let wq: Vec<f32> = data(hd, 3).iter().map(|v| v * 0.3 + 1.0).collect();
        let wk: Vec<f32> = data(hd, 4).iter().map(|v| v * 0.2 + 1.0).collect();
        let t2 = |v: &[f32], c: usize| {
            Tensor::<2>::from_data(TensorData::new(v.to_vec(), [tokens, c]), &dev)
        };
        let t1 = |v: &[f32]| Tensor::<1>::from_data(TensorData::new(v.to_vec(), [hd]), &dev);
        let (qt, kt, wqt, wkt) = (t2(&qg, nh * 2 * hd), t2(&k, nkv * hd), t1(&wq), t1(&wk));
        let vt = t2(&v, nkv * hd)
            .reshape([tokens, nkv, hd])
            .slice([rows.clone(), 0..nkv, 0..hd])
            .swap_dims(0, 1);
        let lq = HeadLayout {
            heads: nh,
            head_dim: hd,
            head_stride: 2 * hd,
            head_off: 0,
        };
        let lk = HeadLayout {
            heads: nkv,
            head_dim: hd,
            head_stride: hd,
            head_off: 0,
        };
        let conv = FreqConvention::Ggml;
        let h4 = |t: Tensor<4>| konyok_ops::tensor::to_host(t).unwrap();
        let (pages, pt, page, row) = (3usize, 8usize, 1usize, 5usize);
        for (dtype, half_pool) in [
            (konyok_core::DType::F16, false),
            (konyok_core::DType::F16, true),
            (konyok_core::DType::F32, false),
        ] {
            let pool = |seed| {
                let t = Tensor::<4>::from_data(
                    TensorData::new(data(pages * nkv * pt * hd, seed), [pages, nkv, pt, hd]),
                    &dev,
                );
                if half_pool {
                    t.cast(burn::tensor::DType::F16)
                } else {
                    t
                }
            };
            let (kp1, vp1) = (pool(21), pool(22));
            let (q1, k1) = rope::norm_rope_heads_pair(
                &p,
                conv,
                (&qt, lq, &wqt),
                (&kt, lk, &wkt),
                rows.clone(),
                pos0,
                1e-6,
            )
            .unwrap()
            .expect("pair kernel on a cube device");
            let k1h = k1.clone().reshape([nkv, 1, hd]);
            let (kp1, vp1) =
                konyok_ops::tensor::kv_store(&k1h, &vt, &kp1, &vp1, 0, 1, page, row, dtype)
                    .unwrap()
                    .expect("kv_store on a cube device");
            let (kp2, vp2) = (pool(21), pool(22));
            let (q2, k2, kp2, vp2) = rope::norm_rope_heads_pair_kv(
                &p,
                conv,
                (&qt, lq, &wqt),
                (&kt, lk, &wkt),
                rows.clone(),
                pos0,
                1e-6,
                &vt,
                (&kp2, &vp2),
                page,
                row,
                dtype,
                None,
            )
            .unwrap()
            .expect("pair + kv kernel on a cube device");
            assert_eq!(h4(q2), h4(q1), "q {dtype:?}");
            assert_eq!(h4(k2), h4(k1), "k {dtype:?}");
            assert_eq!(
                kp2.dtype(),
                if half_pool {
                    burn::tensor::DType::F16
                } else {
                    burn::tensor::DType::F32
                }
            );
            assert_eq!(h4(kp2), h4(kp1), "k pool {dtype:?} half {half_pool}");
            assert_eq!(h4(vp2), h4(vp1), "v pool {dtype:?} half {half_pool}");
        }
    }

    /// The pair + KV kernel in an active one-token decode step (`konyok_ops::step`): the position
    /// (rope angles), the row and, through the device block table, the page come from the device
    /// (the host page argument is deliberately wrong), and q, k and the pools equal the eager
    /// launch at the right page. A recorded step therefore replays at every position.
    #[test]
    fn norm_rope_pair_kv_reads_the_step_on_the_device() {
        let (dev, _) = pair_device();
        let p = RopeParams::qwen35(64, 1.0e7, [11, 11, 10, 0]);
        let (hd, nh, nkv) = (256usize, 3usize, 2usize);
        let (pages, pt) = (3usize, 8usize);
        let (pos, page, row) = (13usize, 2usize, 5usize);
        let table = Tensor::<1, burn::tensor::Int>::from_data(
            TensorData::new(vec![0i32, 2, 1, 0], [4]),
            &dev,
        );
        let qg = data(nh * 2 * hd, 5);
        let k = data(nkv * hd, 9);
        let v = data(nkv * hd, 13);
        let wq: Vec<f32> = data(hd, 3).iter().map(|v| v * 0.3 + 1.0).collect();
        let wk: Vec<f32> = data(hd, 4).iter().map(|v| v * 0.2 + 1.0).collect();
        let t2 =
            |v: &[f32], c: usize| Tensor::<2>::from_data(TensorData::new(v.to_vec(), [1, c]), &dev);
        let t1 = |v: &[f32]| Tensor::<1>::from_data(TensorData::new(v.to_vec(), [hd]), &dev);
        let (qt, kt, wqt, wkt) = (t2(&qg, nh * 2 * hd), t2(&k, nkv * hd), t1(&wq), t1(&wk));
        let vt = t2(&v, nkv * hd).reshape([1, nkv, hd]).swap_dims(0, 1);
        let lq = HeadLayout {
            heads: nh,
            head_dim: hd,
            head_stride: 2 * hd,
            head_off: 0,
        };
        let lk = HeadLayout {
            heads: nkv,
            head_dim: hd,
            head_stride: hd,
            head_off: 0,
        };
        let conv = FreqConvention::Ggml;
        let h4 = |t: Tensor<4>| konyok_ops::tensor::to_host(t).unwrap();
        let pool = |seed| {
            Tensor::<4>::from_data(
                TensorData::new(data(pages * nkv * pt * hd, seed), [pages, nkv, pt, hd]),
                &dev,
            )
        };
        for dtype in [konyok_core::DType::F16, konyok_core::DType::F32] {
            let run = |host_page: usize, step: bool| {
                if step {
                    konyok_ops::step::force_all_devices(true);
                    assert!(konyok_ops::step::begin(&dev, pos));
                }
                let (kp, vp) = (pool(21), pool(22));
                let got = rope::norm_rope_heads_pair_kv(
                    &p,
                    conv,
                    (&qt, lq, &wqt),
                    (&kt, lk, &wkt),
                    0..1,
                    pos,
                    1e-6,
                    &vt,
                    (&kp, &vp),
                    host_page,
                    row,
                    dtype,
                    Some(&table),
                )
                .unwrap()
                .expect("pair + kv kernel on a cube device");
                if step {
                    konyok_ops::step::end();
                    konyok_ops::step::force_all_devices(false);
                }
                got
            };
            let (q1, k1, kp1, vp1) = run(page, false);
            let (q2, k2, kp2, vp2) = run(0, true);
            assert_eq!(h4(q2), h4(q1), "q {dtype:?}");
            assert_eq!(h4(k2), h4(k1), "k {dtype:?}");
            assert_eq!(h4(kp2), h4(kp1), "k pool {dtype:?}");
            assert_eq!(h4(vp2), h4(vp1), "v pool {dtype:?}");
        }
    }

    /// 65537 tokens × 1 head: a prime cube count above 65535 (no exact x·y split) runs on the
    /// padded grid, the spare cube stopped by the kernel's guard; every row still matches. Metal.
    #[test]
    fn gpu_norm_rope_over_a_prime_cube_count() {
        let Ok(dev) = konyok_backend::open(&"metal:0".parse().unwrap()) else {
            return;
        };
        let p = RopeParams::modernbert(64, 10_000.0);
        let (hd, tokens, pos0) = (64usize, 65_537usize, 3usize);
        assert!(konyok_backend::exact_grid_split(tokens).is_none());
        let src = data(tokens * hd, 7);
        let w: Vec<f32> = data(hd, 3).iter().map(|v| v * 0.3 + 1.0).collect();
        let st = Tensor::<2>::from_data(TensorData::new(src.clone(), [tokens, hd]), &dev);
        let wt = Tensor::<1>::from_data(TensorData::new(w.clone(), [hd]), &dev);
        let layout = HeadLayout {
            heads: 1,
            head_dim: hd,
            head_stride: hd,
            head_off: 0,
        };
        let got = rope::norm_rope_heads(
            &p,
            FreqConvention::Ggml,
            &st,
            layout,
            0..tokens,
            pos0,
            &wt,
            1e-6,
        )
        .unwrap()
        .expect("fused on a cube device");
        let got = konyok_ops::tensor::to_host(got).unwrap();
        assert_eq!(got.len(), tokens * hd);
        let mut y = vec![0.0f32; hd];
        for j in 0..tokens {
            konyok_ops::reference::rms_norm(&src[j * hd..(j + 1) * hd], &w, 1e-6, &mut y).unwrap();
            rope::rope_ref(
                &p,
                FreqConvention::Ggml,
                rope::text_pos((pos0 + j) as i64),
                &mut y,
            )
            .unwrap();
            for (i, (a, b)) in got[j * hd..(j + 1) * hd].iter().zip(&y).enumerate() {
                assert!(
                    (a - b).abs() <= 2e-4 * b.abs().max(1.0),
                    "row {j} [{i}]: {a} vs {b}"
                );
            }
        }
    }

    /// The fused q/k path (norm + rope, read in place, head-major out) equals the composition:
    /// rms_norm (reference) then `rope_ref` on each head, at text positions `pos0 + j`.
    #[test]
    fn fused_norm_rope_matches_norm_then_rope() {
        let (dev, _) = pair_device();
        let kinds = [
            (RopeParams::qwen35(64, 1.0e7, [11, 11, 10, 0]), 256usize),
            (RopeParams::modernbert(64, 10_000.0), 64),
            (
                RopeParams {
                    kind: RopeKind::Normal,
                    n_rot: 32,
                    theta: 10_000.0,
                    freq_scale: 1.0,
                },
                48,
            ),
        ];
        for (ki, (p, hd)) in kinds.into_iter().enumerate() {
            let layouts = [(2usize, 2 * hd, hd), (2, hd, 0), (1, 2 * hd, 0)];
            {
                let (heads, stride, off) = layouts[ki];
                let (tokens, rows, pos0) = (4usize, 1..3usize, 37usize);
                let rs = heads * stride;
                let src = data(tokens * rs, hd + off);
                let w: Vec<f32> = data(hd, 3).iter().map(|v| v * 0.3 + 1.0).collect();
                let st = Tensor::<2>::from_data(TensorData::new(src.clone(), [tokens, rs]), &dev);
                let wt = Tensor::<1>::from_data(TensorData::new(w.clone(), [hd]), &dev);
                let layout = HeadLayout {
                    heads,
                    head_dim: hd,
                    head_stride: stride,
                    head_off: off,
                };
                let got = rope::norm_rope_heads(
                    &p,
                    FreqConvention::Ggml,
                    &st,
                    layout,
                    rows.clone(),
                    pos0,
                    &wt,
                    1e-6,
                )
                .unwrap()
                .expect("fused on a cube device");
                let n = rows.len();
                assert_eq!(got.dims(), [1, heads, n, hd]);
                let got = konyok_ops::tensor::to_host(got).unwrap();
                for h in 0..heads {
                    for j in 0..n {
                        let at = (rows.start + j) * rs + h * stride + off;
                        let mut y = vec![0.0f32; hd];
                        konyok_ops::reference::rms_norm(&src[at..at + hd], &w, 1e-6, &mut y)
                            .unwrap();
                        rope::rope_ref(
                            &p,
                            FreqConvention::Ggml,
                            rope::text_pos((pos0 + j) as i64),
                            &mut y,
                        )
                        .unwrap();
                        let g = &got[(h * n + j) * hd..(h * n + j + 1) * hd];
                        for (i, (a, b)) in g.iter().zip(&y).enumerate() {
                            assert!(
                                (a - b).abs() <= 1e-5 * b.abs().max(1.0),
                                "{:?} h {h} j {j} [{i}]: {a} vs {b}",
                                p.kind
                            );
                        }
                    }
                }
            }
        }
        let p = RopeParams::modernbert(64, 10_000.0);
        let (c, _) = rope::device_table(&p, FreqConvention::Hf, 5000, &dev).unwrap();
        assert_eq!(c.dims(), [8192 * 32]);
    }

    /// The KV rotation of `x` on the host in the kernel's f32 operations and order (see
    /// [`super::kernel::kv_rot_kernel`]): the per-run FWHT passes, `· 1/sqrt(n)`, q8_0 with C
    /// `roundf` and f16 rounding, the FWHT again with `back`.
    fn kv_rot_host(x: &[f32], n: usize, quant: bool, back: bool) -> Vec<f32> {
        let sc = 1.0 / (n as f32).sqrt();
        let transform = |v: &mut [f32]| {
            for run in v.chunks_mut(n) {
                let mut s = 1;
                while s < n {
                    for p in 0..n / 2 {
                        let i = (p / s) * 2 * s + p % s;
                        let (a, b) = (run[i], run[i + s]);
                        run[i] = a + b;
                        run[i + s] = a - b;
                    }
                    s *= 2;
                }
            }
        };
        let mut y = x.to_vec();
        transform(&mut y);
        if !quant {
            return y.into_iter().map(|v| v * sc).collect();
        }
        let to_half = |v: f32| half::f16::from_f32(v).to_f32();
        for block in y.chunks_mut(32) {
            let v: Vec<f32> = block.iter().map(|&a| a * sc).collect();
            let max_abs = v.iter().fold(0.0f32, |m, a| m.max(a.abs()));
            let d = max_abs / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let dh = to_half(d);
            for (o, a) in block.iter_mut().zip(v) {
                *o = to_half((a * id).round() * dh);
            }
        }
        if back {
            transform(&mut y);
            y.iter_mut().for_each(|v| *v *= sc);
        }
        y
    }

    /// [`super::kv_rotate_q8`] on `metal:0` (skipped where it does not open: the rotation is
    /// Metal-only) writes the bits of [`kv_rot_host`] for every run length, a partial last cube
    /// and 32-value blocks of very different scales.
    #[test]
    fn kv_rotate_q8_matches_host_bits() {
        let Ok((dev, _)) = konyok_backend::open_with_caps(&"metal:0".parse().unwrap()) else {
            return;
        };
        let mut fails = 0;
        for n in [32usize, 64, 128, 256, 512, 1024, 2048] {
            for (quant, back) in [(false, false), (true, false), (true, true)] {
                for len in [n, 2048 * 3 + n] {
                    let x: Vec<f32> = data(len, n + len)
                        .into_iter()
                        .enumerate()
                        .map(|(i, v)| v * (0.01 + ((i / 32) % 13) as f32 * 0.731))
                        .collect();
                    let t = Tensor::<1>::from_data(TensorData::new(x.clone(), [len]), &dev);
                    let got = super::kv_rotate_q8(t, n, quant, back).unwrap();
                    let got: Vec<u32> = konyok_ops::tensor::to_host(got)
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect();
                    let want: Vec<u32> = kv_rot_host(&x, n, quant, back)
                        .into_iter()
                        .map(f32::to_bits)
                        .collect();
                    let bad = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                    if bad > 0 {
                        eprintln!("n {n} quant {quant} back {back} len {len}: {bad} differ");
                    }
                    fails += bad;
                }
            }
        }
        assert_eq!(fails, 0);
    }

    #[test]
    fn flash_extents_rejects_short_buffers() {
        let dims = [4, 2, 3, 2, 8, 5, 0, 40, 16];
        let exact = [
            2 * 4 * 3 * 16,
            2 * 2 * 8 * 16,
            2 * 2 * 8 * 16,
            2 * 5,
            2 * 3 * 2,
        ];
        assert!(super::flash_extents(exact, dims, 2).is_ok());
        for i in 0..exact.len() {
            let mut short = exact;
            short[i] -= 1;
            let e = super::flash_extents(short, dims, 2).unwrap_err();
            assert_eq!(e.kind(), konyok_core::ErrorKind::InvalidInput, "{i}: {e}");
        }
        let huge = [u32::MAX, 2, u32::MAX, 2, 8, 5, 0, 40, u32::MAX];
        assert!(super::flash_extents([usize::MAX - 1; 5], huge, usize::MAX).is_err());
    }

    #[cfg(target_os = "macos")]
    fn wave(key: usize, salt: usize) -> f32 {
        let hash = (key as u64 * 2_654_435_761 + salt as u64 * 40_503) % 65_521;
        (hash as f32) / 32_760.0 - 1.0
    }

    /// The f64 host attention of one decode query per head over `len` paged keys (page
    /// `token / page_tokens` = pool page, the GQA group's kv head).
    #[cfg(target_os = "macos")]
    fn decode_reference(
        query: &[f32],
        keys: &[f32],
        values: &[f32],
        (heads, kv_heads, head_dim, page_tokens): (usize, usize, usize, usize),
        len: usize,
    ) -> Vec<f64> {
        let group = heads / kv_heads;
        let scale = 1.0 / (head_dim as f64).sqrt();
        let row = |token: usize, kv_head: usize| {
            ((token / page_tokens) * kv_heads + kv_head) * page_tokens * head_dim
                + (token % page_tokens) * head_dim
        };
        let mut out = vec![0f64; heads * head_dim];
        for head in 0..heads {
            let kv_head = head / group;
            let query_row = &query[head * head_dim..(head + 1) * head_dim];
            let scores: Vec<f64> = (0..len)
                .map(|token| {
                    let at = row(token, kv_head);
                    (0..head_dim)
                        .map(|dim| f64::from(query_row[dim]) * f64::from(keys[at + dim]))
                        .sum::<f64>()
                        * scale
                })
                .collect();
            let top = scores.iter().copied().fold(f64::MIN, f64::max);
            let weights: Vec<f64> = scores.iter().map(|score| (score - top).exp()).collect();
            let total: f64 = weights.iter().sum();
            for (token, weight) in weights.iter().enumerate() {
                let at = row(token, kv_head);
                for dim in 0..head_dim {
                    out[head * head_dim + dim] += weight * f64::from(values[at + dim]) / total;
                }
            }
        }
        out
    }

    /// Metal conformance of the split plan: one decode query through the vec kernel on `metal:0`
    /// at 8192 and 32768 keys under each split mode (`legacy`, `auto`, a count), against the f64
    /// host attention within 2e-5, once with the split picked on the host and once on the device
    /// from the step buffer (`dev_splits`, as a replayed decode step picks it), which must give
    /// the same bits. Fails where no Metal device opened or the shape does not take the vec kernel;
    /// built on macOS only, the other lanes have no Metal.
    #[cfg(target_os = "macos")]
    #[test]
    fn split_plan_conformance_metal_kv_short_and_long() {
        use crate::split_plan::{self, SplitMode};
        use crate::{AttentionKernel, AttnParams, MaskSpec, PagedKv};
        use burn::tensor::{Tensor, TensorData};
        let opened = konyok_backend::open_with_caps(&"metal:0".parse().unwrap());
        assert!(
            opened.is_ok(),
            "the split plan conformance test needs metal:0"
        );
        let (dev, caps) = opened.unwrap();
        let ctx = konyok_ops::kernel::KernelCtx {
            caps,
            numerics: konyok_ops::numerics::NumericsProfile::F32,
        };
        let (heads, kv_heads, head_dim, page_tokens) = (32usize, 8usize, 128usize, 16usize);
        let params = AttnParams {
            n_head: heads,
            n_head_kv: kv_heads,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
        };
        let client = Tensor::<1>::from_data(TensorData::new(vec![0f32], [1]), &dev)
            .try_into_primitive::<super::CubeBackend>()
            .ok()
            .map(|tensor| tensor.client);
        assert!(client.is_some(), "metal:0 is a cube device");
        let client = client.unwrap();
        assert!(super::vec_plan(&client, head_dim, heads / kv_heads).is_some());
        assert!(!crate::msl_fa_dec::applies(
            &client,
            1,
            head_dim,
            heads / kv_heads,
            false
        ));
        assert!(!crate::msl_fa::applies(
            &client,
            1,
            head_dim,
            heads / kv_heads,
            page_tokens
        ));
        for len in [8192usize, 32768] {
            let pages = len / page_tokens;
            let pool_len = pages * kv_heads * page_tokens * head_dim;
            let keys: Vec<f32> = (0..pool_len).map(|index| wave(index, 11)).collect();
            let values: Vec<f32> = (0..pool_len).map(|index| wave(index, 13)).collect();
            let query: Vec<f32> = (0..heads * head_dim).map(|index| wave(index, 17)).collect();
            let pool = |data: &[f32]| {
                Tensor::<4>::from_data(
                    TensorData::new(data.to_vec(), [pages, kv_heads, page_tokens, head_dim]),
                    &dev,
                )
            };
            let kv = PagedKv {
                device_table: None,
                page_tokens,
                len,
                block_table: (0..pages as u32).collect(),
                k_pool: pool(&keys),
                v_pool: pool(&values),
            };
            let decode = |step: bool| {
                let query = Tensor::<4>::from_data(
                    TensorData::new(query.clone(), [1, heads, 1, head_dim]),
                    &dev,
                );
                if step {
                    konyok_ops::step::force_all_devices(true);
                    assert!(konyok_ops::step::begin(&dev, len - 1));
                }
                let output = super::FlashCubeAttention
                    .forward_paged(&params, &MaskSpec::causal(), query, &kv, len - 1, &ctx)
                    .unwrap();
                if step {
                    konyok_ops::step::end();
                    konyok_ops::step::force_all_devices(false);
                }
                konyok_ops::tensor::to_host(output.reshape([heads * head_dim])).unwrap()
            };
            let want = decode_reference(
                &query,
                &keys,
                &values,
                (heads, kv_heads, head_dim, page_tokens),
                len,
            );
            for mode in [SplitMode::Legacy, SplitMode::Auto, SplitMode::Exact(7)] {
                let (host, device) = split_plan::with_mode(mode, || (decode(false), decode(true)));
                let worst = host
                    .iter()
                    .zip(&want)
                    .map(|(&got, &want)| (f64::from(got) - want).abs())
                    .fold(0f64, f64::max);
                eprintln!("vec decode kv {len} {mode:?}: max |err| {worst:.3e}");
                assert!(worst < 2e-5, "kv {len} {mode:?}: max |err| {worst:.3e}");
                assert_eq!(
                    device, host,
                    "kv {len} {mode:?}: device split vs host split"
                );
            }
        }
    }
}
