// SPDX-License-Identifier: Apache-2.0

//! Fast-mode decode GEMV for 2-bit affine weights (Q2_0 / PQ2_0, groups a multiple of 32) on
//! 32-lane planes (CUDA): llama.cpp MMVQ-style integer dot products.
//!
//! * The activation rows are quantised ONCE to Q8_1 per 32 values ([`q8_1_quantize_w`], one warp
//!   per block: the codes of `q8_1_quantize_t` in the transposed `dp4a` byte order, f16-rounded
//!   scale, exact code sum) into a per-thread buffer ([`quantize`]), and every GEMV that reads the
//!   same input reuses them (`CubeQMatmul::matmul_many_with` quantises once for all its weights).
//!   The `GgmlCuda` rows GEMV (`kernels::qgemv_rows`, Q8 mode) takes its activations from
//!   [`quantize`] too on 32-lane planes: the same bits, and no launch where the producer published
//!   its codes (bonsai decode on the 3090: 401 quantiser launches per token, 2.17 ms, gone).
//! * [`qgemv_q8f`]: a warp owns `rpw` rows and streams their whole K (or a `1/ksplit` slice of
//!   it, the slices of a row group reduced through shared memory); lane `l` takes the 32-value
//!   chunks `l, l + 32·ksplit, …`: its 8 code bytes per row (two aligned-to-two words out of three
//!   aligned loads), the block scale, and the chunk's activation codes once for all `rpw` rows —
//!   `Σ (c − 1)·q = Σ c·q − Σ q` by 8 `dp4a` over the 2-bit fields `(w >> 2i) & 0x03030303`, then
//!   `acc = fma(d_w·d_a, isum, acc)`; `depth` chunks of loads are in flight before the first
//!   `dp4a`. The partials are summed with `plane_sum`.
//! * [`qgemv_q8s`]: the same sums with the weights staged through shared memory by coalesced
//!   128-bit loads (128-value groups, `k % 1024 == 0`); faster only for the LM head.
//!
//! Measured on the RTX 3090 (bonsai decode, nsys, CUDA graph): 17408×5120 30.1 µs (84 % of
//! 936 GB/s; the f32 `qgemv_uni` 40.1 µs), 5120×17408 30.8 µs (82 %), 12288×5120 22.0 µs (81 %),
//! 10240×5120 18.5 µs (81 %), 6144×5120 12.1 µs (74 %), 5120×6144 13.8 µs (65 %), 1024×5120
//! 4.1 µs (36 %, launch-bound), 248320×5120 394 µs (91 %).
//!
//! Numerics: the activations are rounded to 8 bits per value (one f16-rounded scale per 32): the
//! `GgmlCuda` class, not the F32 one — the F32 / TorchF32 profiles' decode GEMV in fast mode, which
//! is the CUDA default ([`fast_on`]; `KONYOK_GEMV_Q8=0` / `exact` keeps the f32-activation GEMV).
//! Gate (bonsai-10, greedy 32, 2026-12-04): greedy 320/320 identical to the exact path, decode
//! steps' top-1 100 %, top-8 ids identical on 83 %, mean KL over the top-8 3.5e-5, max |Δlogit|
//! 0.17; prefill logits unchanged (the GEMM). `KONYOK_Q8F=rpw,ksplit,depth,wpc[,cubes[,staged]]` fixes
//! the launch shape (benches).
//!
//! On CUDA the integer dots need `vendor/cubecl-llvm`'s hardware `dp4a` (upstream lowers it to a
//! byte polyfill: then this GEMV was no faster than the f32 one).

#![allow(clippy::manual_is_multiple_of)]

use super::kernels::{Xq4, f16_at_sel, f16_bits_to_f32, round_to_f16, roundf_i32};
use super::{grid, u32_of};
use burn::tensor::DType;
use burn_cubecl::tensor::CubeTensor;
use cubecl::prelude::*;
use konyok_backend::kernel_output;
use konyok_backend::{burn_cubecl, cubecl};
use konyok_core::Result;

/// [`super::kernels::q8_1_quantize_t`] with ONE WARP PER 32-VALUE BLOCK (the same codes, scale and
/// code sum): lane `l` reads value `l` (coalesced), the block's `amax` and code sum come from
/// `plane_max` / `plane_sum`, and lanes 0..8 gather word `4h + i` (bytes `q[16h + 4m + i]`, m < 4)
/// with four `plane_shuffle`s. `CUBE_DIM = (32, w)`, PLANE_DIM = 32; block = cube·w + y.
#[cube(launch_unchecked)]
pub fn q8_1_quantize_w(
    x: &Tensor<f32>,
    xq: &mut Tensor<i32>,
    xd: &mut Tensor<f32>,
    xs: &mut Tensor<i32>,
    n_blocks: u32,
) {
    let lane = UNIT_POS_X;
    let blk = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_Y + UNIT_POS_Y) as usize;
    if blk < n_blocks as usize {
        let v = x[blk * 32 + lane as usize];
        let amax = plane_max(f32::abs(v));
        let d = amax / 127.0f32;
        let mut q = 0i32;
        if amax != 0.0 {
            q = roundf_i32(v / d);
        }
        let sum = plane_sum(q);
        let wi = lane % 8;
        let h = wi / 4;
        let i = wi % 4;
        let mut word = 0u32;
        #[unroll]
        for m in 0..4u32 {
            let b = plane_shuffle(q, 16 * h + 4 * m + i);
            word |= (u32::reinterpret(b) & 0xFF) << (8 * m);
        }
        if lane < 8 {
            xq[blk * 8 + lane as usize] = i32::reinterpret(word);
        }
        if lane == 0 {
            xd[blk] = round_to_f16(d);
            xs[blk] = sum;
        }
    }
}

/// See the module docs. `out[t·rows + r] = Σ_k w[r, k]·x̂[t, k]` with x̂ the Q8_1 activations.
///
/// Launched unchecked: `k % 32 == 0`, `group % 32 == 0`; `CUBE_DIM = (32, wpc)` with
/// `wpc % ksplit == 0` and PLANE_DIM = 32; rows past `rows` read row `rows − 1` (uniform per warp)
/// and write nothing.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn qgemv_q8f(
    w: &Tensor<i32>,
    xt4: &Tensor<Xq4>,
    xd: &Tensor<f32>,
    xs: &Tensor<i32>,
    out: &mut Tensor<f32>,
    rows: u32,
    k: u32,
    row_bytes: u32,
    group: u32,
    cblocks: u32,
    #[comptime] tokens: usize,
    #[comptime] rpw: usize,
    #[comptime] ksplit: usize,
    #[comptime] depth: usize,
    #[comptime] wpc: usize,
    #[comptime] hw: bool,
) {
    let lane = UNIT_POS_X as usize;
    let y = UNIT_POS_Y as usize;
    let ncubes = (CUBE_COUNT_X * CUBE_COUNT_Y) as usize;
    let mut cube = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let gpc = comptime![wpc / ksplit];
    while cube < cblocks as usize {
        let g = cube * gpc + y / ksplit;
        let slice = y % ksplit;
        let r0 = g * rpw;
        let rows = rows as usize;
        let rb = row_bytes as usize;
        let sub = (group / 32) as usize;
        let bb = (2 + group / 4) as usize;
        let nch = (k / 32) as usize;
        let nthreads = comptime![32 * ksplit];
        let nacc = comptime![rpw * tokens];
        let mask = 0x0303_0303u32;
        let mut rowb = Array::<usize>::new(rpw);
        #[unroll]
        for rr in 0..rpw {
            let mut r = r0 + rr;
            if r >= rows {
                r = rows - 1;
            }
            rowb[rr] = r * rb;
        }
        let mut acc = Array::<f32>::new(nacc);
        #[unroll]
        for e in 0..nacc {
            acc[e] = 0.0f32;
        }
        let mut c = slice * 32 + lane;
        while c < nch {
            let mut c0 = Array::<u32>::new(comptime![rpw * depth]);
            let mut c1 = Array::<u32>::new(comptime![rpw * depth]);
            let mut dw = Array::<f32>::new(comptime![rpw * depth]);
            #[unroll]
            for d in 0..depth {
                let mut cd = c + d * nthreads;
                if cd >= nch {
                    cd = c;
                }
                let b = cd / sub;
                let cofs = b * bb + 2 + 8 * (cd % sub);
                #[unroll]
                for rr in 0..rpw {
                    let off = rowb[rr] + cofs;
                    let a = off / 4;
                    let x0 = u32::reinterpret(w[a]);
                    let x1 = u32::reinterpret(w[a + 1]);
                    let x2 = u32::reinterpret(w[a + 2]);
                    let mut lo = x0;
                    let mut hi = x1;
                    if off % 4 != 0 {
                        lo = (x0 >> 16) | (x1 << 16);
                        hi = (x1 >> 16) | (x2 << 16);
                    }
                    c0[d * rpw + rr] = lo;
                    c1[d * rpw + rr] = hi;
                    dw[d * rpw + rr] = f16_at_sel(w, rowb[rr] + b * bb, hw);
                }
            }
            #[unroll]
            for d in 0..depth {
                let cd = c + d * nthreads;
                if cd < nch {
                    #[unroll]
                    for t in 0..tokens {
                        let ab = t * nch + cd;
                        let a0 = xt4[2 * ab];
                        let a1 = xt4[2 * ab + 1];
                        let da = xd[ab];
                        let sa = xs[ab];
                        #[unroll]
                        for rr in 0..rpw {
                            let lo = c0[d * rpw + rr];
                            let hi = c1[d * rpw + rr];
                            let mut isum = 0i32 - sa;
                            #[unroll]
                            for i in 0..4usize {
                                let f0 = i32::reinterpret((lo >> (2 * i as u32)) & mask);
                                let f1 = i32::reinterpret((hi >> (2 * i as u32)) & mask);
                                isum = dp4a(f0, a0.extract_dynamic(i), isum);
                                isum = dp4a(f1, a1.extract_dynamic(i), isum);
                            }
                            let e = rr * tokens + t;
                            acc[e] = fma(dw[d * rpw + rr] * da, f32::cast_from(isum), acc[e]);
                        }
                    }
                }
            }
            c += comptime![32 * ksplit * depth];
        }
        #[unroll]
        for e in 0..nacc {
            acc[e] = plane_sum(acc[e]);
        }
        if comptime![ksplit == 1] {
            if lane == 0 {
                #[unroll]
                for rr in 0..rpw {
                    if r0 + rr < rows {
                        #[unroll]
                        for t in 0..tokens {
                            out[t * rows + r0 + rr] = acc[rr * tokens + t];
                        }
                    }
                }
            }
        } else {
            let mut part = Shared::<[f32]>::new_slice(comptime![wpc * rpw * tokens]);
            if lane == 0 {
                #[unroll]
                for e in 0..nacc {
                    part[y * nacc + e] = acc[e];
                }
            }
            sync_cube();
            if slice == 0 && lane < nacc {
                let mut s = part[y * nacc + lane];
                #[unroll]
                for q in 1..ksplit {
                    s += part[(y + q) * nacc + lane];
                }
                let rr = lane / tokens;
                let t = lane % tokens;
                if r0 + rr < rows {
                    out[t * rows + r0 + rr] = s;
                }
            }
            sync_cube();
        }
        cube += ncubes;
    }
}

/// Codes per staged tile of [`qgemv_q8s`]: 8 blocks of 128 values (272 bytes, 17 aligned 128-bit
/// vectors, 32 chunks of 32 values).
pub const TILE_VALUES: usize = 1024;

/// [`qgemv_q8f`] for 128-value groups with `k % 1024 == 0` (bonsai's PQ2_0), weights STAGED: per
/// step a warp reads `depth` tiles of 8 blocks of each of its `rpw` rows with coalesced 128-bit
/// loads (a tile is 272 bytes, 17 aligned vectors: rows are `17·k/1024` vectors), parks them in
/// shared memory, and lane `l` then takes chunk `l` of every tile from there (the same `dp4a` sum
/// as [`qgemv_q8f`]). The K slices of a row group (`ksplit`) take every `ksplit`-th step.
///
/// Launched unchecked: as [`qgemv_q8f`], plus `group == 128`, `k % 1024 == 0` and the weight
/// buffer 16-byte aligned.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, unused_assignments)]
pub fn qgemv_q8s(
    w4: &Tensor<Xq4>,
    xt4: &Tensor<Xq4>,
    xd: &Tensor<f32>,
    xs: &Tensor<i32>,
    out: &mut Tensor<f32>,
    rows: u32,
    k: u32,
    cblocks: u32,
    #[comptime] tokens: usize,
    #[comptime] rpw: usize,
    #[comptime] ksplit: usize,
    #[comptime] depth: usize,
    #[comptime] wpc: usize,
    #[comptime] hw: bool,
) {
    let lane = UNIT_POS_X as usize;
    let y = UNIT_POS_Y as usize;
    let ncubes = (CUBE_COUNT_X * CUBE_COUNT_Y) as usize;
    let mut cube = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let gpc = comptime![wpc / ksplit];
    let nv = comptime![rpw * depth * 17];
    let nld = comptime![(rpw * depth * 17).div_ceil(32)];
    let wstage = comptime![rpw * depth * 68 + 4];
    let mut stage = Shared::<[u32]>::new_slice(comptime![wpc * (rpw * depth * 68 + 4)]);
    let sbase = y * wstage;
    let mut part = Shared::<[f32]>::new_slice(comptime![wpc * rpw * tokens]);
    let rows = rows as usize;
    let ntiles = (k / 1024) as usize;
    let rv = ntiles * 17;
    let nch = (k / 32) as usize;
    let nacc = comptime![rpw * tokens];
    let mask = 0x0303_0303u32;
    let bl = lane / 4;
    let coff = bl * 34 + 2 + 8 * (lane % 4);
    let cw = coff / 4;
    let cmis = coff % 4 != 0;
    let dwrd = (bl * 34) / 4;
    let dsh = ((bl * 34) % 4) as u32 * 8;
    while cube < cblocks as usize {
        let g = cube * gpc + y / ksplit;
        let slice = y % ksplit;
        let r0 = g * rpw;
        let mut rbase = Array::<usize>::new(rpw);
        #[unroll]
        for rr in 0..rpw {
            let mut r = r0 + rr;
            if r >= rows {
                r = rows - 1;
            }
            rbase[rr] = r * rv;
        }
        let mut acc = Array::<f32>::new(nacc);
        #[unroll]
        for e in 0..nacc {
            acc[e] = 0.0f32;
        }
        let mut t0 = slice * depth;
        while t0 < ntiles {
            let mut regs = Array::<Xq4>::new(nld);
            #[unroll]
            for q in 0..nld {
                let v = lane + 32 * q;
                let rr = v / comptime![depth * 17];
                let rem = v % comptime![depth * 17];
                let mut tile = t0 + rem / 17;
                if tile >= ntiles {
                    tile = t0;
                }
                if v < nv {
                    regs[q] = w4[rbase[rr % rpw] + tile * 17 + rem % 17];
                }
            }
            #[unroll]
            for q in 0..nld {
                let v = lane + 32 * q;
                if v < nv {
                    let x = regs[q];
                    #[unroll]
                    for e in 0..4usize {
                        stage[sbase + 4 * v + e] = u32::reinterpret(x.extract(e));
                    }
                }
            }
            sync_plane();
            #[unroll]
            for d in 0..depth {
                let tile = t0 + d;
                if tile < ntiles {
                    let c = tile * 32 + lane;
                    #[unroll]
                    for t in 0..tokens {
                        let ab = t * nch + c;
                        let a0 = xt4[2 * ab];
                        let a1 = xt4[2 * ab + 1];
                        let da = xd[ab];
                        let sa = xs[ab];
                        #[unroll]
                        for rr in 0..rpw {
                            let tb = sbase + (rr * depth + d) * 68;
                            let x0 = stage[tb + cw];
                            let x1 = stage[tb + cw + 1];
                            let mut lo = x0;
                            let mut hi = x1;
                            if cmis {
                                let x2 = stage[tb + cw + 2];
                                lo = (x0 >> 16) | (x1 << 16);
                                hi = (x1 >> 16) | (x2 << 16);
                            }
                            let bits = (stage[tb + dwrd] >> dsh) & 0xFFFF;
                            let mut dw = 0.0f32;
                            if comptime![hw] {
                                dw = f32::cast_from(half::f16::reinterpret(u16::cast_from(bits)));
                            } else {
                                dw = f16_bits_to_f32(bits);
                            }
                            let mut isum = 0i32 - sa;
                            #[unroll]
                            for i in 0..4usize {
                                let f0 = i32::reinterpret((lo >> (2 * i as u32)) & mask);
                                let f1 = i32::reinterpret((hi >> (2 * i as u32)) & mask);
                                isum = dp4a(f0, a0.extract_dynamic(i), isum);
                                isum = dp4a(f1, a1.extract_dynamic(i), isum);
                            }
                            let e = rr * tokens + t;
                            acc[e] = fma(dw * da, f32::cast_from(isum), acc[e]);
                        }
                    }
                }
            }
            sync_plane();
            t0 += comptime![ksplit * depth];
        }
        #[unroll]
        for e in 0..nacc {
            acc[e] = plane_sum(acc[e]);
        }
        if comptime![ksplit == 1] {
            if lane == 0 {
                #[unroll]
                for rr in 0..rpw {
                    if r0 + rr < rows {
                        #[unroll]
                        for t in 0..tokens {
                            out[t * rows + r0 + rr] = acc[rr * tokens + t];
                        }
                    }
                }
            }
        } else {
            if lane == 0 {
                #[unroll]
                for e in 0..nacc {
                    part[y * nacc + e] = acc[e];
                }
            }
            sync_cube();
            if slice == 0 && lane < nacc {
                let mut s = part[y * nacc + lane];
                #[unroll]
                for q in 1..ksplit {
                    s += part[(y + q) * nacc + lane];
                }
                let rr = lane / tokens;
                let t = lane % tokens;
                if r0 + rr < rows {
                    out[t * rows + r0 + rr] = s;
                }
            }
            sync_cube();
        }
        cube += ncubes;
    }
}

/// Launch shape of [`qgemv_q8f`]: `rpw` rows per warp, `ksplit` warps per row group (K slices),
/// `depth` chunks per lane in flight, `wpc` warps per cube.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q8fShape {
    pub rpw: usize,
    pub ksplit: usize,
    pub depth: usize,
    pub wpc: usize,
    /// Grid cap in cubes (0: one cube per row block; else a persistent grid of this many).
    pub cubes: usize,
    /// [`qgemv_q8s`] (staged 128-bit loads) where it applies.
    pub staged: bool,
}

impl Q8fShape {
    pub fn parse(v: &str) -> Option<Q8fShape> {
        let n: Vec<usize> = v.split(',').filter_map(|p| p.trim().parse().ok()).collect();
        let s = Q8fShape {
            rpw: *n.first()?,
            ksplit: *n.get(1)?,
            depth: *n.get(2)?,
            wpc: *n.get(3)?,
            cubes: n.get(4).copied().unwrap_or(0),
            staged: n.get(5).copied().unwrap_or(1) != 0,
        };
        ((1..=4).contains(&s.rpw)
            && (1..=8).contains(&s.ksplit)
            && (1..=4).contains(&s.depth)
            && s.wpc >= s.ksplit
            && s.wpc % s.ksplit == 0
            && s.wpc <= 32)
            .then_some(s)
    }

    /// The shape for `rows` × `k` at `tokens`: `KONYOK_Q8F`, else by size.
    pub fn for_shape(rows: usize, k: usize, tokens: usize) -> Q8fShape {
        if let Some(s) = FORCED.with(|f| f.get()) {
            return s;
        }
        static ENV: std::sync::OnceLock<Option<Q8fShape>> = std::sync::OnceLock::new();
        if let Some(s) = *ENV.get_or_init(|| {
            crate::knobs::plain::get()
                .q8f
                .as_deref()
                .and_then(Q8fShape::parse)
        }) {
            return s;
        }
        let _ = tokens;
        let (rpw, ksplit, depth, wpc, staged) = if rows > 65_536 {
            (2, 1, 2, 4, true)
        } else if rows >= 8192 || k >= 8192 {
            (4, 2, 1, 4, false)
        } else if rows >= 4096 {
            (2, 1, 1, 8, false)
        } else {
            (2, 4, 1, 4, false)
        };
        Q8fShape {
            rpw,
            ksplit,
            depth,
            wpc,
            cubes: 0,
            staged,
        }
    }
}

thread_local! {
    static FORCED: std::cell::Cell<Option<Q8fShape>> = const { std::cell::Cell::new(None) };
}

/// Run `f` with this thread's [`qgemv_q8f`] launch shape fixed (tests, benches).
pub fn with_shape<R>(shape: Option<Q8fShape>, f: impl FnOnce() -> R) -> R {
    let old = FORCED.with(|v| v.replace(shape));
    let r = f();
    FORCED.with(|v| v.set(old));
    r
}

/// Fast mode on for `client`? `KONYOK_GEMV_Q8` (read once): `1` / `on` / `q8` → on (any runtime with
/// 32-lane planes), `0` / `off` / `exact` → off (the F32-mode GEMV, as before 2026-12-04); unset →
/// on CUDA only (owner policy: tiny-loss wins are adopted, the exact path stays selectable; bonsai-10
/// gate: greedy 320/320 identical, decode top-1 100 %, see the module docs).
pub fn fast_on(client: &cubecl::client::Client) -> bool {
    match konyok_ops::knobs::kernels::get().gemv_q8 {
        Some(on) => on,
        None => client.name() == "cuda" && !cfg!(test),
    }
}

/// Q8_1 activations of a contiguous f32 `[tokens, k]` input ([`quantize`]).
#[derive(Clone, Debug)]
pub struct QuantX {
    pub xq: CubeTensor,
    pub xd: CubeTensor,
    pub xs: CubeTensor,
    pub tokens: usize,
    pub k: usize,
}

/// This thread's buffer for `n_blocks` quantised blocks (`[codes 8·n | scales n | sums n]` words,
/// `konyok_ops::q8::scratch`): one per device and size, kept for the life of the thread. Every
/// quantiser launch (here or in a producer kernel, `konyok_ops::q8`) writes the buffer of its size and
/// every reader is enqueued right after it on the same thread (so the same stream) — what the
/// previous launch's readers saw is never overwritten early, a recorded decode step (CUDA graph)
/// keeps addresses that stay valid, and the hot path allocates nothing: in the engine three small
/// allocations per quantiser cost ~25 µs of host time per launch (eager decode 56 → 37 t/s).
fn scratch(
    client: &cubecl::client::Client,
    dev: &burn_cubecl::CubeDevice,
    n_blocks: usize,
) -> CubeTensor {
    konyok_ops::q8::scratch(client, dev, n_blocks)
}

/// One quantiser launch for `x` (contiguous `[tokens, k]` f32, `k % 32 == 0`) into this thread's
/// buffer of that size ([`scratch`]): valid until the next [`quantize`] of the same size on this
/// thread, so its GEMVs are enqueued before that.
///
/// When the kernel that produced `x` wrote its codes too (`konyok_ops::q8::publish`), they are used as
/// they are: no launch (the same bits: the producers run this kernel's arithmetic).
pub fn quantize(x: &CubeTensor, tokens: usize, k: usize) -> Result<QuantX> {
    let n_blocks = tokens * k / 32;
    if let Some(buf) = konyok_ops::q8::lookup(x) {
        let (xq, xd, xs) = konyok_ops::q8::views(&buf, n_blocks);
        return Ok(QuantX {
            xq,
            xd,
            xs,
            tokens,
            k,
        });
    }
    let client = x.client.clone();
    let dev = x.device.clone();
    let buf = scratch(&client, &dev, n_blocks);
    let (xq, xd, xs) = konyok_ops::q8::views(&buf, n_blocks);
    quantize_into([x], [&xq, &xd, &xs], [tokens, k])?;
    Ok(QuantX {
        xq,
        xd,
        xs,
        tokens,
        k,
    })
}

/// [`qgemv_q8f`] of the weight words `w` (`rows` rows of `rb` bytes, `group` values per scale)
/// against `qx`: the `[tokens, rows]` f32 output.
pub fn gemv(w: &CubeTensor, qx: &QuantX, rows: usize, rb: usize, group: u32) -> Result<CubeTensor> {
    let client = qx.xq.client.clone();
    let (tokens, k) = (qx.tokens, qx.k);
    let out = kernel_output(
        client.clone(),
        qx.xq.device.clone(),
        [tokens, rows].into(),
        DType::F32,
    );
    gemv_into(
        [w, &qx.xq, &qx.xd, &qx.xs],
        [&out],
        [rows, rb],
        group,
        [tokens, k],
    )?;
    Ok(out)
}

/// M4-S8d, `q.q8f_x`, a = `[tokens, k]`; moved from [`quantize`] (
/// `crates/konyok-quant/src/cube/q8f.rs:547–574`, launch `:562`; `n_blocks = tokens·k/32`, `per = 4`
/// and the grid inside). `ins = [x]` (contiguous `[tokens, k]` f32, `k % 32 == 0`), `outs = [xq,
/// xd, xs]` (the [`QuantX`] parts in field order: the three `konyok_ops::q8::views` of one
/// `10·n_blocks`-word buffer). [`quantize`] keeps the `konyok_ops::q8::lookup` early return, the
/// [`scratch`] buffer and its `views`, calls this, and returns the [`QuantX`].
pub(crate) fn quantize_into(
    ins: [&CubeTensor; 1],
    outs: [&CubeTensor; 3],
    [tokens, k]: [usize; 2],
) -> Result<()> {
    let _t = konyok_backend::ltrace::scope("q.q8f_x", &[tokens as u32, k as u32]);
    let [x] = ins;
    let [xq, xd, xs] = outs;
    let n_blocks = tokens * k / 32;
    let per = 4usize;
    // SAFETY: one warp per block `blk < n_blocks` (checked in the kernel, uniform per warp); lane l
    unsafe {
        q8_1_quantize_w::launch_unchecked(
            &x.client.clone(),
            grid(n_blocks.div_ceil(per))?,
            CubeDim::new_2d(32, per as u32),
            x.clone().into_tensor_arg(),
            xq.clone().into_tensor_arg(),
            xd.clone().into_tensor_arg(),
            xs.clone().into_tensor_arg(),
            u32_of(n_blocks, "blocks")?,
        );
    }
    Ok(())
}

/// M4-S8e, `q.q8f_gemv`, a = `[rows, rb, group, tokens, k]`; moved from [`gemv`] (an earlier branch
/// 58d3815e `q8f.rs:578–646`): `s = Q8fShape::for_shape(rows, k, tokens)`, `groups`, `gpc`,
/// `cblocks`, `cubes` and both launches inside, the staged `qgemv_q8s` (`:586–614`, launch `:593`,
/// under the same `s.staged && group == 128 && ..` test) and `qgemv_q8f` (`:615–645`, launch
/// `:623`). `ins = [w, xq, xd, xs]` (the weight words and the [`QuantX`] parts), `outs = [out]`
/// (`[tokens, rows]` f32). [`gemv`] keeps the `kernel_output`, calls this, and returns `out`.
pub(crate) fn gemv_into(
    ins: [&CubeTensor; 4],
    outs: [&CubeTensor; 1],
    [rows, rb]: [usize; 2],
    group: u32,
    [tokens, k]: [usize; 2],
) -> Result<()> {
    let _t = konyok_backend::ltrace::scope(
        "q.q8f_gemv",
        &[rows as u32, rb as u32, group, tokens as u32, k as u32],
    );
    let [w, xq, xd, xs] = ins;
    let [out] = outs;
    let client = xq.client.clone();
    let s = Q8fShape::for_shape(rows, k, tokens);
    let groups = rows.div_ceil(s.rpw);
    let gpc = s.wpc / s.ksplit;
    let cblocks = groups.div_ceil(gpc);
    let cubes = if s.cubes == 0 {
        cblocks
    } else {
        s.cubes.min(cblocks)
    };
    if s.staged && group == 128 && k % TILE_VALUES == 0 && rb * TILE_VALUES == 272 * k {
        // SAFETY: as for `qgemv_q8f` below; row r = min(g·rpw + rr, rows − 1) reads the 128-bit
        unsafe {
            qgemv_q8s::launch_unchecked(
                &client,
                grid(cubes)?,
                CubeDim::new_2d(32, u32_of(s.wpc, "warps")?),
                w.clone().into_tensor_arg(),
                xq.clone().into_tensor_arg(),
                xd.clone().into_tensor_arg(),
                xs.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                u32_of(rows, "rows")?,
                u32_of(k, "k")?,
                u32_of(cblocks, "row blocks")?,
                tokens,
                s.rpw,
                s.ksplit,
                s.depth,
                s.wpc,
                super::universal::hw_f16(&client),
            );
        }
        return Ok(());
    }
    // SAFETY: warp y of cube c serves row group g = c·gpc + y/ksplit (rows g·rpw.., clamped to
    unsafe {
        qgemv_q8f::launch_unchecked(
            &client,
            grid(cubes)?,
            CubeDim::new_2d(32, u32_of(s.wpc, "warps")?),
            w.clone().into_tensor_arg(),
            xq.clone().into_tensor_arg(),
            xd.clone().into_tensor_arg(),
            xs.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            u32_of(rows, "rows")?,
            u32_of(k, "k")?,
            u32_of(rb, "row bytes")?,
            group,
            u32_of(cblocks, "row blocks")?,
            tokens,
            s.rpw,
            s.ksplit,
            s.depth,
            s.wpc,
            super::universal::hw_f16(&client),
        );
    }
    Ok(())
}

#[cfg(test)]
#[path = "q8f_s8_tests.rs"]
mod s8_tests;

/// Bandwidth ceiling probe (`q8f_bench`): each unit xors `per` 128-bit words, consecutive units
/// consecutive words per step (`v[i·stride + id]`), and writes one word.
#[cfg(test)]
#[cube(launch_unchecked)]
pub fn bw_probe(
    v: &Tensor<Vector<u32, Const<4>>>,
    out: &mut Tensor<u32>,
    n: u32,
    #[comptime] per: usize,
) {
    let id = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    let stride = (CUBE_COUNT_X * CUBE_COUNT_Y * CUBE_DIM_X) as usize;
    let mut acc = 0u32;
    let mut i = id;
    while i < n as usize {
        let mut vals = Array::<u32>::new(per);
        #[unroll]
        for p in 0..per {
            let mut j = i + p * stride;
            if j >= n as usize {
                j = i;
            }
            let x = v[j];
            vals[p] = x.extract(0usize) ^ x.extract(1usize) ^ x.extract(2usize) ^ x.extract(3usize);
        }
        #[unroll]
        for p in 0..per {
            acc ^= vals[p];
        }
        i += per * stride;
    }
    out[id] = acc;
}
