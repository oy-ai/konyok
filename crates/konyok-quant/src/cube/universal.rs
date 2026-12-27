// SPDX-License-Identifier: Apache-2.0

//! Universal (portable) fast paths for 2-bit affine weights (Q2_0 / Q2_0g64 / PQ2_0, any group that
//! is a multiple of 32), `F32` mode: ONE `#[cube]` source per kernel for Metal (MSL), Vulkan
//! (SPIR-V), CUDA and ROCm, with the launch shape picked per device by autotuning.
//!
//! * [`qgemv_uni`]: decode GEMV (≤ 8 tokens), bandwidth first. A cube of `units` threads owns
//!   `rpc` rows and splits K over all its threads: thread `tid` takes the 16-value units
//!   `tid, tid + units, …` (one code word + the block scale per row, consecutive threads read
//!   consecutive words), `depth` units per thread in flight before the first FMA; the 16
//!   activations of a unit are read once as four 128-bit loads and shared by the `rpc` rows. The
//!   partials are summed per plane (`plane_sum`) and the planes through shared memory. Nothing
//!   assumes a plane width: the plane index is `UNIT_POS / PLANE_DIM` at run time, so RDNA's
//!   wave32 / wave64 (Vulkan lets the driver pick either), Apple's 32 and NVIDIA's 32 all run the
//!   same code.
//! * [`qgemm_cmma_h`]: prefill GEMM on the cooperative-matrix units through CubeCL `cmma` (Metal
//!   `simdgroup_matrix` 8×8×8, Vulkan `KHR_cooperative_matrix` 16×16×16 on RDNA3 WMMA, CUDA
//!   WMMA): per `ks`-value K stage the cube dequantises its weight tile to half (`(code − 1)·d`
//!   with an f16 `d`: exact in half) and rounds its activation tile to half, both into shared
//!   memory, and `cmma::execute` accumulates in f32. The plane-to-fragment mapping is also plane-
//!   width agnostic: a cube has `P = pt·pr` virtual planes (fragment blocks of `bt × br`), the real
//!   planes take them round-robin (`vpp` blocks each at most, comptime).
//!
//! Numerics: the GEMV is an f32 dot of the exact weights and f32 activations (a blocked order, as
//! `qgemv_pairs` on Metal). The GEMM is in the HALF class (activations rounded to half, products
//! exact, f32 accumulation): llama.cpp's `mul_mm` class and the Metal tensor-op GEMM's default
//! `Half` mode. Neither reproduces a documented order bit for bit.
//!
//! Selection (`KONYOK_UNIVERSAL`, read once): `auto` (default) = on where the hand-written / 32-lane
//! kernels do not run (no 32-wide fixed planes, i.e. Vulkan on RDNA), `all`, `gemv`, `gemm`,
//! `off`. `KONYOK_UNI_GEMV=units,rpc,depth` / `KONYOK_UNI_GEMM=T,R,pt,pr,ks` fix the launch shape (no
//! tuning); `KONYOK_UNI_TUNE=0` takes the default shape instead of autotuning. The shapes are ranked
//! by `konyok_kernel::tune::ColdTuner` (device-timed on weights read from DRAM, winners kept per
//! shape and, with `KONYOK_TUNE_CACHE`, on disk so every process runs the same shapes);
//! `KONYOK_COLD_TUNE=0` ranks them with CubeCL's tuner instead (per process, as before). Under
//! exact numerics ([`konyok_kernel::tune::exact`]) the GEMV tuner keeps the default `units` (which
//! threads sum which values; `rpc` and `depth` leave a row's order alone) and the GEMM takes its
//! default tile.

#![allow(clippy::manual_is_multiple_of)]

use super::kernels::{F4, dot16_cvt, f16_at_sel, word_at_even};
use super::{grid, u32_of};
use burn::tensor::DType;
use burn_cubecl::tensor::CubeTensor;
use cubecl::prelude::cmma::MatrixIdent;
use cubecl::prelude::*;
use half::f16;
use konyok_backend::kernel_output;
use konyok_backend::{burn_cubecl, cubecl};
use konyok_core::{Error, Result};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};

/// Decode GEMV, see the module docs. `out[t·rows + r] = Σ_k w[r, k]·x[t, k]`.
///
/// Launched unchecked: `k % 16 == 0`, `group % 16 == 0` (so every 16-value unit lies in one block),
/// rows past `rows` read the last row (uniform per cube) and write nothing; `max_planes ≥
/// units / PLANE_DIM`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn qgemv_uni(
    w: &Tensor<i32>,
    x4: &Tensor<F4>,
    out: &mut Tensor<f32>,
    rows: u32,
    k: u32,
    row_bytes: u32,
    group: u32,
    #[comptime] tokens: usize,
    #[comptime] rpc: usize,
    #[comptime] units: usize,
    #[comptime] depth: usize,
    #[comptime] max_planes: usize,
    #[comptime] hw: bool,
) {
    let tid = UNIT_POS as usize;
    let r0 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize * rpc;
    let rows = rows as usize;
    let k = k as usize;
    let rb = row_bytes as usize;
    let bb = (2 + group / 4) as usize;
    let upb = (group / 16) as usize;
    let nu = k / 16;
    let k4 = k / 4;
    let nacc = comptime![rpc * tokens];
    let mut acc = Array::<f32>::new(nacc);
    #[unroll]
    for e in 0..nacc {
        acc[e] = 0.0f32;
    }
    let mut u = tid;
    while u < nu {
        let mut code = Array::<u32>::new(comptime![rpc * depth]);
        let mut dw = Array::<f32>::new(comptime![rpc * depth]);
        #[unroll]
        for d in 0..depth {
            let mut ud = u + d * units;
            if ud >= nu {
                ud = u;
            }
            let b = ud / upb;
            let wi = ud % upb;
            #[unroll]
            for rr in 0..rpc {
                let mut r = r0 + rr;
                if r >= rows {
                    r = rows - 1;
                }
                let base = r * rb + b * bb;
                dw[d * rpc + rr] = f16_at_sel(w, base, hw);
                code[d * rpc + rr] = word_at_even(w, base + 2 + 4 * wi);
            }
        }
        #[unroll]
        for d in 0..depth {
            let ud = u + d * units;
            if ud < nu {
                #[unroll]
                for t in 0..tokens {
                    let xb = t * k4 + 4 * ud;
                    let mut xs = Array::<f32>::new(16usize);
                    let mut sx = 0.0f32;
                    #[unroll]
                    for q in 0..4usize {
                        let v = x4[xb + q];
                        #[unroll]
                        for e in 0..4usize {
                            let xv = v.extract(e);
                            sx += xv;
                            xs[4 * q + e] =
                                xv * f32::reinterpret(((127 - 2 * (4 * q + e)) as u32) << 23);
                        }
                    }
                    #[unroll]
                    for rr in 0..rpc {
                        let dot = dot16_cvt(code[d * rpc + rr], &xs);
                        let e = rr * tokens + t;
                        acc[e] = fma(dw[d * rpc + rr], dot - sx, acc[e]);
                    }
                }
            }
        }
        u += comptime![units * depth];
    }
    #[unroll]
    for e in 0..nacc {
        acc[e] = plane_sum(acc[e]);
    }
    let pdim = PLANE_DIM as usize;
    let pid = tid / pdim;
    let npl = units / pdim;
    let mut part = Shared::<[f32]>::new_slice(comptime![max_planes * rpc * tokens]);
    if UNIT_POS_PLANE == 0 {
        #[unroll]
        for e in 0..nacc {
            part[pid * nacc + e] = acc[e];
        }
    }
    sync_cube();
    if tid < nacc {
        let mut s = 0.0f32;
        for p in 0..npl {
            s += part[p * nacc + tid];
        }
        let rr = tid / tokens;
        let t = tid % tokens;
        if r0 + rr < rows {
            out[t * rows + r0 + rr] = s;
        }
    }
}

/// Prefill GEMM on cooperative matrices with half operands, see the module docs. A cube computes
/// `T = m·bt·pt` tokens × `R = n·br·pr` rows; virtual plane `vp < pt·pr` owns the `bt × br`
/// fragment block at tokens `m·bt·(vp / pr)`, rows `n·br·(vp % pr)`.
///
/// Shared memory per stage: weights `R × ks` halves (row `r` at `r·SK`, i.e. B = K×N column-major)
/// and activations `T × ks` halves (A = M×K row-major), `SK = ks + 8` (16-byte aligned rows).
/// Global data of stage c+1 is loaded into registers before stage c's multiplies.
///
/// Launched unchecked: `k % ks == 0`, `group % 16 == 0`, `rows % n == 0`, `out` is
/// `[T·⌈tokens/T⌉, rows]` (token-padded); `units` threads per cube with `R·ks/16` and `T·ks/4`
/// multiples of `units`; `vpp ≥ pt·pr / (units / PLANE_DIM)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn qgemm_cmma_h(
    w: &Tensor<i32>,
    x4: &Tensor<F4>,
    out: &mut Tensor<f32>,
    rows: u32,
    k: u32,
    tokens: u32,
    row_bytes: u32,
    group: u32,
    #[comptime] m: usize,
    #[comptime] n: usize,
    #[comptime] kf: usize,
    #[comptime] bt: usize,
    #[comptime] br: usize,
    #[comptime] pt: usize,
    #[comptime] pr: usize,
    #[comptime] ks: usize,
    #[comptime] units: usize,
    #[comptime] vpp: usize,
    #[comptime] hw: bool,
) {
    let tile_t = comptime![m * bt * pt];
    let tile_r = comptime![n * br * pr];
    let np = comptime![pt * pr];
    let sk = comptime![ks + 8];
    let wu = comptime![tile_r * ks / 16 / units];
    let av = comptime![tile_t * ks / 4 / units];
    let upr = comptime![ks / 16];
    let vpr = comptime![ks / 4];
    let nacc = comptime![vpp * bt * br];
    let tid = UNIT_POS as usize;
    let pdim = PLANE_DIM as usize;
    let pid = tid / pdim;
    let npl = units / pdim;
    let t0 = CUBE_POS_X as usize * tile_t;
    let r0 = CUBE_POS_Y as usize * tile_r;
    let rows = rows as usize;
    let k = k as usize;
    let tokens = tokens as usize;
    let rb = row_bytes as usize;
    let g = group as usize;
    let bb = 2 + g / 4;
    let k4 = k / 4;
    let nk = k / ks;
    let mut wsm = Shared::<[f16]>::new_slice(comptime![tile_r * (ks + 8)]);
    let mut asm = Shared::<[f16]>::new_slice(comptime![tile_t * (ks + 8)]);
    let mut acc = Sequence::<cmma::Matrix<f32>>::new();
    #[unroll]
    for _q in 0..nacc {
        acc.push(cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            m,
            n,
            kf,
            cmma::MatrixLayout::Undefined,
            0.0f32,
        ));
    }
    let mut wcode = Array::<u32>::new(wu);
    let mut wd = Array::<f32>::new(wu);
    let mut areg = Array::<F4>::new(av);
    #[unroll]
    for i in 0..wu {
        let uu = tid + units * i;
        let r = r0 + uu / upr;
        let kpos = 16 * (uu % upr);
        let mut d = 0.0f32;
        let mut c = 0u32;
        if r < rows {
            let base = r * rb + (kpos / g) * bb;
            d = f16_at_sel(w, base, hw);
            c = word_at_even(w, base + 2 + 4 * ((kpos % g) / 16));
        }
        wd[i] = d;
        wcode[i] = c;
    }
    #[unroll]
    for i in 0..av {
        let vv = tid + units * i;
        let t = t0 + vv / vpr;
        let mut v = F4::new(0.0f32);
        if t < tokens {
            v = x4[t * k4 + vv % vpr];
        }
        areg[i] = v;
    }
    for c in 0..nk {
        #[unroll]
        for i in 0..wu {
            let uu = tid + units * i;
            let off = (uu / upr) * sk + 16 * (uu % upr);
            let code = wcode[i];
            let d = wd[i];
            #[unroll]
            for e in 0..16u32 {
                let q = ((code >> (2 * e)) & 3) as i32 - 1;
                wsm[off + e as usize] = f16::cast_from(f32::cast_from(q) * d);
            }
        }
        #[unroll]
        for i in 0..av {
            let vv = tid + units * i;
            let off = (vv / vpr) * sk + 4 * (vv % vpr);
            let v = areg[i];
            #[unroll]
            for e in 0..4usize {
                asm[off + e] = f16::cast_from(v.extract(e));
            }
        }
        sync_cube();
        let cn = c + 1;
        if cn < nk {
            #[unroll]
            for i in 0..wu {
                let uu = tid + units * i;
                let r = r0 + uu / upr;
                let kpos = cn * ks + 16 * (uu % upr);
                if r < rows {
                    let base = r * rb + (kpos / g) * bb;
                    wd[i] = f16_at_sel(w, base, hw);
                    wcode[i] = word_at_even(w, base + 2 + 4 * ((kpos % g) / 16));
                }
            }
            #[unroll]
            for i in 0..av {
                let vv = tid + units * i;
                let t = t0 + vv / vpr;
                if t < tokens {
                    areg[i] = x4[t * k4 + cn * vpr + vv % vpr];
                }
            }
        }
        #[unroll]
        for kk in 0..comptime![ks / kf] {
            #[unroll]
            for v in 0..vpp {
                let vp = pid + npl * v;
                if vp < np {
                    let pbt = vp / pr;
                    let pbr = vp % pr;
                    let mut fb = Sequence::<cmma::Matrix<f16>>::new();
                    #[unroll]
                    for j in 0..br {
                        // SAFETY: loaded from shared memory right below, before any use.
                        let mut b = unsafe {
                            cmma::Matrix::<f16>::uninitialized(
                                MatrixIdent::B,
                                m,
                                n,
                                kf,
                                cmma::MatrixLayout::ColMajor,
                            )
                        };
                        let offb = (pbr * br + j) * n * sk + kk * kf;
                        cmma::load(&mut b, wsm.slice(offb, offb + (n - 1) * sk + kf), sk as u32);
                        fb.push(b);
                    }
                    #[unroll]
                    for i in 0..bt {
                        // SAFETY: loaded from shared memory right below, before any use.
                        let mut a = unsafe {
                            cmma::Matrix::<f16>::uninitialized(
                                MatrixIdent::A,
                                m,
                                n,
                                kf,
                                cmma::MatrixLayout::RowMajor,
                            )
                        };
                        let offa = (pbt * bt + i) * m * sk + kk * kf;
                        cmma::load(&mut a, asm.slice(offa, offa + (m - 1) * sk + kf), sk as u32);
                        #[unroll]
                        for j in 0..br {
                            let q = comptime![v * bt * br + i * br + j];
                            cmma::execute::<f16, f16, f32, f32, cmma::Plane>(
                                &a,
                                fb.index(j),
                                acc.index(q),
                                acc.index(q),
                            );
                        }
                    }
                }
            }
        }
        sync_cube();
    }
    #[unroll]
    for v in 0..vpp {
        let vp = pid + npl * v;
        if vp < np {
            let pbt = vp / pr;
            let pbr = vp % pr;
            #[unroll]
            for i in 0..bt {
                #[unroll]
                for j in 0..br {
                    let q = comptime![v * bt * br + i * br + j];
                    let t = t0 + (pbt * bt + i) * m;
                    let r = r0 + (pbr * br + j) * n;
                    if r < rows {
                        let off = t * rows + r;
                        cmma::store(
                            out.slice_mut(off, off + (m - 1) * rows + n),
                            acc.index(q),
                            rows as u32,
                            cmma::MatrixLayout::RowMajor,
                        );
                    }
                }
            }
        }
    }
}

/// Plane width probe: `out[0] = PLANE_DIM`, `out[1] = number of planes` of a `units` cube.
#[cube(launch_unchecked)]
pub fn plane_probe(out: &mut Tensor<u32>) {
    if UNIT_POS == 0 {
        out[0] = PLANE_DIM;
        out[1] = CUBE_DIM / PLANE_DIM;
    }
}

/// Which universal kernels run (`KONYOK_UNIVERSAL`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UniSelect {
    /// Where the hand-written / 32-lane kernels do not run (default).
    Auto,
    Off,
    Gemv,
    Gemm,
    All,
}

impl UniSelect {
    pub fn parse(s: &str) -> Option<UniSelect> {
        Some(match s.trim() {
            "" | "auto" => UniSelect::Auto,
            "off" | "0" => UniSelect::Off,
            "gemv" => UniSelect::Gemv,
            "gemm" => UniSelect::Gemm,
            "all" | "1" | "on" => UniSelect::All,
            _ => return None,
        })
    }

    fn get() -> UniSelect {
        if let Some(s) = FORCED.with(|v| v.get()) {
            return s;
        }
        static S: std::sync::OnceLock<UniSelect> = std::sync::OnceLock::new();
        *S.get_or_init(|| {
            crate::knobs::plain::get()
                .universal
                .as_deref()
                .and_then(UniSelect::parse)
                .unwrap_or(UniSelect::Auto)
        })
    }
}

thread_local! {
    /// Tests and benches: this thread's selection in place of `KONYOK_UNIVERSAL`.
    static FORCED: std::cell::Cell<Option<UniSelect>> = const { std::cell::Cell::new(None) };
}

/// Makes `sel` this thread's selection in place of `KONYOK_UNIVERSAL` until the guard drops (tests,
/// benches): thread-local, so parallel tests do not race on the process environment.
pub fn select_on_thread(sel: UniSelect) -> ThreadSelect {
    ThreadSelect(FORCED.with(|v| v.replace(Some(sel))))
}

/// See [`select_on_thread`]; restores the thread's previous selection on drop.
#[must_use]
#[derive(Debug)]
pub struct ThreadSelect(Option<UniSelect>);

impl Drop for ThreadSelect {
    fn drop(&mut self) {
        FORCED.with(|v| v.set(self.0));
    }
}

/// Run `f` with `sel` as this thread's selection ([`select_on_thread`]).
pub fn with_selected<R>(sel: UniSelect, f: impl FnOnce() -> R) -> R {
    let _g = select_on_thread(sel);
    f()
}

/// Whether the 32-lane / hand-written kernels own this client (`Auto` leaves it to them).
/// Whether the runtime of `client` converts f16 in hardware (the kernels' `hw` argument:
/// [`f16_at_sel`](super::kernels::f16_at_sel)). `KONYOK_UNI_F16=int` keeps the integer conversion
/// (A/B; both give the same bits).
pub fn hw_f16(client: &cubecl::client::Client) -> bool {
    use cubecl::ir::{ElemType, FloatKind};
    crate::knobs::plain::get().uni_f16
        && client
            .properties()
            .supports_type(ElemType::Float(FloatKind::F16))
}

fn native_fast_paths(client: &cubecl::client::Client) -> bool {
    super::plane32(client)
}

fn plane_ok(client: &cubecl::client::Client) -> bool {
    let p = client.properties();
    p.features.plane.contains(cubecl::features::Plane::Ops)
        && p.hardware.plane_size_min >= 8
        && p.hardware.max_units_per_cube >= 64
}

/// Whether the universal GEMV is selected explicitly (`gemv` / `all`): the Metal multi-weight and
/// fused pair-kernel paths then step aside.
pub fn gemv_forced() -> bool {
    matches!(UniSelect::get(), UniSelect::Gemv | UniSelect::All)
}

/// Whether the universal GEMM is selected explicitly (`gemm` / `all`).
pub fn gemm_forced() -> bool {
    matches!(UniSelect::get(), UniSelect::Gemm | UniSelect::All)
}

/// Whether the universal GEMV can run here: plane operations, `k` and the group multiples of 16.
pub fn gemv_ok(client: &cubecl::client::Client, k: usize, group: u32) -> bool {
    plane_ok(client) && k.is_multiple_of(16) && group.is_multiple_of(16)
}

/// Whether the universal GEMV takes this launch (F32 mode, 2-bit affine, ≤ 8 tokens).
pub fn gemv_wanted(client: &cubecl::client::Client, k: usize, group: u32) -> bool {
    let on = match UniSelect::get() {
        UniSelect::Off | UniSelect::Gemm => false,
        UniSelect::Gemv | UniSelect::All => true,
        UniSelect::Auto => !native_fast_paths(client),
    };
    on && gemv_ok(client, k, group)
}

/// Every half × half → f32 cooperative-matrix shape (m, n, k) of this client that the GEMM can
/// tile: m, n multiples of 8 up to 64, k 8, 16 or 32. Vulkan on RDNA3: 16×16×16; Metal: 8×8×8
/// (`simdgroup_matrix`) and, with Metal 4 tensor ops on matrix hardware (M5), the
/// `mpp::tensor_ops::matmul2d` shapes of the vendored `cubecl-cpp` (n = 32; m, k 16 or 32).
pub fn mma_shapes(client: &cubecl::client::Client) -> Vec<(usize, usize, usize)> {
    use cubecl::ir::{ElemType, FloatKind};
    let h = ElemType::Float(FloatKind::F16);
    let f = ElemType::Float(FloatKind::F32);
    client
        .features()
        .matmul
        .cmma
        .iter()
        .filter(|c| c.a_type == h && c.b_type == h && c.cd_type == f)
        .map(|c| (c.m as usize, c.n as usize, c.k as usize))
        .filter(|&(m, n, k)| {
            m % 8 == 0 && n % 8 == 0 && m <= 64 && n <= 64 && [8, 16, 32].contains(&k)
        })
        .collect()
}

/// Whether this client has cooperative-matrix shapes beyond one fixed fragment (Metal 4 tensor
/// ops): the GEMM then tunes the fragment shape and larger tiles too.
pub fn flexible_mma(client: &cubecl::client::Client) -> bool {
    mma_shapes(client).len() > 2
}

/// The default half cooperative-matrix shape (m, n, k) of this client, if any: with Metal 4 tensor
/// ops [`TENSOR_OP_DEFAULT_FRAGMENT`]; else 16×16×16 (RDNA3 / NVIDIA), else 8×8×8 (Apple), else
/// the smallest square one listed.
pub fn mma_shape(client: &cubecl::client::Client) -> Option<(usize, usize, usize)> {
    let shapes = mma_shapes(client);
    if flexible_mma(client) && shapes.contains(&TENSOR_OP_DEFAULT_FRAGMENT) {
        return Some(TENSOR_OP_DEFAULT_FRAGMENT);
    }
    [16usize, 8, 32]
        .into_iter()
        .map(|s| (s, s, s))
        .find(|s| shapes.contains(s))
}

/// The fragment the GEMM defaults to where `cmma` lowers to Metal 4 tensor ops (fixed shapes,
/// `KONYOK_UNI_TUNE=0`, the fallback of a forced tile without one).
pub const TENSOR_OP_DEFAULT_FRAGMENT: (usize, usize, usize) = (32, 32, 32);

/// Whether the universal GEMM takes this launch (F32 mode, 2-bit affine, > 8 tokens): a half
/// cmma shape exists, `rows % n == 0`, `k % 32 == 0`.
pub fn gemm_wanted(
    client: &cubecl::client::Client,
    rows: usize,
    k: usize,
    group: u32,
) -> Option<(usize, usize, usize)> {
    let on = match UniSelect::get() {
        UniSelect::Off | UniSelect::Gemv => false,
        UniSelect::Gemm | UniSelect::All => true,
        UniSelect::Auto => !native_fast_paths(client),
    };
    if !on || !plane_ok(client) || !k.is_multiple_of(32) || !group.is_multiple_of(16) {
        return None;
    }
    let s = mma_shape(client)?;
    if rows.is_multiple_of(s.1) {
        return Some(s);
    }
    let shapes = mma_shapes(client);
    [16usize, 8]
        .into_iter()
        .map(|q| (q, q, q))
        .find(|f| shapes.contains(f) && rows.is_multiple_of(f.1))
}

/// GEMV launch shape: `units` threads per cube, `rpc` rows per cube, `depth` units per thread in
/// flight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GemvShape {
    pub units: usize,
    pub rpc: usize,
    pub depth: usize,
}

impl std::fmt::Display for GemvShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "gemv_u{}_r{}_d{}", self.units, self.rpc, self.depth)
    }
}

impl GemvShape {
    pub const DEFAULT: GemvShape = GemvShape {
        units: 128,
        rpc: 4,
        depth: 2,
    };

    pub fn parse(v: &str) -> Option<GemvShape> {
        let n: Vec<usize> = v.split(',').filter_map(|p| p.trim().parse().ok()).collect();
        let s = GemvShape {
            units: *n.first()?,
            rpc: *n.get(1)?,
            depth: *n.get(2)?,
        };
        (s.units.is_power_of_two()
            && (32..=1024).contains(&s.units)
            && (1..=16).contains(&s.rpc)
            && (1..=4).contains(&s.depth))
        .then_some(s)
    }

    /// The tuning candidates for `tokens` (accumulators are `rpc · tokens` registers).
    pub fn candidates(max_units: u32, tokens: usize) -> Vec<GemvShape> {
        let mut v = Vec::new();
        for units in [64usize, 128, 256] {
            for rpc in [1usize, 2, 4, 8] {
                for depth in [1usize, 2] {
                    if units as u32 <= max_units && rpc * tokens <= 32 && rpc * depth <= 16 {
                        v.push(GemvShape { units, rpc, depth });
                    }
                }
            }
        }
        v
    }
}

/// GEMM tile: `t × r` per cube, `pt × pr` fragment blocks (virtual planes), `ks` K per stage,
/// `frag` the cooperative-matrix shape (m, n, k) (`None`: the client's default, [`mma_shape`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GemmShape {
    pub t: usize,
    pub r: usize,
    pub pt: usize,
    pub pr: usize,
    pub ks: usize,
    pub frag: Option<(usize, usize, usize)>,
}

impl std::fmt::Display for GemmShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "gemm_t{}_r{}_p{}x{}_k{}",
            self.t, self.r, self.pt, self.pr, self.ks
        )?;
        if let Some((m, n, k)) = self.frag {
            write!(f, "_f{m}x{n}x{k}")?;
        }
        Ok(())
    }
}

/// The comptime launch parameters of [`qgemm_cmma_h`] for a shape on a client.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GemmLaunch {
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) kf: usize,
    pub(crate) bt: usize,
    pub(crate) br: usize,
    pub(crate) units: usize,
    pub(crate) vpp: usize,
}

impl GemmShape {
    pub const DEFAULT: GemmShape = GemmShape {
        t: 64,
        r: 64,
        pt: 2,
        pr: 2,
        ks: 32,
        frag: None,
    };

    /// `T,R,pt,pr,ks[,m,n,k]`.
    pub fn parse(v: &str) -> Option<GemmShape> {
        let n: Vec<usize> = v.split(',').filter_map(|p| p.trim().parse().ok()).collect();
        let frag = match n.len() {
            5 => None,
            8 => Some((n[5], n[6], n[7])),
            _ => return None,
        };
        Some(GemmShape {
            t: n[0],
            r: n[1],
            pt: n[2],
            pr: n[3],
            ks: n[4],
            frag,
        })
    }

    /// The default tile for a client: [`DEFAULT`](Self::DEFAULT), or with Metal 4 tensor ops
    /// [`TENSOR_OP_DEFAULT`](Self::TENSOR_OP_DEFAULT).
    pub fn default_for(client: &cubecl::client::Client) -> GemmShape {
        if flexible_mma(client) {
            Self::TENSOR_OP_DEFAULT
        } else {
            Self::DEFAULT
        }
    }

    /// The default tile where `cmma` lowers to Metal 4 tensor ops.
    pub const TENSOR_OP_DEFAULT: GemmShape = GemmShape {
        t: 64,
        r: 64,
        pt: 2,
        pr: 2,
        ks: 32,
        frag: None,
    };

    /// The launch parameters on a client with plane widths `pmin..=pmax`, cooperative shape
    /// `mma` and `max_units` threads per cube, or `None` where the shape does not fit.
    pub(crate) fn launch(
        self,
        mma: (usize, usize, usize),
        pmin: u32,
        pmax: u32,
        max_units: u32,
        max_smem: usize,
    ) -> Option<GemmLaunch> {
        let (m, n, kf) = self.frag.unwrap_or(mma);
        let np = self.pt * self.pr;
        if np == 0 || self.ks % kf != 0 || self.ks % 16 != 0 {
            return None;
        }
        if self.t % (m * self.pt) != 0 || self.r % (n * self.pr) != 0 {
            return None;
        }
        let (bt, br) = (self.t / (m * self.pt), self.r / (n * self.pr));
        let units = np * pmin as usize;
        let vpp = (pmax / pmin).max(1) as usize;
        let budget = vpp * bt * br * (m * n / 64);
        let smem = 2 * (self.t + self.r) * (self.ks + 8);
        let ok = bt > 0
            && br > 0
            && budget <= 64
            && units as u32 <= max_units
            && (self.r * self.ks / 16) % units == 0
            && (self.t * self.ks / 4) % units == 0
            && smem <= max_smem;
        ok.then_some(GemmLaunch {
            m,
            n,
            kf,
            bt,
            br,
            units,
            vpp,
        })
    }

    /// The tuning candidates with the client's default fragment (filtered per client by
    /// [`launch`](Self::launch)).
    pub fn candidates() -> Vec<GemmShape> {
        let mut v = Vec::new();
        for (t, r) in [
            (64usize, 64usize),
            (64, 128),
            (128, 64),
            (128, 128),
            (32, 64),
            (64, 32),
        ] {
            for (pt, pr) in [(2usize, 2usize), (2, 4), (4, 2), (1, 4), (4, 1)] {
                for ks in [32usize, 64] {
                    v.push(GemmShape {
                        t,
                        r,
                        pt,
                        pr,
                        ks,
                        frag: None,
                    });
                }
            }
        }
        v
    }

    /// The tuning candidates for a client. Without Metal 4 tensor ops ([`flexible_mma`]):
    /// [`candidates`](Self::candidates) on the launch's fragment. With them: larger tiles over the
    /// tensor-op fragment shapes in `frags`, then `candidates` on the largest square fragment of
    /// at most 16 (simdgroup 8×8×8) for rows that are no multiple of a tensor-op fragment; every
    /// one names its fragment (the tuner's set is built once per device, not per launch).
    pub fn candidates_for(frags: &[(usize, usize, usize)], flexible: bool) -> Vec<GemmShape> {
        if !flexible {
            return Self::candidates();
        }
        let mut v = Vec::new();
        for &(t, r, pt, pr) in TENSOR_OP_TILES {
            for &frag in TENSOR_OP_FRAGMENTS.iter().filter(|f| frags.contains(f)) {
                for ks in [32usize, 64] {
                    v.push(GemmShape {
                        t,
                        r,
                        pt,
                        pr,
                        ks,
                        frag: Some(frag),
                    });
                }
            }
        }
        if let Some(&small) = [(16usize, 16usize, 16usize), (8, 8, 8)]
            .iter()
            .find(|f| frags.contains(f))
        {
            v.extend(Self::candidates().into_iter().map(|s| GemmShape {
                frag: Some(small),
                ..s
            }));
        }
        v
    }

    /// Whether this tile runs on a Metal 4 tensor-op fragment (tuned before the others).
    pub(crate) fn tensor_op(self) -> bool {
        self.frag.is_some_and(|f| TENSOR_OP_FRAGMENTS.contains(&f))
    }
}

/// Tiles (T, R, pt, pr) tuned where `cmma` lowers to Metal 4 tensor ops: 4 or 8 planes, 32..128
/// tokens × rows per plane.
const TENSOR_OP_TILES: &[(usize, usize, usize, usize)] = &[
    (64, 64, 2, 2),
    (128, 64, 2, 2),
    (64, 128, 2, 2),
    (128, 128, 2, 2),
    (128, 128, 4, 2),
    (128, 128, 2, 4),
    (256, 128, 4, 2),
    (128, 256, 2, 4),
];

/// Fragment shapes tuned with Metal 4 tensor ops (where the client lists them).
pub(crate) const TENSOR_OP_FRAGMENTS: &[(usize, usize, usize)] =
    &[(32, 32, 16), (32, 32, 32), (16, 32, 32)];

static GEMV_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static GEMM_LAUNCHES: AtomicU64 = AtomicU64::new(0);

/// Universal GEMV / GEMM launches so far in this process (tests, benches).
pub fn launches() -> (u64, u64) {
    (
        GEMV_LAUNCHES.load(Ordering::Relaxed),
        GEMM_LAUNCHES.load(Ordering::Relaxed),
    )
}

fn max_planes(client: &cubecl::client::Client, units: usize) -> usize {
    let pmin = client.properties().hardware.plane_size_min.max(1) as usize;
    units.div_ceil(pmin).max(1)
}

/// One [`qgemv_uni`] launch with `shape` into `out` (`[tokens, rows]` f32).
#[allow(clippy::too_many_arguments)]
fn gemv_with(
    shape: GemvShape,
    w: &CubeTensor,
    x: &CubeTensor,
    out: &CubeTensor,
    rows: usize,
    k: usize,
    tokens: usize,
    rb: usize,
    group: u32,
) -> Result<()> {
    uni_gemv_into([w, x], [out], [rows, k, tokens, rb], group, shape)
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GemvKey {
    rows: usize,
    k: usize,
    tokens: usize,
    group: u32,
}

impl std::fmt::Display for GemvKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "uni-gemv-{}x{}-t{}-g{}",
            self.rows, self.k, self.tokens, self.group
        )
    }
}

impl cubecl::tune::AutotuneKey for GemvKey {}

type GemvIn = (
    CubeTensor,
    CubeTensor,
    CubeTensor,
    usize,
    usize,
    usize,
    usize,
    u32,
);

/// A launch shape from a `quant.plain` knob, parsed once into `cell`.
fn knob_shape<S: Copy>(
    v: Option<&str>,
    cell: &'static std::sync::OnceLock<Option<S>>,
    parse: fn(&str) -> Option<S>,
) -> Option<S> {
    *cell.get_or_init(|| v.and_then(parse))
}

/// The cold tuner ([`konyok_kernel::tune::ColdTuner`]) ranks the shapes unless `KONYOK_COLD_TUNE=0`
/// (CubeCL's tuner then, as before) outside exact numerics (CubeCL's tuner would rank every
/// summation order).
fn cold_tune_on() -> bool {
    konyok_config::section::<konyok_config::fixed::Tune>().cold || konyok_kernel::tune::exact()
}

/// FNV-1a of this source file, computed at compile time: the bytes are hashed, not linked into
/// the binary (`konyok_kernel::tune::src_version_hashed`; release leak gate).
const SRC_FNV1A: u64 = konyok_kernel::tune::fnv1a(include_bytes!("universal.rs"));

/// The on-disk tuning version of these kernels: crate version + a hash of this source file.
fn tune_version() -> &'static str {
    static V: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    V.get_or_init(|| konyok_kernel::tune::src_version_hashed(env!("CARGO_PKG_VERSION"), SRC_FNV1A))
}

pub(crate) fn tune_on() -> bool {
    crate::knobs::plain::get().uni_tune
}

thread_local! {
    /// Tests and benches: this thread's GEMV shape in place of the tuner's / environment's.
    static GEMV_FORCED: std::cell::Cell<Option<GemvShape>> = const { std::cell::Cell::new(None) };
    static GEMM_FORCED: std::cell::Cell<Option<GemmShape>> = const { std::cell::Cell::new(None) };
}

/// Run `f` with this thread's universal launch shapes fixed (tests, benches).
pub fn with_shapes<R>(
    gemv: Option<GemvShape>,
    gemm: Option<GemmShape>,
    f: impl FnOnce() -> R,
) -> R {
    let a = GEMV_FORCED.with(|v| v.replace(gemv));
    let b = GEMM_FORCED.with(|v| v.replace(gemm));
    let r = f();
    GEMV_FORCED.with(|v| v.set(a));
    GEMM_FORCED.with(|v| v.set(b));
    r
}

/// Universal GEMV of the contiguous f32 `x` (`[tokens, k]`, tokens ≤ 8) by the 2-bit weight
/// words `w` (`rows` rows of `rb` bytes): the `[tokens, rows]` output. Launch shape: the thread's
/// forced one, `KONYOK_UNI_GEMV`, autotune (`KONYOK_UNI_TUNE` not `0`), or [`GemvShape::DEFAULT`].
#[allow(clippy::too_many_arguments)]
pub fn gemv(
    w: &CubeTensor,
    x: &CubeTensor,
    rows: usize,
    k: usize,
    tokens: usize,
    rb: usize,
    group: u32,
) -> Result<CubeTensor> {
    use cubecl::tune::{LocalTuner, Tunable, TunableSet, TuneGroup, local_tuner};
    let client = x.client.clone();
    let out = kernel_output(
        client.clone(),
        x.device.clone(),
        [tokens, rows].into(),
        DType::F32,
    );
    let max_units = client
        .properties()
        .hardware
        .max_units_per_cube
        .min(client.properties().hardware.max_cube_dim.0);
    static ENV: std::sync::OnceLock<Option<GemvShape>> = std::sync::OnceLock::new();
    let fixed = GEMV_FORCED.with(|v| v.get()).or_else(|| {
        knob_shape(
            crate::knobs::plain::get().uni_gemv.as_deref(),
            &ENV,
            GemvShape::parse,
        )
    });
    if let Some(s) = fixed.or((!tune_on()).then_some(GemvShape::DEFAULT)) {
        let s = GemvShape {
            units: s.units.min(max_units as usize),
            ..s
        };
        gemv_with(s, w, x, &out, rows, k, tokens, rb, group)?;
        return Ok(out);
    }
    if cold_tune_on() {
        static COLD: konyok_kernel::tune::ColdTuner = konyok_kernel::tune::ColdTuner::new("konyok-uni-gemv");
        let pinned = GemvShape {
            units: GemvShape::DEFAULT.units.min(max_units as usize),
            ..GemvShape::DEFAULT
        };
        let cands = konyok_kernel::tune::order_pinned(
            GemvShape::candidates(max_units, GEMV_TUNE_TOKENS),
            &pinned,
            |s| s.units,
        );
        let key = GemvKey {
            rows,
            k,
            tokens,
            group,
        }
        .to_string();
        let i = COLD.pick(w, rows * rb, tune_version(), &key, &cands, &|&shape, wc| {
            if shape.rpc * tokens > 32 {
                return Err(Error::InvalidInput(format!(
                    "{shape}: too many accumulators for {tokens} tokens"
                )));
            }
            gemv_with(shape, wc, x, &out, rows, k, tokens, rb, group)
        })?;
        gemv_with(cands[i], w, x, &out, rows, k, tokens, rb, group)?;
        return Ok(out);
    }
    static TUNER: LocalTuner<GemvKey, cubecl::CubeTuneId> = local_tuner!("konyok-uni-gemv");
    let id = cubecl::CubeTuneId::new(&client, &x.device);
    let set = TUNER.init(&id, move || {
        let group_all = TuneGroup::<GemvKey>::new("all", |_| 1);
        let key_of = |i: &GemvIn| GemvKey {
            rows: i.3,
            k: i.4,
            tokens: i.5,
            group: i.7,
        };
        let mut set: TunableSet<GemvKey, GemvIn, ()> = TunableSet::new_cloning_inputs(key_of);
        for shape in GemvShape::candidates(max_units, GEMV_TUNE_TOKENS) {
            let t = Tunable::new(
                &shape.to_string(),
                move |(w, x, out, rows, k, tokens, rb, group): GemvIn| {
                    if shape.rpc * tokens > 32 {
                        return Err(format!(
                            "{shape}: too many accumulators for {tokens} tokens"
                        ));
                    }
                    gemv_with(shape, &w, &x, &out, rows, k, tokens, rb, group)
                        .map_err(|e| e.to_string())
                },
            )
            .group(&group_all, |_| 1);
            set = set.with(t);
        }
        set
    });
    TUNER.execute(
        &id,
        &client,
        set,
        (
            w.clone(),
            x.clone(),
            out.clone(),
            rows,
            k,
            tokens,
            rb,
            group,
        ),
    );
    Ok(out)
}

/// The token count the GEMV candidates are filtered for (`rpc · tokens ≤ 32` holds for all of them
/// at one token; launches with more tokens reject the shapes that exceed it).
const GEMV_TUNE_TOKENS: usize = 1;

/// One [`qgemm_cmma_h`] launch; returns the `[tokens, rows]` prefix view of a token-padded output.
#[allow(clippy::too_many_arguments)]
fn gemm_with(
    shape: GemmShape,
    mma: (usize, usize, usize),
    w: &CubeTensor,
    x: &CubeTensor,
    rows: usize,
    k: usize,
    tokens: usize,
    rb: usize,
    group: u32,
) -> Result<CubeTensor> {
    let client = x.client.clone();
    let tiles_t = tokens.div_ceil(shape.t);
    let padded = kernel_output(
        client.clone(),
        x.device.clone(),
        [tiles_t * shape.t, rows].into(),
        DType::F32,
    );
    cmma_gemm_into([w, x], [&padded], mma, [rows, k, tokens, rb], group, shape)?;
    Ok(CubeTensor::new_contiguous(
        client,
        x.device.clone(),
        [tokens, rows].into(),
        padded.handle.clone(),
        DType::F32,
    ))
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GemmKey {
    rows: usize,
    k: usize,
    /// tokens rounded up to a power of two (≥ 16)
    tokens: usize,
    group: u32,
}

impl std::fmt::Display for GemmKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "uni-gemm-{}x{}-t{}-g{}",
            self.rows, self.k, self.tokens, self.group
        )
    }
}

impl cubecl::tune::AutotuneKey for GemmKey {}

/// Tuner inputs; the output slot is filled by the winning launch.
type GemmIn = (
    CubeTensor,
    CubeTensor,
    usize,
    usize,
    usize,
    usize,
    u32,
    std::sync::Arc<std::sync::Mutex<Option<CubeTensor>>>,
);

/// Universal GEMM (see [`qgemm_cmma_h`]) of the contiguous f32 `x` (`[tokens, k]`) by the 2-bit
/// weight words `w`, on the half cooperative-matrix shape `mma` ([`gemm_wanted`]). Launch shape:
/// the thread's forced one, `KONYOK_UNI_GEMM`, autotune, or [`GemmShape::DEFAULT`].
#[allow(clippy::too_many_arguments)]
pub fn gemm(
    mma: (usize, usize, usize),
    w: &CubeTensor,
    x: &CubeTensor,
    rows: usize,
    k: usize,
    tokens: usize,
    rb: usize,
    group: u32,
) -> Result<CubeTensor> {
    use cubecl::tune::{LocalTuner, Tunable, TunableSet, TuneGroup, local_tuner};
    let client = x.client.clone();
    static ENV: std::sync::OnceLock<Option<GemmShape>> = std::sync::OnceLock::new();
    let fixed = GEMM_FORCED.with(|v| v.get()).or_else(|| {
        knob_shape(
            crate::knobs::plain::get().uni_gemm.as_deref(),
            &ENV,
            GemmShape::parse,
        )
    });
    let pinned = !tune_on() || konyok_kernel::tune::exact();
    if let Some(s) = fixed.or(pinned.then(|| GemmShape::default_for(&client))) {
        let s = if k.is_multiple_of(s.ks) {
            s
        } else {
            GemmShape { ks: 32, ..s }
        };
        return gemm_with(s, mma, w, x, rows, k, tokens, rb, group);
    }
    let hw = client.properties().hardware.clone();
    let frags = mma_shapes(&client);
    let flexible = flexible_mma(&client);
    if cold_tune_on() {
        static COLD: konyok_kernel::tune::ColdTuner = konyok_kernel::tune::ColdTuner::new("konyok-uni-gemm");
        let max_units = hw.max_units_per_cube.min(hw.max_cube_dim.0);
        let all: Vec<GemmShape> = GemmShape::candidates_for(&frags, flexible)
            .into_iter()
            .filter(|s| {
                s.launch(
                    mma,
                    hw.plane_size_min.max(1),
                    hw.plane_size_max.max(1),
                    max_units,
                    hw.max_shared_memory_size,
                )
                .is_some()
            })
            .collect();
        let fits =
            |s: &GemmShape| k.is_multiple_of(s.ks) && rows.is_multiple_of(s.frag.unwrap_or(mma).1);
        let top: Vec<GemmShape> = all
            .iter()
            .copied()
            .filter(|s| s.tensor_op() && fits(s))
            .collect();
        let cands = if top.is_empty() { all } else { top };
        let key = GemmKey {
            rows,
            k,
            tokens: tokens.next_power_of_two().max(16),
            group,
        }
        .to_string();
        let i = COLD.pick(w, rows * rb, tune_version(), &key, &cands, &|&shape, wc| {
            if !fits(&shape) {
                return Err(Error::InvalidInput(format!(
                    "{shape}: rows = {rows}, k = {k}"
                )));
            }
            gemm_with(shape, mma, wc, x, rows, k, tokens, rb, group).map(|_| ())
        })?;
        return gemm_with(cands[i], mma, w, x, rows, k, tokens, rb, group);
    }
    static TUNER: LocalTuner<GemmKey, cubecl::CubeTuneId> = local_tuner!("konyok-uni-gemm");
    let id = cubecl::CubeTuneId::new(&client, &x.device);
    let set = TUNER.init(&id, move || {
        let group_all = TuneGroup::<GemmKey>::new("all", |_| 1);
        let key_of = |i: &GemmIn| GemmKey {
            rows: i.2,
            k: i.3,
            tokens: i.4.next_power_of_two().max(16),
            group: i.6,
        };
        let mut set: TunableSet<GemmKey, GemmIn, ()> = TunableSet::new_cloning_inputs(key_of);
        let max_units = hw.max_units_per_cube.min(hw.max_cube_dim.0);
        for shape in GemmShape::candidates_for(&frags, flexible) {
            if shape
                .launch(
                    mma,
                    hw.plane_size_min.max(1),
                    hw.plane_size_max.max(1),
                    max_units,
                    hw.max_shared_memory_size,
                )
                .is_none()
            {
                continue;
            }
            let n = shape.frag.unwrap_or(mma).1;
            let level = if shape.tensor_op() { 2 } else { 1 };
            let t = Tunable::new(
                &shape.to_string(),
                move |(w, x, rows, k, tokens, rb, group, slot): GemmIn| {
                    if !k.is_multiple_of(shape.ks) {
                        return Err(format!("{shape}: k = {k}"));
                    }
                    if !rows.is_multiple_of(n) {
                        return Err(format!("{shape}: rows = {rows}"));
                    }
                    let o = gemm_with(shape, mma, &w, &x, rows, k, tokens, rb, group)
                        .map_err(|e| e.to_string())?;
                    *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(o);
                    Ok::<(), String>(())
                },
            )
            .group(&group_all, move |key: &GemmKey| {
                if key.k % shape.ks == 0 && key.rows % n == 0 {
                    level
                } else {
                    -1
                }
            });
            set = set.with(t);
        }
        set
    });
    let slot = std::sync::Arc::new(std::sync::Mutex::new(None));
    TUNER.execute(
        &id,
        &client,
        set,
        (
            w.clone(),
            x.clone(),
            rows,
            k,
            tokens,
            rb,
            group,
            slot.clone(),
        ),
    );
    let out = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
    out.ok_or_else(|| Error::Internal("universal GEMM: the tuner ran no launch".into()))
}

/// M4-S8k, `q.uni_gemv`, a = `[rows, k, tokens, rb, group, shape.units, shape.rpc,
/// shape.depth]`; moved from [`gemv_with`] (
/// `crates/konyok-quant/src/cube/universal.rs:798–840`, the `qgemv_uni::launch_unchecked` at :820;
/// `grid(rows.div_ceil(shape.rpc))`, `max_planes`, `hw_f16` inside). `ins = [w, x]` (weight words,
/// contiguous `[tokens, k]` f32), `outs = [out]` (`[tokens, rows]` f32). `shape` as the caller
/// clamped it (`units ≤ max_units`). Afterwards `gemv_with(shape, w, x, out, ..)` is
/// `uni_gemv_into([w, x], [out], [rows, k, tokens, rb], group, shape)`.
pub(crate) fn uni_gemv_into(
    ins: [&CubeTensor; 2],
    outs: [&CubeTensor; 1],
    [rows, k, tokens, rb]: [usize; 4],
    group: u32,
    shape: GemvShape,
) -> Result<()> {
    let a: Vec<u32> = vec![
        rows as u32,
        k as u32,
        tokens as u32,
        rb as u32,
        group,
        shape.units as u32,
        shape.rpc as u32,
        shape.depth as u32,
    ];
    let _t = konyok_backend::ltrace::scope("q.uni_gemv", &a);
    let [w, x] = ins;
    let [out] = outs;
    let client = &x.client;
    GEMV_LAUNCHES.fetch_add(1, Ordering::Relaxed);
    // SAFETY: cube c covers rows c·rpc .. +rpc (extra cubes of the 2-D grid and rows past `rows`
    unsafe {
        qgemv_uni::launch_unchecked(
            client,
            grid(rows.div_ceil(shape.rpc))?,
            CubeDim::new_1d(u32_of(shape.units, "units")?),
            w.clone().into_tensor_arg(),
            x.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            u32_of(rows, "rows")?,
            u32_of(k, "k")?,
            u32_of(rb, "row bytes")?,
            group,
            tokens,
            shape.rpc,
            shape.units,
            shape.depth,
            max_planes(client, shape.units),
            hw_f16(client),
        );
    }
    Ok(())
}

/// M4-S8l, `q.cmma_gemm`, a = `[mma.0, mma.1, mma.2, rows, k, tokens, rb, group, shape.t,
/// shape.r, shape.pt, shape.pr, shape.ks, frag.0, frag.1, frag.2]` (`frag` = `shape.frag`, `[0, 0,
/// 0]` when `None`); moved from [`gemm_with`] (
/// `crates/konyok-quant/src/cube/universal.rs:952–1017`, the `qgemm_cmma_h::launch_unchecked` at :991;
/// `shape.launch(..)`, the `k` / `rows` / grid checks and `hw_f16` inside, verbatim). `ins = [w,
/// x]`, `outs = [padded]` (`[tokens.div_ceil(shape.t)·shape.t, rows]` f32, the token-padded output
/// `gemm_with` allocates; only rows `< tokens` are written). Afterwards `gemm_with` = allocate
/// `padded` + this + `CubeTensor::new_contiguous(.., [tokens, rows], padded.handle, ..)`.
pub(crate) fn cmma_gemm_into(
    ins: [&CubeTensor; 2],
    outs: [&CubeTensor; 1],
    mma: (usize, usize, usize),
    [rows, k, tokens, rb]: [usize; 4],
    group: u32,
    shape: GemmShape,
) -> Result<()> {
    let frag = shape.frag.unwrap_or((0, 0, 0));
    let a: Vec<u32> = vec![
        mma.0 as u32,
        mma.1 as u32,
        mma.2 as u32,
        rows as u32,
        k as u32,
        tokens as u32,
        rb as u32,
        group,
        shape.t as u32,
        shape.r as u32,
        shape.pt as u32,
        shape.pr as u32,
        shape.ks as u32,
        frag.0 as u32,
        frag.1 as u32,
        frag.2 as u32,
    ];
    let _t = konyok_backend::ltrace::scope("q.cmma_gemm", &a);
    let client = ins[1].client.clone();
    let hw = &client.properties().hardware;
    let max_units = hw.max_units_per_cube.min(hw.max_cube_dim.0);
    let l = shape
        .launch(
            mma,
            hw.plane_size_min.max(1),
            hw.plane_size_max.max(1),
            max_units,
            hw.max_shared_memory_size,
        )
        .ok_or_else(|| Error::InvalidInput(format!("{shape} does not fit this device")))?;
    if !k.is_multiple_of(shape.ks) {
        return Err(Error::InvalidInput(format!(
            "{shape}: k = {k} not a multiple of {}",
            shape.ks
        )));
    }
    if !rows.is_multiple_of(l.n) {
        return Err(Error::InvalidInput(format!(
            "{shape}: rows = {rows} not a multiple of the fragment's {}",
            l.n
        )));
    }
    let (tiles_t, tiles_r) = (tokens.div_ceil(shape.t), rows.div_ceil(shape.r));
    if tiles_t > 65_535 || tiles_r > 65_535 {
        return Err(Error::InvalidInput(format!(
            "GEMM grid too large: {rows} rows x {tokens} tokens"
        )));
    }
    GEMM_LAUNCHES.fetch_add(1, Ordering::Relaxed);
    // SAFETY: cube (X, Y) covers tokens T·X .. +T and rows R·Y .. +R; weight reads are guarded by
    unsafe {
        qgemm_cmma_h::launch_unchecked(
            &client,
            CubeCount::Static(
                u32_of(tiles_t, "token tiles")?,
                u32_of(tiles_r, "row tiles")?,
                1,
            ),
            CubeDim::new_1d(u32_of(l.units, "units")?),
            ins[0].clone().into_tensor_arg(),
            ins[1].clone().into_tensor_arg(),
            outs[0].clone().into_tensor_arg(),
            u32_of(rows, "rows")?,
            u32_of(k, "k")?,
            u32_of(tokens, "tokens")?,
            u32_of(rb, "row bytes")?,
            group,
            l.m,
            l.n,
            l.kf,
            l.bt,
            l.br,
            shape.pt,
            shape.pr,
            shape.ks,
            l.units,
            l.vpp,
            hw_f16(&client),
        );
    }
    Ok(())
}

/// The plane width and planes per cube a `units`-thread cube runs with on this client (probe).
pub fn probe_planes(
    client: &cubecl::client::Client,
    device: &burn_cubecl::CubeDevice,
    units: u32,
) -> Result<(u32, u32)> {
    let out = kernel_output(client.clone(), device.clone(), [2].into(), DType::U32);
    // SAFETY: one cube; unit 0 writes out[0], out[1] of the 2-element output.
    unsafe {
        plane_probe::launch_unchecked(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(units),
            out.clone().into_tensor_arg(),
        );
    }
    let bytes = client
        .read_one(out.handle.clone())
        .map_err(|e| Error::Internal(format!("probe read: {e:?}")))?;
    let v: &[u32] = bytemuck::cast_slice(&bytes);
    Ok((v[0], v[1]))
}

#[cfg(test)]
#[path = "universal_s8_tests.rs"]
mod s8_tests;

#[cfg(test)]
mod tune_version_tests {
    /// The compile-time hash gives the version string `src_version` gave over the source text,
    /// so tuner caches keyed by it stay valid.
    #[test]
    fn noleak_tune_version_equals_src_version() {
        let text =
            konyok_kernel::tune::src_version(env!("CARGO_PKG_VERSION"), include_str!("universal.rs"));
        assert_eq!(super::tune_version(), text);
    }
}
