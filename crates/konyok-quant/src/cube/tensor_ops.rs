// SPDX-License-Identifier: Apache-2.0

//! Metal prefill GEMM on the GPU's matrix units (`mpp::tensor_ops::matmul2d`, the Metal 4 tensor
//! API that llama.cpp's `kernel_mul_mm` uses on M5): hand-written MSL launched through CubeCL's
//! precompiled-kernel path (`CubeKernel::source`, wgpu MSL passthrough; the layout patch is in
//! `vendor/cubecl-wgpu`, `precompiled_msl_bindings`). Only the 2-bit codec (`KIND_AFFINE2`:
//! Q2_0 / PQ2_0), whose dequantised weights `(code − 1)·d` with an f16 `d` are exact in half.
//!
//! Structure (llama.cpp-hh `kernel_mul_mm`, tensor path): a threadgroup owns `ra` weight rows ×
//! `rt` tokens; per `ks`-value K step its threads dequantise the rows' weights once into
//! threadgroup memory (half), and `matmul2d` multiplies them with the activations read straight
//! from device memory, accumulating in an f32 cooperative tensor. In `HiLo` one staged tile
//! serves two runs (the hi plane, then the lo plane of the activations); r3-int1 staged it twice
//! and ran one K = 64 run over interleaved halves (`KONYOK_QGEMM_TOPS_V1=1` keeps that, for A/B).
//!
//! Numerics (`TopsMode`; selected by [`TopsSelect`]: `konyok --prefill-gemm`, the serve
//! config's `[metal] prefill_gemm`, or `KONYOK_QGEMM_TOPS=half|hilo|half-big|off`):
//! - `HalfScaled` (`half`): the `hi` plane of `HiLo` alone (one matmul): ~2.7e-5 of Σ|w·x|,
//!   llama.cpp's precision class. Its Metal `kernel_mul_mm` rounds the activations to half as they
//!   are, and a |x| above 65504 overflows there; the per-token power of two excludes that and
//!   changes no bit of an activation that is normal in half.
//! - `HiLo` (`hilo`): the f32 activations are split per token as `x·2^e = hi + lo` with `hi`,
//!   `lo` half and `2^e` a power of two that puts the token's max |x| in [2^13, 2^14) (exact
//!   scaling, no overflow in half); two non-relaxed half matmuls into one f32 accumulator, the
//!   result scaled back by `2^−e`. Products `w·hi`, `w·lo` are exact in f32 (11 × 11 bits) and
//!   `hi + lo` carries 22 of x's 24 bits, so the result is an f32-accurate dot in the matrix
//!   unit's summation order (measured on the M5 Ultra for 17408×5120 t512: max error 1.9e-7 of
//!   Σ|w·x|, the sequential f32 FMA order's own error is 2.0e-7). Not bit-equal to any
//!   documented order — F32 mode claims none on Metal.
//!
//! `KONYOK_QGEMM_TOPS=0` (`off`) keeps the simdgroup f32 kernel (`qgemm_f32_sg`);
//! `KONYOK_QGEMM_TOPS_TILE=ra,rt,sg[,ks[,db]]` overrides the tile (benches).

use super::u32_of;
use cubecl::ir::{UIntKind, metadata::Info, settings::Dim3};
use cubecl::prelude::*;
use cubecl::server::{Handle, KernelArguments, MetadataBindingInfo};
use konyok_backend::cubecl;
use konyok_core::{Error, Result};

/// Activation precision of the tensor-op GEMM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TopsMode {
    /// f32 activations as hi + lo halves (two matmuls): f32-accurate.
    HiLo,
    /// half activations as they are (one matmul): the k-quant and MoE GEMMs only, the 2-bit GEMM
    /// refuses it.
    Half,
    /// W(ternary·int7)A8 on the int8 matrix units ([`gemm_source_i8`]): activations int8 per token
    /// (absmax / 127), each weight group's scale `d` folded into the int8 weights as
    /// `m = rint(d · 127 / max_row |d|)`, int32 accumulation over the whole K, one f32 rescale
    /// per output. LOSSY on both sides (an experiment, `KONYOK_QGEMM_TOPS=int8`).
    Int8,
    /// half activations scaled per token by `HiLo`'s power of two (one matmul): 2-bit GEMM only.
    HalfScaled,
}

/// Tile: `ra` weight rows × `rt` tokens per threadgroup of `sg` simdgroups; `ks` weight values
/// dequantised per K step (one staging of `ra × ks` halves, read by the hi and the lo run), `db`
/// double-buffered staging (one barrier per step instead of two).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TopsTile {
    pub ra: usize,
    pub rt: usize,
    pub sg: usize,
    pub ks: usize,
    pub db: bool,
}

impl TopsTile {
    pub const fn new(ra: usize, rt: usize, sg: usize, ks: usize, db: bool) -> TopsTile {
        TopsTile { ra, rt, sg, ks, db }
    }

    /// Parses `ra,rt,sg[,ks[,db]]` (`ks` default 32, `db` 0/1 default 1).
    pub fn parse(v: &str) -> Option<TopsTile> {
        let n: Vec<usize> = v.split(',').filter_map(|p| p.trim().parse().ok()).collect();
        let t = TopsTile::new(
            *n.first()?,
            *n.get(1)?,
            *n.get(2)?,
            n.get(3).copied().unwrap_or(32),
            n.get(4).copied().unwrap_or(1) != 0,
        );
        t.valid().then_some(t)
    }

    /// `KONYOK_QGEMM_TOPS_TILE=ra,rt,sg[,ks[,db]]` (read once; `KONYOK_QGEMM_TOPS_TILE_LONG` the same for
    /// the long-K shapes only) or the default for the shape (`rows` × `k`). Chosen on whole
    /// bonsai pp512 passes (`konyok bench`, one binary, interleaved, 12-02), not on the
    /// isolated kernel: a scratch microbench ranked k64 / double-buffered / 64×128 tiles first
    /// (17408×5120 1.69 vs 1.75 ms), but in the pass they lose (k64 842, double-buffered 800-830,
    /// 64×128 825 t/s). Default: 128 rows × 64 tokens for long K (≥ 6144: ffn_down, ssm_out,
    /// attn_output), 64 × 64 otherwise, both k32 single-buffered: 870-872 t/s against r3-int1's
    /// interleaved kernel 861 (`KONYOK_QGEMM_TOPS_V1=1`).
    pub fn for_shape(rows: usize, k: usize) -> TopsTile {
        static ENV: std::sync::OnceLock<Option<TopsTile>> = std::sync::OnceLock::new();
        let env =
            ENV.get_or_init(|| TopsTile::parse(crate::knobs::gemm::get().tops_tile.as_deref()?));
        static LONG: std::sync::OnceLock<Option<TopsTile>> = std::sync::OnceLock::new();
        let long = LONG
            .get_or_init(|| TopsTile::parse(crate::knobs::gemm::get().tops_tile_long.as_deref()?));
        let is_long = k >= 6144 && rows <= 8192;
        match (env, long) {
            (_, Some(t)) if is_long => return *t,
            (Some(t), _) => return *t,
            _ => {}
        }
        if is_long {
            TopsTile::new(128, 64, 4, 32, false)
        } else {
            TopsTile::new(64, 64, 4, 32, false)
        }
    }
    pub fn valid(self) -> bool {
        [1, 2, 4, 8].contains(&self.sg)
            && self.ra.is_multiple_of(16)
            && self.rt.is_multiple_of(16)
            && (16..=256).contains(&self.ra)
            && (16..=256).contains(&self.rt)
            && [32, 64, 128].contains(&self.ks)
            && (if self.db { 2 } else { 1 }) * self.ra * self.ks * 2 <= 32_768
    }
}

/// Which activation precision the prefill tensor-op GEMM uses, process-wide (see [`mode_for`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TopsSelect {
    /// The tensor-op GEMM off: the simdgroup f32 kernel (`qgemm_f32_sg`).
    Off,
    /// f32 activations as hi + lo halves (two matmuls): f32-accurate, ~0.65x of `Half`'s speed.
    HiLo,
    /// Half activations, scaled per token so that none overflows (one matmul): llama.cpp
    /// `kernel_mul_mm`'s precision class.
    Half,
    /// `Half` for weights with a side ≥ 16384 (bonsai's FFN), `HiLo` otherwise (an experiment).
    HalfBig,
    /// int8 activations (per-token absmax) on the int8 matrix units: the fastest, lossy
    /// (KL ~1e-4 vs `HiLo`). The default since 2026-12-02 (perf-all: max performance).
    Int8,
}

impl TopsSelect {
    /// The default when neither [`select`] nor `KONYOK_QGEMM_TOPS` says otherwise.
    pub const DEFAULT: TopsSelect = TopsSelect::Int8;

    /// Parses `int8` (or `fast`), `half`, `hilo` (or `exact`), `half-big`, `off` (or `0`).
    pub fn parse(v: &str) -> Option<TopsSelect> {
        match v.trim() {
            "int8" | "fast" => Some(TopsSelect::Int8),
            "half" => Some(TopsSelect::Half),
            "hilo" | "exact" => Some(TopsSelect::HiLo),
            "half-big" => Some(TopsSelect::HalfBig),
            "off" | "0" => Some(TopsSelect::Off),
            _ => None,
        }
    }

    /// The name [`TopsSelect::parse`] reads.
    pub const fn name(self) -> &'static str {
        match self {
            TopsSelect::Off => "off",
            TopsSelect::HiLo => "hilo",
            TopsSelect::Half => "half",
            TopsSelect::HalfBig => "half-big",
            TopsSelect::Int8 => "int8",
        }
    }
}

static SELECTED: std::sync::OnceLock<TopsSelect> = std::sync::OnceLock::new();

thread_local! {
    static SCOPED: std::cell::Cell<Option<TopsSelect>> = const { std::cell::Cell::new(None) };
}

/// Fixes the process-wide selection (the CLI's `--prefill-gemm`, the serve config's
/// `[metal] prefill_gemm`); it wins over `KONYOK_QGEMM_TOPS`. Call it before the first prefill:
/// once a GEMM has read the selection it is fixed, and a different value is an error.
pub fn select(sel: TopsSelect) -> Result<()> {
    let got = *SELECTED.get_or_init(|| sel);
    if got == sel {
        Ok(())
    } else {
        Err(Error::InvalidInput(format!(
            "prefill GEMM mode is already {}; cannot switch to {} in this process",
            got.name(),
            sel.name()
        )))
    }
}

/// The process-wide selection: [`select`]'s, else `KONYOK_QGEMM_TOPS` (read once; an unknown value
/// is warned about and ignored), else [`TopsSelect::DEFAULT`].
pub fn selected() -> TopsSelect {
    if let Some(s) = SCOPED.with(std::cell::Cell::get) {
        return s;
    }
    *SELECTED.get_or_init(|| {
        let set = crate::knobs::gemm::get();
        if !set.half_xt {
            tracing::warn!("quant.gemm.half_xt (KONYOK_HALF_XT) has no effect any more");
        }
        match set.tops.as_deref() {
            Some(v) => TopsSelect::parse(v).unwrap_or_else(|| {
                tracing::warn!(value = %v, "KONYOK_QGEMM_TOPS: expected int8|half|hilo|half-big|off; using the default");
                TopsSelect::DEFAULT
            }),
            None => TopsSelect::DEFAULT,
        }
    })
}

/// Makes `sel` this thread's selection until the guard drops (tests: one numerics class per
/// test, whatever the process default or the other tests' threads use).
pub fn select_on_thread(sel: TopsSelect) -> ThreadSelect {
    ThreadSelect(SCOPED.with(|c| c.replace(Some(sel))))
}

/// See [`select_on_thread`]; restores the thread's previous selection on drop.
#[must_use]
#[derive(Debug)]
pub struct ThreadSelect(Option<TopsSelect>);

impl Drop for ThreadSelect {
    fn drop(&mut self) {
        SCOPED.with(|c| c.set(self.0));
    }
}

/// Runs `f` with `sel` as this thread's selection ([`select_on_thread`]).
pub fn with_selected<R>(sel: TopsSelect, f: impl FnOnce() -> R) -> R {
    let _g = select_on_thread(sel);
    f()
}

/// The mode the 2-bit tensor-op GEMM runs in for a `rows` × `k` weight, or `None` when it is off
/// (see [`selected`]).
pub fn mode_for(rows: usize, k: usize) -> Option<TopsMode> {
    match selected() {
        TopsSelect::Off => None,
        TopsSelect::HiLo => Some(TopsMode::HiLo),
        TopsSelect::Half => Some(TopsMode::HalfScaled),
        TopsSelect::HalfBig if rows.max(k) >= 16_384 => Some(TopsMode::HalfScaled),
        TopsSelect::HalfBig => Some(TopsMode::HiLo),
        TopsSelect::Int8 => Some(TopsMode::Int8),
    }
}

/// [`mode_for`] for the block-format (`kq` / MoE) GEMMs, which stage weights as half and have no
/// scaled or int8 variant: `HalfScaled` and `Int8` (the ternary weights' default) run them in
/// `Half`, the llama.cpp `mul_mm` precision class.
pub fn mode_for_kq(rows: usize, k: usize) -> Option<TopsMode> {
    match mode_for(rows, k) {
        Some(TopsMode::Int8 | TopsMode::HalfScaled) => Some(TopsMode::Half),
        m => m,
    }
}

/// [`mode_for`] where the shape does not matter (benches).
pub fn mode() -> Option<TopsMode> {
    mode_for(0, 0)
}

/// `quant.gemm.tops_v1` (`KONYOK_QGEMM_TOPS_V1=1`): r3-int1's interleaved hi/lo GEMM ([`gemm_source_v1`]), for A/B.
fn v1() -> bool {
    crate::knobs::gemm::get().tops_v1
}

/// Tensor-op GEMM launches so far in this process (benches and tests report which kernel ran).
static LAUNCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Number of tensor-op GEMM launches so far in this process.
pub fn launches() -> u64 {
    LAUNCHES.load(std::sync::atomic::Ordering::Relaxed)
}

/// A hand-written MSL kernel: the source is the kernel (its id hashes the source).
pub(crate) struct MslKernel {
    pub(crate) name: &'static str,
    pub(crate) entry: String,
    pub(crate) source: String,
    pub(crate) threads: u32,
}

impl KernelMetadata for MslKernel {
    fn name(&self) -> &'static str {
        self.name
    }
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .info(self.source.clone())
            .cube_dim(CubeDim::new_1d(self.threads).into())
    }
    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}

impl CubeKernel for MslKernel {
    fn define(&self) -> KernelDefinition {
        let mut settings = KernelSettings::new(
            Dim3::from(CubeDim::new_1d(self.threads)),
            ExecutionMode::Unchecked,
            AddressType::U32,
        );
        settings.kernel_name = self.entry.clone();
        KernelDefinition {
            body: Scope::root(settings.clone()),
            settings,
            info: Info::default(),
        }
    }
    fn source(&self) -> Option<PrecompiledSource> {
        Some(PrecompiledSource {
            source: self.source.clone(),
            entrypoint_name: self.entry.clone(),
            lang: "msl",
        })
    }
}

const SPLIT_THREADS: u32 = 256;

/// Per token t (one threadgroup): s = 2^e with max|x_t|·s in [2^13, 2^14) (1 for an all-zero or
/// non-finite row), hi = half(x·s), lo = half(x·s − hi), inv[t] = 2^−e. Buffers: x [tokens, k]
/// f32 (k a multiple of 32), xh [2, tokens, k] half (the hi plane, then the lo plane), inv
/// [tokens] f32; info: k, tokens. [`scaled_half_source`] is the same pass without the lo plane.
const SPLIT_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void konyok_split_hilo(
    device const float* x [[buffer(0)]],
    device half* xh [[buffer(1)]],
    device float* inv [[buffer(2)]],
    device const ulong* info [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sgi [[simdgroup_index_in_threadgroup]]) {
    const uint k = (uint)info[0];
    const ulong plane = (ulong)info[1] * k;
    const ulong base = (ulong)tg.x * k;
    threadgroup uint red[8];
    uint m = 0;
    for (uint i = tid; i < k; i += 256) {
        m = max(m, as_type<uint>(x[base + i]) & 0x7fffffffu);
    }
    m = simd_max(m);
    if (lane == 0) { red[sgi] = m; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = red[0];
    for (ushort j = 1; j < 8; j++) { m = max(m, red[j]); }
    int n = 0;
    const int ex = (int)(m >> 23);
    if (m != 0u && ex < 255) {
        n = clamp(13 + 127 - max(ex, 1), -126, 127);
    }
    const float s = as_type<float>((uint)(127 + n) << 23);
    if (tid == 0) {
        inv[tg.x] = n == 127 ? as_type<float>(1u << 22) : as_type<float>((uint)(127 - n) << 23);
    }
    for (uint i = tid; i < k; i += 256) {
        const float v = x[base + i] * s;
        const half h = (half)v;
        if (info[2] != 0) {
            const ulong o = 2 * base + 64 * (i / 32) + i % 32;
            xh[o] = h;
            xh[o + 32] = (half)(v - (float)h);
        } else {
            xh[base + i] = h;
            xh[plane + base + i] = (half)(v - (float)h);
        }
    }
}
"#;
/// The part of [`SPLIT_SRC`] that stores the two planes.
const SPLIT_STORE: &str = r#"        const half h = (half)v;
        if (info[2] != 0) {
            const ulong o = 2 * base + 64 * (i / 32) + i % 32;
            xh[o] = h;
            xh[o + 32] = (half)(v - (float)h);
        } else {
            xh[base + i] = h;
            xh[plane + base + i] = (half)(v - (float)h);
        }
"#;
/// `HalfScaled`'s operand: [`SPLIT_SRC`]'s scale and hi plane, xh [tokens, k] half.
pub(super) fn scaled_half_source() -> String {
    SPLIT_SRC
        .replace("konyok_split_hilo", "konyok_scale_half")
        .replace("    const ulong plane = (ulong)info[1] * k;\n", "")
        .replace(SPLIT_STORE, "        xh[base + i] = (half)v;\n")
}
/// The GEMM kernel's source for a tile, mode, weight group (a compile-time constant) and `nw`
/// weights in one grid. Buffers: w0..w{nw-1} (the weight bytes), xa, inv, out0.. ([tokens,
/// rows_i] f32); info: k, tokens, then per weight rows, row bytes, row tiles.
/// `HiLo`: xa is [2, tokens, k] half (hi plane, lo plane); per K step the `ra × ks` weight tile is
/// dequantised once into threadgroup memory and two `matmul2d` runs (hi, then lo) accumulate into
/// one f32 cooperative tensor; xb is unused. `HalfScaled`: xa is the hi plane alone, one run per
/// step.
fn gemm_source(tile: TopsTile, mode: TopsMode, group: u32, nw: usize) -> (String, String) {
    let TopsTile { ra, rt, sg, ks, db } = tile;
    let threads = 32 * sg;
    let hilo = mode == TopsMode::HiLo;
    let nb = if db { 2 } else { 1 };
    let entry = format!(
        "konyok_qgemm_tops_{ra}x{rt}s{sg}k{ks}{}g{group}w{nw}{}",
        if db { "d" } else { "" },
        if hilo { "_hilo2" } else { "_half2" }
    );
    let mut params = String::new();
    for i in 0..nw {
        params += &format!("    device const uchar* w{i} [[buffer({i})]],\n");
    }
    params += &format!(
        "    device const half* xa [[buffer({nw})]],\n    device const float* inv [[buffer({})]],\n",
        nw + 1
    );
    for i in 0..nw {
        params += &format!("    device float* out{i} [[buffer({})]],\n", nw + 2 + i);
    }
    params += &format!("    device const ulong* info [[buffer({})]],\n", 2 * nw + 2);
    let mut select = String::from(
        "    device const uchar* w = w0;\n    device float* out = out0;\n    int rows = (int)info[2];\n    ulong rb = info[3];\n    int ty = (int)tg.y;\n",
    );
    let mut close = String::new();
    for i in 1..nw {
        select += &format!(
            "    if (ty >= (int)info[{f}]) {{ ty -= (int)info[{f}]; w = w{i}; out = out{i}; rows = (int)info[{r}]; rb = info[{b}];\n",
            f = 4 + 3 * (i - 1),
            r = 2 + 3 * i,
            b = 3 + 3 * i,
        );
        close += "    }";
    }
    if !close.is_empty() {
        select += &close;
        select += "\n";
    }
    let lo_run = if hilo {
        "        auto tBl = tensor((device half*)xa + plane + lk + t0 * K, dextents<int32_t, 2>({ks}, N - t0), array<int, 2>({{1, K}}));\n        mm.run(tBl, tAv, cT);\n"
            .replace("{ks}", &ks.to_string())
            .replace("{{", "{")
            .replace("}}", "}")
    } else {
        String::new()
    };
    let scale = "            const int t = t0 + id[1];\n            if (t < N) { cT[i] *= inv[t]; }\n";
    let buf = if db {
        format!("sa + (step & 1) * {ra} * {ks}")
    } else {
        "sa".to_string()
    };
    let tail_barrier = if db {
        ""
    } else {
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    };
    let bb = 2 + group / 4;
    let src = format!(
        r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
[[max_total_threads_per_threadgroup({threads})]] [[kernel]] void {entry}(
{params}    uint3 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {{
    const int K = (int)info[0];
    const int N = (int)info[1];
{select}    const ulong plane = (ulong)N * (ulong)K;
    alignas(16) threadgroup half sa[{nb} * {ra} * {ks}];
    const int r0 = ty * {ra};
    const int t0 = (int)tg.x * {rt};
    auto tB = tensor((device half*)xa, dextents<int32_t, 2>(K, N), array<int, 2>({{1, K}}));
    auto tA = tensor((threadgroup half*)sa, dextents<int32_t, 2>({ks}, {ra}), array<int, 2>({{1, {ks}}}));
    matmul2d<matmul2d_descriptor({rt}, {ra}, static_cast<int>(dynamic_extent), false, true, false,
             matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<{sg}>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
        if (cT.is_valid_element(i)) {{ cT[i] = 0.0f; }}
    }}
    int step = 0;
    for (int lk = 0; lk < K; lk += {ks}, step++) {{
        threadgroup half* buf = {buf};
        for (int it = tid; it < {ra} * ({ks} / 16); it += {threads}) {{
            const int row = it / ({ks} / 16);
            const int c16 = it % ({ks} / 16);
            const int k0 = lk + 16 * c16;
            const int r = r0 + row;
            threadgroup half* dst = buf + row * {ks} + 16 * c16;
            if (r < rows) {{
                device const uchar* blk = w + (ulong)r * rb + (ulong)(k0 / {group}) * {bb};
                const half d = as_type<half>(*(device const ushort*)blk);
                device const ushort* q = (device const ushort*)(blk + 2 + (k0 % {group}) / 4);
                const uint b = (uint)q[0] | ((uint)q[1] << 16);
                #pragma unroll
                for (int i = 0; i < 4; i++) {{
                    const uint c = b >> (8 * i);
                    *(threadgroup half4*)(dst + 4 * i) = (half4(ushort4((ushort)c, (ushort)(c >> 2), (ushort)(c >> 4), (ushort)(c >> 6)) & ushort4(3)) - 1.0h) * d;
                }}
            }} else {{
                #pragma unroll
                for (int i = 0; i < 4; i++) {{
                    *(threadgroup half4*)(dst + 4 * i) = half4(0.0h);
                }}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tAv = tensor((threadgroup half*)buf, dextents<int32_t, 2>({ks}, {ra}), array<int, 2>({{1, {ks}}}));
        auto tBv = tensor((device half*)xa + lk + t0 * K, dextents<int32_t, 2>({ks}, N - t0), array<int, 2>({{1, K}}));
        mm.run(tBv, tAv, cT);
{lo_run}{tail_barrier}    }}
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
        if (cT.is_valid_element(i)) {{
            auto id = cT.get_multidimensional_index(i);
{scale}        }}
    }}
    auto tD = tensor(out, dextents<int32_t, 2>(rows, N), array<int, 2>({{1, rows}}));
    cT.store(tD.slice(r0, t0));
}}
"#
    );
    (entry, src)
}
/// r3-int1's GEMM (`KONYOK_QGEMM_TOPS_V1=1`, A/B only): the hi/lo halves interleaved per 32-value chunk
/// and the weight tile staged twice, one K = 64 run per 32-value step. The kernel's source for a tile, mode and weight group (a compile-time constant). Buffers:
/// w (the weight bytes), xa, xb, inv, out [tokens, rows] f32; info: rows, k, tokens, row bytes.
/// `HiLo`: xa is the interleaved [tokens, 2k] hi/lo buffer (per 32-value chunk: 32 hi, then 32
/// lo) and the weight tile is staged twice side by side, so one K = 64 `matmul2d` run covers
/// both halves; xb is unused. `Half`: xa is [tokens, k] half.
fn gemm_source_v1(tile: TopsTile, mode: TopsMode, group: u32) -> (String, String) {
    let TopsTile { ra, rt, sg, .. } = tile;
    let threads = 32 * sg;
    let hilo = mode == TopsMode::HiLo;
    let kw = if hilo { 64 } else { 32 };
    let xmul = if hilo { 2 } else { 1 };
    let entry = format!(
        "konyok_qgemm_tops_{ra}x{rt}s{sg}g{group}{}",
        if hilo { "_hilo" } else { "_half" }
    );
    let dup = if hilo {
        "                *(threadgroup half4*)(dst + 32 + 4 * i) = v;\n"
    } else {
        ""
    };
    let dupz = if hilo {
        "                *(threadgroup half4*)(dst + 32 + 4 * i) = half4(0.0h);\n"
    } else {
        ""
    };
    let scale = "            const int t = t0 + id[1];\n            if (t < N) { cT[i] *= inv[t]; }\n";
    let bb = 2 + group / 4;
    let src = format!(
        r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
[[max_total_threads_per_threadgroup({threads})]] [[kernel]] void {entry}(
    device const uchar* w [[buffer(0)]],
    device const half* xa [[buffer(1)]],
    device const half* xb [[buffer(2)]],
    device const float* inv [[buffer(3)]],
    device float* out [[buffer(4)]],
    device const ulong* info [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {{
    const int rows = (int)info[0];
    const int K = (int)info[1];
    const int N = (int)info[2];
    const ulong rb = info[3];
    const int KX = {xmul} * K;
    alignas(16) threadgroup half sa[{ra} * {kw}];
    const int r0 = (int)tg.y * {ra};
    const int t0 = (int)tg.x * {rt};
    auto tB = tensor((device half*)xa, dextents<int32_t, 2>(KX, N), array<int, 2>({{1, KX}}));
    auto tA = tensor((threadgroup half*)sa, dextents<int32_t, 2>({kw}, {ra}), array<int, 2>({{1, {kw}}}));
    matmul2d<matmul2d_descriptor({rt}, {ra}, static_cast<int>(dynamic_extent), false, true, false,
             matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<{sg}>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
        if (cT.is_valid_element(i)) {{ cT[i] = 0.0f; }}
    }}
    for (int lk = 0; lk < K; lk += 32) {{
        for (int it = tid; it < {ra} * 2; it += {threads}) {{
            const int row = it >> 1;
            const int k0 = lk + 16 * (it & 1);
            const int r = r0 + row;
            threadgroup half* dst = sa + row * {kw} + 16 * (it & 1);
            if (r < rows) {{
                device const uchar* blk = w + (ulong)r * rb + (ulong)(k0 / {group}) * {bb};
                const half d = as_type<half>(*(device const ushort*)blk);
                device const ushort* q = (device const ushort*)(blk + 2 + (k0 % {group}) / 4);
                const uint b = (uint)q[0] | ((uint)q[1] << 16);
                #pragma unroll
                for (int i = 0; i < 4; i++) {{
                    const uint c = b >> (8 * i);
                    const half4 v = (half4(ushort4((ushort)c, (ushort)(c >> 2), (ushort)(c >> 4), (ushort)(c >> 6)) & ushort4(3)) - 1.0h) * d;
                    *(threadgroup half4*)(dst + 4 * i) = v;
{dup}                }}
            }} else {{
                #pragma unroll
                for (int i = 0; i < 4; i++) {{
                    *(threadgroup half4*)(dst + 4 * i) = half4(0.0h);
{dupz}                }}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tBv = tensor((device half*)xa + {xmul} * lk + t0 * KX, dextents<int32_t, 2>({kw}, N - t0), array<int, 2>({{1, KX}}));
        mm.run(tBv, tA, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
        if (cT.is_valid_element(i)) {{
            auto id = cT.get_multidimensional_index(i);
{scale}        }}
    }}
    auto tD = tensor(out, dextents<int32_t, 2>(rows, N), array<int, 2>({{1, rows}}));
    cT.store(tD.slice(r0, t0));
}}
"#
    );
    (entry, src)
}
/// Whether `client` runs hand-written MSL (wgpu's Metal backend with the MSL compiler).
pub fn runs_msl(client: &cubecl::client::Client) -> bool {
    client.name() == "wgpu<msl>"
}
/// Whether `client` runs hand-written MSL with Metal 4 tensor ops (`mpp::tensor_ops::matmul2d`)
/// on matrix hardware: the runtime advertises the tensor-op `cmma` shapes, which vendored
/// cubecl-wgpu does on Apple10 (M5 / A19 and later) GPUs whose compiler builds them. Otherwise
/// (M1–M4, or `CUBECL_METAL_TENSOR_OPS=0` to force it on any Mac) the hand-written GEMMs take
/// their Metal 3 kernels (`simdgroup_matrix` 8×8) and `cmma` lowers to simdgroup 8×8 too: one
/// switch for the whole Metal 3 path.
pub fn has_tensor_ops(client: &cubecl::client::Client) -> bool {
    use cubecl::ir::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    let (h, f) = (
        ElemType::Float(FloatKind::F16),
        ElemType::Float(FloatKind::F32),
    );
    let cfg = MmaConfig {
        a_type: h,
        b_type: h,
        cd_type: f,
        m: 32,
        n: 32,
        k: 16,
    };
    runs_msl(client) && client.features().matmul.cmma.contains(&cfg)
}
/// `out[t·rows + r] = Σ_k W[r, k]·x[t, k]` for the 2-bit codec on the tensor-op GEMM; `w` the
/// weight words (row r at byte r·rb), `x` contiguous [tokens, k] f32, `out` [tokens, rows] f32.
/// `k` a multiple of 32 and of `group` (a multiple of 32).
#[allow(clippy::too_many_arguments)]
pub fn gemm(
    client: &cubecl::client::Client,
    mode: TopsMode,
    w: &Handle,
    x: &Handle,
    out: &Handle,
    rows: usize,
    k: usize,
    tokens: usize,
    rb: usize,
    group: u32,
) -> Result<()> {
    gemm_with(
        client,
        mode,
        TopsTile::for_shape(rows, k),
        w,
        x,
        out,
        rows,
        k,
        tokens,
        rb,
        group,
    )
}
/// [`gemm`] on a given tile (benches).
#[allow(clippy::too_many_arguments)]
pub fn gemm_with(
    client: &cubecl::client::Client,
    mode: TopsMode,
    tile: TopsTile,
    w: &Handle,
    x: &Handle,
    out: &Handle,
    rows: usize,
    k: usize,
    tokens: usize,
    rb: usize,
    group: u32,
) -> Result<()> {
    let xp = prepare_x(client, mode, x, tokens, k)?;
    gemm_prepared(client, &xp, tile, w, out, rows, rb, group)
}
/// The activations in the GEMM's operand form ([`prepare_x`]); one preparation serves every
/// weight of the same input.
#[derive(Debug)]
pub struct PreparedX {
    pub(crate) mode: TopsMode,
    pub(crate) xa: Handle,
    xb: Handle,
    pub(crate) inv: Handle,
    pub(crate) tokens: usize,
    pub(crate) k: usize,
    /// `xa` is the caller's f32 activations, unconverted ([`raw_x`]: the kernel rounds them).
    pub(crate) f32x: bool,
}
/// The contiguous `[tokens, k]` f32 activations `x` as they are, for a `Half` GEMM that rounds
/// them to half while staging (the Metal 3 k-quant GEMM; no `konyok_to_half` pass).
pub fn raw_x(
    client: &cubecl::client::Client,
    x: &Handle,
    tokens: usize,
    k: usize,
) -> Result<PreparedX> {
    if k == 0 || !k.is_multiple_of(32) || tokens == 0 || i32::try_from(2 * tokens * k).is_err() {
        return Err(Error::InvalidInput(format!("GEMM input {tokens} x {k}")));
    }
    Ok(PreparedX {
        mode: TopsMode::Half,
        xa: x.clone(),
        xb: client.empty(4),
        inv: client.empty(4),
        tokens,
        k,
        f32x: true,
    })
}
/// Converts the contiguous `[tokens, k]` f32 activations `x` into the GEMM's operand: `HiLo` the
/// interleaved hi/lo halves and per-token scales (`konyok_split_hilo`), `HalfScaled` the hi halves
/// and scales, `Half` half values.
pub fn prepare_x(
    client: &cubecl::client::Client,
    mode: TopsMode,
    x: &Handle,
    tokens: usize,
    k: usize,
) -> Result<PreparedX> {
    if k == 0 || !k.is_multiple_of(32) || tokens == 0 || i32::try_from(2 * tokens * k).is_err() {
        return Err(Error::InvalidInput(format!(
            "tensor-op GEMM input {tokens} x {k}"
        )));
    }
    let n = tokens * k;
    let (xa, xb, inv) = match mode {
        TopsMode::HiLo => (
            client.empty(4 * n),
            client.empty(4),
            client.empty(4 * tokens),
        ),
        TopsMode::Half => (client.empty(2 * n), client.empty(4), client.empty(4)),
        TopsMode::HalfScaled => (
            client.empty(2 * n),
            client.empty(4),
            client.empty(4 * tokens),
        ),
        TopsMode::Int8 => (
            client.empty(n.next_multiple_of(4)),
            client.empty(4),
            client.empty(4 * tokens),
        ),
    };
    tops_x_into(client, mode, x, [tokens, k], &xa, &inv)?;
    Ok(PreparedX {
        mode,
        xa,
        xb,
        inv,
        tokens,
        k,
        f32x: false,
    })
}
/// `Half` operand from activations that are already f16 (`[tokens, k]` contiguous, e.g. a fused
/// producer's transformed output): exactly what [`prepare_x`] makes from their f32 values.
pub fn prepared_half(
    client: &cubecl::client::Client,
    xh: &Handle,
    tokens: usize,
    k: usize,
) -> Result<PreparedX> {
    if k == 0 || !k.is_multiple_of(32) || tokens == 0 || i32::try_from(2 * tokens * k).is_err() {
        return Err(Error::InvalidInput(format!(
            "tensor-op GEMM input {tokens} x {k}"
        )));
    }
    Ok(PreparedX {
        mode: TopsMode::Half,
        xa: xh.clone(),
        xb: client.empty(4),
        inv: client.empty(4),
        tokens,
        k,
        f32x: false,
    })
}
/// `out[t·rows + r] = Σ_k W[r, k]·x[t, k]` from prepared activations (see [`gemm`]).
#[allow(clippy::too_many_arguments)]
pub fn gemm_prepared(
    client: &cubecl::client::Client,
    xp: &PreparedX,
    tile: TopsTile,
    w: &Handle,
    out: &Handle,
    rows: usize,
    rb: usize,
    group: u32,
) -> Result<()> {
    gemm_prepared_many(client, xp, tile, &[GemmWeight { w, out, rows, rb }], group)
}
/// One weight of [`gemm_prepared_many`]: the weight bytes (row r at byte r·rb), its `[tokens,
/// rows]` f32 output.
#[derive(Debug, Clone, Copy)]
pub struct GemmWeight<'a> {
    pub w: &'a Handle,
    pub out: &'a Handle,
    pub rows: usize,
    pub rb: usize,
}
/// Most weights [`gemm_prepared_many`] puts in one launch.
pub const MAX_GROUPED: usize = 3;

/// [`gemm_prepared`] for 1..=[`MAX_GROUPED`] weights of the same input in ONE launch: the grid's
/// row tiles run over the weights in order (each threadgroup computes exactly what the
/// per-weight launch would, so the results are the same bits). The weights' tiles overlap at
/// the boundaries instead of a barrier and a partial wave between two launches (gate+up,
/// qkv+z, q+k+v). `KONYOK_QGEMM_TOPS_GROUP=0` launches each weight alone.
pub fn gemm_prepared_many(
    client: &cubecl::client::Client,
    xp: &PreparedX,
    tile: TopsTile,
    ws: &[GemmWeight<'_>],
    group: u32,
) -> Result<()> {
    let k = xp.k;
    if ws.is_empty() || ws.len() > MAX_GROUPED {
        return Err(Error::InvalidInput(format!(
            "tensor-op GEMM: {} weights in one launch",
            ws.len()
        )));
    }
    if !tile.valid() {
        return Err(Error::InvalidInput(format!("tensor-op GEMM tile {tile:?}")));
    }
    if group == 0 || !group.is_multiple_of(32) || !k.is_multiple_of(group as usize) {
        return Err(Error::InvalidInput(format!(
            "tensor-op GEMM: k {k}, group {group}"
        )));
    }
    if (v1() && xp.mode != TopsMode::Int8) || (ws.len() > 1 && !grouping()) {
        for g in ws {
            tops_gemm_into(client, xp, tile, std::slice::from_ref(g), group)?;
        }
        return Ok(());
    }
    tops_gemm_into(client, xp, tile, ws, group)
}
/// `quant.gemm.tops_group` (`KONYOK_QGEMM_TOPS_GROUP=0`) turns [`gemm_prepared_many`]'s one-launch grouping off.
fn grouping() -> bool {
    crate::knobs::gemm::get().tops_group
}
/// M4-S6f shim: the launch code moved to [`tops_gemm_into`]; this stays (test-only) because the
/// old accept test (`tops_s6_tests.rs`) compares against it. Production callers go through
/// [`tops_gemm_into`].
#[cfg(test)]
fn launch_one(
    client: &cubecl::client::Client,
    xp: &PreparedX,
    tile: TopsTile,
    ws: &[GemmWeight<'_>],
    group: u32,
) -> Result<()> {
    tops_gemm_into(client, xp, tile, ws, group)
}
const TO_HALF_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void konyok_to_half(
    device const float* x [[buffer(0)]],
    device half* xh [[buffer(1)]],
    device const ulong* info [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 ng [[threadgroups_per_grid]],
    uint lt [[thread_index_in_threadgroup]]) {
    const ulong i = ((ulong)tg.y * ng.x + tg.x) * 256 + lt;
    if (4 * i < info[0]) { ((device half4*)xh)[i] = half4(((device const float4*)x)[i]); }
}
"#;
/// The plain-weight prefill GEMM in hand-written MSL ([`super::plain`]'s order: per output
/// `acc = fma(w, x, acc)` along K from zero, then one `fma(0, 0, acc)` when K is not a multiple
/// of 32 — the tiled kernel's zero padding): one thread per output (`t·rows + r`, rows fastest),
/// 8 columns per step through 4-wide loads issued before the FMAs. The CubeCL kernels walk K
/// one scalar load at a time, which on the M5 is load-latency bound (bonsai's 48 × 5120 BF16
/// `ssm_alpha` / `ssm_beta` at t512: ~0.58 ms per call in 16 × 16 tiles, ~0.5 ms one unit per
/// output; this kernel ~0.36 ms). Activations f32 as is (no rounding: the F32 / TorchF32 profiles). `elem`: 0 F32,
/// 1 F16, 2 BF16 (the `plain::ELEM_*` values); `k` a multiple of 8.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plain_gemm(
    client: &cubecl::client::Client,
    elem: u32,
    w: &Handle,
    x: &Handle,
    out: &Handle,
    rows: usize,
    k: usize,
    tokens: usize,
) -> Result<()> {
    if !k.is_multiple_of(8)
        || elem > 2
        || u32::try_from(rows * k).is_err()
        || u32::try_from(tokens * k).is_err()
        || u32::try_from(rows * tokens + 64 * 65_535).is_err()
    {
        return Err(Error::InvalidInput(format!(
            "plain MSL GEMM: {rows} x {k} x {tokens}, elem {elem}"
        )));
    }
    plain_gemm_into(client, elem, w, x, out, rows, k, tokens)
}
/// Tokens per thread of [`plain_gemm`] (`KONYOK_PLAIN_TPT`, benches; default 1). Measured on bonsai
/// t512 (stamps, 12-02): 1 → 362 us per call, 2 → 379, 4 → 384, 8 → 1301. The kernel is bound by
/// the serial FMA chain of each output (5120 dependent FMAs), not by the weight loads that more
/// tokens per thread would share: a bare 5120-FMA chain on 24576 threads takes ~0.13 ms.
fn plain_tokens_per_thread() -> usize {
    crate::knobs::gemm::get()
        .plain_tpt
        .map(|t| t as usize)
        .filter(|t| [1usize, 2, 4, 8].contains(t))
        .unwrap_or(1)
}
/// Tile of the int8 GEMM ([`gemm_source_i8`]): `KONYOK_QGEMM_I8_TILE=ra,rt,sg` (read once), default 64
/// weight rows × 128 tokens, 4 simdgroups (scratch microbench, 17408×5120 t512: 0.63 ms against the
/// half kernel's 0.99). The K step is the weight group.
fn i8_tile() -> TopsTile {
    static ENV: std::sync::OnceLock<TopsTile> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| {
        crate::knobs::gemm::get()
            .i8_tile
            .as_deref()
            .and_then(|v| TopsTile::parse(&format!("{v},32,0")))
            .unwrap_or(TopsTile::new(64, 128, 4, 32, false))
    })
}
/// Per token t (one threadgroup): s = max|x_t| / 127, xq = rint(x / s) as int8, inv[t] = s (0 for an
/// all-zero row). Buffers: x [tokens, k] f32, xq [tokens, k] int8, inv [tokens] f32; info: k.
const QUANT_I8_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void konyok_quant_i8(
    device const float* x [[buffer(0)]],
    device char* xq [[buffer(1)]],
    device float* inv [[buffer(2)]],
    device const ulong* info [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sgi [[simdgroup_index_in_threadgroup]]) {
    const uint k = (uint)info[0];
    const ulong base = (ulong)tg.x * k;
    threadgroup float red[8];
    float m = 0.0f;
    for (uint i = tid; i < k; i += 256) { m = max(m, fabs(x[base + i])); }
    m = simd_max(m);
    if (lane == 0) { red[sgi] = m; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = red[0];
    for (ushort j = 1; j < 8; j++) { m = max(m, red[j]); }
    const float is = m > 0.0f ? 127.0f / m : 0.0f;
    if (tid == 0) { inv[tg.x] = m / 127.0f; }
    for (uint i = tid; i < k; i += 256) { xq[base + i] = (char)clamp(rint(x[base + i] * is), -127.0f, 127.0f); }
}
"#;
/// The int8 GEMM's source (`TopsMode::Int8`) for a tile, weight group (the K step) and `nw` weights
/// in one grid; buffers and info as [`gemm_source`] (xa int8 [tokens, k], inv the per-token scale).
/// Per threadgroup: the rows' `max |d|` first; per K step (one group) the `ra × group` codes are
/// staged as int8 `(code − 1) · m`, `m = rint(d · 127 / max|d|)` (|m| ≤ 127, so a product fits in
/// int8 and an int32 sum over K ≤ 133152 cannot overflow), and one `matmul2d` int8 × int8 run
/// accumulates into an int32 cooperative tensor; the output is `acc · (max|d| / 127) · s_t`.
fn gemm_source_i8(tile: TopsTile, group: u32, nw: usize) -> (String, String) {
    let TopsTile { ra, rt, sg, .. } = tile;
    let threads = 32 * sg;
    let entry = format!("konyok_qgemm_i8_{ra}x{rt}s{sg}g{group}w{nw}");
    let mut params = String::new();
    for i in 0..nw {
        params += &format!("    device const uchar* w{i} [[buffer({i})]],\n");
    }
    params += &format!(
        "    device const char* xa [[buffer({nw})]],\n    device const float* inv [[buffer({})]],\n",
        nw + 1
    );
    for i in 0..nw {
        params += &format!("    device float* out{i} [[buffer({})]],\n", nw + 2 + i);
    }
    params += &format!("    device const ulong* info [[buffer({})]],\n", 2 * nw + 2);
    let mut select = String::from(
        "    device const uchar* w = w0;\n    device float* out = out0;\n    int rows = (int)info[2];\n    ulong rb = info[3];\n    int ty = (int)tg.y;\n",
    );
    let mut close = String::new();
    for i in 1..nw {
        select += &format!(
            "    if (ty >= (int)info[{f}]) {{ ty -= (int)info[{f}]; w = w{i}; out = out{i}; rows = (int)info[{r}]; rb = info[{b}];\n",
            f = 4 + 3 * (i - 1),
            r = 2 + 3 * i,
            b = 3 + 3 * i,
        );
        close += "    }";
    }
    if !close.is_empty() {
        select += &close;
        select += "\n";
    }
    let bb = 2 + group / 4;
    let g = group;
    let src = format!(
        r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
inline uint fold4(uint b, char m) {{
    const uint v = (b & 3u) | ((b & 0xCu) << 6) | ((b & 0x30u) << 12) | ((b & 0xC0u) << 18);
    return as_type<uint>(as_type<char4>(((v | 0x80808080u) - 0x01010101u) ^ 0x80808080u) * m);
}}
[[max_total_threads_per_threadgroup({threads})]] [[kernel]] void {entry}(
{params}    uint3 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {{
    const int K = (int)info[0];
    const int N = (int)info[1];
{select}    alignas(16) threadgroup uint sa[{ra} * {g} / 4];
    threadgroup float sinv[{ra}];
    threadgroup float sdm[{ra}];
    const int r0 = ty * {ra};
    const int t0 = (int)tg.x * {rt};
    const int nb = K / {g};
    for (int row = tid; row < {ra}; row += {threads}) {{
        const int r = r0 + row;
        float m = 0.0f;
        if (r < rows) {{
            for (int b = 0; b < nb; b++) {{
                m = max(m, fabs((float)as_type<half>(*(device const ushort*)(w + (ulong)r * rb + (ulong)b * {bb}))));
            }}
        }}
        sdm[row] = m / 127.0f;
        sinv[row] = m > 0.0f ? 127.0f / m : 0.0f;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tB = tensor((device int8_t*)xa, dextents<int32_t, 2>(K, N), array<int, 2>({{1, K}}));
    auto tA = tensor((threadgroup int8_t*)sa, dextents<int32_t, 2>({g}, {ra}), array<int, 2>({{1, {g}}}));
    matmul2d<matmul2d_descriptor({rt}, {ra}, static_cast<int>(dynamic_extent), false, true, false,
             matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<{sg}>> mm;
    auto cI = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), int32_t>();
    #pragma unroll
    for (uint16_t i = 0; i < cI.get_capacity(); ++i) {{
        if (cI.is_valid_element(i)) {{ cI[i] = 0; }}
    }}
    for (int lk = 0; lk < K; lk += {g}) {{
        for (int it = tid; it < {ra} * ({g} / 16); it += {threads}) {{
            const int row = it / ({g} / 16);
            const int c16 = it % ({g} / 16);
            const int k0 = lk + 16 * c16;
            const int r = r0 + row;
            threadgroup uint* dst = sa + row * ({g} / 4) + 4 * c16;
            if (r < rows) {{
                device const uchar* blk = w + (ulong)r * rb + (ulong)(k0 / {g}) * {bb};
                const char m = (char)rint((float)as_type<half>(*(device const ushort*)blk) * sinv[row]);
                device const ushort* q = (device const ushort*)(blk + 2 + (k0 % {g}) / 4);
                const uint b = (uint)q[0] | ((uint)q[1] << 16);
                *(threadgroup uint4*)dst = uint4(fold4(b & 255u, m), fold4((b >> 8) & 255u, m), fold4((b >> 16) & 255u, m), fold4(b >> 24, m));
            }} else {{
                *(threadgroup uint4*)dst = uint4(0u);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tBv = tensor((device int8_t*)xa + lk + t0 * K, dextents<int32_t, 2>({g}, N - t0), array<int, 2>({{1, K}}));
        mm.run(tBv, tA, cI);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    auto cF = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cF.get_capacity(); ++i) {{
        if (cF.is_valid_element(i)) {{
            auto id = cF.get_multidimensional_index(i);
            const int t = t0 + id[1];
            cF[i] = t < N ? (float)cI[i] * sdm[id[0]] * inv[t] : 0.0f;
        }}
    }}
    auto tD = tensor(out, dextents<int32_t, 2>(rows, N), array<int, 2>({{1, rows}}));
    cF.store(tD.slice(r0, t0));
}}
"#
    );
    (entry, src)
}
/// Most weights [`plain_gemm_many`] takes in one launch.
pub(crate) const PLAIN_MANY_MAX: usize = 4;
/// [`plain_gemm`]'s outputs for 1..=[`PLAIN_MANY_MAX`] plain weights of the same element type on
/// the same input, in ONE launch, each output bit-identical to [`plain_gemm`]'s (the same
/// `acc = fma(w, x, acc)` chain along K from zero per output, the same padding FMA).
///
/// [`plain_gemm`] gives every output a thread that streams its own weight row and activation row
/// from device memory one 8-column step at a time: at bonsai's 48 × 5120 BF16 `ssm_alpha` /
/// `ssm_beta` at t512 it is bound by load latency (~126 us per weight). Here a threadgroup owns 32
/// rows (lane = row, over the weights' rows end to end) × `tt` tokens, one simdgroup per `tpt`
/// tokens: per K chunk the threads stage the rows' weights (widened to f32, column-major, so a
/// simdgroup reads 32 consecutive floats) and the tokens' activations into threadgroup memory,
/// and every thread runs its chain(s) over the chunk from there (the activations a float4 that
/// is the same address for the whole simdgroup). Compiled with IEEE arithmetic
/// (`math_mode(safe)`; FMAs either way). A first version read the activations from device
/// memory (4 tokens per thread, 96 threadgroups): 403 us for both weights, slower than two
/// launches of [`plain_gemm`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn plain_gemm_many(
    client: &cubecl::client::Client,
    elem: u32,
    ws: &[(&Handle, &Handle, usize)],
    x: &Handle,
    k: usize,
    tokens: usize,
) -> Result<()> {
    let nw = ws.len();
    let total: usize = ws.iter().map(|w| w.2).sum();
    if nw == 0
        || nw > PLAIN_MANY_MAX
        || !k.is_multiple_of(8)
        || elem > 2
        || total == 0
        || ws.iter().any(|w| u32::try_from(w.2 * k).is_err())
        || u32::try_from(tokens * k).is_err()
    {
        return Err(Error::InvalidInput(format!(
            "plain MSL GEMM many: {nw} weights, {total} x {k} x {tokens}, elem {elem}"
        )));
    }
    plain_gemm_many_into(client, elem, ws, x, k, tokens)
}

/// M4-S6e, `q.tops_x` (M4-L30; also what Apple M-series's L34 `q.kq_x` stages: `kq::prepare` launches only
/// through this, `raw_x` launches nothing), a = `[mode, k, tokens, v1]` (`v1 = v1()`, read only by
/// `HiLo`); moved from `prepare_x` (`crates/konyok-quant/src/cube/tensor_ops.rs:676–
/// 748`: the `match mode` of :690–746 with its three launches `konyok_split_hilo` :701, `konyok_to_half`
/// :718, `konyok_quant_i8` :734). `x` contiguous `[tokens, k]` f32; `xa` / `inv` exactly the buffers
/// `prepare_x` allocates for `mode` (`HiLo`: `4·n` / `4·tokens` bytes, `Half`: `2·n` / unread,
/// `Int8`: `n` rounded up to 4 / `4·tokens`; `n = tokens·k`). `prepare_x` keeps the checks and
/// the allocations, calls this, returns the `PreparedX`.
pub(crate) fn tops_x_into(
    client: &cubecl::client::Client,
    mode: TopsMode,
    x: &Handle,
    [tokens, k]: [usize; 2],
    xa: &Handle,
    inv: &Handle,
) -> Result<()> {
    let _t = konyok_backend::ltrace::scope(
        "q.tops_x",
        &[mode as u32, k as u32, tokens as u32, u32::from(v1())],
    );
    let n = tokens * k;
    match mode {
        TopsMode::HiLo | TopsMode::HalfScaled => {
            let (name, source) = if mode == TopsMode::HiLo {
                ("konyok_split_hilo", SPLIT_SRC.to_owned())
            } else {
                ("konyok_scale_half", scaled_half_source())
            };
            let split = MslKernel {
                name,
                entry: name.into(),
                source,
                threads: SPLIT_THREADS,
            };
            client.launch(
                Box::new(split),
                CubeCount::Static(u32_of(tokens, "tokens")?, 1, 1),
                KernelArguments::new()
                    .with_buffer(x.clone().binding())
                    .with_buffer(xa.clone().binding())
                    .with_buffer(inv.clone().binding())
                    .with_info(MetadataBindingInfo::custom(vec![
                        k as u64,
                        tokens as u64,
                        u64::from(v1()),
                    ])),
            );
        }
        TopsMode::Half => {
            let conv = MslKernel {
                name: "konyok_to_half",
                entry: "konyok_to_half".into(),
                source: TO_HALF_SRC.into(),
                threads: 256,
            };
            client.launch(
                Box::new(conv),
                super::grid((n / 4).div_ceil(256))?,
                KernelArguments::new()
                    .with_buffer(x.clone().binding())
                    .with_buffer(xa.clone().binding())
                    .with_info(MetadataBindingInfo::custom(vec![n as u64])),
            );
        }
        TopsMode::Int8 => {
            let quant = MslKernel {
                name: "konyok_quant_i8",
                entry: "konyok_quant_i8".into(),
                source: QUANT_I8_SRC.into(),
                threads: SPLIT_THREADS,
            };
            client.launch(
                Box::new(quant),
                CubeCount::Static(u32_of(tokens, "tokens")?, 1, 1),
                KernelArguments::new()
                    .with_buffer(x.clone().binding())
                    .with_buffer(xa.clone().binding())
                    .with_buffer(inv.clone().binding())
                    .with_info(MetadataBindingInfo::custom(vec![k as u64])),
            );
        }
    }
    Ok(())
}
/// M4-S6f, `q.tops_gemm` (M4-L31), a = `[mode, v1, tile.ra, tile.rt, tile.sg, tile.ks, tile.db,
/// group, n weights, k, tokens, then per weight rows, rb]` (`tile` after the body's settling:
/// `ks` halving, `i8_tile`, the v1 tile; `v1` = the body's `v1` local); moved from `launch_one`
/// (`crates/konyok-quant/src/cube/tensor_ops.rs:826–897`, the `client.launch` at
/// :891; `LAUNCHES.fetch_add` moves with it). Same arguments as `launch_one`; the outputs are the
/// `GemmWeight::out` handles. `launch_one` remains only as a `#[cfg(test)]` shim for the old
/// accept test; `gemm_prepared_many` (:795–819) calls this in its two places.
pub(crate) fn tops_gemm_into(
    client: &cubecl::client::Client,
    xp: &PreparedX,
    tile: TopsTile,
    ws: &[GemmWeight<'_>],
    group: u32,
) -> Result<()> {
    if xp.mode == TopsMode::Half {
        return Err(Error::Internal(
            "2-bit GEMM: unscaled half activations overflow above 65504".into(),
        ));
    }
    let (k, tokens) = (xp.k, xp.tokens);
    let mut tile = tile;
    while !k.is_multiple_of(tile.ks) {
        tile.ks /= 2;
    }
    if xp.mode == TopsMode::Int8 {
        tile = i8_tile();
    }
    if v1() && xp.mode != TopsMode::Int8 && crate::knobs::gemm::get().tops_tile.is_none() {
        let rows = ws[0].rows;
        tile = if k >= 6144 && rows <= 8192 {
            TopsTile::new(128, 64, 4, 32, false)
        } else {
            TopsTile::new(64, 64, 4, 32, false)
        };
    }
    let tiles_t = tokens.div_ceil(tile.rt);
    let tiles: Vec<usize> = ws.iter().map(|g| g.rows.div_ceil(tile.ra)).collect();
    let tiles_r: usize = tiles.iter().sum();
    if tiles_t > 65_535 || tiles_r > 65_535 || ws.iter().any(|g| i32::try_from(g.rows).is_err()) {
        return Err(Error::InvalidInput(format!(
            "tensor-op GEMM too large: {tiles_r} row tiles x {k} x {tokens}"
        )));
    }
    let v1 = v1() && xp.mode != TopsMode::Int8;
    let a: Vec<u32> = [
        xp.mode as u32,
        u32::from(v1),
        tile.ra as u32,
        tile.rt as u32,
        tile.sg as u32,
        tile.ks as u32,
        u32::from(tile.db),
        group,
        ws.len() as u32,
        k as u32,
        tokens as u32,
    ]
    .into_iter()
    .chain(ws.iter().flat_map(|g| [g.rows as u32, g.rb as u32]))
    .collect();
    let _t = konyok_backend::ltrace::scope("q.tops_gemm", &a);
    let (entry, source) = if xp.mode == TopsMode::Int8 {
        gemm_source_i8(tile, group, ws.len())
    } else if v1 {
        gemm_source_v1(tile, xp.mode, group)
    } else {
        gemm_source(tile, xp.mode, group, ws.len())
    };
    let kernel = MslKernel {
        name: "konyok_qgemm_tops",
        entry,
        source,
        threads: u32_of(32 * tile.sg, "threads")?,
    };
    LAUNCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let args = if v1 {
        let g = ws[0];
        KernelArguments::new()
            .with_buffer(g.w.clone().binding())
            .with_buffer(xp.xa.clone().binding())
            .with_buffer(xp.xb.clone().binding())
            .with_buffer(xp.inv.clone().binding())
            .with_buffer(g.out.clone().binding())
            .with_info(MetadataBindingInfo::custom(vec![
                g.rows as u64,
                k as u64,
                tokens as u64,
                g.rb as u64,
            ]))
    } else {
        let mut args = KernelArguments::new();
        for g in ws {
            args = args.with_buffer(g.w.clone().binding());
        }
        args = args
            .with_buffer(xp.xa.clone().binding())
            .with_buffer(xp.inv.clone().binding());
        for g in ws {
            args = args.with_buffer(g.out.clone().binding());
        }
        let mut info = vec![k as u64, tokens as u64];
        for (g, t) in ws.iter().zip(&tiles) {
            info.extend([g.rows as u64, g.rb as u64, *t as u64]);
        }
        args.with_info(MetadataBindingInfo::custom(info))
    };
    client.launch(
        Box::new(kernel),
        CubeCount::Static(
            u32_of(tiles_t, "token tiles")?,
            u32_of(tiles_r, "row tiles")?,
            1,
        ),
        args,
    );
    Ok(())
}
/// M4-S6g, `q.plain_gemm` (M4-L32, shared with S6h), a = `[many, elem, tpt, k, tokens, n weights,
/// then the rows of each weight]` = here `[0, elem, plain_tokens_per_thread(), k, tokens, 1,
/// rows]`; moved from `plain_gemm` (
/// `crates/konyok-quant/src/cube/tensor_ops.rs:925–1017`, everything after the check of :935–937:
/// the source generation and the `client.launch` at :1006). Same arguments as `plain_gemm`;
/// `plain_gemm` keeps its check and becomes a call of this (its caller `plain.rs:1357` is S8's
/// file and stays as it is).
#[allow(clippy::too_many_arguments)]
pub(crate) fn plain_gemm_into(
    client: &cubecl::client::Client,
    elem: u32,
    w: &Handle,
    x: &Handle,
    out: &Handle,
    rows: usize,
    k: usize,
    tokens: usize,
) -> Result<()> {
    let _t = konyok_backend::ltrace::scope(
        "q.plain_gemm",
        &[
            0,
            elem,
            plain_tokens_per_thread() as u32,
            k as u32,
            tokens as u32,
            1,
            rows as u32,
        ],
    );
    let (wty, widen) = match elem {
        0 => ("float4", "float4(v)"),
        1 => ("half4", "float4(v)"),
        _ => ("ushort4", "as_type<float4>(uint4(v) << 16)"),
    };
    let pad = if k.is_multiple_of(32) {
        ""
    } else {
        "        a = fma(0.0f, 0.0f, a);\n"
    };
    let tpt = plain_tokens_per_thread();
    let entry = format!(
        "konyok_plain_gemm_e{elem}t{tpt}{}",
        if pad.is_empty() { "" } else { "_pad" }
    );
    let source = format!(
        r#"
#include <metal_stdlib>
using namespace metal;
inline float4 widen({wty} v) {{ return {widen}; }}
[[max_total_threads_per_threadgroup(64)]] [[kernel]] void {entry}(
    device const {wty}* w [[buffer(0)]],
    device const float4* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    device const ulong* info [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 ng [[threadgroups_per_grid]],
    uint lt [[thread_index_in_threadgroup]]) {{
    const uint i = (tg.y * ng.x + tg.x) * 64 + lt;
    const uint rows = (uint)info[0];
    const uint k4 = (uint)info[1] / 4;
    const uint tokens = (uint)info[2];
    const uint groups = (tokens + {tpt} - 1) / {tpt};
    if (i >= rows * groups) {{ return; }}
    const uint t0 = (i / rows) * {tpt};
    const uint r = i % rows;
    device const {wty}* wr = w + r * k4;
    device const float4* xr[{tpt}];
    #pragma unroll
    for (uint u = 0; u < {tpt}; u++) {{ xr[u] = x + min(t0 + u, tokens - 1) * k4; }}
    float acc[{tpt}];
    #pragma unroll
    for (uint u = 0; u < {tpt}; u++) {{ acc[u] = 0.0f; }}
    for (uint c = 0; c < k4; c += 2) {{
        float4 wv[2];
        float4 xv[{tpt}][2];
        #pragma unroll
        for (int j = 0; j < 2; j++) {{
            wv[j] = widen(wr[c + j]);
            #pragma unroll
            for (uint u = 0; u < {tpt}; u++) {{ xv[u][j] = xr[u][c + j]; }}
        }}
        #pragma unroll
        for (uint u = 0; u < {tpt}; u++) {{
            #pragma unroll
            for (int j = 0; j < 2; j++) {{
                acc[u] = fma(wv[j].x, xv[u][j].x, acc[u]);
                acc[u] = fma(wv[j].y, xv[u][j].y, acc[u]);
                acc[u] = fma(wv[j].z, xv[u][j].z, acc[u]);
                acc[u] = fma(wv[j].w, xv[u][j].w, acc[u]);
            }}
        }}
    }}
    #pragma unroll
    for (uint u = 0; u < {tpt}; u++) {{
        float a = acc[u];
{pad}        if (t0 + u < tokens) {{ out[(t0 + u) * rows + r] = a; }}
    }}
}}
"#
    );
    let kernel = MslKernel {
        name: "konyok_plain_gemm",
        entry,
        source,
        threads: 64,
    };
    client.launch(
        Box::new(kernel),
        super::grid((rows * tokens.div_ceil(tpt)).div_ceil(64))?,
        KernelArguments::new()
            .with_buffer(w.clone().binding())
            .with_buffer(x.clone().binding())
            .with_buffer(out.clone().binding())
            .with_info(MetadataBindingInfo::custom(vec![
                rows as u64,
                k as u64,
                tokens as u64,
            ])),
    );
    Ok(())
}
/// M4-S6h, `q.plain_gemm` (M4-L32, shared with S6g), a = `[1, elem, TPT (1), k, tokens, n
/// weights, then the rows of each weight]`; moved from `plain_gemm_many` (
/// `crates/konyok-quant/src/cube/tensor_ops.rs:1210–1366`, everything after the check of :1223–1233:
/// the source generation, the info and the `client.launch` at :1360; the `TPT` / `SGN` / `KC`
/// consts :1218–1220 and `nw` / `total` :1221–1222 are copied into this). Same arguments as `plain_gemm_many` (`ws[i] = (w, out, rows)`);
/// `plain_gemm_many` keeps its check and becomes a call of this (caller `plain.rs:994`, S8's
/// file, unchanged).
pub(crate) fn plain_gemm_many_into(
    client: &cubecl::client::Client,
    elem: u32,
    ws: &[(&Handle, &Handle, usize)],
    x: &Handle,
    k: usize,
    tokens: usize,
) -> Result<()> {
    const TPT: usize = 1;
    const SGN: usize = 8;
    const KC: usize = 128;
    let nw = ws.len();
    let total: usize = ws.iter().map(|w| w.2).sum();
    let a: Vec<u32> = [1, elem, TPT as u32, k as u32, tokens as u32, nw as u32]
        .into_iter()
        .chain(ws.iter().map(|w| w.2 as u32))
        .collect();
    let _t = konyok_backend::ltrace::scope("q.plain_gemm", &a);
    let (wty, wvec, widen) = match elem {
        0 => ("float", "float4", "float4(v)"),
        1 => ("half", "half4", "float4(v)"),
        _ => ("ushort", "ushort4", "as_type<float4>(uint4(v) << 16)"),
    };
    let pad = if k.is_multiple_of(32) {
        ""
    } else {
        "        a = fma(0.0f, 0.0f, a);\n"
    };
    let tt = TPT * SGN;
    let entry = format!(
        "konyok_plain_gemm_many_e{elem}_w{nw}{}",
        if pad.is_empty() { "" } else { "_pad" }
    );
    let wparams: String = (0..nw)
        .map(|i| format!("    device const {wty}* w{i} [[buffer({i})]],\n"))
        .collect();
    let oparams: String = (0..nw)
        .map(|i| format!("    device float* out{i} [[buffer({})]],\n", nw + 1 + i))
        .collect();
    let mut pick_w = String::new();
    let mut pick_o = String::new();
    for i in (0..nw).rev() {
        pick_w.push_str(&format!("    if (wi == {i}) {{ return w{i}; }}\n"));
        pick_o.push_str(&format!("    if (wi == {i}) {{ return out{i}; }}\n"));
    }
    let source = format!(
        r#"
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
constant constexpr uint NW = {nw};
constant constexpr uint TPT = {TPT};
constant constexpr uint SGN = {SGN};
constant constexpr uint TT = {tt};
constant constexpr uint KC = {KC};
constant constexpr uint NT = 32 * SGN;
inline float4 widen({wvec} v) {{ return {widen}; }}
[[max_total_threads_per_threadgroup({threads})]] [[kernel]] void {entry}(
{wparams}    device const float4* x [[buffer({nw})]],
{oparams}    device const ulong* info [[buffer({info})]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sgi [[simdgroup_index_in_threadgroup]]) {{
    const uint k = (uint)info[0];
    const uint tokens = (uint)info[1];
    const uint total = (uint)info[2];
    threadgroup float ws[KC][32];
    threadgroup float4 xs[TT][KC / 4];
    const uint g = min(tg.y * 32 + lane, total - 1);
    uint wi = 0;
    for (uint i = 1; i < NW; i++) {{ if (g >= (uint)info[3 + i]) {{ wi = i; }} }}
    const uint r = g - (uint)info[3 + wi];
    const uint rows = (uint)info[3 + wi + 1] - (uint)info[3 + wi];
    const uint tt0 = tg.x * TT;
    const uint tl = sgi * TPT;
    const uint sg_ = min(tg.y * 32 + tid % 32, total - 1);
    uint swi = 0;
    for (uint i = 1; i < NW; i++) {{ if (sg_ >= (uint)info[3 + i]) {{ swi = i; }} }}
    const uint sr = sg_ - (uint)info[3 + swi];
    const uint sc = (tid / 32) * (KC / SGN);
    device const {wvec}* wrow = (device const {wvec}*)(wptr(swi{wargs}) + (ulong)sr * k);
    float acc[TPT];
    #pragma unroll
    for (uint u = 0; u < TPT; u++) {{ acc[u] = 0.0f; }}
    for (uint c0 = 0; c0 < k; c0 += KC) {{
        const uint kc = min(KC, k - c0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = sc; c < min(sc + KC / SGN, kc); c += 4) {{
            const float4 v = widen(wrow[(c0 + c) / 4]);
            ws[c][tid % 32] = v.x;
            ws[c + 1][tid % 32] = v.y;
            ws[c + 2][tid % 32] = v.z;
            ws[c + 3][tid % 32] = v.w;
        }}
        for (uint e = tid; e < TT * (kc / 4); e += NT) {{
            const uint t = e / (kc / 4);
            const uint c4 = e % (kc / 4);
            xs[t][c4] = x[(ulong)min(tt0 + t, tokens - 1) * (k / 4) + c0 / 4 + c4];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0; c < kc; c += 4) {{
            const float w0 = ws[c][lane];
            const float w1 = ws[c + 1][lane];
            const float w2 = ws[c + 2][lane];
            const float w3 = ws[c + 3][lane];
            #pragma unroll
            for (uint u = 0; u < TPT; u++) {{
                const float4 xv = xs[tl + u][c / 4];
                acc[u] = fma(w0, xv.x, acc[u]);
                acc[u] = fma(w1, xv.y, acc[u]);
                acc[u] = fma(w2, xv.z, acc[u]);
                acc[u] = fma(w3, xv.w, acc[u]);
            }}
        }}
    }}
    if (tg.y * 32 + lane >= total) {{ return; }}
    device float* out = optr(wi{oargs});
    #pragma unroll
    for (uint u = 0; u < TPT; u++) {{
        float a = acc[u];
{pad}        if (tt0 + tl + u < tokens) {{ out[(ulong)(tt0 + tl + u) * rows + r] = a; }}
    }}
}}
"#,
        threads = 32 * SGN,
        info = 2 * nw + 1,
        wargs = (0..nw).map(|i| format!(", w{i}")).collect::<String>(),
        oargs = (0..nw).map(|i| format!(", out{i}")).collect::<String>(),
    );
    let helpers = format!(
        "inline device const {wty}* wptr(uint wi{wp}) {{\n{pick_w}}}\ninline device float* optr(uint wi{op}) {{\n{pick_o}}}\n",
        wp = (0..nw)
            .map(|i| format!(", device const {wty}* w{i}"))
            .collect::<String>(),
        op = (0..nw)
            .map(|i| format!(", device float* out{i}"))
            .collect::<String>(),
    );
    let source = source.replacen(
        "inline float4 widen",
        &format!("{helpers}inline float4 widen"),
        1,
    );
    let kernel = MslKernel {
        name: "konyok_plain_gemm",
        entry,
        source,
        threads: (32 * SGN) as u32,
    };
    let mut args = KernelArguments::new();
    for w in ws {
        args = args.with_buffer(w.0.clone().binding());
    }
    args = args.with_buffer(x.clone().binding());
    for w in ws {
        args = args.with_buffer(w.1.clone().binding());
    }
    let mut info = vec![k as u64, tokens as u64, total as u64];
    let mut start = 0u64;
    for w in ws {
        info.push(start);
        start += w.2 as u64;
    }
    info.push(start);
    client.launch(
        Box::new(kernel),
        CubeCount::Static(
            u32_of(tokens.div_ceil(tt), "plain token tiles")?,
            u32_of(total.div_ceil(32), "plain row tiles")?,
            1,
        ),
        args.with_info(MetadataBindingInfo::custom(info)),
    );
    Ok(())
}
#[cfg(test)]
#[path = "tops_s6_tests.rs"]
mod s6_tests;