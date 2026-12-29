// SPDX-License-Identifier: Apache-2.0

//! `qmatmul_cube`: CubeCL fused dequant + GEMV (decode, ≤ 8 tokens) and dequant + tiled GEMM
//! (prefill) for `Affine2Bit { group }` (Q2_0, Prism PQ2_0, any group that is a multiple of 32) and
//! `SymInt8 { 32 }` (Q8_0) weights, on every CubeCL runtime (compiled when konyok-backend has one,
//! `konyok_backend::with_cube!`).
//!
//! * `prepare` uploads the ggml block bytes once as little-endian u32 words in a `Tensor<1, Int>`
//!   (I32, `bytemuck` cast, no value conversion; padded by two words so the kernels' 8-byte reads at
//!   the end stay in bounds).
//! * Profiles: `GgmlCuda` → Q8 mode (activations Q8_1-quantised on the device exactly as ggml's
//!   `quantize_q8_1`; GEMV equal to [`crate::cuda_emu`] bit for bit); `F32` / `TorchF32` → F32 mode.
//!   `GgmlCpu` is not reproduced (`select` then picks `qmatmul_ggml_cpu`).
//! * Summation orders: see [`kernels`]; [`order`] holds their host twins, which the tests use to
//!   check the kernels exactly on cube-cpu.
//! * Plain F32 / F16 / BF16 weights are [`plain`]'s (`qmatmul_plain_cube`: ggml mmvf order).

#[cfg(test)]
mod cmma_check;
#[cfg(test)]
mod copy_async_check;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) mod bounds;
pub mod dequant;
pub mod int8_gemm;
pub mod kernels;
pub mod kq;
pub mod kq_cube;
pub mod kq_gemv_cube;
pub mod kq_gemv_dsk;
pub mod kq_gemv_hand;
pub mod kq_gemv_iq;
pub mod mmq;
pub mod moe;
pub mod moe_cube;
pub mod order;
pub mod packed;
pub mod plain;
pub mod q8_gemm;
pub mod q8f;
pub mod skinny;
#[cfg(test)]
mod subgroup_check;
pub mod tensor_ops;
pub mod universal;

use crate::{BlockCodec, QMatmulKernel, QMatmulRegistry, QWeight, QuantFormat, knobs, row_bytes};
use burn::tensor::{DType, Int, Tensor, TensorData};
use burn_cubecl::CubeBackend;
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::tensor::CubeTensor;
use cubecl::prelude::*;
use konyok_backend::kernel_output;
use konyok_backend::{burn_cubecl, cubecl};
use konyok_core::{Error, Plugin, Result, register};
use konyok_ops::NumericsProfile;
use konyok_ops::kernel::{KernelCtx, KernelPlugin, PRIORITY_CUBE};
use kernels::{
    GEMM_F32_THREADS, GEMM_MAX_TR, GEMM_MAX_TT, GEMM_MMA_TOKENS, GEMM_ROWS, GEMM_THREADS,
    GEMV_MAX_TOKENS, KIND_AFFINE2, KIND_SYMINT8, MODE_F32, MODE_Q8,
};

/// Codec parameters the kernels are specialised on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CubeCodec {
    pub kind: u32,
    /// Values per weight scale.
    pub group: u32,
    /// The weight is proven to hold no code 3 ([`QWeight::ternary`]); a format alone never says so.
    pub ternary: bool,
}

impl CubeCodec {
    pub fn of(fmt: &dyn QuantFormat) -> Option<CubeCodec> {
        match fmt.codec() {
            BlockCodec::Affine2Bit { group } if group > 0 && group.is_multiple_of(32) => {
                Some(CubeCodec {
                    kind: KIND_AFFINE2,
                    group: u32::try_from(group).ok()?,
                    ternary: false,
                })
            }
            BlockCodec::SymInt8 { group: 32 } => Some(CubeCodec {
                kind: KIND_SYMINT8,
                group: 32,
                ternary: false,
            }),
            _ => None,
        }
    }

    /// The codec of a weight's format with what its load proved about its codes.
    pub fn of_weight(w: &QWeight) -> Option<CubeCodec> {
        let codec = CubeCodec::of(w.format)?;
        Some(CubeCodec { ternary: w.ternary, ..codec })
    }
}

/// Whether the packed 2-bit rows in `w` hold no code 3. Reads every code: the answer lets the int8
/// GEMM run, whose `(code - 1) * m` with `m <= 127` does not fit in int8 for code 3.
fn has_no_code_three(w: &QWeight) -> Result<bool> {
    let BlockCodec::Affine2Bit { group } = w.format.codec() else {
        return Ok(false);
    };
    let need = row_bytes(w.format, w.cols)?.checked_mul(w.rows);
    let Some(rows) = need.and_then(|need| w.host.as_slice().get(..need)) else {
        return Ok(false);
    };
    let block = w.format.block_bytes();
    if !group.is_multiple_of(32) || block != 2 + group / 4 {
        return Ok(false);
    }
    Ok(rows.chunks_exact(block).all(|packed| {
        let both_bits = packed[2..].chunks_exact(8).fold(0u64, |seen, codes| {
            let mut word = [0u8; 8];
            word.copy_from_slice(codes);
            let codes = u64::from_le_bytes(word);
            seen | (codes & (codes >> 1))
        });
        both_bits & 0x5555_5555_5555_5555 == 0
    }))
}

/// The CubeCL kernel plugin.
#[derive(Debug)]
pub struct CubeQMatmul;

impl Plugin for CubeQMatmul {
    fn id(&self) -> &'static str {
        "qmatmul_cube"
    }
    fn description(&self) -> &'static str {
        "CubeCL fused dequant+GEMV (MMVQ order) / dequant+tiled GEMM; Q8_1 (GgmlCuda) or f32 activations"
    }
}

impl KernelPlugin for CubeQMatmul {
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

/// Upload a weight's packed bytes as I32 words (+ 2 words of padding).
pub fn upload_words(host: &[u8], device: &burn::tensor::Device) -> Tensor<1, Int> {
    let mut words: Vec<u32> = host
        .chunks(4)
        .map(|c| {
            let mut b = [0u8; 4];
            b[..c.len()].copy_from_slice(c);
            u32::from_le_bytes(b)
        })
        .collect();
    words.extend([0, 0]);
    let n = words.len();
    let ints: Vec<i32> = bytemuck::cast_vec(words);
    Tensor::<1, Int>::from_data(TensorData::new(ints, [n]), device)
}

/// The device words of a model weight: a clone of [`QWeight::device`] when it already lives on
/// `device` (the host bytes are not looked at), else the first `need` host bytes uploaded by
/// [`upload_words`]. Errors ([`Error::Format`]) when the weight has no device words on `device`
/// and its host bytes are shorter than `need`.
pub(crate) fn device_words(
    weight: &QWeight,
    need: usize,
    device: &burn::tensor::Device,
) -> Result<Tensor<1, Int>> {
    if let Some(words) = &weight.device
        && words.device() == *device
    {
        return Ok(words.clone());
    }
    let host = weight.host.as_slice();
    if host.len() < need {
        return Err(Error::Format(format!(
            "{}: weight needs {need} bytes, have {}",
            weight.name,
            host.len()
        )));
    }
    Ok(upload_words(&host[..need], device))
}

/// [`upload_words`] for a model weight at load (`QMatmulKernel::prepare`): afterwards the host
/// pages are released ([`release_host_pages`]) and the queue of uploads is bounded
/// ([`bound_uploads`]). Not for uploads made while a model runs.
pub fn upload_weight_words(host: &[u8], device: &burn::tensor::Device) -> Tensor<1, Int> {
    let t = upload_words(host, device);
    release_host_pages(host);
    bound_uploads(host.len(), device);
    t
}

/// Bytes of weight uploads queued since the last wait (see [`bound_uploads`]).
static UPLOADS_IN_FLIGHT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Wait for the device once ~256 MiB of uploads are queued (`KONYOK_UPLOAD_SYNC_MIB`, 0 = never).
/// `from_data` returns once the host copy is queued to the device thread, which stages it later:
/// a whole model's copies could be in flight at the end of the load. Qwen3-14B Q4_K_M on a 16 GB
/// Mac: footprint 10.5 GB right after the load (9.0 steady).
fn bound_uploads(bytes: usize, device: &burn::tensor::Device) {
    use std::sync::atomic::Ordering;
    let limit = (konyok_config::section::<konyok_config::fixed::Mem>().upload_sync_mib as usize) << 20;
    if limit == 0 {
        return;
    }
    if UPLOADS_IN_FLIGHT.fetch_add(bytes, Ordering::Relaxed) + bytes >= limit {
        UPLOADS_IN_FLIGHT.store(0, Ordering::Relaxed);
        let _ = device.sync();
    }
}

/// Tell the kernel the pages wholly inside `host` are not needed soon (macOS
/// `madvise(MADV_DONTNEED)`: the pages go to the inactive list, their contents stay valid and fault
/// back in on access; for a file mapping they are clean and are the first memory reclaimed). Called
/// once a weight is copied for upload: the mmapped file's pages otherwise stay active next to the
/// GPU copy, and loading Qwen3-14B Q4_K_M (9 GB) on a 16 GB Mac compressed ~7.7 GB of other memory
/// to keep them. A no-op elsewhere (Linux `MADV_DONTNEED` would zero anonymous memory).
pub fn release_host_pages(host: &[u8]) {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: `sysconf` has no preconditions.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let Ok(page) = usize::try_from(page) else {
            return;
        };
        if page == 0 {
            return;
        }
        let start = (host.as_ptr() as usize).next_multiple_of(page);
        let end = (host.as_ptr() as usize + host.len()) / page * page;
        if end > start {
            // SAFETY: [start, end) lies inside `host`, a live allocation or mapping; on Darwin
            unsafe { libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_DONTNEED) };
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = host;
}

fn to_cube(t: Tensor<1, Int>, what: &str) -> Result<CubeTensor> {
    t.try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::InvalidInput(format!("{what}: not a CubeCL tensor ({e:?})")))
}

fn to_cube_f(t: Tensor<2>, what: &str) -> Result<CubeTensor> {
    t.try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::InvalidInput(format!("{what}: not a CubeCL tensor ({e:?})")))
}

/// Units per cube for these kernels: the hardware limit on a GPU, ONE on the CubeCL CPU runtime
/// ([`konyok_backend::devcaps::cube_units`]). The kernels loop over their virtual threads, so the
/// float order is the same either way.
fn units_per_cube(client: &cubecl::client::Client) -> u32 {
    konyok_backend::devcaps::client_units(client)
}

/// Rows (one warp each) per cube of the plane GEMV.
const PLANE_ROWS_PER_CUBE: u32 = 4;

/// The plane GEMV (`kernels::qgemv_plane`) runs where planes are exactly 32 lanes (CUDA; never the
/// CubeCL CPU runtime, whose plane is one unit — the tests there check `qgemv`, the same order) and
/// a cube holds `32 · PLANE_ROWS_PER_CUBE` units.
fn plane32(client: &cubecl::client::Client) -> bool {
    let p = client.properties();
    let hw = &p.hardware;
    p.features.plane.contains(cubecl::features::Plane::Ops)
        && hw.plane_size_min == 32
        && hw.plane_size_max == 32
        && hw.max_units_per_cube >= 32 * PLANE_ROWS_PER_CUBE
        && hw.max_cube_dim.1 >= PLANE_ROWS_PER_CUBE
}

/// Planes of 32-lane segments (`plane32`, or on Vulkan wider planes whose width is a multiple of
/// 32: RDNA wave64): `kernels::qgemv_plane` runs there unchanged — a `CubeDim (32, rpc)` cube
/// puts row y on lanes `32·(y mod W/32) ..` of its plane, and the xor butterfly (offsets 16..1)
/// never leaves a 32-lane segment, so every output keeps `qgemv`'s bits. `KONYOK_QGEMV_SEG32=0` turns
/// it off (the one-cube-per-row `qgemv` then runs, as before).
pub(crate) fn seg32(client: &cubecl::client::Client) -> bool {
    if !knobs::gemv::get().seg32 {
        return plane32(client);
    }
    let p = client.properties();
    let hw = &p.hardware;
    plane32(client)
        || (client.name() == "wgpu<spirv>"
            && p.features.plane.contains(cubecl::features::Plane::Ops)
            && hw.plane_size_min >= 32
            && hw.plane_size_min.is_multiple_of(32)
            && hw.plane_size_max.is_multiple_of(32)
            && hw.max_units_per_cube >= 32 * PLANE_ROWS_PER_CUBE
            && hw.max_cube_dim.1 >= PLANE_ROWS_PER_CUBE)
}

/// Which kernel runs a GEMV (≤ 8 tokens). Every choice except `Pairs` computes the same bits (MMVQ
/// order); they differ in speed only. [`GemvKernel::Auto`] = `Rows` for 2-bit weights in Q8 mode
/// where planes are 32 lanes (CUDA) or the runtime is the one-unit-per-cube CPU runtime, `Pairs`
/// for 2-bit 128-groups in F32 mode on Metal (its own blocked order: F32 claims no reference order
/// there), `Plane` for the other cases on 32-lane planes, `Cube` elsewhere. `KONYOK_QGEMV` (read once)
/// overrides it for benches: `cube`, `plane`, `rows` or `rows1`/`rows2`/`rows4`/`rows8` (rows per
/// warp), `pairs` or `pairs1`/`pairs2`/`pairs4`/`pairs8`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemvKernel {
    Auto,
    /// `kernels::qgemv`: one cube per row, shared-memory reduction.
    Cube,
    /// `kernels::qgemv_plane`: one warp per row.
    Plane,
    /// `kernels::qgemv_rows`: one warp per `n` rows (0 = by token count), `dp4a`, activations read
    /// once per warp. 2-bit weights in Q8 mode only (the others fall back to `Auto`'s choice).
    Rows(u32),
    /// `kernels::qgemv_pairs`: one plane per `n` rows (0 = by shape), block pairs, f32 activations
    /// as 128-bit loads. F32 mode, 2-bit weights in 128-value groups, `k % 256 == 0`, 32-lane
    /// planes only (the others fall back to `Auto`'s choice).
    Pairs(u32),
    /// `universal::qgemv_uni`: the portable GEMV (F32 mode, 2-bit weights; the others fall back
    /// to `Auto`'s choice).
    Uni,
}

impl GemvKernel {
    /// Parse an `KONYOK_QGEMV` value.
    pub fn parse(s: &str) -> Option<GemvKernel> {
        match s.trim() {
            "" | "auto" => Some(GemvKernel::Auto),
            "cube" => Some(GemvKernel::Cube),
            "plane" => Some(GemvKernel::Plane),
            "rows" => Some(GemvKernel::Rows(0)),
            "pairs" => Some(GemvKernel::Pairs(0)),
            "uni" => Some(GemvKernel::Uni),
            other => {
                let (make, n): (fn(u32) -> GemvKernel, &str) =
                    if let Some(n) = other.strip_prefix("rows") {
                        (GemvKernel::Rows, n)
                    } else {
                        (GemvKernel::Pairs, other.strip_prefix("pairs")?)
                    };
                match n.parse::<u32>().ok()? {
                    n @ (1 | 2 | 4 | 8) => Some(make(n)),
                    _ => None,
                }
            }
        }
    }

    /// The process-wide choice: `KONYOK_QGEMV`, or `Auto` when unset or not understood.
    pub fn from_env() -> GemvKernel {
        static CHOICE: std::sync::OnceLock<GemvKernel> = std::sync::OnceLock::new();
        *CHOICE.get_or_init(|| {
            knobs::gemv::get()
                .force
                .as_deref()
                .and_then(GemvKernel::parse)
                .unwrap_or(GemvKernel::Auto)
        })
    }
}

/// Rows per warp of `kernels::qgemv_rows` by token count (`Rows(0)` / `Auto`): accumulators are
/// `nwarps · rows · tokens` registers per lane.
fn rows_per_warp(tokens: usize) -> u32 {
    if tokens <= 2 { 4 } else { 2 }
}

/// Warps (row groups) per cube of `kernels::qgemv_rows` on planes.
const ROWS_WARPS_PER_CUBE: u32 = 4;

/// Rows per plane of `kernels::qgemv_pairs` (`Pairs(0)` / `Auto`): 4 while that still leaves
/// enough planes to fill the GPU, fewer for short outputs; fewer with more tokens (accumulators
/// are `rows · tokens` registers per lane).
fn pairs_rows_per_plane(rows: usize, tokens: usize) -> u32 {
    let by_rows = if rows >= 2048 { 4 } else { 2 };
    if tokens <= 2 { by_rows } else { by_rows.min(2) }
}

/// The reference rows per plane that fix a pair GEMV's K split ([`pairs_split`]), so its order:
/// the one-token value for every token count, so a column of a 2-8-token GEMV has the bits of
/// the one-token GEMV of that column (speculative verify, metal-spec-ngram). Before, 3-8 tokens
/// took the K split of 2 rows per plane.
fn pairs_split_rows(rows: usize) -> u32 {
    pairs_rows_per_plane(rows, 1)
}

/// Rows per plane a `kernels::qgemv_pairs{,_multi}` launch USES (`Pairs(0)` / `Auto`); the K split
/// stays [`pairs_rows_per_plane`]'s (the order, so the bits, do not depend on it). Since r3-2 (rolling
/// prefetch in the single-weight kernel, 2 planes per cube, native encoder) four rows per plane are
/// the fastest for every bonsai decode shape (tg128, interleaved in one lock hold: 2 rows for the
/// mid-size GEMVs 76.4 t/s, 4 for all 77.7); r3-1 had measured two rows faster for the mid-size
/// ones. Below `KONYOK_QGEMV_RPW4_FROM` rows, `KONYOK_QGEMV_RPW_MID_S` (single-weight) / `_M` (multi)
/// override the rows per plane (benches).
fn pairs_launch_rows_per_plane(rows: usize, tokens: usize, single: bool) -> u32 {
    let kn = knobs::gemv::get();
    let from = kn.rpw4_from;
    let get = |v: Option<u32>| v.filter(|n| matches!(n, 1 | 2 | 4 | 8)).unwrap_or(4);
    let mid = if single {
        get(kn.rpw_mid_s)
    } else {
        get(kn.rpw_mid_m)
    };
    if tokens > 1 {
        return kn
            .rpw_verify
            .filter(|n| matches!(n, 1 | 2 | 4 | 8))
            .unwrap_or(2);
    }
    if rows >= from {
        pairs_rows_per_plane(rows, tokens)
    } else {
        mid
    }
}

/// A power-of-two override from a `quant.gemv` knob (benches).
fn pow2(v: Option<u32>) -> Option<u32> {
    v.filter(|n| matches!(n, 1 | 2 | 4 | 8 | 16))
}

/// `kernels::qgemv_pairs` launch shape: (K slices per row group, planes per cube). K is split
/// over planes of one cube when the row groups alone would leave the GPU short of planes.
/// `groups0` counts the row groups at the REFERENCE rows per plane ([`pairs_rows_per_plane`]):
/// the K split fixes the float order, so it depends on the shape only, never on the rows per plane
/// a launch actually uses. `KONYOK_QGEMV_KSPLIT` / `KONYOK_QGEMV_PLANES` override them (benches).
fn pairs_split(groups0: usize) -> (u32, u32) {
    let groups = groups0;
    let ks = pow2(knobs::gemv::get().ksplit).unwrap_or(if groups >= 16384 {
        1
    } else if groups >= 4096 {
        2
    } else if groups >= 1024 {
        4
    } else {
        8
    });
    let planes = pow2(knobs::gemv::get().planes).unwrap_or(2).max(ks);
    (ks, planes)
}

/// Pair steps per loop iteration of `kernels::qgemv_pairs{,_multi}` (loads of all of them in
/// flight before the first FMA; the same bits whatever the depth). `KONYOK_QGEMV_DEPTH` overrides it.
fn pairs_depth(single: bool) -> u32 {
    pairs_depth_inner(single) + if pairs_lv() { 256 } else { 0 }
}

/// Two weight loads per row and pair step plus a shuffle for the scale word (`lv`, r4-gemv)
/// instead of three loads. `KONYOK_QGEMV_LV=0|1` (benches). `pub(crate)`: the `q.pairs*` launchers
/// (`dev/`) check a recorded `lv` arg against it.
pub(crate) fn pairs_lv() -> bool {
    if let Some(d) = PAIRS_LV.with(|v| v.get()) {
        return d;
    }
    knobs::gemv::get().lv
}

fn pairs_depth_inner(single: bool) -> u32 {
    if let Some(d) = PAIRS_DEPTH.with(|v| v.get()) {
        return d;
    }
    let kn = knobs::gemv::get();
    let pf = if (single && kn.pf_s) || (!single && kn.pf_m) {
        0
    } else {
        u32::MAX
    };
    if pf != u32::MAX {
        return pf;
    }
    pow2(kn.depth).unwrap_or(1)
}

thread_local! {
    /// Tests: the `lv` load form of this thread's pair GEMV launches (`pairs_lv`).
    static PAIRS_LV: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

thread_local! {
    /// Tests: the pair steps per iteration (0 = rolling prefetch) of this thread's pair GEMV
    /// launches, in place of the default / environment's choice.
    static PAIRS_DEPTH: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };

}

/// A 1-D or 2-D grid covering `n` cubes (runtimes cap one grid dimension at 65 535).
fn grid(n: usize) -> Result<CubeCount> {
    let n = u32::try_from(n).map_err(|_| Error::InvalidInput("grid too large".into()))?;
    let x = n.clamp(1, 65_535);
    Ok(CubeCount::Static(x, n.div_ceil(x).max(1), 1))
}

/// Exactly `n` groups over x·y (both ≤ 65 535), for kernels that take their index as
/// `tg.y·ng.x + tg.x` with no bounds guard.
fn exact_count(n: usize, what: &str) -> Result<CubeCount> {
    let (x, y) = konyok_backend::exact_grid_split(n).ok_or_else(|| {
        Error::InvalidInput(format!("{what}: {n} groups have no x·y split within 65535"))
    })?;
    Ok(CubeCount::Static(x, y, 1))
}

/// Q8-mode GEMM batches above this many tokens go to the tensor-core kernel when it is available
/// (a 64-token tile; smaller batches keep the dp4a kernel's narrower tiles).
pub const GEMM_MMA_MIN_TOKENS: usize = 32;

/// Tensor-core GEMM launches so far in this process (benches report which kernel ran).
static MMA_LAUNCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Number of `qgemm_q8_mma` launches so far in this process.
pub fn mma_launches() -> u64 {
    MMA_LAUNCHES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether the int8 tensor-core GEMM (`qgemm_q8_mma`) runs on this client: the runtime reports
/// manual `mma` m16n8k32 s8·s8 → s32 (CUDA sm_80+), planes are exactly 32 lanes and a cube holds
/// 128 units. It gives the documented GEMM order bit for bit, as the dp4a kernel does (`qgemm_pp`
/// checks both). Default OFF; `KONYOK_QGEMM_MMA=1` turns it on (read once).
pub fn use_tensor_cores(client: &cubecl::client::Client) -> bool {
    use cubecl::ir::features::MmaConfig;
    use cubecl::ir::{ElemType, IntKind};
    if !knobs::gemm::get().mma {
        return false;
    }
    let hw = &client.properties().hardware;
    let cfg = MmaConfig {
        a_type: ElemType::Int(IntKind::I8),
        b_type: ElemType::Int(IntKind::I8),
        cd_type: ElemType::Int(IntKind::I32),
        m: 16,
        n: 8,
        k: 32,
    };
    hw.plane_size_min == 32
        && hw.plane_size_max == 32
        && hw.max_units_per_cube.min(hw.max_cube_dim.0) >= GEMM_THREADS as u32
        && client.features().matmul.mma.contains(&cfg)
}

/// Whether the F32-mode GEMM runs on 8×8×8 f32 cooperative matrices (`qgemm_f32_sg`): the runtime
/// reports that `cmma` configuration (Metal `simdgroup_float8x8`), planes are exactly 32 lanes and
/// a cube holds [`GEMM_SG_THREADS`] units. Default ON where available; `KONYOK_QGEMM_SG=0` keeps the
/// SIMT kernel (`qgemm_f32`, the documented K order bit for bit), read once.
pub fn use_simdgroup_f32(client: &cubecl::client::Client) -> bool {
    use cubecl::ir::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    if !knobs::gemm::get().sg {
        return false;
    }
    let hw = &client.properties().hardware;
    let f32t = ElemType::Float(FloatKind::F32);
    let cfg = MmaConfig {
        a_type: f32t,
        b_type: f32t,
        cd_type: f32t,
        m: 8,
        n: 8,
        k: 8,
    };
    hw.plane_size_min == 32
        && hw.plane_size_max == 32
        && hw.max_units_per_cube.min(hw.max_cube_dim.0) >= SgTile::MAX_THREADS
        && client.features().matmul.cmma.contains(&cfg)
}

/// The tensor-op GEMM's mode for this launch, or `None`: F32 mode, the 2-bit codec, the default
/// kernel choice (no forced SIMT thread count), a runtime that takes hand-written MSL with Metal 4
/// tensor ops ([`tensor_ops::has_tensor_ops`]; the Metal 3 path keeps `qgemm_f32_sg`), `k` a
/// multiple of the group, and `KONYOK_QGEMM_TOPS` not `0` (see [`tensor_ops`]). `Int8` only for a
/// weight proven ternary; every other one runs in `Half`, which holds all four codes.
fn tensor_ops_mode(
    client: &cubecl::client::Client,
    mode: u32,
    codec: CubeCodec,
    rows: usize,
    k: usize,
    f32_threads: Option<u32>,
) -> Option<tensor_ops::TopsMode> {
    if mode != MODE_F32
        || codec.kind != KIND_AFFINE2
        || f32_threads.is_some()
        || !k.is_multiple_of(codec.group as usize)
        || !tensor_ops::has_tensor_ops(client)
    {
        return None;
    }
    match tensor_ops::mode_for(rows, k) {
        Some(tensor_ops::TopsMode::Int8) if !codec.ternary => Some(tensor_ops::TopsMode::Half),
        mode => mode,
    }
}

/// Tile of `qgemm_f32_sg`: `ft × fr` 8×8 fragments per plane, `sg_t × sg_r` planes per cube
/// (`fr = 2·sg_t`: the cube's `2·R` threads dequantise 16 weights each per chunk).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SgTile {
    pub ft: usize,
    pub fr: usize,
    pub sg_t: usize,
    pub sg_r: usize,
}

impl SgTile {
    /// Most threads per cube of any tile chosen here.
    pub const MAX_THREADS: u32 = 256;

    pub fn tokens(self) -> usize {
        8 * self.ft * self.sg_t
    }
    pub fn rows(self) -> usize {
        8 * self.fr * self.sg_r
    }
    pub fn threads(self) -> usize {
        32 * self.sg_t * self.sg_r
    }
    fn valid(self) -> bool {
        self.fr == 2 * self.sg_t
            && self.ft > 0
            && self.sg_r > 0
            && self.threads() as u32 <= Self::MAX_THREADS
            && self.ft * self.fr <= 64
    }
    /// `KONYOK_QGEMM_SG_TILE=ft,fr,sg_t,sg_r` (read once; benches) or the default for the shape:
    /// 64 tokens × 64 rows (4 planes of 32 × 32), and 64 × 128 (8 planes) for long K (>= 12288:
    /// bonsai's ffn_down), where fewer, longer cubes measured faster on the M5 (12-02: 3.8 vs
    /// 4.2 ms for 5120×17408 t512, 2.6 vs 2.3 ms at t91 — within noise there, kept for t512).
    pub fn for_shape(tokens: usize, k: usize) -> SgTile {
        static ENV: std::sync::OnceLock<Option<SgTile>> = std::sync::OnceLock::new();
        let env = ENV.get_or_init(|| {
            let v = knobs::gemm::get().sg_tile.as_deref()?;
            let n: Vec<usize> = v.split(',').filter_map(|p| p.trim().parse().ok()).collect();
            let t = SgTile {
                ft: *n.first()?,
                fr: *n.get(1)?,
                sg_t: *n.get(2)?,
                sg_r: *n.get(3)?,
            };
            t.valid().then_some(t)
        });
        if let Some(t) = env {
            return *t;
        }
        if k >= 12_288 && tokens >= 256 {
            SgTile {
                ft: 4,
                fr: 4,
                sg_t: 2,
                sg_r: 4,
            }
        } else {
            SgTile {
                ft: 4,
                fr: 4,
                sg_t: 2,
                sg_r: 2,
            }
        }
    }
}

/// Simdgroup-matrix F32 GEMM launches so far in this process (benches report which kernel ran).
static SG_LAUNCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Number of `qgemm_f32_sg` launches so far in this process.
pub fn sg_launches() -> u64 {
    SG_LAUNCHES.load(std::sync::atomic::Ordering::Relaxed)
}

/// GEMM tokens per thread: the smallest `tt` in {1, 2, 4, 8} whose `16·tt` tokens cover the batch
/// (a short prompt does not pay for a 128-token tile), 8 beyond 64 tokens.
pub fn gemm_tt(tokens: usize) -> usize {
    if let Some(tt) = GEMM_TT.with(std::cell::Cell::get) {
        return tt;
    }
    match tokens {
        0..=16 => 1,
        17..=32 => 2,
        33..=64 => 4,
        _ => GEMM_MAX_TT,
    }
}

thread_local! {
    static GEMM_TT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with [`gemm_tt`] fixed to `tt` (1, 2, 4 or [`GEMM_MAX_TT`]) on this thread: the
/// `#[konyok_kernel]` knob of `qgemm_q8` (tests, benches; every `tt` gives the same bits).
pub fn with_gemm_tt<R>(tt: Option<usize>, f: impl FnOnce() -> R) -> R {
    let b = GEMM_TT.with(|v| v.replace(tt));
    let r = f();
    GEMM_TT.with(|v| v.set(b));
    r
}

/// GEMM units per cube: `want` threads on a GPU (one unit per thread, accumulators in registers);
/// otherwise the largest power of two the runtime allows (1 on the CubeCL CPU runtime), each unit
/// running `want / units` virtual threads.
///
/// A cube's [`GEMM_ROWS`] rows split evenly over the units × virtual threads, so the thread count is
/// snapped to a power of two in `64..=1024` (`16` lanes × `1..=64` row groups) first: any other
/// count would leave a row group short and read/write outside the tile.
fn gemm_units_of(want: u32, max_units: u32) -> u32 {
    let hi = (GEMM_ROWS * 16) as u32;
    let lo = (GEMM_ROWS * 16 / GEMM_MAX_TR) as u32;
    let mut u = 1u32;
    while u * 2 <= want.min(hi) {
        u *= 2;
    }
    let mut u = u.max(lo);
    while u > max_units.max(1) {
        u /= 2;
    }
    u
}

/// Threads per cube of the F32-mode GEMM: [`GEMM_F32_THREADS`] where the runtime allows a cube that
/// large (a GPU), else [`GEMM_THREADS`] — on the CubeCL CPU runtime units are threads meeting at spin
/// barriers, where more of them is slower, not faster.
fn gemm_f32_threads(max_units: u32) -> u32 {
    if max_units >= GEMM_F32_THREADS as u32 {
        GEMM_F32_THREADS as u32
    } else {
        GEMM_THREADS as u32
    }
}

fn u32_of(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::InvalidInput(format!("{what} = {v} exceeds u32")))
}

impl QMatmulKernel for CubeQMatmul {
    fn supports(&self, format: &dyn QuantFormat) -> bool {
        CubeCodec::of(format).is_some()
    }

    fn prepare(&self, mut w: QWeight, device: &burn::tensor::Device) -> Result<QWeight> {
        if CubeCodec::of(w.format).is_none() {
            return Err(Error::Unsupported(format!(
                "{}: qmatmul_cube does not handle {}",
                w.name,
                w.format.id()
            )));
        }
        w.ternary = has_no_code_three(&w)?;
        w.device = Some(upload_weight_words(w.host.as_slice(), device));
        Ok(w)
    }

    fn matmul(&self, w: &QWeight, x: Tensor<2>, ctx: &KernelCtx) -> Result<Tensor<2>> {
        self.matmul_with(w, x, ctx, GemvKernel::from_env())
    }

    fn matmul_many_prepared(
        &self,
        ws: &[(&QWeight, Option<&Tensor<2>>)],
        x: Tensor<2>,
        ctx: &KernelCtx,
    ) -> Result<Vec<Tensor<2>>> {
        let ws: Vec<&QWeight> = ws.iter().map(|(w, _)| *w).collect();
        self.matmul_many_with(&ws, x, ctx, GemvKernel::from_env())
    }

    fn half_input(&self, w: &QWeight, tokens: usize, ctx: &KernelCtx) -> bool {
        half_input(w, tokens, ctx)
    }

    fn matmul_many_with_plain(
        &self,
        ws: &[(&QWeight, Option<&Tensor<2>>)],
        x: Tensor<2>,
        plain: &[&QWeight],
        xp: Tensor<2>,
        ctx: &KernelCtx,
    ) -> Result<Option<(Vec<Tensor<2>>, Vec<Tensor<2>>)>> {
        let ws: Vec<&QWeight> = ws.iter().map(|(w, _)| *w).collect();
        self.matmul_many_plain(&ws, x, plain, xp, ctx, GemvKernel::from_env())
    }

    /// Q8_0 up + gate + SwiGLU of one token in one launch where `q8_multi` applies (Vulkan
    /// wave64 / 32-lane segments): the bits of the two GEMVs and `konyok_ops`' SwiGLU.
    fn matmul_swiglu_prepared(
        &self,
        up: &QWeight,
        gate: &QWeight,
        x: Tensor<2>,
        ctx: &KernelCtx,
    ) -> Result<Option<Tensor<2>>> {
        if GemvKernel::from_env() != GemvKernel::Auto {
            return Ok(None);
        }
        Ok(q8_multi(&[up, gate], &x, ctx, true)?.and_then(|mut v| v.pop()))
    }
}

/// [`QMatmulKernel::half_input`] for `qmatmul_cube`: the input of `tokens` rows reaches the
/// tensor-op GEMM in `Half` mode (`launch`'s path for the 2-bit codec, F32 / TorchF32 profile, more
/// than `GEMV_MAX_TOKENS` tokens, Metal MSL, the weight on a device), which rounds it to half as
/// its first step (`konyok_to_half`), so an f16 input is the same operand. `KONYOK_HALF_XT=0` turns it off
/// (the producers then write f32 and the GEMM converts).
fn half_input(w: &QWeight, tokens: usize, ctx: &KernelCtx) -> bool {
    if !knobs::gemm::get().half_xt
        || ctx.caps.kind != konyok_backend::DeviceKind::Metal
        || !matches!(
            ctx.numerics,
            NumericsProfile::F32 | NumericsProfile::TorchF32
        )
        || tokens <= GEMV_MAX_TOKENS
        || w.rows == 0
    {
        return false;
    }
    let Some(codec) = CubeCodec::of_weight(w) else {
        return false;
    };
    if codec.kind != KIND_AFFINE2 || w.cols == 0 || !w.cols.is_multiple_of(codec.group as usize) {
        return false;
    }
    let Some(dev) = &w.device else { return false };
    let Ok(t) = to_cube(dev.clone(), &w.name) else {
        return false;
    };
    tensor_ops_mode(&t.client, MODE_F32, codec, w.rows, w.cols, None)
        == Some(tensor_ops::TopsMode::Half)
}

impl CubeQMatmul {
    /// [`QMatmulKernel::matmul_many_with_plain`] with an explicit GEMV kernel choice: two pair
    /// weights and two plain weights in ONE `kernels::qgemv_pairs2_plain2` launch where it applies
    /// (Metal, the pair kernel, `F32` profile, f32 accumulation in the plain kernel, ≤ 8 tokens),
    /// `None` otherwise. `KONYOK_UNFUSED=gemv_plain` turns it off.
    #[allow(clippy::type_complexity)]
    pub fn matmul_many_plain(
        &self,
        ws: &[&QWeight],
        x: Tensor<2>,
        plain: &[&QWeight],
        xp: Tensor<2>,
        ctx: &KernelCtx,
        gemv: GemvKernel,
    ) -> Result<Option<(Vec<Tensor<2>>, Vec<Tensor<2>>)>> {
        if !konyok_ops::tensor::fusion_on(konyok_ops::tensor::Fusion::GemvPlain)
            || universal::gemv_forced()
            || ctx.caps.kind != konyok_backend::DeviceKind::Metal
            || ctx.numerics != NumericsProfile::F32
            || !matches!(gemv, GemvKernel::Auto | GemvKernel::Pairs(_))
            || ws.len() != 2
            || plain.len() != 2
        {
            return Ok(None);
        }
        let [tokens, cols] = x.dims();
        let device = x.device();
        let pair_weight = |w: &QWeight| {
            CubeCodec::of(w.format)
                == Some(CubeCodec {
                    kind: KIND_AFFINE2,
                    group: kernels::PAIRS_GROUP as u32,
                    ternary: false,
                })
                && w.cols == cols
                && w.rows > 0
                && matches!(&w.device, Some(t) if t.device() == device)
        };
        let Some(pelem) = plain::elem_of(plain[0].format) else {
            return Ok(None);
        };
        let plain_weight = |w: &QWeight| {
            plain::elem_of(w.format) == Some(pelem)
                && w.cols == cols
                && w.rows > 0
                && matches!(&w.device, Some(t) if t.device() == device)
        };
        let pthreads = plain::mmvf_block_size(cols);
        if xp.dims() != [tokens, cols]
            || xp.device() != device
            || x.dtype() != DType::F32
            || xp.dtype() != DType::F32
            || !(1..=GEMV_MAX_TOKENS).contains(&tokens)
            || !cols.is_multiple_of(2 * kernels::PAIRS_GROUP)
            || !ws.iter().all(|w| pair_weight(w))
            || !plain.iter().all(|w| plain_weight(w))
            || pthreads > 32 * 8
        {
            return Ok(None);
        }
        let xt = into_contiguous(to_cube_f(x, "matmul_many_plain")?);
        if !plane32(&xt.client) || plain::Accum::best_for(&xt.client) != plain::Accum::F32 {
            return Ok(None);
        }
        let xpt = into_contiguous(to_cube_f(xp, "matmul_many_plain")?);
        let words = |w: &QWeight| -> Result<CubeTensor> {
            let t = w
                .device
                .clone()
                .ok_or_else(|| Error::Internal(format!("{}: no device words", w.name)))?;
            Ok(into_contiguous(to_cube(t, &w.name)?))
        };
        let wt = [words(ws[0])?, words(ws[1])?];
        let pt = [words(plain[0])?, words(plain[1])?];
        let rows = [ws[0].rows, ws[1].rows];
        let prows = [plain[0].rows, plain[1].rows];
        let rpw = match gemv {
            GemvKernel::Pairs(n) if n > 0 => n,
            _ => pairs_launch_rows_per_plane(rows.iter().sum(), tokens, false),
        };
        let client = xt.client.clone();
        let dev = xt.device.clone();
        let shapes: Vec<burn::tensor::Shape> = rows
            .iter()
            .chain(&prows)
            .map(|&r| [tokens, r].into())
            .collect();
        let mut all = konyok_backend::kernel_outputs(client.clone(), dev.clone(), &shapes, DType::F32);
        let pouts = all.split_off(2);
        let outs = all;
        pairs2_plain2_into(
            [&wt[0], &wt[1], &xt, &pt[0], &pt[1], &xpt],
            [&outs[0], &outs[1], &pouts[0], &pouts[1]],
            rows,
            prows,
            [cols, tokens],
            rpw,
            pelem,
        )?;
        let wrap = |t: CubeTensor| Tensor::<2>::from_primitive::<CubeBackend>(t);
        Ok(Some((
            outs.into_iter().map(wrap).collect(),
            pouts.into_iter().map(wrap).collect(),
        )))
    }

    /// [`QMatmulKernel::matmul_many_prepared`] with an explicit GEMV kernel choice: two or three
    /// weights of one input in ONE `kernels::qgemv_pairs_multi` launch where the pair kernel runs
    /// (same bits as one `qgemv_pairs` launch each), one [`matmul_with`](Self::matmul_with) per
    /// weight otherwise.
    pub fn matmul_many_with(
        &self,
        ws: &[&QWeight],
        x: Tensor<2>,
        ctx: &KernelCtx,
        gemv: GemvKernel,
    ) -> Result<Vec<Tensor<2>>> {
        let gemv = if gemv == GemvKernel::Auto && ctx.caps.kind == konyok_backend::DeviceKind::Metal {
            GemvKernel::Pairs(0)
        } else {
            gemv
        };
        let [tokens, cols] = x.dims();
        let device = x.device();
        let pair_weight = |w: &QWeight| {
            CubeCodec::of(w.format)
                == Some(CubeCodec {
                    kind: KIND_AFFINE2,
                    group: kernels::PAIRS_GROUP as u32,
                    ternary: false,
                })
                && w.cols == cols
                && w.rows > 0
                && matches!(&w.device, Some(t) if t.device() == device)
        };
        let eligible = matches!(gemv, GemvKernel::Pairs(_))
            && !universal::gemv_forced()
            && (2..=3).contains(&ws.len())
            && matches!(
                ctx.numerics,
                NumericsProfile::F32 | NumericsProfile::TorchF32
            )
            && (1..=GEMV_MAX_TOKENS).contains(&tokens)
            && cols.is_multiple_of(2 * kernels::PAIRS_GROUP)
            && x.dtype() == DType::F32
            && ws.iter().all(|w| pair_weight(w));
        if !eligible {
            if let Some(outs) = self.tops_many(ws, &x, ctx)? {
                return Ok(outs);
            }
            if gemv == GemvKernel::Auto
                && let Some(outs) = q8_multi(ws, &x, ctx, false)?
            {
                return Ok(outs);
            }
            if let Some(outs) = self.q8f_many(ws, &x, ctx, gemv)? {
                return Ok(outs);
            }
            return ws
                .iter()
                .map(|w| self.matmul_full(w, x.clone(), ctx, gemv, None))
                .collect();
        }
        let xt = into_contiguous(to_cube_f(x.clone(), "matmul_many")?);
        if !plane32(&xt.client) {
            return ws
                .iter()
                .map(|w| self.matmul_full(w, x.clone(), ctx, gemv, None))
                .collect();
        }
        let mut wt = Vec::with_capacity(3);
        for w in ws {
            let words = w
                .device
                .clone()
                .ok_or_else(|| Error::Internal(format!("{}: no device words", w.name)))?;
            wt.push(into_contiguous(to_cube(words, &w.name)?));
        }
        let rows: Vec<usize> = ws.iter().map(|w| w.rows).collect();
        let rpw = match gemv {
            GemvKernel::Pairs(n) if n > 0 => n,
            _ => pairs_launch_rows_per_plane(rows.iter().sum(), tokens, false),
        };
        let outs = if tok_on(tokens) {
            launch_tok(&wt, &xt, &rows, cols, tokens, rpw)?
        } else {
            launch_multi(&wt, &xt, &rows, cols, tokens, rpw)?
        };
        Ok(outs
            .into_iter()
            .map(Tensor::<2>::from_primitive::<CubeBackend>)
            .collect())
    }

    /// Decode GEMVs of several weights of one input in fast mode ([`q8f`]): the activations are
    /// quantised once for all of them. `None` where it does not apply to every weight.
    fn q8f_many(
        &self,
        ws: &[&QWeight],
        x: &Tensor<2>,
        ctx: &KernelCtx,
        gemv: GemvKernel,
    ) -> Result<Option<Vec<Tensor<2>>>> {
        let [tokens, cols] = x.dims();
        let device = x.device();
        if ws.len() < 2
            || !matches!(
                ctx.numerics,
                NumericsProfile::F32 | NumericsProfile::TorchF32
            )
            || x.dtype() != DType::F32
        {
            return Ok(None);
        }
        let mut wt = Vec::with_capacity(ws.len());
        for w in ws {
            let Some(codec) = CubeCodec::of_weight(w) else {
                return Ok(None);
            };
            let Some(words) = w.device.clone().filter(|t| t.device() == device) else {
                return Ok(None);
            };
            if w.cols != cols || w.rows == 0 {
                return Ok(None);
            }
            wt.push((
                into_contiguous(to_cube(words, &w.name)?),
                codec,
                row_bytes(w.format, cols)?,
                w.rows,
            ));
        }
        let xt = into_contiguous(to_cube_f(x.clone(), "matmul_many")?);
        if wt.iter().all(|(_, codec, rb, _)| {
            mmq_applies(&xt.client, *codec, MODE_F32, None, cols, tokens, *rb)
        }) {
            let qx = q8f::quantize(&xt, tokens, cols)?;
            let outs = wt
                .iter()
                .map(|(w, _, rb, rows)| mmq::gemm(w, &qx, *rows, *rb))
                .collect::<Result<Vec<_>>>()?;
            return Ok(Some(
                outs.into_iter()
                    .map(Tensor::<2>::from_primitive::<CubeBackend>)
                    .collect(),
            ));
        }
        if wt.iter().all(|(_, codec, _, rows)| {
            int8_gemm_applies(&xt.client, *codec, MODE_F32, None, [*rows, cols, tokens])
        }) {
            let codes = int8_gemm::quantize(&xt, tokens, cols)?;
            let outs = wt.iter().map(|(words, codec, row_bytes, rows)| {
                int8_gemm::gemm(words, &codes, *rows, *row_bytes, codec.group)
                    .map(Tensor::<2>::from_primitive::<CubeBackend>)
            });
            return outs.collect::<Result<Vec<_>>>().map(Some);
        }
        if !wt.iter().all(|(_, codec, _, _)| {
            q8f_applies(&xt.client, *codec, MODE_F32, gemv, None, cols, tokens)
        }) {
            return Ok(None);
        }
        let qx = q8f::quantize(&xt, tokens, cols)?;
        let outs = wt
            .iter()
            .map(|(w, codec, rb, rows)| q8f::gemv(w, &qx, *rows, *rb, codec.group))
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(
            outs.into_iter()
                .map(Tensor::<2>::from_primitive::<CubeBackend>)
                .collect(),
        ))
    }

    /// Prefill of several weights of one input on the tensor-op GEMM: the activations are split
    /// into the GEMM's operand form once for all of them. `None` where it does not apply (each
    /// weight then takes `matmul_full`, which picks the same kernel per weight when it applies).
    /// Int8 only where every weight is proven ternary and the input is not yet rounded to half: a
    /// producer asks one weight of the group (`half_input`).
    fn tops_many(
        &self,
        ws: &[&QWeight],
        x: &Tensor<2>,
        ctx: &KernelCtx,
    ) -> Result<Option<Vec<Tensor<2>>>> {
        let [tokens, cols] = x.dims();
        let device = x.device();
        if tokens <= GEMV_MAX_TOKENS
            || universal::gemm_forced()
            || ws.len() < 2
            || !matches!(
                ctx.numerics,
                NumericsProfile::F32 | NumericsProfile::TorchF32
            )
            || !matches!(x.dtype(), DType::F32 | DType::F16)
        {
            return Ok(None);
        }
        let mut wt = Vec::with_capacity(ws.len());
        for w in ws {
            let Some(codec) = CubeCodec::of_weight(w) else {
                return Ok(None);
            };
            let ok = codec.kind == KIND_AFFINE2
                && w.cols == cols
                && w.rows > 0
                && cols.is_multiple_of(codec.group as usize)
                && matches!(&w.device, Some(t) if t.device() == device);
            if !ok {
                return Ok(None);
            }
            let words = w
                .device
                .clone()
                .ok_or_else(|| Error::Internal(format!("{}: no device words", w.name)))?;
            wt.push((
                into_contiguous(to_cube(words, &w.name)?),
                codec,
                row_bytes(w.format, cols)?,
                w.rows,
            ));
        }
        let xt = into_contiguous(to_cube_f(x.clone(), "matmul_many")?);
        let client = xt.client.clone();
        let max_rows = wt.iter().map(|w| w.3).max().unwrap_or(0);
        wt[0].1.ternary = xt.dtype != DType::F16 && wt.iter().all(|(_, codec, ..)| codec.ternary);
        let Some(tmode) = tensor_ops_mode(&client, MODE_F32, wt[0].1, max_rows, cols, None) else {
            return Ok(None);
        };
        let xp = if xt.dtype == DType::F16 {
            if tmode != tensor_ops::TopsMode::Half {
                return Err(Error::Internal(format!(
                    "matmul_many: f16 input for the {tmode:?} GEMM"
                )));
            }
            tensor_ops::prepared_half(&client, &xt.handle, tokens, cols)?
        } else {
            tensor_ops::prepare_x(&client, tmode, &xt.handle, tokens, cols)?
        };
        let outs: Vec<CubeTensor> = wt
            .iter()
            .map(|(_, _, _, rows)| {
                kernel_output(
                    client.clone(),
                    xt.device.clone(),
                    [tokens, *rows].into(),
                    DType::F32,
                )
            })
            .collect();
        let mut i = 0;
        while i < wt.len() {
            let tile = tensor_ops::TopsTile::for_shape(wt[i].3, cols);
            let mut j = i + 1;
            while j < wt.len()
                && j - i < tensor_ops::MAX_GROUPED
                && tensor_ops::TopsTile::for_shape(wt[j].3, cols) == tile
                && wt[j].1.group == wt[i].1.group
            {
                j += 1;
            }
            let group: Vec<tensor_ops::GemmWeight<'_>> = (i..j)
                .map(|m| tensor_ops::GemmWeight {
                    w: &wt[m].0.handle,
                    out: &outs[m].handle,
                    rows: wt[m].3,
                    rb: wt[m].2,
                })
                .collect();
            tensor_ops::gemm_prepared_many(&client, &xp, tile, &group, wt[i].1.group)?;
            i = j;
        }
        Ok(Some(
            outs.into_iter()
                .map(Tensor::<2>::from_primitive::<CubeBackend>)
                .collect(),
        ))
    }

    /// [`QMatmulKernel::matmul`] with an explicit GEMV kernel choice (tests and benches; every choice
    /// gives the same bits).
    pub fn matmul_with(
        &self,
        w: &QWeight,
        x: Tensor<2>,
        ctx: &KernelCtx,
        gemv: GemvKernel,
    ) -> Result<Tensor<2>> {
        self.matmul_full(w, x, ctx, gemv, None)
    }

    /// [`matmul_with`](Self::matmul_with) with an explicit F32-mode threads per cube (`None` = the
    /// device default; tests and benches — every choice gives the same bits).
    pub fn matmul_with_threads(
        &self,
        w: &QWeight,
        x: Tensor<2>,
        ctx: &KernelCtx,
        gemv: GemvKernel,
        f32_threads: Option<u32>,
    ) -> Result<Tensor<2>> {
        self.matmul_full(w, x, ctx, gemv, f32_threads)
    }

    fn matmul_full(
        &self,
        w: &QWeight,
        x: Tensor<2>,
        ctx: &KernelCtx,
        gemv: GemvKernel,
        f32_threads: Option<u32>,
    ) -> Result<Tensor<2>> {
        let codec = CubeCodec::of_weight(w).ok_or_else(|| {
            Error::Unsupported(format!(
                "{}: qmatmul_cube does not handle {}",
                w.name,
                w.format.id()
            ))
        })?;
        let mode = match ctx.numerics {
            NumericsProfile::GgmlCuda => MODE_Q8,
            NumericsProfile::F32 | NumericsProfile::TorchF32 => MODE_F32,
            NumericsProfile::GgmlCpu => {
                return Err(Error::Unsupported(
                    "qmatmul_cube does not reproduce the GgmlCpu profile".into(),
                ));
            }
        };
        let [tokens, cols] = x.dims();
        if cols != w.cols {
            return Err(Error::InvalidInput(format!(
                "{}: input has {cols} columns, weight has {}",
                w.name, w.cols
            )));
        }
        let group = codec.group as usize;
        if cols == 0 || !cols.is_multiple_of(group) {
            return Err(Error::InvalidInput(format!(
                "{}: {cols} columns is not a positive multiple of {group}",
                w.name
            )));
        }
        let rb = row_bytes(w.format, w.cols)?;
        let need = rb
            .checked_mul(w.rows)
            .ok_or_else(|| Error::Format(format!("{}: weight size overflows", w.name)))?;
        let device = x.device();
        let words = device_words(w, need, &device)?;
        let keep_half =
            x.dtype() == DType::F16 && f32_threads.is_none() && half_input(w, tokens, ctx);
        let x = if x.dtype() == DType::F32 || keep_half {
            x
        } else {
            x.cast(DType::F32)
        };
        if tokens == 0 || w.rows == 0 {
            return Ok(Tensor::<2>::zeros([tokens, w.rows], &device));
        }
        let wt = into_contiguous(to_cube(words, &w.name)?);
        if keep_half {
            let xt = into_contiguous(to_cube_f(x, &w.name)?);
            let client = xt.client.clone();
            let out = kernel_output(
                client.clone(),
                xt.device.clone(),
                [tokens, w.rows].into(),
                DType::F32,
            );
            let xp = tensor_ops::prepared_half(&client, &xt.handle, tokens, cols)?;
            tensor_ops::gemm_prepared(
                &client,
                &xp,
                tensor_ops::TopsTile::for_shape(w.rows, cols),
                &wt.handle,
                &out.handle,
                w.rows,
                rb,
                codec.group,
            )?;
            return Ok(Tensor::<2>::from_primitive::<CubeBackend>(out));
        }
        let xt = into_contiguous(to_cube_f(x, &w.name)?);
        let gemv = if gemv == GemvKernel::Auto && ctx.caps.kind == konyok_backend::DeviceKind::Metal {
            GemvKernel::Pairs(0)
        } else {
            gemv
        };
        let out = launch(
            codec,
            mode,
            &wt,
            &xt,
            w.rows,
            cols,
            tokens,
            rb,
            gemv,
            f32_threads,
        )?;
        Ok(Tensor::<2>::from_primitive::<CubeBackend>(out))
    }
}

register!(QMatmulRegistry, CubeQMatmul);

/// `kernels::qgemv_pairs_tok` over 1-3 weights of the contiguous f32 input `x` (`[tokens, k]`,
/// 2 <= tokens <= 8, k a multiple of 256) after one `kernels::pairs_prescale` of it: each column
/// has the bits of the one-token pair GEMV (`launch` / `launch_multi` / the fused SwiGLU GEMV:
/// the same K split, `pairs_split_rows` of the weights' total rows). Returns one `[tokens,
/// rows[i]]` per weight. `KONYOK_UNFUSED=gemv_tok` turns it off (the pair kernels then run with
/// `tokens` accumulators each, the same bits).
fn launch_tok(
    w: &[CubeTensor],
    x: &CubeTensor,
    rows: &[usize],
    k: usize,
    tokens: usize,
    rpw: u32,
) -> Result<Vec<CubeTensor>> {
    let client = x.client.clone();
    let dev = x.device.clone();
    let n = w.len();
    if !(1..=3).contains(&n)
        || rows.len() != n
        || !k.is_multiple_of(256)
        || !(2..=GEMV_MAX_TOKENS).contains(&tokens)
    {
        return Err(Error::Internal(
            "launch_tok: 1-3 weights, k % 256 == 0, 2-8 tokens".into(),
        ));
    }
    let units = tokens * k / 16;
    let pre = konyok_backend::kernel_outputs(
        client.clone(),
        dev.clone(),
        &[[tokens, k].into(), [units].into()],
        DType::F32,
    );
    let mut shapes: Vec<burn::tensor::Shape> = rows.iter().map(|&r| [tokens, r].into()).collect();
    for _ in n..3 {
        shapes.push([1].into());
    }
    let mut outs = konyok_backend::kernel_outputs(client.clone(), dev.clone(), &shapes, DType::F32);
    let ws: Vec<CubeTensor> = (0..3).map(|i| w[i.min(n - 1)].clone()).collect();
    let rows3: [usize; 3] = std::array::from_fn(|i| rows.get(i).copied().unwrap_or(0));
    pairs_tok_into(
        [&ws[0], &ws[1], &ws[2], x],
        [&pre[0], &pre[1], &outs[0], &outs[1], &outs[2]],
        rows3,
        [k, tokens],
        rpw,
    )?;
    outs.truncate(n);
    Ok(outs)
}

/// Whether several-token pair GEMVs take `launch_tok`.
fn tok_on(tokens: usize) -> bool {
    tokens > 1 && konyok_ops::tensor::fusion_on(konyok_ops::tensor::Fusion::GemvTok)
}

/// Two or three Q8_0 weights on one token in ONE `kernels::qgemv_plane_q8_multi` launch (F32 /
/// TorchF32, planes of 32-lane segments, row counts multiples of the cube's rows, the default
/// kernel choice): each output bit-identical to its own `qgemv_plane` launch; with `swiglu` (up,
/// gate of equal rows) the single output `silu(gate·x)·(up·x)` as `konyok_ops`' SwiGLU of the two.
/// `None` where it does not apply (`KONYOK_UNFUSED=q8_multi` too).
pub(crate) fn q8_multi(
    ws: &[&QWeight],
    x: &Tensor<2>,
    ctx: &KernelCtx,
    swiglu: bool,
) -> Result<Option<Vec<Tensor<2>>>> {
    let [tokens, cols] = x.dims();
    let device = x.device();
    let n = ws.len();
    let rpc = PLANE_ROWS_PER_CUBE as usize;
    let q8 = |w: &QWeight| {
        CubeCodec::of(w.format).is_some_and(|c| c.kind == KIND_SYMINT8 && c.group == 32)
            && w.cols == cols
            && w.rows > 0
            && w.rows.is_multiple_of(rpc)
            && matches!(&w.device, Some(t) if t.device() == device)
    };
    if !(2..=3).contains(&n)
        || (swiglu && (n != 2 || ws[0].rows != ws[1].rows))
        || tokens != 1
        || cols == 0
        || !cols.is_multiple_of(32)
        || !matches!(
            ctx.numerics,
            NumericsProfile::F32 | NumericsProfile::TorchF32
        )
        || x.dtype() != DType::F32
        || !ws.iter().all(|w| q8(w))
        || q8_uni().1
        || konyok_config::section::<konyok_config::fixed::Fusion>()
            .disable
            .iter()
            .any(|p| p == "q8_multi")
    {
        return Ok(None);
    }
    let Ok(xt) = to_cube_f(x.clone(), "q8_multi") else {
        return Ok(None);
    };
    let xt = into_contiguous(xt);
    let client = xt.client.clone();
    if !seg32(&client) || plane32(&client) && ctx.caps.kind == konyok_backend::DeviceKind::Metal {
        return Ok(None);
    }
    let mut wt = Vec::with_capacity(n);
    for w in ws {
        let words = w
            .device
            .clone()
            .ok_or_else(|| Error::Internal(format!("{}: no device words", w.name)))?;
        wt.push(into_contiguous(to_cube(words, &w.name)?));
    }
    let rows: Vec<usize> = ws.iter().map(|w| w.rows).collect();
    let rb = row_bytes(ws[0].format, cols)?;
    let mut shapes: Vec<burn::tensor::Shape> = if swiglu {
        vec![[1, rows[0]].into()]
    } else {
        rows.iter().map(|&r| [1, r].into()).collect()
    };
    while shapes.len() < 3 {
        shapes.push([1].into());
    }
    let outs = konyok_backend::kernel_outputs(client.clone(), xt.device.clone(), &shapes, DType::F32);
    let w2 = wt.get(2).unwrap_or(&wt[1]).clone();
    plane_q8_multi_into(
        [&wt[0], &wt[1], &w2, &xt],
        [&outs[0], &outs[1], &outs[2]],
        &rows,
        [cols, rb],
        swiglu,
    )?;
    let k = if swiglu { 1 } else { n };
    Ok(Some(
        outs.into_iter()
            .take(k)
            .map(Tensor::<2>::from_primitive::<CubeBackend>)
            .collect(),
    ))
}

/// `kernels::qgemv_pairs_multi` over 2 or 3 weights (`w[i]`: `rows[i]` × `k` words, k a multiple
/// of 256) of the contiguous f32 input `x` (`[tokens, k]`); returns one `[tokens, rows[i]]` per
/// weight.
fn launch_multi(
    w: &[CubeTensor],
    x: &CubeTensor,
    rows: &[usize],
    k: usize,
    tokens: usize,
    rpw: u32,
) -> Result<Vec<CubeTensor>> {
    let client = x.client.clone();
    let dev = x.device.clone();
    let n = w.len();
    if !(2..=3).contains(&n) || rows.len() != n || !k.is_multiple_of(256) {
        return Err(Error::Internal(
            "launch_multi: 2 or 3 weights, k % 256 == 0".into(),
        ));
    }
    let rpw0 = pairs_split_rows(rows.iter().sum()) as usize;
    let (ksplit, planes) = pairs_split(rows.iter().map(|r| r.div_ceil(rpw0)).sum());
    let gpc = (planes / ksplit) as usize;
    let cubes: Vec<usize> = rows
        .iter()
        .map(|r| r.div_ceil(rpw as usize).div_ceil(gpc))
        .collect();
    let mut shapes: Vec<burn::tensor::Shape> = rows.iter().map(|&r| [tokens, r].into()).collect();
    if n == 2 {
        shapes.push([1].into());
    }
    let mut outs = konyok_backend::kernel_outputs(client.clone(), dev.clone(), &shapes, DType::F32);
    let (w2, out2) = if n == 3 {
        (w[2].clone(), outs[2].clone())
    } else {
        (
            w[1].clone(),
            outs.pop()
                .ok_or_else(|| Error::InvalidInput("qgemv pairs: no placeholder output".into()))?,
        )
    };
    let rows2 = if n == 3 { rows[2] } else { 0 };
    let row_words = u32_of(k / 256 * 17, "row words")?;
    let all_cubes: usize = cubes.iter().sum();
    // SAFETY: cube c serves matrix m (c < cubes0 → 0, < cubes0 + cubes1 → 1, else 2: the grid has
    unsafe {
        kernels::qgemv_pairs_multi::launch_unchecked(
            &client,
            grid(all_cubes)?,
            CubeDim::new_2d(32, planes),
            w[0].clone().into_tensor_arg(),
            w[1].clone().into_tensor_arg(),
            w2.into_tensor_arg(),
            x.clone().into_tensor_arg(),
            outs[0].clone().into_tensor_arg(),
            outs[1].clone().into_tensor_arg(),
            out2.into_tensor_arg(),
            u32_of(rows[0], "rows")?,
            u32_of(rows[1], "rows")?,
            u32_of(rows2, "rows")?,
            u32_of(cubes[0], "cubes")?,
            u32_of(cubes[1], "cubes")?,
            u32_of(k, "k")?,
            row_words,
            tokens,
            rpw as usize,
            ksplit as usize,
            planes as usize,
            pairs_depth(false) as usize,
        );
    }
    Ok(outs)
}

/// Iterations of `kernels::qgemv_plane_q8f` whose loads are issued together (`KONYOK_Q8_DEPTH`,
/// 1..4; default 0 = the plain `qgemv_plane`). Every depth computes the same bits. On Strix Halo
/// (moe_bench_dense, 248320×2048 cold) depth 0 / 1 / 2 / 4 = 221 / 218 / 193 / 155 GB/s: the
/// extra registers cost more than the loads in flight gain, so it stays off.
fn q8f_depth() -> usize {
    knobs::gemm::get().q8_depth as usize
}

/// `KONYOK_Q8_UNI=gemm,gemv` (default `gemm`): which Q8_0 launches take the portable `moe_cube`
/// kernels where the universal ones are selected (`none` keeps the generic kernels).
fn q8_uni() -> (bool, bool) {
    static V: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let v = knobs::gemm::get().q8_uni.as_deref().unwrap_or("gemm");
        (
            v.split(',').any(|p| p == "gemm"),
            v.split(',').any(|p| p == "gemv"),
        )
    })
}

/// Does the fast-mode GEMV ([`q8f`]) run this launch? Fast mode on ([`q8f::fast_on`]), F32 mode, 2-bit weights
/// in groups of a multiple of 32, ≤ 8 tokens, the default kernel choice (`KONYOK_QGEMV` unset), 32-lane
/// planes — ahead of the universal GEMV whatever `KONYOK_UNIVERSAL` selects.
#[allow(clippy::too_many_arguments)]
fn q8f_applies(
    client: &cubecl::client::Client,
    codec: CubeCodec,
    mode: u32,
    gemv: GemvKernel,
    f32_threads: Option<u32>,
    k: usize,
    tokens: usize,
) -> bool {
    q8f::fast_on(client)
        && mode == MODE_F32
        && codec.kind == KIND_AFFINE2
        && codec.group.is_multiple_of(32)
        && k.is_multiple_of(codec.group as usize)
        && (1..=GEMV_MAX_TOKENS).contains(&tokens)
        && f32_threads.is_none()
        && gemv == GemvKernel::Auto
        && plane32(client)
}

/// Does the fast-mode prefill GEMM ([`mmq`]) run this launch? [`mmq::on`], F32 mode, 2-bit weights
/// in 128-value groups with `k % 256 == 0`, more than [`GEMV_MAX_TOKENS`] tokens, 32-lane planes —
/// ahead of the universal GEMM whatever `KONYOK_UNIVERSAL` selects.
#[allow(clippy::too_many_arguments)]
fn mmq_applies(
    client: &cubecl::client::Client,
    codec: CubeCodec,
    mode: u32,
    f32_threads: Option<u32>,
    k: usize,
    tokens: usize,
    rb: usize,
) -> bool {
    tokens > GEMV_MAX_TOKENS
        && mode == MODE_F32
        && codec.kind == KIND_AFFINE2
        && mmq::applies(codec.group, k, rb)
        && f32_threads.is_none()
        && plane32(client)
        && mmq::on(client)
}

/// The Q8 mode activations of `x`: codes (packed 4 per word), scales and code sums on the device.
/// Other modes get unused placeholders of the right kinds (4 code words: the plane GEMV reads them
/// as 128-bit vectors).
///
/// The rows GEMV on 32-lane planes takes [`q8f::quantize`]: the bits of `q8_1_quantize_t` from one
/// warp per block, and no launch at all when the kernel that produced `x` published its codes
/// (`konyok_ops::q8`). Its buffer is reused by the next quantiser of this size, so the caller
/// enqueues the GEMV before that.
fn activations(
    x: &CubeTensor,
    [tokens, k]: [usize; 2],
    mode: u32,
    rows_kernel: bool,
) -> Result<[CubeTensor; 3]> {
    let empty = |len: usize, dtype| {
        kernel_output(x.client.clone(), x.device.clone(), [len].into(), dtype)
    };
    if mode != MODE_Q8 {
        return Ok([empty(4, DType::I32), empty(1, DType::F32), empty(1, DType::I32)]);
    }
    if rows_kernel && plane32(&x.client) {
        let quantized = q8f::quantize(x, tokens, k)?;
        return Ok([quantized.xq, quantized.xd, quantized.xs]);
    }
    let blocks = tokens * k / 32;
    let codes = empty(blocks * 8, DType::I32);
    let scales = empty(blocks, DType::F32);
    let sums = empty(if rows_kernel { blocks } else { 1 }, DType::I32);
    if rows_kernel {
        q8_xt_into([x], [&codes, &scales, &sums], [tokens, k])?;
    } else {
        q8_x_into([x], [&codes, &scales], [tokens, k])?;
    }
    Ok([codes, scales, sums])
}

/// Does the int8 cooperative-matrix GEMM ([`int8_gemm`]) run this `[rows, cols, tokens]` launch?
/// Where the universal GEMM is selected ([`universal::gemm_wanted`]) and [`int8_gemm::on`]: F32 mode,
/// 2-bit weights, more than [`GEMV_MAX_TOKENS`] tokens.
fn int8_gemm_applies(
    client: &cubecl::client::Client,
    codec: CubeCodec,
    mode: u32,
    f32_threads: Option<u32>,
    [rows, cols, tokens]: [usize; 3],
) -> bool {
    tokens > GEMV_MAX_TOKENS
        && mode == MODE_F32
        && codec.kind == KIND_AFFINE2
        && f32_threads.is_none()
        && int8_gemm::on(client)
        && universal::gemm_wanted(client, rows, cols, codec.group).is_some()
        && int8_gemm::applies(client, codec.group, cols)
}

/// The `[rows, cols, tokens]` prefill on integer matrix units where one takes it: [`mmq`] (Q8_1
/// activations on the int8 tensor cores), else [`int8_gemm`].
fn integer_prefill(
    codec: CubeCodec,
    mode: u32,
    weight: &CubeTensor,
    input: &CubeTensor,
    [rows, cols, tokens]: [usize; 3],
    row_bytes: usize,
    f32_threads: Option<u32>,
) -> Option<Result<CubeTensor>> {
    let client = &input.client;
    if mmq_applies(client, codec, mode, f32_threads, cols, tokens, row_bytes) {
        let codes = q8f::quantize(input, tokens, cols);
        return Some(codes.and_then(|codes| mmq::gemm(weight, &codes, rows, row_bytes)));
    }
    if int8_gemm_applies(client, codec, mode, f32_threads, [rows, cols, tokens]) {
        let codes = int8_gemm::quantize(input, tokens, cols);
        return Some(
            codes.and_then(|codes| {
                int8_gemm::gemm(weight, &codes, rows, row_bytes, codec.group)
            }),
        );
    }
    None
}

/// Launch the quantiser (Q8 mode) and the GEMV or GEMM; returns `[tokens, rows]` f32.
#[allow(clippy::too_many_arguments)]
fn launch(
    codec: CubeCodec,
    mode: u32,
    w: &CubeTensor,
    x: &CubeTensor,
    rows: usize,
    k: usize,
    tokens: usize,
    rb: usize,
    gemv: GemvKernel,
    f32_threads: Option<u32>,
) -> Result<CubeTensor> {
    let client = x.client.clone();
    let dev = x.device.clone();
    if q8f_applies(&client, codec, mode, gemv, f32_threads, k, tokens) {
        let qx = q8f::quantize(x, tokens, k)?;
        return q8f::gemv(w, &qx, rows, rb, codec.group);
    }
    if let Some(out) = integer_prefill(codec, mode, w, x, [rows, k, tokens], rb, f32_threads) {
        return out;
    }
    if mode == MODE_F32 && codec.kind == KIND_AFFINE2 && f32_threads.is_none() {
        if tokens <= GEMV_MAX_TOKENS {
            let pick = match gemv {
                GemvKernel::Uni => universal::gemv_ok(&client, k, codec.group),
                GemvKernel::Auto | GemvKernel::Pairs(0) => {
                    universal::gemv_wanted(&client, k, codec.group)
                }
                _ => false,
            };
            if pick {
                return universal::gemv(w, x, rows, k, tokens, rb, codec.group);
            }
        } else if let Some(mma) = universal::gemm_wanted(&client, rows, k, codec.group) {
            return universal::gemm(mma, w, x, rows, k, tokens, rb, codec.group);
        }
    }
    if mode == MODE_F32
        && codec.kind == KIND_SYMINT8
        && f32_threads.is_none()
        && moe_cube::runs_on(&client)
    {
        let sel = q8_uni();
        let bank = || moe_cube::BankRef {
            words: w.clone(),
            fmt: moe_cube::FMT_Q8,
            rb,
            stride: rows * rb,
            rows,
            cols: k,
        };
        if tokens > GEMV_MAX_TOKENS
            && sel.0
            && universal::gemm_wanted(&client, rows, k, 32).is_some()
            && moe_cube::gemm_ok(&client)
        {
            let tv = [
                0i32,
                0,
                i32::try_from(tokens).map_err(|_| Error::InvalidInput("tokens".into()))?,
            ];
            let tab = CubeTensor::new_contiguous(
                client.clone(),
                dev.clone(),
                [3].into(),
                client.create_from_slice(bytemuck::cast_slice(&tv)),
                DType::I32,
            );
            return moe_cube::gemm_id(&bank(), x, None, &tab, tokens, 1, tokens, tokens);
        }
        if tokens <= GEMV_MAX_TOKENS && sel.1 && universal::gemv_wanted(&client, k, 32) {
            let iv = vec![0i32; tokens];
            let ids = CubeTensor::new_contiguous(
                client.clone(),
                dev.clone(),
                [tokens].into(),
                client.create_from_slice(bytemuck::cast_slice(&iv)),
                DType::I32,
            );
            return moe_cube::gemv(&bank(), None, x, &ids, tokens, 1, None, None);
        }
    }
    let max_units = units_per_cube(&client);
    let plane = plane32(&client);
    let seg = seg32(&client);
    let gemv = if tokens > GEMV_MAX_TOKENS {
        None
    } else {
        let rows_ok = mode == MODE_Q8 && codec.kind == KIND_AFFINE2 && (plane || max_units == 1);
        let pairs_ok = mode == MODE_F32
            && codec.kind == KIND_AFFINE2
            && codec.group as usize == kernels::PAIRS_GROUP
            && k.is_multiple_of(2 * kernels::PAIRS_GROUP)
            && plane;
        let auto = if rows_ok {
            GemvKernel::Rows(0)
        } else if seg {
            GemvKernel::Plane
        } else {
            GemvKernel::Cube
        };
        Some(match gemv {
            GemvKernel::Rows(n) if rows_ok => GemvKernel::Rows(n),
            GemvKernel::Pairs(n) if pairs_ok => GemvKernel::Pairs(n),
            GemvKernel::Cube => GemvKernel::Cube,
            GemvKernel::Plane if seg => GemvKernel::Plane,
            GemvKernel::Plane | GemvKernel::Rows(_) if seg => GemvKernel::Plane,
            GemvKernel::Plane | GemvKernel::Rows(_) => GemvKernel::Cube,
            GemvKernel::Auto | GemvKernel::Pairs(_) | GemvKernel::Uni => auto,
        })
    };
    if let Some(GemvKernel::Pairs(n)) = gemv {
        let rpw = if n == 0 {
            pairs_launch_rows_per_plane(rows, tokens, true)
        } else {
            n
        };
        if tok_on(tokens) {
            let mut outs = launch_tok(std::slice::from_ref(w), x, &[rows], k, tokens, rpw)?;
            return outs
                .pop()
                .ok_or_else(|| Error::Internal("launch_tok output".into()));
        }
        let out = kernel_output(
            client.clone(),
            dev.clone(),
            [tokens, rows].into(),
            DType::F32,
        );
        pairs_into([w, x], [&out], [rows, k, tokens, rb], rpw)?;
        return Ok(out);
    }
    let rows_kernel = matches!(gemv, Some(GemvKernel::Rows(_)));
    for (v, what) in [
        (rows, "rows"),
        (k, "k"),
        (tokens, "tokens"),
        (rb, "row bytes"),
    ] {
        u32_of(v, what)?;
    }
    let out = kernel_output(
        client.clone(),
        dev.clone(),
        [tokens, rows].into(),
        DType::F32,
    );
    let [activation_codes, activation_scales, activation_sums] = activations(x, [tokens, k], mode, rows_kernel)?;
    if let Some(GemvKernel::Rows(n)) = gemv {
        rows_into(
            [w, &activation_codes, &activation_scales, &activation_sums],
            [&out],
            [rows, k, tokens, rb],
            codec.group,
            n,
        )?;
    } else if gemv == Some(GemvKernel::Plane)
        && mode == MODE_F32
        && codec.kind == KIND_SYMINT8
        && q8f_depth() > 0
    {
        plane_q8f_into([w, x], [&out], [rows, k, tokens, rb])?;
    } else if gemv == Some(GemvKernel::Plane) {
        plane_into([w, &activation_codes, &activation_scales, x], [&out], [rows, k, tokens, rb], codec, mode)?;
    } else if gemv.is_some() {
        cube_into([w, &activation_codes, &activation_scales, x], [&out], [rows, k, tokens, rb], codec, mode)?;
    } else if mode == MODE_Q8 && tokens > GEMM_MMA_MIN_TOKENS && use_tensor_cores(&client) {
        gemm_q8_tc_into([w, &activation_codes, &activation_scales], [&out], [rows, k, tokens, rb], codec)?;
    } else if let Some(tmode) = tensor_ops_mode(&client, mode, codec, rows, k, f32_threads) {
        tensor_ops::gemm(
            &client,
            tmode,
            &w.handle,
            &x.handle,
            &out.handle,
            rows,
            k,
            tokens,
            rb,
            codec.group,
        )?;
    } else if mode == MODE_F32
        && f32_threads.is_none()
        && rows.is_multiple_of(8)
        && use_simdgroup_f32(&client)
    {
        let tile = SgTile::for_shape(tokens, k);
        let tiles_t = tokens.div_ceil(tile.tokens());
        let tpad = tiles_t * tile.tokens();
        let padded = kernel_output(client.clone(), dev.clone(), [tpad, rows].into(), DType::F32);
        gemm_f32_sg_into([w, x], [&padded], [rows, k, tokens, rb], codec)?;
        return Ok(CubeTensor::new_contiguous(
            client,
            dev,
            [tokens, rows].into(),
            padded.handle.clone(),
            DType::F32,
        ));
    } else {
        let tt = gemm_tt(tokens);
        let threads = match mode {
            MODE_F32 => f32_threads.unwrap_or_else(|| gemm_f32_threads(max_units)),
            _ => GEMM_THREADS as u32,
        };
        if rows.div_ceil(GEMM_ROWS) > 65_535 || tokens.div_ceil(16 * tt) > 65_535 {
            return Err(Error::InvalidInput(format!(
                "GEMM grid too large: {rows} rows x {tokens} tokens"
            )));
        }
        if mode == MODE_Q8 {
            gemm_q8_into([w, &activation_codes, &activation_scales], [&out], [rows, k, tokens, rb], codec)?;
        } else {
            gemm_f32_into([w, x], [&out], [rows, k, tokens, rb], codec, threads)?;
        }
    }
    Ok(out)
}

/// M4-S5a, `q.q8_x`, a = `[tokens, k]`; moved from `launch` :1806–1826 (the `else if mode ==
/// MODE_Q8` arm, `kernels::q8_1_quantize::launch_unchecked` :1816; `n_blocks = tokens·k/32`,
/// `per = 64.min(units_per_cube(client))` inside). `ins = [x]` (contiguous f32 `[tokens, k]`),
/// `outs = [xq, xd]` (`xq` i32 `[n_blocks·8]`, `xd` f32 `[n_blocks]`); the wrapper keeps the
/// three `kernel_output`s (`xs` = the 1-word placeholder) and calls this.
pub(crate) fn q8_x_into(
    ins: [&CubeTensor; 1],
    outs: [&CubeTensor; 2],
    [tokens, k]: [usize; 2],
) -> Result<()> {
    let _t = konyok_backend::ltrace::scope("q.q8_x", &[tokens as u32, k as u32]);
    let [x] = ins;
    let [xq, xd] = outs;
    let client = ins[0].client.clone();
    let n_blocks = tokens * k / 32;
    let per = 64u32.min(units_per_cube(&client)) as usize;
    // SAFETY: one unit per block `blk < n_blocks` (checked in the kernel); it reads x[32·blk..+32]
    unsafe {
        kernels::q8_1_quantize::launch_unchecked(
            &client,
            grid(n_blocks.div_ceil(per))?,
            CubeDim::new_1d(per as u32),
            x.clone().into_tensor_arg(),
            xq.clone().into_tensor_arg(),
            xd.clone().into_tensor_arg(),
            u32_of(n_blocks, "blocks")?,
        );
    }
    Ok(())
}

/// M4-S5a, `q.q8_xt` (new launcher id; M4-J0 confirms), a = `[tokens, k]`; moved from `launch`
/// :1786–1805 (the `mode == MODE_Q8 && rows_kernel` arm, `kernels::q8_1_quantize_t` :1794).
/// `ins = [x]`, `outs = [xq, xd, xs]` (`xs` i32 `[n_blocks]`: the code sums `qgemv_rows` reads).
pub(crate) fn q8_xt_into(
    ins: [&CubeTensor; 1],
    outs: [&CubeTensor; 3],
    [tokens, k]: [usize; 2],
) -> Result<()> {
    let _t = konyok_backend::ltrace::scope("q.q8_xt", &[tokens as u32, k as u32]);
    let [x] = ins;
    let [xq, xd, xs] = outs;
    let client = ins[0].client.clone();
    let n_blocks = tokens * k / 32;
    let per = 64u32.min(units_per_cube(&client)) as usize;
    // SAFETY: as for `q8_1_quantize` in [`q8_x_into`], plus xs[blk] (n_blocks values).
    unsafe {
        kernels::q8_1_quantize_t::launch_unchecked(
            &client,
            grid(n_blocks.div_ceil(per))?,
            CubeDim::new_1d(per as u32),
            x.clone().into_tensor_arg(),
            xq.clone().into_tensor_arg(),
            xd.clone().into_tensor_arg(),
            xs.clone().into_tensor_arg(),
            u32_of(n_blocks, "blocks")?,
        );
    }
    Ok(())
}

/// M4-S5b, `q.rows`, a = `[rows, k, tokens, rb, group, mode]` (header `dev/rows.rs`; `mode` is
/// always `MODE_Q8` here); moved from `launch` :1835–1872 (`kernels::qgemv_rows` :1854; `nwarps
/// = mmvq_nwarps(tokens)`, `rpw = if n == 0 { rows_per_warp(tokens) } else { n }`, `plane =
/// plane32(client)` and the grid / cube dim inside). `ins = [w, xq, xd, xs]` (the outputs of
/// [`q8_xt_into`]), `outs = [out]` (f32 `[tokens, rows]`); `n` = the `GemvKernel::Rows(n)` of
/// the wrapper. O note: the header's list omits `rpw` and `plane` (both change the launch): the
/// M4-A9-style alignment of the q headers adds them, not this row.
pub(crate) fn rows_into(
    ins: [&CubeTensor; 4],
    outs: [&CubeTensor; 1],
    [rows, k, tokens, rb]: [usize; 4],
    group: u32,
    n: u32,
) -> Result<()> {
    let _t = konyok_backend::ltrace::scope(
        "q.rows",
        &[
            rows as u32,
            k as u32,
            tokens as u32,
            rb as u32,
            group,
            MODE_Q8,
        ],
    );
    let client = ins[0].client.clone();
    let (rows_u, k_u, rb_u) = (
        u32_of(rows, "rows")?,
        u32_of(k, "k")?,
        u32_of(rb, "row bytes")?,
    );
    let nwarps = crate::cuda_emu::mmvq_nwarps(tokens);
    let rpw = if n == 0 { rows_per_warp(tokens) } else { n };
    let groups = rows.div_ceil(rpw as usize);
    let plane = plane32(&client);
    let (count, dim) = if plane {
        (
            grid(groups.div_ceil(ROWS_WARPS_PER_CUBE as usize))?,
            CubeDim::new_2d(32, ROWS_WARPS_PER_CUBE),
        )
    } else {
        (grid(groups)?, CubeDim::new_1d(1))
    };
    // SAFETY: row group g (= cube·CUBE_DIM_Y + y on planes, = cube otherwise; extra groups of the
    unsafe {
        kernels::qgemv_rows::launch_unchecked(
            &client,
            count,
            dim,
            ins[0].clone().into_tensor_arg(),
            ins[1].clone().into_tensor_arg(),
            ins[2].clone().into_tensor_arg(),
            ins[3].clone().into_tensor_arg(),
            outs[0].clone().into_tensor_arg(),
            rows_u,
            k_u,
            rb_u,
            group,
            tokens,
            nwarps,
            rpw as usize,
            plane,
        );
    }
    Ok(())
}

/// M4-S5c, `q.plane`, a = `[rows, k, tokens, rb, group, mode]` (header `dev/plane.rs`; O note:
/// `kind` changes the launch and is missing there); moved from `launch` :1897–1923
/// (`kernels::qgemv_plane` :1905; `nwarps`, `rpc = PLANE_ROWS_PER_CUBE`, the grid inside).
/// `ins = [w, xq, xd, x]` (`xq` / `xd`: [`q8_x_into`]'s outputs in Q8 mode, the 4-word / 1-word
/// placeholders in F32 mode), `outs = [out]` (f32 `[tokens, rows]`).
pub(crate) fn plane_into(
    ins: [&CubeTensor; 4],
    outs: [&CubeTensor; 1],
    [rows, k, tokens, rb]: [usize; 4],
    codec: CubeCodec,
    mode: u32,
) -> Result<()> {
    let _t = konyok_backend::ltrace::scope(
        "q.plane",
        &[
            rows as u32,
            k as u32,
            tokens as u32,
            rb as u32,
            codec.group,
            mode,
        ],
    );
    let client = ins[0].client.clone();
    let rows_u = u32_of(rows, "rows")?;
    let k_u = u32_of(k, "k")?;
    let rb_u = u32_of(rb, "row bytes")?;
    let nwarps = crate::cuda_emu::mmvq_nwarps(tokens);
    let rpc = PLANE_ROWS_PER_CUBE;
    // SAFETY: as for `qgemv` below (same reads and writes per row); row r = cube·rpc + y is
    unsafe {
        kernels::qgemv_plane::launch_unchecked(
            &client,
            grid(rows.div_ceil(rpc as usize))?,
            CubeDim::new_2d(32, rpc),
            ins[0].clone().into_tensor_arg(),
            ins[1].clone().into_tensor_arg(),
            ins[2].clone().into_tensor_arg(),
            ins[3].clone().into_tensor_arg(),
            outs[0].clone().into_tensor_arg(),
            rows_u,
            k_u,
            rb_u,
            codec.group,
            tokens,
            nwarps,
            codec.kind,
            mode,
        );
    }
    Ok(())
}

/// M4-S5c, `q.plane_q8f` (new launcher id; M4-J0 confirms), a = `[rows, k, rb, tokens, depth]`
/// (`depth = q8f_depth()`); moved from `launch` :1873–1896 (`kernels::qgemv_plane_q8f` :1882; Q8_0
/// weights, F32 mode, `KONYOK_Q8_DEPTH` > 0). `ins = [w, x]`, `outs = [out]` (f32 `[tokens, rows]`).
pub(crate) fn plane_q8f_into(
    ins: [&CubeTensor; 2],
    outs: [&CubeTensor; 1],
    [rows, k, tokens, rb]: [usize; 4],
) -> Result<()> {
    let _t = konyok_backend::ltrace::scope(
        "q.plane_q8f",
        &[
            rows as u32,
            k as u32,
            rb as u32,
            tokens as u32,
            q8f_depth() as u32,
        ],
    );
    let client = ins[0].client.clone();
    let rows_u = u32_of(rows, "rows")?;
    let k_u = u32_of(k, "k")?;
    let rb_u = u32_of(rb, "row bytes")?;
    let nwarps = crate::cuda_emu::mmvq_nwarps(tokens);
    let rpc = PLANE_ROWS_PER_CUBE;
    // SAFETY: as `qgemv_plane` (row r = cube·rpc + y guarded by `r < rows`, uniform over its
    unsafe {
        kernels::qgemv_plane_q8f::launch_unchecked(
            &client,
            grid(rows.div_ceil(rpc as usize))?,
            CubeDim::new_2d(32, rpc),
            ins[0].clone().into_tensor_arg(),
            ins[1].clone().into_tensor_arg(),
            outs[0].clone().into_tensor_arg(),
            rows_u,
            k_u,
            rb_u,
            tokens,
            nwarps,
            q8f_depth(),
        );
    }
    Ok(())
}

/// M4-S5d, `q.cube`, a = `[rows, k, tokens, rb, group, mode]` (header `dev/cube.rs`; O note:
/// `kind` missing there); moved from `launch` :1924–1952 (`kernels::qgemv` :1934; `nwarps`,
/// `units = (32·nwarps).min(units_per_cube)`, `grid(rows)` inside). `ins = [w, xq, xd, x]` as in
/// [`plane_into`], `outs = [out]`.
pub(crate) fn cube_into(
    ins: [&CubeTensor; 4],
    outs: [&CubeTensor; 1],
    [rows, k, tokens, rb]: [usize; 4],
    codec: CubeCodec,
    mode: u32,
) -> Result<()> {
    let _t = konyok_backend::ltrace::scope(
        "q.cube",
        &[
            rows as u32,
            k as u32,
            tokens as u32,
            rb as u32,
            codec.group,
            mode,
        ],
    );
    let [w, xq, xd, x] = ins;
    let out = outs[0];
    let client = w.client.clone();
    let (rows_u, k_u, rb_u) = (
        u32_of(rows, "rows")?,
        u32_of(k, "k")?,
        u32_of(rb, "row bytes")?,
    );
    let nwarps = crate::cuda_emu::mmvq_nwarps(tokens);
    let units = u32_of(32 * nwarps, "units")?.min(units_per_cube(&client));
    // SAFETY: one cube per row (`r < rows` guards the extra cubes of the 2-D grid); row r reads
    unsafe {
        kernels::qgemv::launch_unchecked(
            &client,
            grid(rows)?,
            CubeDim::new_1d(units),
            w.clone().into_tensor_arg(),
            xq.clone().into_tensor_arg(),
            xd.clone().into_tensor_arg(),
            x.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            rows_u,
            k_u,
            rb_u,
            codec.group,
            tokens,
            nwarps,
            codec.kind,
            mode,
        );
    }
    Ok(())
}

/// M4-S5e, `q.gemm_q8`, a = `[rows, k, tokens, rb, group]` (header `dev/gemm_q8.rs`; O note:
/// `kind`, `tt`, `vt` missing there); moved from `launch` :2045–2100 (the shared shape lines
/// :2046–2076 with `threads = GEMM_THREADS`, and the `mode == MODE_Q8` arm,
/// `kernels::qgemm_q8` :2080; the "GEMM grid too large" check stays an `Err`). `ins = [w, xq,
/// xd]`, `outs = [out]` (f32 `[tokens, rows]`).
pub(crate) fn gemm_q8_into(
    ins: [&CubeTensor; 3],
    outs: [&CubeTensor; 1],
    [rows, k, tokens, rb]: [usize; 4],
    codec: CubeCodec,
) -> Result<()> {
    let a = vec![rows as u32, k as u32, tokens as u32, rb as u32, codec.group];
    let _t = konyok_backend::ltrace::scope("q.gemm_q8", &a);
    let [w, xq, xd] = ins;
    let [out] = outs;
    let client = w.client.clone();
    let max_units = units_per_cube(&client);
    let tt = gemm_tt(tokens);
    let threads = GEMM_THREADS as u32;
    let units = gemm_units_of(threads, max_units);
    let span = gemm_units_of(threads, u32::MAX).max(units);
    let vt = (span / units).max(1) as usize;
    let count = CubeCount::Static(
        u32_of(tokens.div_ceil(16 * tt), "token tiles")?,
        u32_of(rows.div_ceil(GEMM_ROWS), "row tiles")?,
        1,
    );
    if rows.div_ceil(GEMM_ROWS) > 65_535 || tokens.div_ceil(16 * tt) > 65_535 {
        return Err(Error::InvalidInput(format!(
            "GEMM grid too large: {rows} rows x {tokens} tokens"
        )));
    }
    let dim = CubeDim::new_1d(units);
    let (rows_u, k_u, tokens_u, rb_u) = (
        u32_of(rows, "rows")?,
        u32_of(k, "k")?,
        u32_of(tokens, "tokens")?,
        u32_of(rb, "row bytes")?,
    );
    // SAFETY: cube (X, Y) covers rows r0 = 64·Y .. +64 and tokens t0 = 16·tt·X .. +16·tt; every
    unsafe {
        kernels::qgemm_q8::launch_unchecked(
            &client,
            count,
            dim,
            w.clone().into_tensor_arg(),
            xq.clone().into_tensor_arg(),
            xd.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            rows_u,
            k_u,
            tokens_u,
            rb_u,
            codec.group,
            codec.kind,
            tt,
            vt,
        );
    }
    Ok(())
}

/// M4-S5e, `q.gemm_q8_tc` (new launcher id; M4-J0 confirms; NOT `q.gemm_mma`, which is
/// `mmq.rs`'s fast-mode kernel), a = `[rows, k, tokens, rb, group, kind]`; moved from `launch`
/// :1953–1984 (`kernels::qgemm_q8_mma` :1969, the grid check and `MMA_LAUNCHES` inside). `ins =
/// [w, xq, xd]`, `outs = [out]`.
pub(crate) fn gemm_q8_tc_into(
    ins: [&CubeTensor; 3],
    outs: [&CubeTensor; 1],
    [rows, k, tokens, rb]: [usize; 4],
    codec: CubeCodec,
) -> Result<()> {
    let a = vec![
        rows as u32,
        k as u32,
        tokens as u32,
        rb as u32,
        codec.group,
        codec.kind,
    ];
    let _t = konyok_backend::ltrace::scope("q.gemm_q8_tc", &a);
    let [w, xq, xd] = ins;
    let [out] = outs;
    let client = w.client.clone();
    let count = CubeCount::Static(
        u32_of(tokens.div_ceil(GEMM_MMA_TOKENS), "token tiles")?,
        u32_of(rows.div_ceil(GEMM_ROWS), "row tiles")?,
        1,
    );
    if rows.div_ceil(GEMM_ROWS) > 65_535 || tokens.div_ceil(GEMM_MMA_TOKENS) > 65_535 {
        return Err(Error::InvalidInput(format!(
            "GEMM grid too large: {rows} rows x {tokens} tokens"
        )));
    }
    MMA_LAUNCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let (rows_u, k_u, tokens_u, rb_u) = (
        u32_of(rows, "rows")?,
        u32_of(k, "k")?,
        u32_of(tokens, "tokens")?,
        u32_of(rb, "row bytes")?,
    );
    // SAFETY: as for qgemm_q8 above (the same guarded reads and writes); 128 units = 4 full
    unsafe {
        kernels::qgemm_q8_mma::launch_unchecked(
            &client,
            count,
            CubeDim::new_1d(GEMM_THREADS as u32),
            w.clone().into_tensor_arg(),
            xq.clone().into_tensor_arg(),
            xd.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            rows_u,
            k_u,
            tokens_u,
            rb_u,
            codec.group,
            codec.kind,
        );
    }
    Ok(())
}

/// M4-S5f, `q.gemm_f32` (new launcher id; M4-J0 confirms), a = `[rows, k, tokens, rb, group,
/// kind, tt, vt, tr]`; moved from `launch` :2045–2076 + :2100–2120 (the shared shape lines with
/// `threads` given, and the F32 arm, `kernels::qgemm_f32` :2102). `ins = [w, x]`, `outs =
/// [out]`; `threads` = the wrapper's `f32_threads.unwrap_or_else(|| gemm_f32_threads(max_units))`.
pub(crate) fn gemm_f32_into(
    ins: [&CubeTensor; 2],
    outs: [&CubeTensor; 1],
    [rows, k, tokens, rb]: [usize; 4],
    codec: CubeCodec,
    threads: u32,
) -> Result<()> {
    let [w, x] = ins;
    let [out] = outs;
    let client = w.client.clone();
    let max_units = units_per_cube(&client);
    let tt = gemm_tt(tokens);
    let units = gemm_units_of(threads, max_units);
    let span = gemm_units_of(threads, u32::MAX).max(units);
    let vt = (span / units).max(1) as usize;
    let tr = GEMM_ROWS * 16 / (units as usize * vt);
    let _t = konyok_backend::ltrace::scope(
        "q.gemm_f32",
        &[
            rows as u32,
            k as u32,
            tokens as u32,
            rb as u32,
            codec.group,
            codec.kind,
            tt as u32,
            vt as u32,
            tr as u32,
        ],
    );
    let rows_u = u32_of(rows, "rows")?;
    let k_u = u32_of(k, "k")?;
    let tokens_u = u32_of(tokens, "tokens")?;
    let rb_u = u32_of(rb, "row bytes")?;
    let count = CubeCount::Static(
        u32_of(tokens.div_ceil(16 * tt), "token tiles")?,
        u32_of(rows.div_ceil(GEMM_ROWS), "row tiles")?,
        1,
    );
    if rows.div_ceil(GEMM_ROWS) > 65_535 || tokens.div_ceil(16 * tt) > 65_535 {
        return Err(Error::InvalidInput(format!(
            "GEMM grid too large: {rows} rows x {tokens} tokens"
        )));
    }
    let dim = CubeDim::new_1d(units);
    // SAFETY: cube (X, Y) covers rows r0 = 64·Y .. +64 and tokens t0 = 16·tt·X .. +16·tt; every
    // SAFETY: see above, plus `tr·units·vt/16 = GEMM_ROWS` (rows per thread × row groups =
    unsafe {
        kernels::qgemm_f32::launch_unchecked(
            &client,
            count,
            dim,
            w.clone().into_tensor_arg(),
            x.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            rows_u,
            k_u,
            tokens_u,
            rb_u,
            codec.group,
            codec.kind,
            tt,
            vt,
            tr,
        );
    }
    Ok(())
}

/// M4-S5f, `q.gemm_f32_sg` (new launcher id; M4-J0 confirms), a = `[rows, k, tokens, rb, group,
/// kind, ft, fr, sg_t, sg_r]` (the `SgTile` fields; two dispatches, direct then staged tiles);
/// moved from `launch` :1988–2037 (`kernels::qgemm_f32_sg` :2015, `SgTile::for_shape`, the
/// grid check, `SG_LAUNCHES` and the two-pass loop inside). `ins = [w, x]`, `outs = [padded]`
/// (f32 `[tiles_t·tile.tokens(), rows]`); the wrapper keeps allocating `padded` and returning its
/// `[tokens, rows]` prefix view (:2038–2044).
pub(crate) fn gemm_f32_sg_into(
    ins: [&CubeTensor; 2],
    outs: [&CubeTensor; 1],
    [rows, k, tokens, rb]: [usize; 4],
    codec: CubeCodec,
) -> Result<()> {
    let [w, x] = ins;
    let [padded] = outs;
    let client = w.client.clone();
    let rows_u = u32_of(rows, "rows")?;
    let k_u = u32_of(k, "k")?;
    let tokens_u = u32_of(tokens, "tokens")?;
    let rb_u = u32_of(rb, "row bytes")?;
    let tile = SgTile::for_shape(tokens, k);
    let (tiles_t, tiles_r) = (tokens.div_ceil(tile.tokens()), rows.div_ceil(tile.rows()));
    let _t = konyok_backend::ltrace::scope(
        "q.gemm_f32_sg",
        &[
            rows as u32,
            k as u32,
            tokens as u32,
            rb as u32,
            codec.group,
            codec.kind,
            tile.ft as u32,
            tile.fr as u32,
            tile.sg_t as u32,
            tile.sg_r as u32,
        ],
    );
    if tiles_r > 65_535 || tiles_t > 65_535 {
        return Err(Error::InvalidInput(format!(
            "GEMM grid too large: {rows} rows x {tokens} tokens"
        )));
    }
    SG_LAUNCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let full = tokens / tile.tokens();
    for (t_base, n_tiles, direct) in [
        (0, full, true),
        (full * tile.tokens(), tiles_t - full, false),
    ] {
        if n_tiles == 0 {
            continue;
        }
        // SAFETY: cube (X, Y) covers tokens t_base + T·X .. +T and rows R·Y .. +R with
        unsafe {
            kernels::qgemm_f32_sg::launch_unchecked(
                &client,
                CubeCount::Static(
                    u32_of(n_tiles, "token tiles")?,
                    u32_of(tiles_r, "row tiles")?,
                    1,
                ),
                CubeDim::new_2d(32, u32_of(tile.sg_t * tile.sg_r, "planes")?),
                w.clone().into_tensor_arg(),
                x.clone().into_tensor_arg(),
                padded.clone().into_tensor_arg(),
                rows_u,
                k_u,
                tokens_u,
                rb_u,
                codec.group,
                u32_of(t_base, "token base")?,
                codec.kind,
                direct,
                tile.ft,
                tile.fr,
                tile.sg_t,
                tile.sg_r,
            );
        }
    }
    Ok(())
}

/// M4-S5g, `q.pairs`, a = `[rows, k, row_words, tokens, rpw, ksplit, planes, depth]` (A rule; the
/// L25 header copies it); moved from `launch` :1731–1771 minus the `tok_on` early return (which
/// stays in `launch`) (`kernels::qgemv_pairs` :1753; `rpw0 = pairs_split_rows(rows)`, `(ksplit,
/// planes) = pairs_split(rows.div_ceil(rpw0))`, `row_words = rb/4`, `depth = pairs_depth(true)`,
/// the grid inside). `ins = [w, x]`, `outs = [out]` (f32 `[tokens, rows]`); `rpw` = the rows per
/// plane `launch` computes (`n`, or `pairs_launch_rows_per_plane(rows, tokens, true)`).
pub(crate) fn pairs_into(
    ins: [&CubeTensor; 2],
    outs: [&CubeTensor; 1],
    [rows, k, tokens, rb]: [usize; 4],
    rpw: u32,
) -> Result<()> {
    let [w, x] = ins;
    let [out] = outs;
    let client = w.client.clone();
    let rpw0 = pairs_split_rows(rows);
    let (ksplit, planes) = pairs_split(rows.div_ceil(rpw0 as usize));
    let groups_per_cube = (planes / ksplit) as usize;
    let depth = pairs_depth(true);
    let row_words = u32_of(rb / 4, "row words")?;
    let _t = konyok_backend::ltrace::scope(
        "q.pairs",
        &[
            rows as u32,
            k as u32,
            row_words,
            tokens as u32,
            rpw,
            ksplit,
            planes,
            depth,
        ],
    );
    // SAFETY: plane y of cube c serves row group g = c·(planes/ksplit) + y/ksplit (extra groups
    unsafe {
        kernels::qgemv_pairs::launch_unchecked(
            &client,
            grid(rows.div_ceil(rpw as usize).div_ceil(groups_per_cube))?,
            CubeDim::new_2d(32, planes),
            w.clone().into_tensor_arg(),
            x.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            u32_of(rows, "rows")?,
            u32_of(k, "k")?,
            row_words,
            tokens,
            rpw as usize,
            ksplit as usize,
            planes as usize,
            depth as usize,
        );
    }
    Ok(())
}

/// M4-S5h, `q.pairs_tok`, a = `[rows[0], rows[1], rows[2], cubes0, cubes1, k, row_words, tokens,
/// rpw, ksplit, planes]` (A rule, the L27 header copies it; `units = tokens·k/16` of the
/// prescale is derived); moved from `launch_tok` :1356–1415 (the checks :1343–1349 and the
/// `kernel_outputs` of `pre` / `outs` stay in `launch_tok`; `kernels::pairs_prescale` :1361 then
/// `kernels::qgemv_pairs_tok` :1391, both in ONE scope; `rpw0`, `pairs_split`, `cubes`,
/// `row_words` inside). `ins = [w0, w1, w2, x]`
/// (unused weights = the last used one, as `ws` there), `outs = [xs, sx, out0, out1, out2]`
/// (`xs` f32 `[tokens, k]`, `sx` f32 `[tokens·k/16]`: the prescale scratch; unused outs = the
/// 1-element placeholders); `rows` = the weights' rows, 0 for unused ones.
pub(crate) fn pairs_tok_into(
    ins: [&CubeTensor; 4],
    outs: [&CubeTensor; 5],
    rows: [usize; 3],
    [k, tokens]: [usize; 2],
    rpw: u32,
) -> Result<()> {
    let client = ins[0].client.clone();
    let units = tokens * k / 16;
    let rpw0 = pairs_split_rows(rows.iter().sum()) as usize;
    let (ksplit, planes) = pairs_split(rows.iter().map(|r| r.div_ceil(rpw0)).sum());
    let gpc = (planes / ksplit) as usize;
    let cubes: Vec<usize> = rows
        .iter()
        .map(|r| r.div_ceil(rpw as usize).div_ceil(gpc))
        .collect();
    let row_words = u32_of(k / 256 * 17, "row words")?;
    let _t = konyok_backend::ltrace::scope(
        "q.pairs_tok",
        &[
            rows[0] as u32,
            rows[1] as u32,
            rows[2] as u32,
            cubes[0] as u32,
            cubes[1] as u32,
            k as u32,
            row_words,
            tokens as u32,
            rpw,
            ksplit,
            planes,
        ],
    );
    let [w0, w1, w2, x] = ins;
    let [xs, sx, out0, out1, out2] = outs;
    // SAFETY: thread u < units reads x4[4u..4u+4) (x is the contiguous [tokens, k] input, k/4
    unsafe {
        kernels::pairs_prescale::launch_unchecked(
            &client,
            grid(units.div_ceil(256))?,
            CubeDim::new_1d(256),
            x.clone().into_tensor_arg(),
            xs.clone().into_tensor_arg(),
            sx.clone().into_tensor_arg(),
            u32_of(units, "units")?,
        );
    }
    let all_cubes: usize = cubes.iter().sum();
    // SAFETY: as `launch_multi` (cube c serves matrix m by the cumulative cubes; unused matrices
    unsafe {
        kernels::qgemv_pairs_tok::launch_unchecked(
            &client,
            grid(all_cubes)?,
            CubeDim::new_2d(32, planes),
            w0.clone().into_tensor_arg(),
            w1.clone().into_tensor_arg(),
            w2.clone().into_tensor_arg(),
            xs.clone().into_tensor_arg(),
            sx.clone().into_tensor_arg(),
            out0.clone().into_tensor_arg(),
            out1.clone().into_tensor_arg(),
            out2.clone().into_tensor_arg(),
            u32_of(rows[0], "rows")?,
            u32_of(rows[1], "rows")?,
            u32_of(rows[2], "rows")?,
            u32_of(cubes[0], "cubes")?,
            u32_of(cubes[1], "cubes")?,
            u32_of(k, "k")?,
            row_words,
            tokens,
            rpw as usize,
            ksplit as usize,
            planes as usize,
        );
    }
    Ok(())
}

/// M4-S5i, `q.pairs_multi`, a = `[rows[0], rows[1], rows[2], cubes0, cubes1, k, row_words,
/// tokens, rpw, ksplit, planes, depth]` (A rule, the L26 header copies it; `depth =
/// pairs_depth(false)`); moved from `launch_multi` :1524–1527 + :1539–1575 (the check
/// :1521–1523 and the output / placeholder allocation :1528–1538 stay;
/// `kernels::qgemv_pairs_multi` :1551).
/// `ins = [w0, w1, w2, x]` (two weights: `w2 = w1`), `outs = [out0, out1, out2]` (two weights:
/// `out2` = the 1-element placeholder), `rows[2] = 0` for two weights.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn pairs_multi_into(
    ins: [&CubeTensor; 4],
    outs: [&CubeTensor; 3],
    rows: [usize; 3],
    [k, tokens]: [usize; 2],
    rpw: u32,
) -> Result<()> {
    let client = ins[3].client.clone();
    let rpw0 = pairs_split_rows(rows.iter().sum()) as usize;
    let (ksplit, planes) = pairs_split(rows.iter().map(|r| r.div_ceil(rpw0)).sum());
    let gpc = (planes / ksplit) as usize;
    let cubes: Vec<usize> = rows
        .iter()
        .map(|r| r.div_ceil(rpw as usize).div_ceil(gpc))
        .collect();
    let rows2 = rows[2];
    let row_words = u32_of(k / 256 * 17, "row words")?;
    let all_cubes: usize = cubes.iter().sum();
    // SAFETY: cube c serves matrix m (c < cubes0 → 0, < cubes0 + cubes1 → 1, else 2: the grid has
    unsafe {
        kernels::qgemv_pairs_multi::launch_unchecked(
            &client,
            grid(all_cubes)?,
            CubeDim::new_2d(32, planes),
            ins[0].clone().into_tensor_arg(),
            ins[1].clone().into_tensor_arg(),
            ins[2].clone().into_tensor_arg(),
            ins[3].clone().into_tensor_arg(),
            outs[0].clone().into_tensor_arg(),
            outs[1].clone().into_tensor_arg(),
            outs[2].clone().into_tensor_arg(),
            u32_of(rows[0], "rows")?,
            u32_of(rows[1], "rows")?,
            u32_of(rows2, "rows")?,
            u32_of(cubes[0], "cubes")?,
            u32_of(cubes[1], "cubes")?,
            u32_of(k, "k")?,
            row_words,
            tokens,
            rpw as usize,
            ksplit as usize,
            planes as usize,
            pairs_depth(false) as usize,
        );
    }
    Ok(())
}

/// M4-S5j, `q.plane_q8_multi`, a = `[n weights, swiglu, tokens (1), cols, rows of each weight]`
/// (header `dev/plane_q8_multi.rs`); moved from `q8_multi` :1473–1502 (`w2`, `r(i)`, `nwarps`,
/// `total`, `kernels::qgemv_plane_q8_multi` :1483; the checks, `kernel_outputs` and the `take(k)`
/// stay in `q8_multi`). `ins = [w0, w1, w2, x]` (two weights: `w2 = w1`), `outs = [out0, out1,
/// out2]` (unused ones = the 1-element placeholders; with `swiglu` one `[1, rows[0]]` output),
/// `rows` = 2 or 3 row counts, `rb` = the Q8_0 row bytes.
pub(crate) fn plane_q8_multi_into(
    ins: [&CubeTensor; 4],
    outs: [&CubeTensor; 3],
    rows: &[usize],
    [cols, rb]: [usize; 2],
    swiglu: bool,
) -> Result<()> {
    let mut a: Vec<u32> = vec![rows.len() as u32, u32::from(swiglu), 1, cols as u32];
    a.extend(rows.iter().map(|&v| v as u32));
    let _t = konyok_backend::ltrace::scope("q.plane_q8_multi", &a);
    let [w0, w1, w2, xt] = ins;
    let [out0, out1, out2] = outs;
    let rpc = PLANE_ROWS_PER_CUBE as usize;
    let total = if swiglu { rows[0] } else { rows.iter().sum() };
    let r = |i: usize| -> Result<u32> {
        u32_of(
            if swiglu {
                if i == 0 { rows[0] } else { 0 }
            } else {
                rows.get(i).copied().unwrap_or(0)
            },
            "rows",
        )
    };
    let nwarps = crate::cuda_emu::mmvq_nwarps(1);
    // SAFETY: cube c serves rows c·rpc .. +rpc of ONE weight (row counts multiples of rpc): row r of
    unsafe {
        kernels::qgemv_plane_q8_multi::launch_unchecked(
            &w0.client.clone(),
            grid(total.div_ceil(rpc))?,
            CubeDim::new_2d(32, PLANE_ROWS_PER_CUBE),
            w0.clone().into_tensor_arg(),
            w1.clone().into_tensor_arg(),
            w2.clone().into_tensor_arg(),
            xt.clone().into_tensor_arg(),
            out0.clone().into_tensor_arg(),
            out1.clone().into_tensor_arg(),
            out2.clone().into_tensor_arg(),
            r(0)?,
            r(1)?,
            r(2)?,
            u32_of(cols, "cols")?,
            u32_of(rb, "row bytes")?,
            nwarps,
            swiglu,
        );
    }
    Ok(())
}

/// M4-S5l, `q.pairs2_plain2`, a = `[rows[0], rows[1], cubes0, cubes1, prows[0], prows[1], k,
/// row_words, tokens, rpw, ksplit, planes, pthreads, pelem]` (A rule, the L29 header copies it);
/// moved from `CubeQMatmul::matmul_many_plain` :967–1018 (`rpw0`, `pairs_split`,
/// `planes.max(..)`, `cubes`, the plain-elements check, `all_cubes`,
/// `kernels::qgemv_pairs2_plain2` :990; the checks, the weight words, `rpw` :963–966 and the
/// `kernel_outputs` stay). `ins = [w0, w1, x, p0, p1, xp]` (pair
/// weight words, the f32 input, plain weight words, the plain input), `outs = [out0, out1, pout0,
/// pout1]` (f32 `[tokens, rows_i]`); `pelem` = the wrapper's `plain::elem_of(..)`,
/// `pthreads = plain::mmvf_block_size(cols)` inside, `rpw` as the wrapper computes it.
pub(crate) fn pairs2_plain2_into(
    ins: [&CubeTensor; 6],
    outs: [&CubeTensor; 4],
    rows: [usize; 2],
    prows: [usize; 2],
    [cols, tokens]: [usize; 2],
    rpw: u32,
    pelem: u32,
) -> Result<()> {
    let rpw0 = pairs_split_rows(rows.iter().sum()) as usize;
    let (ksplit, planes) = pairs_split(rows.iter().map(|r| r.div_ceil(rpw0)).sum());
    let pthreads = plain::mmvf_block_size(cols);
    let planes = planes.max(u32_of(pthreads.div_ceil(32), "planes")?);
    let gpc = (planes / ksplit) as usize;
    let cubes: Vec<usize> = rows
        .iter()
        .map(|r| r.div_ceil(rpw as usize).div_ceil(gpc))
        .collect();
    let a: Vec<u32> = vec![
        rows[0] as u32,
        rows[1] as u32,
        cubes[0] as u32,
        cubes[1] as u32,
        prows[0] as u32,
        prows[1] as u32,
        cols as u32,
        (cols / 256 * 17) as u32,
        tokens as u32,
        rpw,
        ksplit,
        planes,
        pthreads as u32,
        pelem,
    ];
    let _t = konyok_backend::ltrace::scope("q.pairs2_plain2", &a);
    u32_of(
        prows.iter().map(|r| r * cols).max().unwrap_or(0),
        "plain weight elements",
    )?;
    let [w0, w1, x, p0, p1, xp] = ins;
    let [out0, out1, pout0, pout1] = outs;
    let client = w0.client.clone();
    let all_cubes = cubes[0] + cubes[1] + prows[0] + prows[1];
    // SAFETY: as `launch_multi` for cubes < cubes0 + cubes1 (pair weights: rows r < rows_m, or
    unsafe {
        kernels::qgemv_pairs2_plain2::launch_unchecked(
            &client,
            grid(all_cubes)?,
            CubeDim::new_2d(32, planes),
            w0.clone().into_tensor_arg(),
            w1.clone().into_tensor_arg(),
            x.clone().into_tensor_arg(),
            out0.clone().into_tensor_arg(),
            out1.clone().into_tensor_arg(),
            p0.clone().into_tensor_arg(),
            p1.clone().into_tensor_arg(),
            xp.clone().into_tensor_arg(),
            pout0.clone().into_tensor_arg(),
            pout1.clone().into_tensor_arg(),
            u32_of(rows[0], "rows")?,
            u32_of(rows[1], "rows")?,
            u32_of(cubes[0], "cubes")?,
            u32_of(cubes[1], "cubes")?,
            u32_of(prows[0], "rows")?,
            u32_of(prows[1], "rows")?,
            u32_of(cols, "k")?,
            u32_of(cols / 256 * 17, "row words")?,
            tokens,
            rpw as usize,
            ksplit as usize,
            planes as usize,
            pthreads,
            pelem,
        );
    }
    Ok(())
}

#[cfg(test)]
#[path = "s5_tests.rs"]
mod s5_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::QuantRegistry;
    use crate::act::{Q8Block, quantize_q8_1_cuda};
    use crate::cuda_emu::{CudaDot, mmvq_row};
    use burn::tensor::TensorData;
    use konyok_core::SharedBytes;

    /// The CubeCL CPU device, or `None` when the runtime is not compiled in (e.g. a CUDA-only
    /// build); every test here then returns early.
    fn cube_cpu() -> Option<burn::tensor::Device> {
        match konyok_backend::open(&"cpu".parse().ok()?) {
            Ok(d) => Some(d),
            Err(e) => {
                eprintln!("cube-cpu runtime not available: {e}");
                None
            }
        }
    }

    /// Every cube device this build can open (`cpu`, `metal:0`, `vulkan:0`, and `cuda:0` with the
    /// `cuda` feature): the CubeCL CPU runtime needs its bundled LLVM, which does not build
    /// everywhere, so a GPU runtime carries the kernel tests on such a host.
    fn cube_devices() -> Vec<burn::tensor::Device> {
        #[cfg(feature = "cuda")]
        let _ = konyok_core::link_plugins!(konyok_backend_cuda);
        let mut sel = vec!["cpu", "metal:0", "vulkan:0"];
        if cfg!(feature = "cuda") {
            sel.push("cuda:0");
        }
        sel.iter()
            .filter_map(|s| {
                let sel: konyok_backend::DeviceSpec = s.parse().ok()?;
                match konyok_backend::open(&sel) {
                    Ok(d) => Some(d),
                    Err(e) => {
                        eprintln!("cube runtime {s} not available: {e}");
                        None
                    }
                }
            })
            .collect()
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

    fn random_weight(
        rng: &mut Rng,
        fmt: &'static dyn QuantFormat,
        rows: usize,
        cols: usize,
    ) -> QWeight {
        let bb = fmt.block_bytes();
        let mut w: Vec<u8> = (0..rows * cols / fmt.block_elems() * bb)
            .map(|_| rng.next() as u8)
            .collect();
        for blk in w.chunks_exact_mut(bb) {
            let d = half::f16::from_f32(0.01 + 0.04 * rng.unit());
            blk[..2].copy_from_slice(&d.to_le_bytes());
        }
        QWeight {
            name: format!("{}-{rows}x{cols}", fmt.id()),
            format: fmt,
            rows,
            cols,
            host: SharedBytes::from_vec(w),
            device: None,
            ternary: false,
        }
    }

    fn random_x(rng: &mut Rng, n: usize) -> Vec<f32> {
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
        p: NumericsProfile,
    ) -> Vec<f32> {
        run_with(dev, w, x, tokens, p, GemvKernel::Auto)
    }

    fn run_with(
        dev: &burn::tensor::Device,
        w: &QWeight,
        x: &[f32],
        tokens: usize,
        p: NumericsProfile,
        gemv: GemvKernel,
    ) -> Vec<f32> {
        let wp = CubeQMatmul.prepare(w.clone(), dev).unwrap();
        let xt = Tensor::<2>::from_data(TensorData::new(x.to_vec(), [tokens, w.cols]), dev);
        CubeQMatmul
            .matmul_with(&wp, xt, &ctx(p), gemv)
            .unwrap()
            .try_to_vec_as::<f32>()
            .unwrap()
    }

    /// A 2-bit affine format with Prism PQ2_0's group (128 values, 34-byte blocks: the unit offsets
    /// alternate between word-aligned and half-word-aligned), for the tests only (PQ2_0 itself is
    /// a plugin outside this crate).
    #[derive(Debug)]
    struct Affine128;
    impl Plugin for Affine128 {
        fn id(&self) -> &'static str {
            "test_affine128"
        }
        fn description(&self) -> &'static str {
            "test-only 2-bit affine, group 128"
        }
    }
    impl QuantFormat for Affine128 {
        fn ggml_type(&self) -> Option<konyok_core::GgmlType> {
            None
        }
        fn block_elems(&self) -> usize {
            128
        }
        fn block_bytes(&self) -> usize {
            34
        }
        fn decode_block(&self, block: &[u8], out: &mut [f32]) -> Result<()> {
            crate::formats::decode_2bit("test_affine128", block, out, 128)
        }
        fn codec(&self) -> BlockCodec {
            BlockCodec::Affine2Bit { group: 128 }
        }
    }

    fn formats() -> Vec<&'static dyn QuantFormat> {
        ["q2_0", "q8_0"]
            .iter()
            .map(|id| QuantRegistry::get(id).unwrap())
            .collect()
    }

    /// Q8_1 activation quantisation on the device equals ggml CUDA's (host emulation) exactly,
    /// including f16-rounded scales of tiny blocks (subnormal f16) and ties.
    #[test]
    fn device_q8_1_equals_the_emulation() {
        let Some(dev) = cube_cpu() else { return };
        let mut rng = Rng(3);
        let mut x = random_x(&mut rng, 32 * 40);
        for v in &mut x[32..64] {
            *v *= 1e-6;
        }
        for (j, v) in x[64..96].iter_mut().enumerate() {
            *v = if j == 0 { 127.0 } else { j as f32 + 0.5 };
        }
        for v in &mut x[96..128] {
            *v = 0.0;
        }
        let w = random_weight(&mut rng, QuantRegistry::get("q8_0").unwrap(), 1, 32 * 40);
        let _ = w;
        let n_blocks = x.len() / 32;
        let xt = Tensor::<2>::from_data(TensorData::new(x.clone(), [1, x.len()]), &dev);
        let xc = into_contiguous(to_cube_f(xt, "x").unwrap());
        let client = xc.client.clone();
        let xq = kernel_output(
            client.clone(),
            xc.device.clone(),
            [x.len() / 4].into(),
            DType::I32,
        );
        let xd = kernel_output(
            client.clone(),
            xc.device.clone(),
            [n_blocks].into(),
            DType::F32,
        );
        let per = units_per_cube(&client).min(64);
        // SAFETY: as in `launch`: n_blocks = len/32 blocks, xq holds 8 words per block, xd one scale.
        unsafe {
            kernels::q8_1_quantize::launch_unchecked(
                &client,
                grid(n_blocks.div_ceil(per as usize)).unwrap(),
                CubeDim::new_1d(per),
                xc.into_tensor_arg(),
                xq.clone().into_tensor_arg(),
                xd.clone().into_tensor_arg(),
                n_blocks as u32,
            );
        }
        let q = Tensor::<1, Int>::from_primitive::<CubeBackend>(xq)
            .try_to_vec_as::<i32>()
            .unwrap();
        let d = Tensor::<1>::from_primitive::<CubeBackend>(xd)
            .try_to_vec_as::<f32>()
            .unwrap();
        let want: Vec<Q8Block> = quantize_q8_1_cuda(&x);
        for (b, wb) in want.iter().enumerate() {
            assert_eq!(
                d[b].to_bits(),
                wb.d.to_bits(),
                "block {b}: {} vs {}",
                d[b],
                wb.d
            );
            for j in 0..32 {
                let byte = q[b * 8 + j / 4].to_le_bytes()[j % 4] as i8;
                assert_eq!(byte, wb.qs[j], "block {b} [{j}]");
            }
        }
    }

    /// Every GEMV kernel choice (`Rows` with 1/2/4/8 rows per warp runs the lane-emulating build of
    /// `qgemv_rows` here: the GPU build's arithmetic, its own butterfly) in Q8 mode equals the MMVQ
    /// emulation bit for bit — 2-bit groups 64 and 128 (both unit alignments), 1..=8 tokens (every
    /// nwarps), row counts that leave partial row groups, K with a partial last round of units.
    #[test]
    fn every_gemv_kernel_equals_mmvq() {
        let Some(dev) = cube_cpu() else { return };
        let mut rng = Rng(11);
        let fmts: [&'static dyn QuantFormat; 2] = [QuantRegistry::get("q2_0").unwrap(), &Affine128];
        let kernels = [
            GemvKernel::Auto,
            GemvKernel::Cube,
            GemvKernel::Plane,
            GemvKernel::Rows(0),
            GemvKernel::Rows(1),
            GemvKernel::Rows(2),
            GemvKernel::Rows(4),
            GemvKernel::Rows(8),
        ];
        for fmt in fmts {
            for &(rows, cols, tokens) in &[
                (7usize, 640usize, 1usize),
                (9, 5120, 2),
                (5, 1152, 3),
                (3, 1024, 8),
                (6, 2048, 5),
            ] {
                let w = random_weight(&mut rng, fmt, rows, cols);
                let x = random_x(&mut rng, tokens * cols);
                let rb = row_bytes(fmt, cols).unwrap();
                let wb = w.host.as_slice();
                let dot = CudaDot::of(fmt).unwrap();
                let want: Vec<f32> = (0..tokens)
                    .flat_map(|t| {
                        let a = quantize_q8_1_cuda(&x[t * cols..(t + 1) * cols]);
                        (0..rows)
                            .map(|r| mmvq_row(dot, &wb[r * rb..(r + 1) * rb], &a, cols, tokens))
                            .collect::<Vec<_>>()
                    })
                    .collect();
                for g in kernels {
                    let got = run_with(&dev, &w, &x, tokens, NumericsProfile::GgmlCuda, g);
                    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "{} {g:?} t{} r{}: {a} vs {b}",
                            w.name,
                            i / rows,
                            i % rows
                        );
                    }
                }
            }
        }
    }

    /// The transposed quantiser of `qgemv_rows` holds the same codes and scales as ggml CUDA's
    /// `quantize_q8_1` (byte `m` of word `8b + 4h + i` = code `16h + 4m + i`) and the exact code sums.
    #[test]
    fn transposed_q8_1_equals_the_emulation() {
        let Some(dev) = cube_cpu() else { return };
        let mut rng = Rng(13);
        let mut x = random_x(&mut rng, 32 * 24);
        for v in &mut x[32..64] {
            *v *= 1e-6;
        }
        for v in &mut x[96..128] {
            *v = 0.0;
        }
        let n_blocks = x.len() / 32;
        let xt = Tensor::<2>::from_data(TensorData::new(x.clone(), [1, x.len()]), &dev);
        let xc = into_contiguous(to_cube_f(xt, "x").unwrap());
        let client = xc.client.clone();
        let xq = kernel_output(
            client.clone(),
            xc.device.clone(),
            [x.len() / 4].into(),
            DType::I32,
        );
        let xd = kernel_output(
            client.clone(),
            xc.device.clone(),
            [n_blocks].into(),
            DType::F32,
        );
        let xs = kernel_output(
            client.clone(),
            xc.device.clone(),
            [n_blocks].into(),
            DType::I32,
        );
        let per = units_per_cube(&client).min(64);
        // SAFETY: as in `launch`.
        unsafe {
            kernels::q8_1_quantize_t::launch_unchecked(
                &client,
                grid(n_blocks.div_ceil(per as usize)).unwrap(),
                CubeDim::new_1d(per),
                xc.into_tensor_arg(),
                xq.clone().into_tensor_arg(),
                xd.clone().into_tensor_arg(),
                xs.clone().into_tensor_arg(),
                n_blocks as u32,
            );
        }
        let q = Tensor::<1, Int>::from_primitive::<CubeBackend>(xq)
            .try_to_vec_as::<i32>()
            .unwrap();
        let d = Tensor::<1>::from_primitive::<CubeBackend>(xd)
            .try_to_vec_as::<f32>()
            .unwrap();
        let sums = Tensor::<1, Int>::from_primitive::<CubeBackend>(xs)
            .try_to_vec_as::<i32>()
            .unwrap();
        for (b, wb) in quantize_q8_1_cuda(&x).iter().enumerate() {
            assert_eq!(d[b].to_bits(), wb.d.to_bits(), "block {b}");
            assert_eq!(
                sums[b],
                wb.qs.iter().map(|&v| i32::from(v)).sum::<i32>(),
                "block {b} sum"
            );
            for h in 0..2 {
                for i in 0..4 {
                    for m in 0..4 {
                        let byte = q[b * 8 + 4 * h + i].to_le_bytes()[m] as i8;
                        assert_eq!(byte, wb.qs[16 * h + 4 * m + i], "block {b} h{h} i{i} m{m}");
                    }
                }
            }
        }
    }

    /// GEMV in Q8 mode (GgmlCuda) equals the MMVQ emulation bit for bit; F32 mode equals its host
    /// twin bit for bit — for 1..=8 tokens (every nwarps) and bonsai-like widths.
    #[test]
    fn gemv_is_exactly_its_documented_order() {
        let Some(dev) = cube_cpu() else { return };
        let mut rng = Rng(5);
        for fmt in formats() {
            let codec = CubeCodec::of(fmt).unwrap();
            for &(rows, cols, tokens) in &[
                (7usize, 640usize, 1usize),
                (5, 5120, 3),
                (3, 1024, 8),
                (4, 2048, 5),
            ] {
                let w = random_weight(&mut rng, fmt, rows, cols);
                let x = random_x(&mut rng, tokens * cols);
                let rb = row_bytes(fmt, cols).unwrap();
                let wb = w.host.as_slice();
                let got = run(&dev, &w, &x, tokens, NumericsProfile::GgmlCuda);
                let dot = CudaDot::of(fmt).unwrap();
                for t in 0..tokens {
                    let a = quantize_q8_1_cuda(&x[t * cols..(t + 1) * cols]);
                    for r in 0..rows {
                        let want = mmvq_row(dot, &wb[r * rb..(r + 1) * rb], &a, cols, tokens);
                        let g = got[t * rows + r];
                        assert_eq!(
                            g.to_bits(),
                            want.to_bits(),
                            "{} t{t} r{r}: {g} vs {want}",
                            w.name
                        );
                    }
                }
                let got = run(&dev, &w, &x, tokens, NumericsProfile::F32);
                for t in 0..tokens {
                    for r in 0..rows {
                        let want = order::gemv_f32_row(
                            codec,
                            &wb[r * rb..(r + 1) * rb],
                            &x[t * cols..(t + 1) * cols],
                            tokens,
                        );
                        let g = got[t * rows + r];
                        assert_eq!(
                            g.to_bits(),
                            want.to_bits(),
                            "{} f32 t{t} r{r}: {g} vs {want}",
                            w.name
                        );
                    }
                }
            }
        }
    }

    /// GEMM (> 8 tokens) equals its host twins bit for bit: every tokens-per-thread factor
    /// (9 → tt 1, 21 → 2, 40 → 4, 75 and 140 → 8, two token tiles), partial tiles on both axes
    /// (19, 33, 70 rows: two row tiles), K in whole stages (256, 640) and a partial last stage
    /// (1088 = 34 chunks).
    #[test]
    fn gemm_is_exactly_its_documented_order() {
        let Some(dev) = cube_cpu() else { return };
        let mut rng = Rng(9);
        for fmt in formats() {
            let codec = CubeCodec::of(fmt).unwrap();
            for &(rows, cols, tokens) in &[
                (19usize, 256usize, 9usize),
                (33, 640, 21),
                (70, 1088, 40),
                (21, 256, 75),
                (9, 128, 140),
            ] {
                let w = random_weight(&mut rng, fmt, rows, cols);
                let x = random_x(&mut rng, tokens * cols);
                let rb = row_bytes(fmt, cols).unwrap();
                let wb = w.host.as_slice();
                let got_q = run(&dev, &w, &x, tokens, NumericsProfile::GgmlCuda);
                let got_f = run(&dev, &w, &x, tokens, NumericsProfile::F32);
                for t in 0..tokens {
                    let xr = &x[t * cols..(t + 1) * cols];
                    let a = quantize_q8_1_cuda(xr);
                    for r in 0..rows {
                        let wr = &wb[r * rb..(r + 1) * rb];
                        let wq = order::gemm_q8_row(codec, wr, &a);
                        let wf = order::gemm_f32_row(codec, wr, xr);
                        assert_eq!(
                            got_q[t * rows + r].to_bits(),
                            wq.to_bits(),
                            "{} q t{t} r{r}",
                            w.name
                        );
                        assert_eq!(
                            got_f[t * rows + r].to_bits(),
                            wf.to_bits(),
                            "{} f t{t} r{r}",
                            w.name
                        );
                    }
                }
            }
        }
    }

    /// The F32-mode GEMM spreads a cube's 64 rows over `GEMM_ROWS·16/threads` rows per thread, one
    /// row group per 16 threads: every thread count (16, 8, 4, 2 and 1 rows per thread) equals the
    /// host twin bit for bit. The row split is a speed knob only — each output still takes
    /// `acc = fma(w, x, acc)` along K in order.
    #[test]
    fn f32_gemm_row_groups_are_exact() {
        let devices = cube_devices();
        if devices.is_empty() {
            return;
        }
        let mut rng = Rng(17);
        for dev in &devices {
            for fmt in formats() {
                let codec = CubeCodec::of(fmt).unwrap();
                for &(rows, cols, tokens) in
                    &[(19usize, 256usize, 9usize), (70, 640, 40), (33, 128, 75)]
                {
                    let w = random_weight(&mut rng, fmt, rows, cols);
                    let x = random_x(&mut rng, tokens * cols);
                    let rb = row_bytes(fmt, cols).unwrap();
                    let wb = w.host.as_slice();
                    let wp = CubeQMatmul.prepare(w.clone(), dev).unwrap();
                    let xt =
                        Tensor::<2>::from_data(TensorData::new(x.clone(), [tokens, cols]), dev);
                    for threads in [64u32, 128, 256, 512, 1024] {
                        let got = CubeQMatmul
                            .matmul_with_threads(
                                &wp,
                                xt.clone(),
                                &ctx(NumericsProfile::F32),
                                GemvKernel::Auto,
                                Some(threads),
                            )
                            .unwrap()
                            .try_to_vec_as::<f32>()
                            .unwrap();
                        for t in 0..tokens {
                            for r in 0..rows {
                                let want = order::gemm_f32_row(
                                    codec,
                                    &wb[r * rb..(r + 1) * rb],
                                    &x[t * cols..(t + 1) * cols],
                                );
                                let g = got[t * rows + r];
                                assert_eq!(
                                    g.to_bits(),
                                    want.to_bits(),
                                    "{} thr{threads} t{t} r{r}: {g} vs {want}",
                                    w.name
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// The simdgroup-matrix F32 GEMM (`qgemm_f32_sg`, wherever the runtime selects it: Metal) against
    /// the documented f32 order: f32 products and accumulation, possibly in another association,
    /// so within 1e-6 of Σ|w·x| (bit-exact counts are printed). Full and partial token tiles, rows
    /// that are not a multiple of the tile, both codecs.
    #[test]
    fn f32_simdgroup_gemm_is_close_to_the_order() {
        let _uni = universal::select_on_thread(universal::UniSelect::Off);
        let _sel = tensor_ops::select_on_thread(tensor_ops::TopsSelect::Off);
        let devices = cube_devices();
        let mut rng = Rng(23);
        for dev in &devices {
            let before = sg_launches();
            for fmt in formats() {
                let codec = CubeCodec::of(fmt).unwrap();
                for &(rows, cols, tokens) in &[
                    (72usize, 256usize, 9usize),
                    (64, 640, 64),
                    (136, 1152, 140),
                    (200, 384, 200),
                    (8, 128, 33),
                ] {
                    let w = random_weight(&mut rng, fmt, rows, cols);
                    let x = random_x(&mut rng, tokens * cols);
                    let rb = row_bytes(fmt, cols).unwrap();
                    let wb = w.host.as_slice();
                    let got = run(dev, &w, &x, tokens, NumericsProfile::F32);
                    let mut exact = 0usize;
                    for r in 0..rows {
                        let wr = &wb[r * rb..(r + 1) * rb];
                        let mut dec = vec![0f32; cols];
                        for (b, chunk) in wr
                            .chunks(fmt.block_bytes())
                            .zip(dec.chunks_mut(fmt.block_elems()))
                        {
                            fmt.decode_block(b, chunk).unwrap();
                        }
                        for t in 0..tokens {
                            let xr = &x[t * cols..(t + 1) * cols];
                            let want = order::gemm_f32_row(codec, wr, xr);
                            let mag: f64 = dec
                                .iter()
                                .zip(xr)
                                .map(|(a, b)| f64::from((a * b).abs()))
                                .sum();
                            let g = got[t * rows + r];
                            exact += usize::from(g.to_bits() == want.to_bits());
                            let d = f64::from((g - want).abs());
                            assert!(
                                d <= 1e-6 * mag,
                                "{} t{t} r{r}: {g} vs {want} (sum |w x| {mag})",
                                w.name
                            );
                        }
                    }
                    eprintln!("{} t{tokens}: {exact}/{} bit-exact", w.name, rows * tokens);
                }
            }
            eprintln!(
                "simdgroup GEMM launches on {dev:?}: {}",
                sg_launches() - before
            );
        }
    }

    /// The `HiLo` tensor-op GEMM (`tensor_ops`, Metal with hand-written MSL; elsewhere the test only
    /// reports that it did not run) is f32-accurate: within 1e-6 of Σ|w·x| of the documented f32
    /// order, for group-32 and group-128 2-bit weights, partial row and token tiles, both tiles
    /// (short and long K), and activations whose per-token scale is far from 1 (rows of ~1e6 and
    /// of ~1e-6, which overflow / underflow half without the power-of-two scaling) and all-zero rows.
    #[test]
    fn f32_tensor_ops_gemm_is_close_to_the_order() {
        let _uni = universal::select_on_thread(universal::UniSelect::Off);
        tensor_ops::with_selected(tensor_ops::TopsSelect::HiLo, f32_tensor_ops_gemm_hilo);
    }

    /// The default `Half` tensor-op GEMM (activations rounded to half, llama.cpp `mul_mm`'s
    /// class): within the half rounding bound, 2^-11 of Σ|w·x| (+ f32 accumulation), of the f32
    /// order, for both codecs and both tiles; activations in half's range.
    #[test]
    fn half_tensor_ops_gemm_is_within_the_half_bound() {
        tensor_ops::with_selected(tensor_ops::TopsSelect::Half, || {
            let devices = cube_devices();
            let mut rng = Rng(31);
            let fmts: Vec<&'static dyn QuantFormat> =
                vec![QuantRegistry::get("q2_0").unwrap(), &Affine128];
            for dev in &devices {
                let before = tensor_ops::launches();
                for &fmt in &fmts {
                    let codec = CubeCodec::of(fmt).unwrap();
                    for &(rows, cols, tokens) in &[
                        (72usize, 256usize, 9usize),
                        (136, 1152, 140),
                        (96, 12_288, 70),
                    ] {
                        let w = random_weight(&mut rng, fmt, rows, cols);
                        let x = random_x(&mut rng, tokens * cols);
                        let rb = row_bytes(fmt, cols).unwrap();
                        let wb = w.host.as_slice();
                        let got = run(dev, &w, &x, tokens, NumericsProfile::F32);
                        let mut worst = 0f64;
                        for r in 0..rows {
                            let wr = &wb[r * rb..(r + 1) * rb];
                            let mut dec = vec![0f32; cols];
                            for (b, chunk) in wr
                                .chunks(fmt.block_bytes())
                                .zip(dec.chunks_mut(fmt.block_elems()))
                            {
                                fmt.decode_block(b, chunk).unwrap();
                            }
                            for t in 0..tokens {
                                let xr = &x[t * cols..(t + 1) * cols];
                                let want = order::gemm_f32_row(codec, wr, xr);
                                let mag: f64 = dec
                                    .iter()
                                    .zip(xr)
                                    .map(|(a, b)| f64::from((a * b).abs()))
                                    .sum();
                                let d = f64::from((got[t * rows + r] - want).abs());
                                if mag > 0.0 {
                                    worst = worst.max(d / mag);
                                }
                                assert!(
                                    d <= 5.0e-4 * mag + 1e-30,
                                    "{} t{t} r{r}: {d} of {mag}",
                                    w.name
                                );
                            }
                        }
                        eprintln!("{} t{tokens} half: worst {worst:.2e} of sum |w x|", w.name);
                    }
                }
                eprintln!(
                    "tensor-op GEMM launches on {dev:?}: {}",
                    tensor_ops::launches() - before
                );
            }
        });
    }

    #[test]
    fn tops_select_parses() {
        use tensor_ops::TopsSelect as S;
        for s in [S::Off, S::HiLo, S::Half, S::HalfBig, S::Int8] {
            assert_eq!(S::parse(s.name()), Some(s));
        }
        assert_eq!(S::parse("0"), Some(S::Off));
        assert_eq!(S::parse("f16"), None);
        assert_eq!(S::DEFAULT, S::Int8);
        assert_eq!(S::parse("exact"), Some(S::HiLo));
        assert_eq!(S::parse("fast"), Some(S::Int8));
        assert_eq!(
            tensor_ops::with_selected(S::HiLo, || tensor_ops::mode_for(1, 1)),
            Some(tensor_ops::TopsMode::HiLo)
        );
        assert_eq!(
            tensor_ops::with_selected(S::Off, || tensor_ops::mode_for(1, 1)),
            None
        );
        assert_eq!(
            tensor_ops::with_selected(S::HalfBig, || (
                tensor_ops::mode_for(17_408, 5120),
                tensor_ops::mode_for(5120, 5120)
            )),
            (
                Some(tensor_ops::TopsMode::Half),
                Some(tensor_ops::TopsMode::HiLo)
            )
        );
    }

    fn f32_tensor_ops_gemm_hilo() {
        let devices = cube_devices();
        let mut rng = Rng(29);
        let fmts: Vec<&'static dyn QuantFormat> =
            vec![QuantRegistry::get("q2_0").unwrap(), &Affine128];
        for dev in &devices {
            let before = tensor_ops::launches();
            for &fmt in &fmts {
                let codec = CubeCodec::of(fmt).unwrap();
                for &(rows, cols, tokens) in &[
                    (72usize, 256usize, 9usize),
                    (64, 640, 64),
                    (136, 1152, 140),
                    (200, 384, 200),
                    (8, 128, 33),
                    (96, 12_288, 70),
                ] {
                    let w = random_weight(&mut rng, fmt, rows, cols);
                    let mut x = random_x(&mut rng, tokens * cols);
                    for t in 0..tokens {
                        let row = &mut x[t * cols..(t + 1) * cols];
                        match t % 4 {
                            1 => row.iter_mut().for_each(|v| *v *= 1.0e6),
                            2 => row.iter_mut().for_each(|v| *v *= 1.0e-6),
                            3 if t % 8 == 3 => row.iter_mut().for_each(|v| *v = 0.0),
                            _ => {}
                        }
                    }
                    let rb = row_bytes(fmt, cols).unwrap();
                    let wb = w.host.as_slice();
                    let got = run(dev, &w, &x, tokens, NumericsProfile::F32);
                    let mut exact = 0usize;
                    let mut worst = 0f64;
                    for r in 0..rows {
                        let wr = &wb[r * rb..(r + 1) * rb];
                        let mut dec = vec![0f32; cols];
                        for (b, chunk) in wr
                            .chunks(fmt.block_bytes())
                            .zip(dec.chunks_mut(fmt.block_elems()))
                        {
                            fmt.decode_block(b, chunk).unwrap();
                        }
                        for t in 0..tokens {
                            let xr = &x[t * cols..(t + 1) * cols];
                            let want = order::gemm_f32_row(codec, wr, xr);
                            let mag: f64 = dec
                                .iter()
                                .zip(xr)
                                .map(|(a, b)| f64::from((a * b).abs()))
                                .sum();
                            let g = got[t * rows + r];
                            exact += usize::from(g.to_bits() == want.to_bits());
                            let d = f64::from((g - want).abs());
                            if mag > 0.0 {
                                worst = worst.max(d / mag);
                            }
                            assert!(
                                d <= 1e-6 * mag,
                                "{} t{t} r{r}: {g} vs {want} (sum |w x| {mag})",
                                w.name
                            );
                        }
                    }
                    eprintln!(
                        "{} t{tokens}: {exact}/{} bit-exact, worst {worst:.2e} of sum |w x|",
                        w.name,
                        rows * tokens
                    );
                }
            }
            eprintln!(
                "tensor-op GEMM launches on {dev:?}: {}",
                tensor_ops::launches() - before
            );
        }
    }

    #[test]
    fn gemv_kernel_names_parse() {
        assert_eq!(GemvKernel::parse(""), Some(GemvKernel::Auto));
        assert_eq!(GemvKernel::parse("cube"), Some(GemvKernel::Cube));
        assert_eq!(GemvKernel::parse("plane"), Some(GemvKernel::Plane));
        assert_eq!(GemvKernel::parse("rows"), Some(GemvKernel::Rows(0)));
        assert_eq!(GemvKernel::parse("rows4"), Some(GemvKernel::Rows(4)));
        assert_eq!(GemvKernel::parse("rows3"), None);
        assert_eq!(GemvKernel::parse("pairs"), Some(GemvKernel::Pairs(0)));
        assert_eq!(GemvKernel::parse("pairs2"), Some(GemvKernel::Pairs(2)));
        assert_eq!(GemvKernel::parse("pairs5"), None);
        assert_eq!(GemvKernel::parse("fast"), None);
    }

    /// Plain read bandwidth on `metal:0` (a measurement): `cargo test --release -p konyok-quant
    /// --features konyok-backend/metal --lib bw_metal_probe -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bw_metal_probe() {
        let Ok(dev) = konyok_backend::open(&"metal:0".parse().unwrap()) else {
            return;
        };
        let total = 1usize << 30;
        let nf = total / 4;
        let x = Tensor::<2>::zeros([1, nf], &dev);
        let xt = into_contiguous(to_cube_f(x, "bw").unwrap());
        let w = upload_words(&vec![0u8; total], &dev);
        let wt = into_contiguous(to_cube(w, "bw").unwrap());
        for &mb in &[1.5f64, 6.7, 23.7, 47.4, 96.0, 338.0] {
            let win = (mb * 1e6) as usize;
            let windows = total / win;
            for &(per, threads) in &[(4usize, 256u32), (8, 256), (16, 256), (32, 256)] {
                for vec in [true, false] {
                    let unit = if vec { 16 } else { 4 };
                    let n = win / unit / per / threads as usize * threads as usize;
                    if n == 0 {
                        continue;
                    }
                    let cubes = n / threads as usize;
                    let out =
                        kernel_output(xt.client.clone(), xt.device.clone(), [n].into(), DType::F32);
                    let launch = |i: usize| {
                        let off = ((i % windows) * win / unit) as u32;
                        if vec {
                            // SAFETY: probe reads `per` vectors per unit inside window `off` of `xt`
                            unsafe {
                                kernels::bw_probe_f4::launch_unchecked(
                                    &xt.client,
                                    grid(cubes).unwrap(),
                                    CubeDim::new_1d(threads),
                                    xt.clone().into_tensor_arg(),
                                    out.clone().into_tensor_arg(),
                                    n as u32,
                                    off,
                                    per,
                                );
                            }
                        } else {
                            // SAFETY: as above, over the word view `wt`.
                            unsafe {
                                kernels::bw_probe_u32::launch_unchecked(
                                    &xt.client,
                                    grid(cubes).unwrap(),
                                    CubeDim::new_1d(threads),
                                    wt.clone().into_tensor_arg(),
                                    out.clone().into_tensor_arg(),
                                    n as u32,
                                    off,
                                    per,
                                );
                            }
                        }
                    };
                    let reps = ((4000.0 / mb) as usize).max(10);
                    let sync = || {
                        let t = Tensor::<1>::from_primitive::<CubeBackend>(out.clone());
                        let _ = t.slice(0..1).try_to_vec_as::<f32>();
                    };
                    for i in 0..5 {
                        launch(i);
                    }
                    sync();
                    let best = (0..3)
                        .map(|_| {
                            let t0 = std::time::Instant::now();
                            for i in 0..reps {
                                launch(i);
                            }
                            sync();
                            t0.elapsed().as_secs_f64() * 1e6 / reps as f64
                        })
                        .fold(f64::INFINITY, f64::min);
                    let bytes = (n * per * unit) as f64;
                    eprintln!(
                        "{mb:>6.1} MB per={per:<2} threads={threads:<4} {}: {best:8.1} us {:7.1} GB/s",
                        if vec { "f4 " } else { "u32" },
                        bytes / best / 1e3
                    );
                }
            }
        }
    }

    /// Prefill tensor-op GEMM throughput on `metal:0` per tile for bonsai's PQ2_0 shapes at t512
    /// (a measurement): `cargo test --release -p konyok-quant --features konyok-backend/metal --lib
    /// tops_metal_bench -- --ignored --nocapture`; `KONYOK_BENCH_TILES=ra,rt,sg;...`, `KONYOK_BENCH_TOKENS`.
    #[test]
    #[ignore]
    fn tops_metal_bench() {
        let Ok(dev) = konyok_backend::open(&"metal:0".parse().unwrap()) else {
            return;
        };
        let probe = Tensor::<1, Int>::from_data(TensorData::new(vec![0i32; 4], [4]), &dev);
        let client = to_cube(probe, "probe").unwrap().client;
        let tiles: Vec<tensor_ops::TopsTile> = crate::knobs::bench::get()
            .tiles
            .as_deref()
            .unwrap_or("64,128,4,64,1;128,128,8,64,1;64,64,4,64,1;64,64,4,64,0;64,64,4,32,1")
            .split(';')
            .filter_map(tensor_ops::TopsTile::parse)
            .collect();
        let tokens: usize = crate::knobs::bench::get().tokens;
        let mode = tensor_ops::mode().unwrap_or(tensor_ops::TopsMode::HiLo);
        let mut rng = Rng(5);
        for &(rows, k) in &[
            (17408usize, 5120usize),
            (5120, 17408),
            (10240, 5120),
            (12288, 5120),
            (6144, 5120),
            (5120, 6144),
            (1024, 5120),
        ] {
            let rb = row_bytes(&Affine128, k).unwrap();
            let mut wb: Vec<u8> = (0..rows * rb + 8).map(|_| rng.next() as u8).collect();
            for r in 0..rows {
                for b in 0..k / 128 {
                    let o = r * rb + b * 34;
                    wb[o..o + 2].copy_from_slice(
                        &half::f16::from_f32(0.01 + 0.02 * rng.unit()).to_le_bytes(),
                    );
                }
            }
            let x: Vec<f32> = random_x(&mut rng, tokens * k);
            let wh = client.create_from_slice(&wb);
            let xh = client.create_from_slice(bytemuck::cast_slice(&x));
            let oh = client.empty(4 * tokens * rows);
            let flops = 2.0 * (rows * k * tokens) as f64;
            for &tile in &tiles {
                let go = |n: usize| {
                    for _ in 0..n {
                        tensor_ops::gemm_with(
                            &client, mode, tile, &wh, &xh, &oh, rows, k, tokens, rb, 128,
                        )
                        .unwrap();
                    }
                    client.read_one(oh.clone()).unwrap();
                };
                go(3);
                let n = 10;
                let mut us = f64::INFINITY;
                for _ in 0..5 {
                    let t0 = std::time::Instant::now();
                    go(n);
                    us = us.min(t0.elapsed().as_secs_f64() * 1e6 / n as f64);
                }
                eprintln!(
                    "{rows:>6}x{k:<6} t{tokens} {tile:?}: {us:8.1} us/call {:6.1} TFLOPS",
                    flops / us / 1e6
                );
            }
        }
    }

    /// Decode GEMV throughput on `metal:0` for bonsai's PQ2_0 shapes (a measurement, not a check):
    /// `cargo test --release -p konyok-quant --features konyok-backend/metal --lib gemv_metal_bench --
    /// --ignored --nocapture`; `KONYOK_BENCH_KERNELS=plane,pairs2,...` picks the kernels. Each figure
    /// is the mean over back-to-back launches (pipelined, one read-back at the end).
    #[test]
    #[ignore]
    fn gemv_metal_bench() {
        let Ok(dev) = konyok_backend::open(&"metal:0".parse().unwrap()) else {
            return;
        };
        let kernels: Vec<GemvKernel> = crate::knobs::bench::get()
            .kernels
            .as_deref()
            .unwrap_or("plane,pairs1,pairs2,pairs4")
            .split(',')
            .filter_map(GemvKernel::parse)
            .collect();
        let mut rng = Rng(23);
        let c = KernelCtx {
            caps: konyok_backend::BackendCaps {
                cubecl_kernels: true,
                kind: konyok_backend::DeviceKind::Metal,
                ..Default::default()
            },
            numerics: NumericsProfile::F32,
        };
        for &(rows, cols, n) in &[
            (17408usize, 5120usize, 200usize),
            (5120, 17408, 200),
            (10240, 5120, 200),
            (6144, 5120, 200),
            (5120, 6144, 200),
            (1024, 5120, 400),
            (248_320, 5120, 24),
        ] {
            if let Some(f) = crate::knobs::bench::get().shapes.as_deref()
                && !f.split(',').any(|s| s == format!("{rows}x{cols}"))
            {
                continue;
            }
            let w = random_weight(&mut rng, &Affine128, rows, cols);
            let x = random_x(&mut rng, cols);
            let xt = Tensor::<2>::from_data(TensorData::new(x, [1, cols]), &dev);
            let bytes = (rows * row_bytes(&Affine128, cols).unwrap()) as f64;
            let copies = crate::knobs::bench::get()
                .copies
                .unwrap_or(((1usize << 30) as f64 / bytes).ceil() as usize)
                .max(1);
            let wps: Vec<QWeight> = (0..copies)
                .map(|_| CubeQMatmul.prepare(w.clone(), &dev).unwrap())
                .collect();
            for &g in &kernels {
                let run = |n: usize| {
                    let mut last = None;
                    for i in 0..n {
                        let wp = &wps[i % copies];
                        last = Some(CubeQMatmul.matmul_with(wp, xt.clone(), &c, g).unwrap());
                    }
                    last.unwrap().try_to_vec_as::<f32>().unwrap()
                };
                run(5);
                let us = (0..3)
                    .map(|_| {
                        let t0 = std::time::Instant::now();
                        run(n);
                        t0.elapsed().as_secs_f64() * 1e6 / n as f64
                    })
                    .fold(f64::INFINITY, f64::min);
                eprintln!(
                    "{rows:>6}x{cols:<6} {g:>9?}: {us:8.1} us/call  {:7.1} GB/s",
                    bytes / us / 1e3
                );
            }
        }
    }

    /// `dot16` (codes widened as f16 subnormals) gives the same bits as `dot16_cvt` (int→float
    /// conversions) for x from 1e-20 to 1e20 (below ~2^-96 the old `x·4^-15` went subnormal and
    /// was flushed; the new form keeps those products exact).
    #[test]
    fn dot16_is_bit_exact() {
        let Ok(dev) = konyok_backend::open(&"metal:0".parse().unwrap()) else {
            return;
        };
        let mut rng = Rng(47);
        let n = 1 << 16;
        let codes: Vec<u8> = (0..n)
            .flat_map(|i| {
                let w = if i < 4 {
                    [0u32, 0x5555_5555, 0xAAAA_AAAA, 0xFFFF_FFFF][i]
                } else {
                    rng.next()
                };
                w.to_le_bytes()
            })
            .collect();
        let x: Vec<f32> = (0..16 * n)
            .map(|i| {
                let e = [1e-20f32, 1e-6, 0.01, 1.0, 37.0, 1e6, 1e20][(i / 16) % 7];
                (rng.unit() - 0.5) * e
            })
            .collect();
        let ct = into_contiguous(to_cube(upload_words(&codes, &dev), "codes").unwrap());
        let xt = into_contiguous(
            to_cube_f(
                Tensor::<2>::from_data(TensorData::new(x, [1, 16 * n]), &dev),
                "x",
            )
            .unwrap(),
        );
        let o1 = kernel_output(ct.client.clone(), ct.device.clone(), [n].into(), DType::F32);
        let o2 = kernel_output(ct.client.clone(), ct.device.clone(), [n].into(), DType::F32);
        // SAFETY: test launch; the buffers are sized for the grid it covers.
        unsafe {
            kernels::dot16_probe::launch_unchecked(
                &ct.client,
                grid(n / 256).unwrap(),
                CubeDim::new_1d(256),
                ct.clone().into_tensor_arg(),
                xt.clone().into_tensor_arg(),
                o1.clone().into_tensor_arg(),
                o2.clone().into_tensor_arg(),
                n as u32,
            );
        }
        let a = Tensor::<1>::from_primitive::<CubeBackend>(o1)
            .try_to_vec_as::<f32>()
            .unwrap();
        let b = Tensor::<1>::from_primitive::<CubeBackend>(o2)
            .try_to_vec_as::<f32>()
            .unwrap();
        for u in 0..n {
            assert_eq!(
                a[u].to_bits(),
                b[u].to_bits(),
                "unit {u}: {} vs {}",
                a[u],
                b[u]
            );
        }
    }

    /// The pair GEMVs' hardware f16 widening equals the integer decode for all 65 536 patterns
    /// (NaNs: both NaN).
    #[test]
    fn f16_conversion_is_exact() {
        let Ok(dev) = konyok_backend::open(&"metal:0".parse().unwrap()) else {
            return;
        };
        let words: Vec<u8> = (0..65_536u32)
            .flat_map(|h| (h as u16).to_le_bytes())
            .collect();
        let w = upload_words(&words, &dev);
        let wt = into_contiguous(to_cube(w, "f16").unwrap());
        let n = 65_536usize;
        let o1 = kernel_output(wt.client.clone(), wt.device.clone(), [n].into(), DType::F32);
        let o2 = kernel_output(wt.client.clone(), wt.device.clone(), [n].into(), DType::F32);
        // SAFETY: test launch; the buffers are sized for the grid it covers.
        unsafe {
            kernels::f16_conv_probe::launch_unchecked(
                &wt.client,
                grid(n / 256).unwrap(),
                CubeDim::new_1d(256),
                wt.clone().into_tensor_arg(),
                o1.clone().into_tensor_arg(),
                o2.clone().into_tensor_arg(),
                n as u32,
            );
        }
        let a = Tensor::<1>::from_primitive::<CubeBackend>(o1)
            .try_to_vec_as::<f32>()
            .unwrap();
        let b = Tensor::<1>::from_primitive::<CubeBackend>(o2)
            .try_to_vec_as::<f32>()
            .unwrap();
        for h in 0..n {
            let want = half::f16::from_bits(h as u16).to_f32();
            assert!(
                b[h].to_bits() == want.to_bits() || (want.is_nan() && b[h].is_nan()),
                "soft {h:#06x}: {} vs {want}",
                b[h]
            );
            assert!(
                a[h].to_bits() == want.to_bits() || (want.is_nan() && a[h].is_nan()),
                "hw {h:#06x}: {} vs {want}",
                a[h]
            );
        }
    }

    /// Dispatch floor and decode GEMV time in a serial chain (`CUBECL_WGPU_NATIVE_SERIAL=1` makes
    /// every dispatch wait for the one before, as the decode's RAW chain does): `cargo test
    /// --release -p konyok-quant --features konyok-backend/metal,konyok-backend/metal-native --lib
    /// gemv_chain_bench -- --ignored --nocapture`. A measurement.
    #[test]
    #[ignore]
    fn gemv_chain_bench() {
        let Ok(dev) = konyok_backend::open(&"metal:0".parse().unwrap()) else {
            return;
        };
        let mut rng = Rng(29);
        let c = KernelCtx {
            caps: konyok_backend::BackendCaps {
                cubecl_kernels: true,
                kind: konyok_backend::DeviceKind::Metal,
                ..Default::default()
            },
            numerics: NumericsProfile::F32,
        };
        let time = |f: &dyn Fn(usize), n: usize, sync: &dyn Fn()| {
            for i in 0..5 {
                f(i);
            }
            sync();
            (0..3)
                .map(|_| {
                    let t0 = std::time::Instant::now();
                    for i in 0..n {
                        f(i);
                    }
                    sync();
                    t0.elapsed().as_secs_f64() * 1e6 / n as f64
                })
                .fold(f64::INFINITY, f64::min)
        };
        for group in crate::knobs::bench::get()
            .multi
            .as_deref()
            .unwrap_or_default()
            .split(',')
            .filter(|g| !g.is_empty())
        {
            let rs: Vec<usize> = group.split('+').filter_map(|r| r.parse().ok()).collect();
            let cols = 5120usize;
            let total: usize = rs.iter().sum();
            let bytes = (total * row_bytes(&Affine128, cols).unwrap()) as f64;
            let copies = ((1usize << 30) as f64 / bytes).ceil() as usize;
            let x = random_x(&mut rng, cols);
            let xt = Tensor::<2>::from_data(TensorData::new(x, [1, cols]), &dev);
            let sets: Vec<Vec<QWeight>> = (0..copies)
                .map(|_| {
                    rs.iter()
                        .map(|&r| {
                            CubeQMatmul
                                .prepare(random_weight(&mut rng, &Affine128, r, cols), &dev)
                                .unwrap()
                        })
                        .collect()
                })
                .collect();
            let ones: Vec<QWeight> = (0..copies)
                .map(|_| {
                    CubeQMatmul
                        .prepare(random_weight(&mut rng, &Affine128, total, cols), &dev)
                        .unwrap()
                })
                .collect();
            let last: std::cell::RefCell<Option<Tensor<2>>> = std::cell::RefCell::new(None);
            let sync = || {
                let _ = last.borrow().clone().unwrap().try_to_vec_as::<f32>();
            };
            let f = |i: usize| {
                let ws: Vec<&QWeight> = sets[i % copies].iter().collect();
                let o = CubeQMatmul
                    .matmul_many_with(&ws, xt.clone(), &c, GemvKernel::Auto)
                    .unwrap();
                *last.borrow_mut() = Some(o[0].clone());
            };
            let us = time(&f, 300, &sync);
            eprintln!(
                "multi {group} x {cols}: {us:8.1} us/call  {:7.1} GB/s",
                bytes / us / 1e3
            );
            let g = |i: usize| {
                *last.borrow_mut() = Some(
                    CubeQMatmul
                        .matmul_with(&ones[i % copies], xt.clone(), &c, GemvKernel::Auto)
                        .unwrap(),
                );
            };
            let us = time(&g, 300, &sync);
            eprintln!(
                "single {total} x {cols}: {us:8.1} us/call  {:7.1} GB/s",
                bytes / us / 1e3
            );
        }
        let shapes: Vec<(usize, usize)> = crate::knobs::bench::get()
            .shapes
            .as_deref()
            .unwrap_or("5120x6144,16384x5120,5120x17408,14336x5120")
            .split(',')
            .filter_map(|s| {
                let (a, b) = s.split_once('x')?;
                Some((a.parse().ok()?, b.parse().ok()?))
            })
            .collect();
        for (rows, cols) in shapes {
            let w = random_weight(&mut rng, &Affine128, rows, cols);
            let x = random_x(&mut rng, cols);
            let xt = Tensor::<2>::from_data(TensorData::new(x, [1, cols]), &dev);
            let bytes = (rows * row_bytes(&Affine128, cols).unwrap()) as f64;
            let copies = ((1usize << 30) as f64 / bytes).ceil() as usize;
            let wps: Vec<QWeight> = (0..copies)
                .map(|_| CubeQMatmul.prepare(w.clone(), &dev).unwrap())
                .collect();
            let last = std::cell::RefCell::new(None);
            let f = |i: usize| {
                *last.borrow_mut() = Some(
                    CubeQMatmul
                        .matmul_with(&wps[i % copies], xt.clone(), &c, GemvKernel::Auto)
                        .unwrap(),
                );
            };
            let sync = || {
                let _ = last.borrow().clone().unwrap().try_to_vec_as::<f32>();
            };
            let us = time(&f, 400, &sync);
            eprintln!(
                "{rows:>6}x{cols:<6}: {us:8.1} us/call  {:7.1} GB/s",
                bytes / us / 1e3
            );
            if rows == cols {
                let cur = std::cell::RefCell::new(xt.clone());
                let g = |i: usize| {
                    let y = CubeQMatmul
                        .matmul_with(&wps[i % copies], cur.borrow().clone(), &c, GemvKernel::Auto)
                        .unwrap();
                    *cur.borrow_mut() = y * 0.001;
                };
                let sync = || {
                    let _ = cur.borrow().clone().try_to_vec_as::<f32>();
                };
                let us = time(&g, 400, &sync);
                eprintln!("{rows:>6}x{cols:<6} chained (+ scale kernel): {us:8.1} us/call");
                let h = |_: usize| {
                    let y = cur.borrow().clone() * 1.0001;
                    *cur.borrow_mut() = y;
                };
                let us = time(&h, 400, &sync);
                eprintln!("  scale kernel alone, chained: {us:8.1} us/call");
            }
        }
    }

    /// Two pair weights + two plain weights in one launch (`matmul_many_plain`, Metal only) give
    /// the SAME BITS as the separate launches: `matmul_many_with` for the pair weights and
    /// `CubePlainQMatmul::matmul` (f32 accumulation) for the plain ones — bonsai's GDN shapes
    /// (qkv 10240 + z 6144, beta + alpha 48 BF16 rows, 5120 wide) and smaller ones, 1..=8 tokens.
    #[test]
    fn many_plain_gemv_is_bit_exact_with_the_separate_launches() {
        let Ok(dev) = konyok_backend::open(&"metal:0".parse().unwrap()) else {
            return;
        };
        let c = KernelCtx {
            caps: konyok_backend::BackendCaps {
                cubecl_kernels: true,
                kind: konyok_backend::DeviceKind::Metal,
                ..Default::default()
            },
            numerics: NumericsProfile::F32,
        };
        let mut rng = Rng(29);
        let plain_w = |rng: &mut Rng, id: &str, rows: usize, cols: usize| {
            let fmt = crate::QuantRegistry::require(id).unwrap();
            let bytes: Vec<u8> = (0..rows * cols)
                .flat_map(|i| {
                    let v = 0.05 * (rng.unit() - 0.5) * if i % 97 == 0 { 20.0 } else { 1.0 };
                    match id {
                        "bf16" => half::bf16::from_f32(v).to_le_bytes().to_vec(),
                        "f16" => half::f16::from_f32(v).to_le_bytes().to_vec(),
                        _ => v.to_le_bytes().to_vec(),
                    }
                })
                .collect();
            let w = QWeight {
                name: format!("{id}-{rows}x{cols}"),
                format: fmt,
                rows,
                cols,
                host: SharedBytes::from_vec(bytes),
                device: None,
                ternary: false,
            };
            plain::CubePlainQMatmul.prepare(w, &dev).unwrap()
        };
        for (q, p, cols, tokens, id) in [
            (
                [10240usize, 6144usize],
                [48usize, 48usize],
                5120usize,
                1usize,
                "bf16",
            ),
            ([10240, 6144], [48, 48], 5120, 2, "bf16"),
            ([700, 300], [5, 9], 1024, 3, "f16"),
            ([96, 33], [17, 1], 512, 8, "f32"),
            ([4096, 4096], [32, 32], 2560, 1, "bf16"),
        ] {
            let ws: Vec<QWeight> = q
                .iter()
                .map(|&r| {
                    CubeQMatmul
                        .prepare(random_weight(&mut rng, &Affine128, r, cols), &dev)
                        .unwrap()
                })
                .collect();
            let ps: Vec<QWeight> = p.iter().map(|&r| plain_w(&mut rng, id, r, cols)).collect();
            let x = random_x(&mut rng, tokens * cols);
            let xp = random_x(&mut rng, tokens * cols);
            let xt = Tensor::<2>::from_data(TensorData::new(x, [tokens, cols]), &dev);
            let xpt = Tensor::<2>::from_data(TensorData::new(xp, [tokens, cols]), &dev);
            let wr: Vec<&QWeight> = ws.iter().collect();
            let pr: Vec<&QWeight> = ps.iter().collect();
            for g in [GemvKernel::Auto, GemvKernel::Pairs(2), GemvKernel::Pairs(4)] {
                let (a, b) = CubeQMatmul
                    .matmul_many_plain(&wr, xt.clone(), &pr, xpt.clone(), &c, g)
                    .unwrap()
                    .expect("fused launch applies");
                let a_ref = CubeQMatmul
                    .matmul_many_with(&wr, xt.clone(), &c, g)
                    .unwrap();
                for (got, want) in a.into_iter().zip(a_ref) {
                    let (got, want) = (
                        got.try_to_vec_as::<f32>().unwrap(),
                        want.try_to_vec_as::<f32>().unwrap(),
                    );
                    assert_eq!(got.len(), want.len());
                    assert!(
                        got.iter()
                            .zip(&want)
                            .all(|(x, y)| x.to_bits() == y.to_bits()),
                        "{g:?} {q:?} pair outputs differ"
                    );
                }
                for (got, w) in b.into_iter().zip(&ps) {
                    let want = plain::CubePlainQMatmul.matmul(w, xpt.clone(), &c).unwrap();
                    let (got, want) = (
                        got.try_to_vec_as::<f32>().unwrap(),
                        want.try_to_vec_as::<f32>().unwrap(),
                    );
                    assert_eq!(got.len(), want.len());
                    let bad = got
                        .iter()
                        .zip(&want)
                        .filter(|(x, y)| x.to_bits() != y.to_bits())
                        .count();
                    assert_eq!(
                        bad,
                        0,
                        "{g:?} {p:?} {id} t{tokens}: {bad} plain outputs differ ({:?} vs {:?})",
                        &got[..2.min(got.len())],
                        &want[..2.min(want.len())]
                    );
                }
            }
        }
    }

    /// Two or three weights of one input in one launch (`matmul_many_with`; on cube-cpu the
    /// per-weight fallback) equal the f64 dots of the decoded weights within f32 rounding, each
    /// output its own shape — bonsai's groups (gate+up, qkv+z, q+k+v) scaled down, partial row
    /// groups, 1..=8 tokens.
    #[test]
    fn many_gemv_matches_the_exact_dot() {
        let _uni = universal::select_on_thread(universal::UniSelect::Off);
        let _sel = tensor_ops::select_on_thread(tensor_ops::TopsSelect::HiLo);
        let mut rng = Rng(19);
        for dev in cube_devices() {
            for (shapes, cols, tokens) in [
                (vec![200usize, 200], 512usize, 1usize),
                (vec![160, 96], 1024, 1),
                (vec![384, 33, 33], 768, 1),
                (vec![12288, 1024, 1024], 5120, 1),
                (vec![70, 9, 130], 256, 3),
                (vec![17, 40], 512, 8),
                (vec![200, 72, 136], 1152, 70),
                (vec![96, 64], 6144, 33),
            ] {
                let ws: Vec<QWeight> = shapes
                    .iter()
                    .map(|&r| {
                        let w = random_weight(&mut rng, &Affine128, r, cols);
                        CubeQMatmul.prepare(w, &dev).unwrap()
                    })
                    .collect();
                let x = random_x(&mut rng, tokens * cols);
                let xt = Tensor::<2>::from_data(TensorData::new(x.clone(), [tokens, cols]), &dev);
                let refs: Vec<&QWeight> = ws.iter().collect();
                for g in [GemvKernel::Pairs(0), GemvKernel::Pairs(2), GemvKernel::Auto] {
                    let outs = CubeQMatmul
                        .matmul_many_with(&refs, xt.clone(), &ctx(NumericsProfile::F32), g)
                        .unwrap();
                    assert_eq!(outs.len(), ws.len());
                    for (w, o) in ws.iter().zip(outs) {
                        assert_eq!(o.dims(), [tokens, w.rows]);
                        let got = o.try_to_vec_as::<f32>().unwrap();
                        let rb = row_bytes(&Affine128, cols).unwrap();
                        let wb = w.host.as_slice();
                        for r in 0..w.rows {
                            let mut row = vec![0f32; cols];
                            for (b, blk) in wb[r * rb..(r + 1) * rb]
                                .as_chunks::<34>()
                                .0
                                .iter()
                                .enumerate()
                            {
                                Affine128
                                    .decode_block(blk, &mut row[b * 128..(b + 1) * 128])
                                    .unwrap();
                            }
                            for t in 0..tokens {
                                let xr = &x[t * cols..(t + 1) * cols];
                                let exact: f64 = row
                                    .iter()
                                    .zip(xr)
                                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                    .sum();
                                let mag: f64 = row
                                    .iter()
                                    .zip(xr)
                                    .map(|(&a, &b)| (f64::from(a) * f64::from(b)).abs())
                                    .sum();
                                let v = f64::from(got[t * w.rows + r]);
                                assert!(
                                    (v - exact).abs() <= 2e-6 * mag + 1e-9,
                                    "{g:?} {shapes:?}x{cols} {} t{t} r{r}: {v} vs {exact}",
                                    w.rows
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// The pair GEMV (`qgemv_pairs`, its own blocked f32 order; where it does not apply — no
    /// 32-lane planes, as on cube-cpu — the choice falls back to an MMVQ-order kernel) equals the
    /// f64 dot of the decoded weights within f32 rounding: 1..=8 tokens, every rows-per-plane
    /// (partial last plane), K of one pair and of many, shapes of bonsai's GEMVs.
    #[test]
    fn pairs_gemv_matches_the_exact_dot() {
        let mut rng = Rng(17);
        for dev in cube_devices() {
            for &(rows, cols, tokens) in &[
                (7usize, 256usize, 1usize),
                (9, 5120, 1),
                (33, 512, 2),
                (5, 2048, 3),
                (4, 1024, 8),
                (1030, 6144, 1),
                (130, 17408, 1),
            ] {
                let w = random_weight(&mut rng, &Affine128, rows, cols);
                let x = random_x(&mut rng, tokens * cols);
                let rb = row_bytes(&Affine128, cols).unwrap();
                let wb = w.host.as_slice();
                let dense: Vec<f32> = (0..rows)
                    .flat_map(|r| {
                        let mut row = vec![0f32; cols];
                        for (b, blk) in wb[r * rb..(r + 1) * rb]
                            .as_chunks::<34>()
                            .0
                            .iter()
                            .enumerate()
                        {
                            Affine128
                                .decode_block(blk, &mut row[b * 128..(b + 1) * 128])
                                .unwrap();
                        }
                        row
                    })
                    .collect();
                for g in [
                    GemvKernel::Pairs(0),
                    GemvKernel::Pairs(1),
                    GemvKernel::Pairs(2),
                    GemvKernel::Pairs(4),
                    GemvKernel::Pairs(8),
                ] {
                    let got = run_with(&dev, &w, &x, tokens, NumericsProfile::F32, g);
                    for t in 0..tokens {
                        let xt = &x[t * cols..(t + 1) * cols];
                        for r in 0..rows {
                            let wr = &dense[r * cols..(r + 1) * cols];
                            let exact: f64 = wr
                                .iter()
                                .zip(xt)
                                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                .sum();
                            let mag: f64 = wr
                                .iter()
                                .zip(xt)
                                .map(|(&a, &b)| (f64::from(a) * f64::from(b)).abs())
                                .sum();
                            let g_ = f64::from(got[t * rows + r]);
                            assert!(
                                (g_ - exact).abs() <= 2e-6 * mag + 1e-9,
                                "{g:?} {rows}x{cols} t{t} r{r}: {g_} vs {exact} (|.| {mag})"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Every launch variant of the pair GEMVs (rolling prefetch, `depth` steps per iteration,
    /// rows per plane) gives the SAME BITS as depth 1, single and multi-weight.
    #[test]
    fn pairs_gemv_variants_are_bit_exact() {
        let _uni = universal::select_on_thread(universal::UniSelect::Off);
        let mut rng = Rng(41);
        for dev in cube_devices() {
            for &(rows, cols, tokens) in &[
                (9usize, 5120usize, 1usize),
                (33, 512, 2),
                (1030, 6144, 1),
                (130, 17408, 1),
                (5120, 6144, 1),
                (4, 1024, 8),
            ] {
                let w = random_weight(&mut rng, &Affine128, rows, cols);
                let w2 = random_weight(&mut rng, &Affine128, rows + 5, cols);
                let x = random_x(&mut rng, tokens * cols);
                let wp = CubeQMatmul.prepare(w.clone(), &dev).unwrap();
                let wp2 = CubeQMatmul.prepare(w2.clone(), &dev).unwrap();
                let run = |depth: u32, g: GemvKernel, lv: bool| {
                    PAIRS_DEPTH.with(|c| c.set(Some(depth)));
                    PAIRS_LV.with(|c| c.set(Some(lv)));
                    let xt =
                        Tensor::<2>::from_data(TensorData::new(x.clone(), [tokens, cols]), &dev);
                    let c = ctx(NumericsProfile::F32);
                    let one = CubeQMatmul
                        .matmul_with(&wp, xt.clone(), &c, g)
                        .unwrap()
                        .try_to_vec_as::<f32>()
                        .unwrap();
                    let many: Vec<Vec<f32>> = CubeQMatmul
                        .matmul_many_with(&[&wp, &wp2], xt, &c, g)
                        .unwrap()
                        .into_iter()
                        .map(|t| t.try_to_vec_as::<f32>().unwrap())
                        .collect();
                    PAIRS_DEPTH.with(|c| c.set(None));
                    PAIRS_LV.with(|c| c.set(None));
                    (one, many)
                };
                let bits = |a: &[f32]| a.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
                let base = run(1, GemvKernel::Pairs(2), false);
                for (d, g) in [
                    (0u32, GemvKernel::Pairs(0)),
                    (0, GemvKernel::Pairs(1)),
                    (0, GemvKernel::Pairs(2)),
                    (0, GemvKernel::Pairs(4)),
                    (1, GemvKernel::Pairs(0)),
                    (2, GemvKernel::Pairs(4)),
                    (4, GemvKernel::Pairs(1)),
                ] {
                    for lv in [false, true] {
                        let got = run(d, g, lv);
                        assert_eq!(
                            bits(&got.0),
                            bits(&base.0),
                            "depth {d} {g:?} lv {lv} single {rows}x{cols} t{tokens}"
                        );
                        for (a, b) in got.1.iter().zip(&base.1) {
                            assert_eq!(
                                bits(a),
                                bits(b),
                                "depth {d} {g:?} lv {lv} multi {rows}x{cols} t{tokens}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn unsupported_inputs_are_errors() {
        let Some(dev) = cube_cpu() else { return };
        let fmt = QuantRegistry::get("q2_0").unwrap();
        let w = random_weight(&mut Rng(1), fmt, 2, 64);
        let x = Tensor::<2>::from_data(TensorData::new(vec![0.0f32; 128], [1, 128]), &dev);
        assert!(
            CubeQMatmul
                .matmul(&w, x, &ctx(NumericsProfile::F32))
                .is_err()
        );
        let x = Tensor::<2>::from_data(TensorData::new(vec![0.0f32; 64], [1, 64]), &dev);
        assert!(
            CubeQMatmul
                .matmul(&w, x, &ctx(NumericsProfile::GgmlCpu))
                .is_err()
        );
        assert!(!CubeQMatmul.supports(QuantRegistry::get("f16").unwrap()));
        assert!(!CubeQMatmul.reproduces(NumericsProfile::GgmlCpu));
    }

    /// Dense f32 rows of a 2-bit weight (decoded on the host).
    fn dense_rows(w: &QWeight) -> Vec<f32> {
        let fmt = w.format;
        let rb = row_bytes(fmt, w.cols).unwrap();
        let wb = w.host.as_slice();
        (0..w.rows)
            .flat_map(|r| {
                let mut row = vec![0f32; w.cols];
                for (blk, chunk) in wb[r * rb..(r + 1) * rb]
                    .chunks(fmt.block_bytes())
                    .zip(row.chunks_mut(fmt.block_elems()))
                {
                    fmt.decode_block(blk, chunk).unwrap();
                }
                row
            })
            .collect()
    }

    /// Largest |got − Σ w·x| / Σ|w·x| over the outputs (f64 reference of the decoded weights).
    fn worst_rel(w: &QWeight, x: &[f32], tokens: usize, got: &[f32]) -> f64 {
        let dense = dense_rows(w);
        let (rows, cols) = (w.rows, w.cols);
        let mut worst = 0f64;
        for r in 0..rows {
            let row = &dense[r * cols..(r + 1) * cols];
            for t in 0..tokens {
                let xr = &x[t * cols..(t + 1) * cols];
                let exact: f64 = row
                    .iter()
                    .zip(xr)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                let mag: f64 = row
                    .iter()
                    .zip(xr)
                    .map(|(&a, &b)| (f64::from(a) * f64::from(b)).abs())
                    .sum();
                let d = (f64::from(got[t * rows + r]) - exact).abs();
                if !d.is_finite() {
                    return f64::INFINITY;
                }
                if mag > 0.0 {
                    worst = worst.max(d / mag);
                }
            }
        }
        worst
    }

    /// The universal GEMV (`universal::qgemv_uni`) equals the f64 dot of the decoded weights within
    /// f32 rounding, for Q2_0 (group 64: 18-byte blocks, half the code words two-byte aligned) and
    /// a 128-group format, 1..=8 tokens, every launch shape the tuner may pick, partial last cubes.
    /// Runs where the kernel can (planes; on cube-cpu the choice falls back to the MMVQ kernels).
    #[test]
    fn universal_gemv_matches_the_exact_dot() {
        let mut rng = Rng(41);
        let fmts: Vec<&'static dyn QuantFormat> =
            vec![QuantRegistry::get("q2_0").unwrap(), &Affine128];
        universal::with_selected(universal::UniSelect::All, || {
            for dev in cube_devices() {
                let before = universal::launches().0;
                for &fmt in &fmts {
                    for &(rows, cols, tokens) in &[
                        (7usize, 256usize, 1usize),
                        (33, 640, 2),
                        (5, 2048, 3),
                        (13, 1024, 8),
                        (1030, 5120, 1),
                        (130, 17408, 1),
                    ] {
                        if cols % fmt.block_elems() != 0 {
                            continue;
                        }
                        let w = random_weight(&mut rng, fmt, rows, cols);
                        let x = random_x(&mut rng, tokens * cols);
                        let mut shapes: Vec<Option<universal::GemvShape>> = vec![None];
                        shapes.extend(
                            universal::GemvShape::candidates(256, tokens)
                                .into_iter()
                                .map(Some),
                        );
                        for shape in shapes {
                            let got = universal::with_shapes(shape, None, || {
                                run_with(
                                    &dev,
                                    &w,
                                    &x,
                                    tokens,
                                    NumericsProfile::F32,
                                    GemvKernel::Uni,
                                )
                            });
                            let worst = worst_rel(&w, &x, tokens, &got);
                            assert!(worst <= 2e-6, "{} {shape:?} t{tokens}: {worst:e}", w.name);
                        }
                    }
                }
                eprintln!(
                    "universal GEMV launches on {dev:?}: {}",
                    universal::launches().0 - before
                );
            }
        });
    }

    /// The universal GEMM's tuning candidates on a device (with Metal 4 tensor ops: the larger
    /// tiles and fragment shapes too).
    fn gemm_candidates(dev: &burn::tensor::Device) -> Vec<universal::GemmShape> {
        let probe = Tensor::<1, Int>::from_data(TensorData::new(vec![0i32; 4], [4]), dev);
        let Ok(pc) = to_cube(probe, "probe") else {
            return universal::GemmShape::candidates();
        };
        if universal::mma_shape(&pc.client).is_none() {
            return Vec::new();
        }
        universal::GemmShape::candidates_for(
            &universal::mma_shapes(&pc.client),
            universal::flexible_mma(&pc.client),
        )
    }

    /// Debug: which outputs of a forced GEMM tile (`KONYOK_DBG_GEMM=T,R,pt,pr,ks,m,n,k`) are off.
    #[test]
    #[ignore]
    fn uni_gemm_debug() {
        let shape = universal::GemmShape::parse(
            &crate::knobs::bench::get()
                .dbg_gemm
                .clone()
                .unwrap_or_else(|| "64,64,2,2,32,32,16,32".into()),
        )
        .unwrap();
        let mut rng = Rng(43);
        let fmt = QuantRegistry::get("q2_0").unwrap();
        let (rows, cols, tokens) = (64usize, 256usize, 9usize);
        universal::with_selected(universal::UniSelect::All, || {
            for dev in cube_devices() {
                let w = random_weight(&mut rng, fmt, rows, cols);
                let x = random_x(&mut rng, tokens * cols);
                let got = universal::with_shapes(None, Some(shape), || {
                    let wp = CubeQMatmul.prepare(w.clone(), &dev).unwrap();
                    let xt =
                        Tensor::<2>::from_data(TensorData::new(x.clone(), [tokens, cols]), &dev);
                    CubeQMatmul.matmul_with(&wp, xt, &ctx(NumericsProfile::F32), GemvKernel::Auto)
                })
                .unwrap()
                .try_to_vec_as::<f32>()
                .unwrap();
                let dense = dense_rows(&w);
                for t in 0..tokens {
                    let mut line = String::new();
                    for r in 0..rows {
                        let exact: f64 = (0..cols)
                            .map(|c| f64::from(dense[r * cols + c]) * f64::from(x[t * cols + c]))
                            .sum();
                        let mag: f64 = (0..cols)
                            .map(|c| {
                                (f64::from(dense[r * cols + c]) * f64::from(x[t * cols + c])).abs()
                            })
                            .sum();
                        let e = (f64::from(got[t * rows + r]) - exact).abs() / mag;
                        line.push(if e <= 5e-4 {
                            '.'
                        } else if e.is_finite() {
                            'x'
                        } else {
                            'N'
                        });
                    }
                    eprintln!("{shape} t{t:2}: {line}");
                    if t < 2 {
                        let v: Vec<String> = (0..6)
                            .map(|r| {
                                let exact: f64 = (0..cols)
                                    .map(|c| {
                                        f64::from(dense[r * cols + c]) * f64::from(x[t * cols + c])
                                    })
                                    .sum();
                                format!("{:.3}/{exact:.3}", got[t * rows + r])
                            })
                            .collect();
                        eprintln!("   got/exact: {}", v.join(" "));
                    }
                }
            }
        });
    }

    /// The universal half-cmma GEMM (`universal::qgemm_cmma_h`) stays within the half rounding bound
    /// (activations rounded to half, exact products, f32 accumulation; the bound of
    /// `half_tensor_ops_gemm_is_within_the_half_bound`) for both 2-bit groups, partial token
    /// tiles, every tile the tuner may pick on this device.
    #[test]
    fn universal_gemm_is_within_the_half_bound() {
        let mut rng = Rng(43);
        let fmts: Vec<&'static dyn QuantFormat> =
            vec![QuantRegistry::get("q2_0").unwrap(), &Affine128];
        universal::with_selected(universal::UniSelect::All, || {
            for dev in cube_devices() {
                let before = universal::launches().1;
                let mut bad: Vec<String> = Vec::new();
                for &fmt in &fmts {
                    for &(rows, cols, tokens) in &[
                        (64usize, 256usize, 9usize),
                        (144, 1152, 140),
                        (96, 12_288, 70),
                        (256, 5120, 512),
                    ] {
                        if cols % fmt.block_elems() != 0 {
                            continue;
                        }
                        let w = random_weight(&mut rng, fmt, rows, cols);
                        let x = random_x(&mut rng, tokens * cols);
                        let mut shapes: Vec<Option<universal::GemmShape>> = vec![None];
                        shapes.extend(gemm_candidates(&dev).into_iter().map(Some));
                        let mut ran = 0;
                        for shape in shapes {
                            let r = universal::with_shapes(None, shape, || {
                                let wp = CubeQMatmul.prepare(w.clone(), &dev).unwrap();
                                let xt = Tensor::<2>::from_data(
                                    TensorData::new(x.clone(), [tokens, cols]),
                                    &dev,
                                );
                                CubeQMatmul.matmul_with(
                                    &wp,
                                    xt,
                                    &ctx(NumericsProfile::F32),
                                    GemvKernel::Auto,
                                )
                            });
                            let Ok(t) = r else { continue };
                            let got = t.try_to_vec_as::<f32>().unwrap();
                            let worst = worst_rel(&w, &x, tokens, &got);
                            if worst > 5e-4 {
                                bad.push(format!("{} {shape:?} t{tokens}: {worst:e}", w.name));
                            }
                            ran += 1;
                            if shape.is_none() {
                                eprintln!(
                                    "{} t{tokens} tuned: worst {worst:.2e} of sum |w x|",
                                    w.name
                                );
                            }
                        }
                        assert!(ran > 0);
                    }
                }
                eprintln!(
                    "universal GEMM launches on {dev:?}: {}",
                    universal::launches().1 - before
                );
                assert!(
                    bad.is_empty(),
                    "outside the half bound:\n{}",
                    bad.join("\n")
                );
            }
        });
    }

    /// Host cost per launch / per output allocation on a device (`KONYOK_BENCH_DEVICE`), with a
    /// one-cube kernel: a measurement, not a check.
    #[test]
    #[ignore]
    fn launch_overhead_bench() {
        #[cfg(feature = "cuda")]
        let _ = konyok_core::link_plugins!(konyok_backend_cuda);
        let spec = crate::knobs::bench::get()
            .device
            .clone()
            .unwrap_or_else(|| "metal:0".into());
        let Ok(dev) = konyok_backend::open(&spec.parse().unwrap()) else {
            return;
        };
        let probe = Tensor::<1, Int>::from_data(TensorData::new(vec![0i32; 4], [4]), &dev);
        let pc = to_cube(probe, "probe").unwrap();
        let client = pc.client.clone();
        let n = 20_000usize;
        let out =
            konyok_backend::kernel_output(client.clone(), pc.device.clone(), [2].into(), DType::U32);
        // SAFETY: test launch; the buffers are sized for the grid it covers.
        let launch = |o: &CubeTensor| unsafe {
            universal::plane_probe::launch_unchecked(
                &client,
                cubecl::CubeCount::Static(1, 1, 1),
                cubecl::CubeDim::new_1d(32),
                o.clone().into_tensor_arg(),
            );
        };
        let sync = || {
            let _ = client.read_one(out.handle.clone());
        };
        for _ in 0..100 {
            launch(&out);
        }
        sync();
        let t0 = std::time::Instant::now();
        for _ in 0..n {
            launch(&out);
        }
        let enq = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
        sync();
        let all = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
        eprintln!("launch only: {enq:.2} us enqueue, {all:.2} us incl. sync");
        let t0 = std::time::Instant::now();
        for _ in 0..n {
            let o = konyok_backend::kernel_output(
                client.clone(),
                pc.device.clone(),
                [2].into(),
                DType::U32,
            );
            launch(&o);
        }
        let enq = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
        sync();
        let all = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
        eprintln!("alloc + launch: {enq:.2} us enqueue, {all:.2} us incl. sync");
        let t0 = std::time::Instant::now();
        for _ in 0..n {
            let o = konyok_backend::kernel_output(
                client.clone(),
                pc.device.clone(),
                [2].into(),
                DType::U32,
            );
            drop(o);
        }
        let enq = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
        sync();
        let all = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
        eprintln!("alloc only: {enq:.2} us enqueue, {all:.2} us incl. sync");
    }

    /// Universal vs hand-written kernels (a measurement, not a check): bonsai's PQ2_0-like
    /// (group 128) and Q2_0g64 decode GEMV and prefill GEMM shapes, cache-cold weight copies for
    /// the GEMV. `cargo test --release -p konyok-quant --features konyok-backend/metal,konyok-backend/metal-native
    /// --lib uni_bench -- --ignored --nocapture`; `KONYOK_BENCH_DEVICE=vulkan:0` elsewhere,
    /// `KONYOK_BENCH_WHAT=gemv|gemm`, `KONYOK_BENCH_ALL_SHAPES=1` times every candidate shape.
    #[test]
    #[ignore]
    fn uni_bench() {
        #[cfg(feature = "cuda")]
        let _ = konyok_core::link_plugins!(konyok_backend_cuda);
        let spec = crate::knobs::bench::get()
            .device
            .clone()
            .unwrap_or_else(|| "metal:0".into());
        let Ok(dev) = konyok_backend::open(&spec.parse().unwrap()) else {
            return;
        };
        let kind = if spec.starts_with("metal") {
            konyok_backend::DeviceKind::Metal
        } else if spec.starts_with("cuda") {
            konyok_backend::DeviceKind::Cuda
        } else {
            konyok_backend::DeviceKind::Vulkan
        };
        let c = KernelCtx {
            caps: konyok_backend::BackendCaps {
                cubecl_kernels: true,
                kind,
                ..Default::default()
            },
            numerics: NumericsProfile::F32,
        };
        let probe = Tensor::<1, Int>::from_data(TensorData::new(vec![0i32; 4], [4]), &dev);
        let pc = to_cube(probe, "probe").unwrap();
        let hw = pc.client.properties().hardware.clone();
        eprintln!(
            "device {spec}: plane {}..{}, max units {}, smem {}, cmma half {:?} of {:?}",
            hw.plane_size_min,
            hw.plane_size_max,
            hw.max_units_per_cube,
            hw.max_shared_memory_size,
            universal::mma_shape(&pc.client),
            universal::mma_shapes(&pc.client)
        );
        for units in [64u32, 128, 256] {
            eprintln!(
                "  probe {units} units: (plane dim, planes) = {:?}",
                universal::probe_planes(&pc.client, &pc.device, units)
            );
        }
        let mut rng = Rng(29);
        let which = crate::knobs::bench::get()
            .what
            .clone()
            .unwrap_or_else(|| "gemv,gemm".into());
        let fmts: Vec<&'static dyn QuantFormat> =
            vec![QuantRegistry::get("q2_0").unwrap(), &Affine128];
        for &fmt in &fmts {
            if which.contains("gemv") {
                let mut gemv_shapes = vec![
                    (17408usize, 5120usize, 200usize),
                    (5120, 17408, 200),
                    (10240, 5120, 200),
                    (6144, 5120, 200),
                    (248_320, 5120, 24),
                ];
                if crate::knobs::bench::get().tiny {
                    gemv_shapes.insert(0, (64, 256, 4000));
                }
                for &(rows, cols, n) in &gemv_shapes {
                    let w = random_weight(&mut rng, fmt, rows, cols);
                    let x = random_x(&mut rng, cols);
                    let xt = Tensor::<2>::from_data(TensorData::new(x, [1, cols]), &dev);
                    let bytes = (rows * row_bytes(fmt, cols).unwrap()) as f64;
                    let copies = ((1usize << 30) as f64 / bytes).ceil().max(1.0) as usize;
                    let wps: Vec<QWeight> = (0..copies)
                        .map(|_| CubeQMatmul.prepare(w.clone(), &dev).unwrap())
                        .collect();
                    let mut variants: Vec<(
                        String,
                        universal::UniSelect,
                        GemvKernel,
                        Option<universal::GemvShape>,
                    )> = vec![
                        (
                            "native".into(),
                            universal::UniSelect::Off,
                            GemvKernel::Auto,
                            None,
                        ),
                        (
                            "uni-tuned".into(),
                            universal::UniSelect::All,
                            GemvKernel::Uni,
                            None,
                        ),
                    ];
                    if crate::knobs::bench::get().all_shapes {
                        for s in universal::GemvShape::candidates(hw.max_units_per_cube, 1) {
                            variants.push((
                                s.to_string(),
                                universal::UniSelect::All,
                                GemvKernel::Uni,
                                Some(s),
                            ));
                        }
                    }
                    if crate::knobs::bench::get().no_native {
                        variants.remove(0);
                    }
                    for (name, sel, g, shape) in variants {
                        let us = universal::with_selected(sel, || {
                            universal::with_shapes(shape, None, || {
                                let run = |n: usize| {
                                    let mut last = None;
                                    for i in 0..n {
                                        last = Some(
                                            CubeQMatmul
                                                .matmul_with(&wps[i % copies], xt.clone(), &c, g)
                                                .unwrap(),
                                        );
                                    }
                                    last.unwrap().try_to_vec_as::<f32>().unwrap()
                                };
                                run(5);
                                (0..3)
                                    .map(|_| {
                                        let t0 = std::time::Instant::now();
                                        run(n);
                                        t0.elapsed().as_secs_f64() * 1e6 / n as f64
                                    })
                                    .fold(f64::INFINITY, f64::min)
                            })
                        });
                        eprintln!(
                            "gemv {:>14} {rows:>6}x{cols:<6} {name:>18}: {us:8.1} us  {:7.1} GB/s",
                            fmt.id(),
                            bytes / us / 1e3
                        );
                    }
                }
            }
            if which.contains("gemm") {
                let tokens: usize = crate::knobs::bench::get().tokens;
                for &(rows, cols) in &[
                    (17408usize, 5120usize),
                    (5120, 17408),
                    (10240, 5120),
                    (6144, 5120),
                ] {
                    let w = random_weight(&mut rng, fmt, rows, cols);
                    let wp = CubeQMatmul.prepare(w.clone(), &dev).unwrap();
                    let x = random_x(&mut rng, tokens * cols);
                    let xt = Tensor::<2>::from_data(TensorData::new(x, [tokens, cols]), &dev);
                    let flops = 2.0 * (rows * cols * tokens) as f64;
                    let mut variants: Vec<(
                        String,
                        universal::UniSelect,
                        Option<universal::GemmShape>,
                    )> = vec![
                        ("native".into(), universal::UniSelect::Off, None),
                        ("uni-tuned".into(), universal::UniSelect::All, None),
                    ];
                    if crate::knobs::bench::get().all_shapes {
                        for s in gemm_candidates(&dev) {
                            variants.push((s.to_string(), universal::UniSelect::All, Some(s)));
                        }
                    }
                    if crate::knobs::bench::get().no_native {
                        variants.remove(0);
                    }
                    for (name, sel, shape) in variants {
                        let r = universal::with_selected(sel, || {
                            universal::with_shapes(None, shape, || {
                                let run = |n: usize| -> Result<()> {
                                    let mut last = None;
                                    for _ in 0..n {
                                        last = Some(CubeQMatmul.matmul_with(
                                            &wp,
                                            xt.clone(),
                                            &c,
                                            GemvKernel::Auto,
                                        )?);
                                    }
                                    if let Some(t) = last {
                                        t.try_to_vec_as::<f32>().unwrap();
                                    }
                                    Ok(())
                                };
                                run(2)?;
                                let mut best = f64::INFINITY;
                                for _ in 0..3 {
                                    let t0 = std::time::Instant::now();
                                    run(5)?;
                                    best = best.min(t0.elapsed().as_secs_f64() * 1e6 / 5.0);
                                }
                                Ok::<f64, Error>(best)
                            })
                        });
                        if let Ok(us) = r {
                            eprintln!(
                                "gemm {:>14} {rows:>6}x{cols:<6} t{tokens} {name:>24}: {us:9.1} us  {:6.2} TFLOPS",
                                fmt.id(),
                                flops / us / 1e6
                            );
                        }
                    }
                }
            }
        }
        eprintln!(
            "universal launches (gemv, gemm): {:?}",
            universal::launches()
        );
    }

    /// The device words and a contiguous f32 input of a fast-mode test.
    fn q8f_inputs(
        dev: &burn::tensor::Device,
        w: &QWeight,
        x: &[f32],
        tokens: usize,
    ) -> (QWeight, CubeTensor, CubeTensor) {
        let wp = CubeQMatmul.prepare(w.clone(), dev).unwrap();
        let wt = into_contiguous(to_cube(wp.device.clone().unwrap(), "w").unwrap());
        let xt = Tensor::<2>::from_data(TensorData::new(x.to_vec(), [tokens, w.cols]), dev);
        let xt = into_contiguous(to_cube_f(xt, "x").unwrap());
        (wp, wt, xt)
    }

    /// `out[t·rows + r]` of the 2-bit weight `w` against Q8_1 activations (transposed codes `xq`,
    /// scales `xd`, code sums unused) summed exactly in f64, and Σ |terms| per output.
    fn q8f_reference(
        w: &QWeight,
        group: usize,
        xq: &[i32],
        xd: &[f32],
        tokens: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        let rb = row_bytes(w.format, w.cols).unwrap();
        let bb = 2 + group / 4;
        let nch = w.cols / 32;
        let host = w.host.as_slice();
        let mut out = vec![0f64; tokens * w.rows];
        let mut mag = vec![0f64; tokens * w.rows];
        for t in 0..tokens {
            for r in 0..w.rows {
                let (mut acc, mut m) = (0f64, 0f64);
                for ch in 0..nch {
                    let b = ch * 32 / group;
                    let base = r * rb + b * bb;
                    let d = half::f16::from_le_bytes([host[base], host[base + 1]]).to_f64();
                    let mut isum = 0i64;
                    for j in 0..32 {
                        let v = (ch * 32) % group + j;
                        let code = ((host[base + 2 + v / 4] >> (2 * (v % 4))) & 3) as i64 - 1;
                        let (h, rem) = (j / 16, j % 16);
                        let word = xq[(t * nch + ch) * 8 + 4 * h + rem % 4] as u32;
                        let q = ((word >> (8 * (rem / 4))) & 0xFF) as u8 as i8 as i64;
                        isum += code * q;
                    }
                    let term = d * xd[t * nch + ch] as f64 * isum as f64;
                    acc += term;
                    m += term.abs();
                }
                out[t * w.rows + r] = acc;
                mag[t * w.rows + r] = m;
            }
        }
        (out, mag)
    }

    /// Fast-mode GEMV (`q8f`, 32-lane planes: CUDA): the warp quantiser writes the bits of
    /// `q8_1_quantize_t`, and every launch shape gives the exact Q8_1 sum up to f32 rounding.
    #[test]
    fn q8f_gemv_matches_q8_reference() {
        let mut rng = Rng(71);
        for dev in cube_devices() {
            let probe = to_cube(
                Tensor::<1, Int>::from_data(TensorData::new(vec![0i32; 4], [4]), &dev),
                "probe",
            )
            .unwrap();
            if !plane32(&probe.client) {
                continue;
            }
            let fmts: Vec<(&'static dyn QuantFormat, usize)> =
                vec![(QuantRegistry::get("q2_0").unwrap(), 64), (&Affine128, 128)];
            for (fmt, group) in fmts {
                for &(rows, cols, tokens) in &[
                    (37usize, 512usize, 1usize),
                    (300, 1024, 1),
                    (64, 2048, 3),
                    (1000, 5120, 1),
                    (9, 256, 8),
                    (77, 3072, 2),
                ] {
                    let w = random_weight(&mut rng, fmt, rows, cols);
                    let x = random_x(&mut rng, tokens * cols);
                    let (_, wt, xt) = q8f_inputs(&dev, &w, &x, tokens);
                    let client = xt.client.clone();
                    let qx = q8f::quantize(&xt, tokens, cols).unwrap();
                    let n_blocks = tokens * cols / 32;
                    let tq = kernel_output(
                        client.clone(),
                        xt.device.clone(),
                        [n_blocks * 8].into(),
                        DType::I32,
                    );
                    let td = kernel_output(
                        client.clone(),
                        xt.device.clone(),
                        [n_blocks].into(),
                        DType::F32,
                    );
                    let ts = kernel_output(
                        client.clone(),
                        xt.device.clone(),
                        [n_blocks].into(),
                        DType::I32,
                    );
                    // SAFETY: the buffers are fresh kernel outputs of n_blocks * 8 / n_blocks / n_blocks
                    unsafe {
                        kernels::q8_1_quantize_t::launch_unchecked(
                            &client,
                            grid(n_blocks.div_ceil(64)).unwrap(),
                            CubeDim::new_1d(64),
                            xt.clone().into_tensor_arg(),
                            tq.clone().into_tensor_arg(),
                            td.clone().into_tensor_arg(),
                            ts.clone().into_tensor_arg(),
                            n_blocks as u32,
                        );
                    }
                    let read_i = |t: &CubeTensor| -> Vec<i32> {
                        bytemuck::cast_slice(&client.read_one(t.handle.clone()).unwrap()).to_vec()
                    };
                    let read_f = |t: &CubeTensor| -> Vec<f32> {
                        bytemuck::cast_slice(&client.read_one(t.handle.clone()).unwrap()).to_vec()
                    };
                    let (xq, xd, xs) = (
                        read_i(&qx.xq)[..8 * n_blocks].to_vec(),
                        read_f(&qx.xd)[..n_blocks].to_vec(),
                        read_i(&qx.xs)[..n_blocks].to_vec(),
                    );
                    assert_eq!(
                        xq,
                        read_i(&tq),
                        "{} {rows}x{cols} t{tokens}: codes",
                        fmt.id()
                    );
                    assert_eq!(
                        xd.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        read_f(&td).iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    );
                    assert_eq!(xs, read_i(&ts));
                    let (want, mag) = q8f_reference(&w, group, &xq, &xd, tokens);
                    let shapes = [
                        None,
                        Some(q8f::Q8fShape {
                            rpw: 1,
                            ksplit: 1,
                            depth: 1,
                            wpc: 1,
                            cubes: 0,
                            staged: false,
                        }),
                        Some(q8f::Q8fShape {
                            rpw: 2,
                            ksplit: 2,
                            depth: 2,
                            wpc: 4,
                            cubes: 0,
                            staged: false,
                        }),
                        Some(q8f::Q8fShape {
                            rpw: 4,
                            ksplit: 4,
                            depth: 3,
                            wpc: 8,
                            cubes: 3,
                            staged: false,
                        }),
                        Some(q8f::Q8fShape {
                            rpw: 1,
                            ksplit: 1,
                            depth: 4,
                            wpc: 8,
                            cubes: 5,
                            staged: false,
                        }),
                        Some(q8f::Q8fShape {
                            rpw: 1,
                            ksplit: 1,
                            depth: 1,
                            wpc: 1,
                            cubes: 0,
                            staged: true,
                        }),
                        Some(q8f::Q8fShape {
                            rpw: 2,
                            ksplit: 2,
                            depth: 2,
                            wpc: 4,
                            cubes: 0,
                            staged: true,
                        }),
                        Some(q8f::Q8fShape {
                            rpw: 3,
                            ksplit: 2,
                            depth: 3,
                            wpc: 8,
                            cubes: 3,
                            staged: true,
                        }),
                        Some(q8f::Q8fShape {
                            rpw: 1,
                            ksplit: 1,
                            depth: 4,
                            wpc: 8,
                            cubes: 5,
                            staged: true,
                        }),
                    ];
                    for shape in shapes {
                        let out = q8f::with_shape(shape, || {
                            q8f::gemv(&wt, &qx, rows, row_bytes(fmt, cols).unwrap(), group as u32)
                        })
                        .unwrap();
                        let got = read_f(&out)[..tokens * rows].to_vec();
                        for i in 0..want.len() {
                            let tol = 1e-5 * mag[i] + 1e-6;
                            assert!(
                                (got[i] as f64 - want[i]).abs() <= tol,
                                "{} {rows}x{cols} t{tokens} {shape:?}: out[{i}] = {} vs {}",
                                fmt.id(),
                                got[i],
                                want[i]
                            );
                        }
                    }
                }
            }
        }
    }

    /// Fast-mode prefill GEMM (`mmq`, CUDA int8 MMA): every launch shape gives the exact Q8_1 sum
    /// up to f32 rounding, with row and token tails.
    #[test]
    fn mmq_gemm_matches_q8_reference() {
        let mut rng = Rng(73);
        for dev in cube_devices() {
            let probe = to_cube(
                Tensor::<1, Int>::from_data(TensorData::new(vec![0i32; 4], [4]), &dev),
                "probe",
            )
            .unwrap();
            if !plane32(&probe.client) || !mmq::int8_mma(&probe.client) {
                continue;
            }
            for &(rows, cols, tokens) in &[
                (128usize, 256usize, 64usize),
                (300, 1024, 9),
                (77, 512, 130),
                (1000, 5120, 64),
                (264, 2048, 200),
            ] {
                let w = random_weight(&mut rng, &Affine128, rows, cols);
                let x = random_x(&mut rng, tokens * cols);
                let (_, wt, xt) = q8f_inputs(&dev, &w, &x, tokens);
                let client = xt.client.clone();
                let qx = q8f::quantize(&xt, tokens, cols).unwrap();
                let n_blocks = tokens * cols / 32;
                let read_i = |t: &CubeTensor| -> Vec<i32> {
                    bytemuck::cast_slice(&client.read_one(t.handle.clone()).unwrap()).to_vec()
                };
                let read_f = |t: &CubeTensor| -> Vec<f32> {
                    bytemuck::cast_slice(&client.read_one(t.handle.clone()).unwrap()).to_vec()
                };
                let (xq, xd) = (
                    read_i(&qx.xq)[..8 * n_blocks].to_vec(),
                    read_f(&qx.xd)[..n_blocks].to_vec(),
                );
                let (want, mag) = q8f_reference(&w, 128, &xq, &xd, tokens);
                let shapes = [
                    None,
                    Some(mmq::MmqShape {
                        mt: 1,
                        nt: 1,
                        wr: 1,
                        wt: 1,
                    }),
                    Some(mmq::MmqShape {
                        mt: 2,
                        nt: 2,
                        wr: 2,
                        wt: 2,
                    }),
                    Some(mmq::MmqShape {
                        mt: 4,
                        nt: 4,
                        wr: 2,
                        wt: 2,
                    }),
                    Some(mmq::MmqShape {
                        mt: 2,
                        nt: 8,
                        wr: 4,
                        wt: 1,
                    }),
                ];
                for shape in shapes {
                    let out = mmq::with_shape(shape, || {
                        mmq::gemm(&wt, &qx, rows, row_bytes(&Affine128, cols).unwrap())
                    })
                    .unwrap();
                    let got = read_f(&out)[..tokens * rows].to_vec();
                    for i in 0..want.len() {
                        let tol = 1e-5 * mag[i] + 1e-6;
                        assert!(
                            (got[i] as f64 - want[i]).abs() <= tol,
                            "{rows}x{cols} t{tokens} {shape:?}: out[{i}] = {} vs {}",
                            got[i],
                            want[i]
                        );
                    }
                }
            }
        }
    }

    /// Few-row plain GEMM (`skinny`, 32-lane planes): BF16 / F16 / F32 weights read in place
    /// equal the f64 sum of the widened products up to f32 rounding, with row and token tails;
    /// with `round` (`GgmlCuda`) the f64 sum of the products with the activation rounded to the
    /// weight's type. Prints the worst `|Δ| / Σ|w·x|` per case.
    #[test]
    fn skinny_gemm_matches_f64() {
        let mut rng = Rng(79);
        for dev in cube_devices() {
            let probe = to_cube(
                Tensor::<1, Int>::from_data(TensorData::new(vec![0i32; 4], [4]), &dev),
                "probe",
            )
            .unwrap();
            if !plane32(&probe.client) {
                continue;
            }
            for elem in [plain::ELEM_BF16, plain::ELEM_F16, plain::ELEM_F32] {
                for &(rows, k, tokens) in &[
                    (48usize, 5120usize, 256usize),
                    (37, 512, 9),
                    (3, 1024, 33),
                    (256, 2048, 17),
                ] {
                    let wv: Vec<f32> = (0..rows * k).map(|_| rng.unit() * 2.0 - 1.0).collect();
                    let (bytes, wf): (Vec<u8>, Vec<f64>) = match elem {
                        plain::ELEM_BF16 => {
                            let h: Vec<half::bf16> =
                                wv.iter().map(|&v| half::bf16::from_f32(v)).collect();
                            (
                                h.iter().flat_map(|v| v.to_le_bytes()).collect(),
                                h.iter().map(|v| v.to_f64()).collect(),
                            )
                        }
                        plain::ELEM_F16 => {
                            let h: Vec<half::f16> =
                                wv.iter().map(|&v| half::f16::from_f32(v)).collect();
                            (
                                h.iter().flat_map(|v| v.to_le_bytes()).collect(),
                                h.iter().map(|v| v.to_f64()).collect(),
                            )
                        }
                        _ => (
                            wv.iter().flat_map(|v| v.to_le_bytes()).collect(),
                            wv.iter().map(|&v| v as f64).collect(),
                        ),
                    };
                    let words = into_contiguous(to_cube(upload_words(&bytes, &dev), "w").unwrap());
                    let x = random_x(&mut rng, tokens * k);
                    let xt = Tensor::<2>::from_data(TensorData::new(x.clone(), [tokens, k]), &dev);
                    let xt = into_contiguous(to_cube_f(xt, "x").unwrap());
                    for round in [false, true] {
                        let mut rounded = x.clone();
                        if round {
                            let dtype = match elem {
                                plain::ELEM_BF16 => konyok_core::DType::BF16,
                                plain::ELEM_F16 => konyok_core::DType::F16,
                                _ => konyok_core::DType::F32,
                            };
                            crate::act::round_plain_act(dtype, &mut rounded);
                        }
                        let out = skinny::launch_act(elem, round, &words, &xt, rows, k)
                            .expect("applies")
                            .unwrap();
                        let got: Vec<f32> =
                            bytemuck::cast_slice(&xt.client.read_one(out.handle.clone()).unwrap())
                                .to_vec();
                        let mut worst = 0f64;
                        for t in 0..tokens {
                            for r in 0..rows {
                                let (mut want, mut mag) = (0f64, 0f64);
                                for pos in 0..k {
                                    let p = wf[r * k + pos] * rounded[t * k + pos] as f64;
                                    want += p;
                                    mag += p.abs();
                                }
                                let g = got[t * rows + r] as f64;
                                worst = worst.max((g - want).abs() / mag.max(1e-30));
                                assert!(
                                    (g - want).abs() <= 1e-5 * mag + 1e-6,
                                    "elem {elem} round {round} {rows}x{k} t{tokens}: out[{t}, {r}] = {g} vs {want}"
                                );
                            }
                        }
                        eprintln!(
                            "skinny elem {elem} round {round} {rows}x{k} t{tokens}: worst {worst:.2e} of sum |w x|"
                        );
                    }
                }
            }
        }
    }

    /// Fast-mode prefill GEMM launch shapes on bonsai's prefill shapes vs the universal half GEMM
    /// (a measurement). `cargo test --release -p konyok-quant --features cuda --lib mmq_bench --
    /// --ignored --nocapture`; `KONYOK_BENCH_MMQ=mt,nt,wr,wt;...` times those shapes,
    /// `KONYOK_BENCH_ROWS=17408x5120,...` those weights, `KONYOK_BENCH_TOKENS` (default 512).
    #[test]
    #[ignore]
    fn mmq_bench() {
        #[cfg(feature = "cuda")]
        let _ = konyok_core::link_plugins!(konyok_backend_cuda);
        let Ok(dev) = konyok_backend::open(&"cuda:0".parse().unwrap()) else {
            return;
        };
        let mut rng = Rng(37);
        let mut shapes = vec![
            (17408usize, 5120usize),
            (5120, 17408),
            (10240, 5120),
            (12288, 5120),
            (6144, 5120),
            (5120, 6144),
            (1024, 5120),
        ];
        if let Some(v) = crate::knobs::bench::get().rows.as_deref() {
            shapes = v
                .split(',')
                .filter_map(|p| {
                    let (a, b) = p.split_once('x')?;
                    Some((a.parse().ok()?, b.parse().ok()?))
                })
                .collect();
        }
        let tokens: usize = crate::knobs::bench::get().tokens;
        let mut cands: Vec<Option<mmq::MmqShape>> = vec![None];
        if let Some(v) = crate::knobs::bench::get().mmq.as_deref() {
            cands.extend(
                v.split(';')
                    .map(|p| Some(mmq::MmqShape::parse(p).expect("shape"))),
            );
        }
        for &(rows, cols) in &shapes {
            let w = random_weight(&mut rng, &Affine128, rows, cols);
            let x = random_x(&mut rng, tokens * cols);
            let (_, wt, xt) = q8f_inputs(&dev, &w, &x, tokens);
            let client = xt.client.clone();
            let rb = row_bytes(&Affine128, cols).unwrap();
            let flops = 2.0 * (rows * cols * tokens) as f64;
            let time = |f: &dyn Fn() -> CubeTensor| -> f64 {
                let _ = client.read_one(f().handle);
                (0..3)
                    .map(|_| {
                        let t0 = std::time::Instant::now();
                        let mut last = None;
                        for _ in 0..20 {
                            last = Some(f());
                        }
                        let _ = client.read_one(last.unwrap().handle);
                        t0.elapsed().as_secs_f64() * 1e6 / 20.0
                    })
                    .fold(f64::INFINITY, f64::min)
            };
            let qx = q8f::quantize(&xt, tokens, cols).unwrap();
            let us = time(&|| q8f::quantize(&xt, tokens, cols).unwrap().xq);
            eprintln!(
                "mmq {rows:>6}x{cols:<6} t{tokens} {:>16}: {us:9.1} us",
                "quantize"
            );
            let _uni = universal::select_on_thread(universal::UniSelect::All);
            if let Some(mma) = universal::gemm_wanted(&client, rows, cols, 128) {
                let us =
                    time(&|| universal::gemm(mma, &wt, &xt, rows, cols, tokens, rb, 128).unwrap());
                eprintln!(
                    "mmq {rows:>6}x{cols:<6} t{tokens} {:>16}: {us:9.1} us  {:6.2} TOPS",
                    "uni-half",
                    flops / us / 1e6
                );
            }
            for &shape in &cands {
                let us =
                    mmq::with_shape(shape, || time(&|| mmq::gemm(&wt, &qx, rows, rb).unwrap()));
                let name = shape.map_or("default".to_string(), |s| {
                    format!("{},{},{},{}", s.mt, s.nt, s.wr, s.wt)
                });
                eprintln!(
                    "mmq {rows:>6}x{cols:<6} t{tokens} {name:>16}: {us:9.1} us  {:6.2} TOPS",
                    flops / us / 1e6
                );
            }
        }
    }

    /// Fast-mode GEMV launch shapes on bonsai's decode shapes (a measurement): cache-cold weight
    /// copies, host-timed back-to-back launches. `cargo test --release -p konyok-quant --features cuda
    /// --lib q8f_bench -- --ignored --nocapture`; `KONYOK_BENCH_Q8F=rpw,ksplit,depth,wpc,cubes,staged;...`
    /// times those shapes only, `KONYOK_BENCH_ROWS=17408x5120,...` those weight shapes; `KONYOK_BENCH_BW=1`
    /// first times plain 128-bit streaming reads (the ceiling), `KONYOK_BENCH_HOST=1` only the host's
    /// The Q8_1 codes a fused producer writes (`konyok_ops::q8`: norm + Hadamard, SwiGLU + Hadamard;
    /// one decode row and a 3-token prefill block) are bit-identical to the stand-alone quantiser's
    /// of its output, and `q8f::quantize` takes them instead of launching (CUDA: the producers
    /// write codes there).
    #[test]
    fn producer_q8_codes_equal_the_quantiser() {
        #[cfg(feature = "cuda")]
        let _ = konyok_core::link_plugins!(konyok_backend_cuda);
        let Ok(dev) = konyok_backend::open(&"cuda:0".parse().unwrap()) else {
            return;
        };
        let n = 5120usize;
        for rows in [1usize, 3] {
            let t2 = |seed: usize| {
                let v: Vec<f32> = (0..rows * n)
                    .map(|i| (((i * 7919 + seed * 131) % 2003) as f32) / 400.0 - 2.5)
                    .collect();
                burn::tensor::Tensor::<2>::from_data(
                    burn::tensor::TensorData::new(v, [rows, n]),
                    &dev,
                )
            };
            let w = burn::tensor::Tensor::<1>::from_data(
                burn::tensor::TensorData::new(vec![0.9f32; n], [n]),
                &dev,
            );
            let signs: Vec<f32> = (0..n)
                .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
                .collect();
            let signs = burn::tensor::Tensor::<1>::from_data(
                burn::tensor::TensorData::new(signs, [n]),
                &dev,
            );
            let bytes = 4 * 10 * rows * n / 32;
            for name in ["norm_hadamard", "swiglu_hadamard"] {
                let out = if name == "norm_hadamard" {
                    konyok_ops::cube::norm_hadamard(
                        t2(1),
                        Some(t2(2)),
                        w.clone(),
                        Some(signs.clone()),
                        1024,
                        1e-6,
                        [false, false],
                    )
                    .2
                } else {
                    konyok_ops::cube::swiglu_hadamard(t2(3), t2(4), Some(signs.clone()), 1024, false).1
                };
                let xt = into_contiguous(to_cube_f(out, "t").unwrap());
                let Some(codes) = konyok_ops::q8::lookup(&xt) else {
                    assert!(
                        !konyok_ops::q8::producer_on(&xt.client),
                        "{name} rows {rows}: no codes published"
                    );
                    return;
                };
                let words = |t: &CubeTensor| -> Vec<u8> {
                    xt.client.read_one(t.handle.clone()).unwrap().to_vec()
                };
                let fused = words(&codes)[..bytes].to_vec();
                assert_eq!(
                    q8f::quantize(&xt, rows, n)
                        .unwrap()
                        .xq
                        .handle
                        .memory
                        .descriptor()
                        .id
                        .value,
                    codes.handle.memory.descriptor().id.value
                );
                let copy = into_contiguous(
                    to_cube_f(
                        burn::tensor::Tensor::<2>::from_primitive::<CubeBackend>(xt.clone()) * 1.0,
                        "c",
                    )
                    .unwrap(),
                );
                let q = q8f::quantize(&copy, rows, n).unwrap();
                let plain = words(&q.xq)[..bytes].to_vec();
                assert_eq!(
                    fused, plain,
                    "{name} rows {rows}: producer codes differ from the quantiser's"
                );
            }
        }
    }

    /// enqueue cost of a quantiser / GEMV launch.
    #[test]
    #[ignore]
    fn q8f_bench() {
        #[cfg(feature = "cuda")]
        let _ = konyok_core::link_plugins!(konyok_backend_cuda);
        let Ok(dev) = konyok_backend::open(&"cuda:0".parse().unwrap()) else {
            return;
        };
        let mut rng = Rng(31);
        let mut gemv_shapes = vec![
            (17408usize, 5120usize),
            (5120, 17408),
            (10240, 5120),
            (12288, 5120),
            (6144, 5120),
            (5120, 6144),
            (1024, 5120),
            (248_320, 5120),
        ];
        if let Some(v) = crate::knobs::bench::get().rows.as_deref() {
            gemv_shapes = v
                .split(',')
                .filter_map(|p| {
                    let (a, b) = p.split_once('x')?;
                    Some((a.parse().ok()?, b.parse().ok()?))
                })
                .collect();
        }
        let mut cands: Vec<Option<q8f::Q8fShape>> = vec![None];
        if let Some(v) = crate::knobs::bench::get().q8f.as_deref() {
            cands.extend(
                v.split(';')
                    .map(|p| Some(q8f::Q8fShape::parse(p).expect("shape"))),
            );
        } else {
            for rpw in [1usize, 2, 4] {
                for ksplit in [1usize, 2, 4] {
                    for depth in [1usize, 2] {
                        for wpc in [4usize, 8] {
                            for (cubes, staged) in [(0usize, false), (0, true)] {
                                if wpc >= ksplit {
                                    cands.push(Some(q8f::Q8fShape {
                                        rpw,
                                        ksplit,
                                        depth,
                                        wpc,
                                        cubes,
                                        staged,
                                    }));
                                }
                            }
                        }
                    }
                }
            }
        }
        if crate::knobs::bench::get().bw {
            let words = (1usize << 30) / 4;
            let t = Tensor::<1, Int>::from_data(TensorData::new(vec![1i32; words], [words]), &dev);
            let vt = into_contiguous(to_cube(t, "bw").unwrap());
            let client = vt.client.clone();
            for chunk_mb in [24usize, 8] {
                let n_vec = chunk_mb << 16;
                let copies = (words / 4) / n_vec;
                for &(threads, cubes, per) in &[
                    (256usize, 82 * 8, 4usize),
                    (256, 82 * 8, 8),
                    (256, 82 * 16, 4),
                    (128, 82 * 16, 8),
                    (512, 82 * 4, 4),
                ] {
                    let out = kernel_output(
                        client.clone(),
                        vt.device.clone(),
                        [threads * cubes].into(),
                        DType::U32,
                    );
                    let run = |n: usize| {
                        for i in 0..n {
                            let off = (i % copies) * n_vec * 16;
                            let view = burn_cubecl::tensor::CubeTensor {
                                handle: vt.handle.clone().offset_start(off as u64),
                                ..vt.clone()
                            };
                            // SAFETY: `view` is a window of `copies` chunks of n_vec 16-byte vectors inside `vt`,
                            unsafe {
                                q8f::bw_probe::launch_unchecked(
                                    &client,
                                    CubeCount::Static(cubes as u32, 1, 1),
                                    CubeDim::new_1d(threads as u32),
                                    view.into_tensor_arg(),
                                    out.clone().into_tensor_arg(),
                                    n_vec as u32,
                                    per,
                                );
                            }
                        }
                        let _ = client.read_one(out.handle.clone());
                    };
                    run(5);
                    let us = (0..3)
                        .map(|_| {
                            let t0 = std::time::Instant::now();
                            run(400);
                            t0.elapsed().as_secs_f64() * 1e6 / 400.0
                        })
                        .fold(f64::INFINITY, f64::min);
                    eprintln!(
                        "bw probe {chunk_mb} MiB threads {threads} cubes {cubes} per {per}: {us:7.2} us {:6.1} GB/s",
                        (n_vec * 16) as f64 / us / 1e3
                    );
                }
            }
        }
        if crate::knobs::bench::get().host {
            let w = random_weight(&mut rng, &Affine128, 1024, 5120);
            let x = random_x(&mut rng, 5120);
            let (_, wt, xt) = q8f_inputs(&dev, &w, &x, 1);
            let client = xt.client.clone();
            let qx = q8f::quantize(&xt, 1, 5120).unwrap();
            let n = 20_000;
            for what in ["quantize", "gemv", "both", "uni"] {
                let t0 = std::time::Instant::now();
                let mut last = None;
                for _ in 0..n {
                    match what {
                        "quantize" => last = Some(q8f::quantize(&xt, 1, 5120).unwrap().xq),
                        "gemv" => last = Some(q8f::gemv(&wt, &qx, 1024, 1360, 128).unwrap()),
                        "both" => {
                            let q = q8f::quantize(&xt, 1, 5120).unwrap();
                            last = Some(q8f::gemv(&wt, &q, 1024, 1360, 128).unwrap());
                        }
                        _ => {
                            last =
                                Some(universal::gemv(&wt, &xt, 1024, 5120, 1, 1360, 128).unwrap())
                        }
                    }
                }
                let enq = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
                let _ = client.read_one(last.unwrap().handle);
                let all = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
                eprintln!("host {what}: {enq:.2} us enqueue, {all:.2} us incl. sync");
            }
            return;
        }
        for &(rows, cols) in &gemv_shapes {
            let w = random_weight(&mut rng, &Affine128, rows, cols);
            let x = random_x(&mut rng, cols);
            let rb = row_bytes(&Affine128, cols).unwrap();
            let bytes = (rows * rb) as f64;
            let copies = ((1usize << 30) as f64 / bytes).ceil().max(1.0) as usize;
            let (_, _, xt) = q8f_inputs(&dev, &w, &x, 1);
            let wts: Vec<CubeTensor> = (0..copies).map(|_| q8f_inputs(&dev, &w, &x, 1).1).collect();
            let client = xt.client.clone();
            let qx = q8f::quantize(&xt, 1, cols).unwrap();
            let n = ((2e5 / (bytes / 1e6).max(1.0)) as usize).clamp(24, 2000);
            let mut best = (f64::INFINITY, None);
            for &shape in &cands {
                let us = q8f::with_shape(shape, || {
                    let run = |n: usize| {
                        let mut last = None;
                        for i in 0..n {
                            last = Some(q8f::gemv(&wts[i % copies], &qx, rows, rb, 128).unwrap());
                        }
                        let _ = client.read_one(last.unwrap().handle);
                    };
                    run(5);
                    (0..3)
                        .map(|_| {
                            let t0 = std::time::Instant::now();
                            run(n);
                            t0.elapsed().as_secs_f64() * 1e6 / n as f64
                        })
                        .fold(f64::INFINITY, f64::min)
                });
                if us < best.0 {
                    best = (us, shape);
                }
                if cands.len() <= 12 {
                    eprintln!(
                        "q8f {rows:>6}x{cols:<6} {:>28}: {us:8.2} us  {:6.1} GB/s",
                        format!("{shape:?}")
                            .replace("Some(Q8fShape ", "")
                            .replace(')', ""),
                        bytes / us / 1e3
                    );
                }
            }
            let (us, shape) = best;
            eprintln!(
                "BEST q8f {rows:>6}x{cols:<6} default {:?}: {us:8.2} us {:6.1} GB/s ({:4.1} % of 936) {shape:?}",
                q8f::Q8fShape::for_shape(rows, cols, 1),
                bytes / us / 1e3,
                bytes / us / 1e3 / 9.36
            );
        }
    }

    /// A Q8_0 weight of `rows * row_bytes(cols)` patterned bytes, with the bytes and `need`.
    fn device_words_case(name: &str) -> (QWeight, Vec<u8>, usize) {
        let format = QuantRegistry::require("q8_0").unwrap();
        let (rows, cols) = (4, 64);
        let need = row_bytes(format, cols).unwrap() * rows;
        let bytes: Vec<u8> = (0..need).map(|offset| offset.wrapping_mul(31) as u8).collect();
        let weight = QWeight {
            name: name.to_string(),
            format,
            rows,
            cols,
            host: SharedBytes::from_vec(bytes.clone()),
            device: None,
            ternary: false,
        };
        (weight, bytes, need)
    }

    /// A weight `prepare` uploaded, its host bytes then freed: the words come from the device.
    #[test]
    fn device_words_from_the_card() {
        let Some(device) = cube_cpu() else {
            return;
        };
        let (weight, bytes, need) = device_words_case("device_words_card");
        let mut weight = CubeQMatmul.prepare(weight, &device).unwrap();
        assert!(weight.device.is_some());
        weight.host = SharedBytes::from_vec(Vec::new());
        let got = device_words(&weight, need, &device).unwrap();
        let want = upload_words(&bytes, &device);
        assert_eq!(
            got.into_data().try_into_vec::<i32>().unwrap(),
            want.into_data().try_into_vec::<i32>().unwrap()
        );
    }

    /// The same weight with its host bytes and no device words: the words come from the upload.
    #[test]
    fn device_words_from_the_host() {
        let Some(device) = cube_cpu() else {
            return;
        };
        let (weight, bytes, need) = device_words_case("device_words_host");
        let got = device_words(&weight, need, &device).unwrap();
        let want = upload_words(&bytes, &device);
        assert_eq!(
            got.into_data().try_into_vec::<i32>().unwrap(),
            want.into_data().try_into_vec::<i32>().unwrap()
        );
    }

    /// No device words and empty host bytes: the refusal names the weight and the bytes.
    #[test]
    fn device_words_refuses_short_bytes() {
        let Some(device) = cube_cpu() else {
            return;
        };
        let (weight, _bytes, need) = device_words_case("device_words_short");
        let weight = QWeight {
            host: SharedBytes::from_vec(Vec::new()),
            ..weight
        };
        let message = device_words(&weight, need, &device)
            .unwrap_err()
            .to_string();
        assert!(message.contains("device_words_short"), "{message}");
        assert!(message.contains("weight needs"), "{message}");
    }
}
