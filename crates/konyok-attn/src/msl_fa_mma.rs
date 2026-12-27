// SPDX-License-Identifier: Apache-2.0

//! Prefill flash attention on Metal 4's tensor ops (`mpp::tensor_ops::matmul2d` on the GPU's
//! matrix units, Apple10 / M5 and later): the `flash_partials` contract (`[rows, 1, d + 2]`: the
//! unnormalised accumulator, the running max and the sum; one split, `flash_combine_kernel`
//! divides).
//!
//! **Two launches.**
//! 1. `konyok_kv_half`: the visible keys of every sequence, gathered through the block table, as half
//!    into a contiguous `[b, n_kv, KX, d]` buffer per K and V (`KX` = the key extent rounded up to
//!    the key block; the tail is zeros). That lets `matmul2d` read K and V straight from device
//!    memory, and costs one read of the visible KV per call.
//! 2. `konyok_fa_mma`: a threadgroup is 8 simdgroups × `QB` = 16 queries of one head; keys in blocks of
//!    `C` = 64 (`KONYOK_FA_MMA_QB`, `KONYOK_FA_MMA_C`). The grid runs heads fastest, so the heads of one
//!    KV group and query block run side by side on the same keys (cache reuse), and the longest
//!    causal query blocks first. 16 rather than llama.cpp's 32 queries: twice the threadgroups in
//!    a third of the threadgroup memory; with the head order, 1.5x faster on Qwen3-8B's shape.
//!    - `S = Q·Kᵀ`: one `matmul2d` (Q half in threadgroup memory, scale folded in; K half from
//!      the device buffer) into threadgroup f32.
//!    - Online softmax per row in the lanes (`QB / 8` rows per simdgroup, 2 columns per lane), in
//!      log2 units (`exp2`, `log2 e` folded into the scale), with the
//!      per-query key interval `[lo, hi)` as the mask.
//!    - `O += P·V`: one `matmul2d` (P half in threadgroup memory, V half from device) accumulating
//!      into an f32 cooperative tensor.
//!    - The running max moves only when it grows by more than 11 (`2¹¹` fits in half). O is
//!      rescaled only in a block where some row moved.
//!    - Blocks outside the threadgroup's key interval are skipped (causal / window block skip).
//!
//! **Precision:** Q (scaled), K, V and P are half. K and V are exact for the default F16 cache.
//! Scores, the softmax, `m`, `l` and O are f32. The same class as [`crate::msl_fa_tile`], and the
//! same test bound (`|err| ≤ 1e-3 · max|v|`).
//!
//! **Selection:** Metal with tensor ops ([`has_tensor_ops`]), at least 16 queries, a `d` of
//! [`width_ok`] for which the device builds the kernel ([`builds`]). `KONYOK_FA_MMA=0` turns it off
//! (back to [`crate::msl_fa_tile`]); [`with_mma`] forces it per thread.

use burn_cubecl::tensor::CubeTensor;
use cubecl::ir::{UIntKind, metadata::Info, settings::Dim3};
use cubecl::prelude::*;
use cubecl::server::{KernelArguments, MetadataBindingInfo};
use konyok_backend::{burn_cubecl, cubecl};
use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};

/// Queries per threadgroup.
fn qb() -> usize {
    crate::knobs::fa::get().mma_qb
}
/// Keys per block.
fn cb() -> usize {
    crate::knobs::fa::get().mma_c
}
const THREADS: u32 = 256;

struct MslKernel {
    name: &'static str,
    entry: String,
    source: String,
    threads: u32,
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

thread_local! {
    static MMA: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Run `f` with this kernel forced on or off on this thread (benches, A/B tests). Forced on, it
/// still needs tensor ops.
pub fn with_mma<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = MMA.with(|c| c.replace(Some(on)));
    let r = f();
    MMA.with(|c| c.set(prev));
    r
}

fn enabled() -> bool {
    MMA.with(std::cell::Cell::get)
        .unwrap_or_else(|| crate::knobs::fa::get().mma.as_deref() != Some("0"))
}

/// Whether `client` runs hand-written MSL with Metal 4 tensor ops on matrix hardware (the same
/// test as `konyok_quant::cube::tensor_ops::has_tensor_ops`: the runtime advertises the tensor-op
/// `cmma` shapes; `CUBECL_METAL_TENSOR_OPS=0` withdraws them).
pub(crate) fn has_tensor_ops(client: &cubecl::client::Client) -> bool {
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
    client.name() == "wgpu<msl>" && client.features().matmul.cmma.contains(&cfg)
}

/// Whether the kernel reads the half pool in place: whole key blocks per page. Otherwise the keys
/// are gathered first.
fn in_place(keys: &CubeTensor, page_tokens: u32) -> bool {
    keys.dtype == burn::tensor::DType::F16
        && (page_tokens as usize).is_multiple_of(cb())
        && crate::knobs::fa::get().mma_direct
}

/// The head widths this kernel is taken for, where the device builds it. Under a causal mask those
/// whose text output and speed were compared with the next kernel's. Without one (the image
/// encoders) every width from 64 up: narrower heads stay on the f32 kernels, which their few values
/// per score need more than speed.
fn width_ok(d: usize, causal: bool) -> bool {
    if causal {
        matches!(d, 64 | 128 | 256)
    } else {
        d >= 64
    }
}

/// Whether [`output`] (`fin`) or [`partials`] takes a call of these `dims` (as [`partials`]).
pub(crate) fn applies(
    client: &cubecl::client::Client,
    dims: [u32; 9],
    causal: bool,
    fin: bool,
    keys: &CubeTensor,
) -> bool {
    let [_, _, queries, _, page_tokens, _, _, _, head_dim] = dims;
    let d = head_dim as usize;
    enabled()
        && queries >= 16
        && width_ok(d, causal)
        && has_tensor_ops(client)
        && builds(client, d, fin, in_place(keys, page_tokens))
}

/// Whether `client`'s device builds the kernel for heads of `d` values. The first call per device
/// and source runs one query on buffers of its own, so a source the device refuses never reaches
/// the tensors of a request; the callers then take the next kernel.
fn builds(client: &cubecl::client::Client, d: usize, fin: bool, direct: bool) -> bool {
    static BUILT: Mutex<BTreeMap<String, bool>> = Mutex::new(BTreeMap::new());
    if d == 0 || !d.is_multiple_of(4) {
        return false;
    }
    let key = format!(
        "{:?} {d} {fin} {direct} {} {}",
        client.service_id(),
        qb(),
        cb()
    );
    let mut built = BUILT.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(&known) = built.get(&key) {
        return known;
    }
    let keys = client.empty(cb() * d * size_of::<half::f16>());
    let out = client.empty((d + 2) * size_of::<f32>());
    let args = KernelArguments::new()
        .with_buffer(client.empty(d * size_of::<f32>()).binding())
        .with_buffer(keys.clone().binding())
        .with_buffer(keys.binding())
        .with_buffer(client.create_from_slice(i32::as_bytes(&[0, 1])).binding())
        .with_buffer(out.clone().binding())
        .with_buffer(client.create_from_slice(i32::as_bytes(&[0])).binding());
    let info = vec![1, 1, 1, 1, cb() as u64, 0, cb() as u64, 1];
    launch_mma(
        client,
        (d, fin, direct),
        CubeCount::Static(1, 1, 1),
        args.with_info(MetadataBindingInfo::custom(info)),
    );
    let checked = client.check([&out]);
    if let Err(error) = &checked {
        tracing::warn!(d, fin, direct, %error, "the device does not build this attention kernel; using another");
    }
    built.insert(key, checked.is_ok());
    checked.is_ok()
}

/// Launches the kernel of [`source`]: [`builds`] to try it, [`launch`] to run it.
fn launch_mma(
    client: &cubecl::client::Client,
    (d, fin, direct): (usize, bool, bool),
    count: CubeCount,
    args: KernelArguments,
) {
    let (entry, source) = source(d, fin, direct);
    client.launch(
        Box::new(MslKernel {
            name: "konyok_fa_mma",
            entry,
            source,
            threads: THREADS,
        }),
        count,
        args,
    );
}

fn gather_source(d: usize, kt: &str) -> (String, String) {
    let entry = format!("konyok_kv_half_d{d}_{kt}");
    let src = format!(
        r#"
#include <metal_stdlib>
using namespace metal;
[[kernel]] void {entry}(
    device const {kt}* kp [[buffer(0)]],
    device const {kt}* vp [[buffer(1)]],
    device const int* table [[buffer(2)]],
    device half* kh [[buffer(3)]],
    device half* vh [[buffer(4)]],
    device const ulong* info [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {{
    constexpr int D = {d};
    const int nkv = (int)info[0];
    const int pt = (int)info[1];
    const int maxp = (int)info[2];
    const int kx = (int)info[3];
    const int ext = (int)info[4];
    const ulong total = (ulong)info[5];
    if ((ulong)gid >= total) {{ return; }}
    const int c4 = (int)(gid % (D / 4));
    const ulong row = gid / (D / 4);
    const int j = (int)(row % (ulong)kx);
    const ulong bh = row / (ulong)kx;
    const int hk = (int)(bh % (ulong)nkv);
    const int b = (int)(bh / (ulong)nkv);
    half4 k4 = half4(0.0h);
    half4 v4 = half4(0.0h);
    if (j < ext) {{
        const int page = table[b * maxp + j / pt];
        const ulong at = ((ulong)(page * nkv + hk) * (ulong)pt + (ulong)(j % pt)) * D + (ulong)c4 * 4;
        k4 = half4(*(device const {kt}4*)(kp + at));
        v4 = half4(*(device const {kt}4*)(vp + at));
    }}
    ((device half4*)kh)[gid] = k4;
    ((device half4*)vh)[gid] = v4;
}}
"#
    );
    (entry, src)
}
/// The inner size of `Q·Kᵀ` in the source: `matmul2d` takes a constant one only as a multiple of
/// 16, any other (72, the vision towers) from its operands.
fn inner_size(d: usize) -> &'static str {
    if d.is_multiple_of(16) {
        "D"
    } else {
        "dynamic_length_v<int>"
    }
}
pub(crate) fn source(d: usize, fin: bool, direct: bool) -> (String, String) {
    #[allow(non_snake_case)]
    let (QB, C) = (qb(), cb());
    let entry = format!(
        "konyok_fa_mma_d{d}_q{QB}_c{C}{}{}",
        if fin { "_final" } else { "" },
        if direct { "_paged" } else { "" }
    );
    let fin = u8::from(fin);
    let direct = u8::from(direct);
    let inner = inner_size(d);
    let src = format!(
        r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
static inline ulong kv_off(bool direct, device const int* table, int b, int maxp, int pt, int nkv, int hk, int ic, int d) {{
    if (direct) {{
        const int page = table[b * maxp + ic / pt];
        return ((ulong)(page * nkv + hk) * (ulong)pt + (ulong)(ic % pt)) * (ulong)d;
    }}
    return (ulong)ic * (ulong)d;
}}
#define kvoff(ic) kv_off(DIRECT, table, b, maxp, pt, nkv, hk, (ic), D)
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void {entry}(
    device const float* q [[buffer(0)]],
    device const half* kh [[buffer(1)]],
    device const half* vh [[buffer(2)]],
    device const int* ranges [[buffer(3)]],
    device float* out [[buffer(4)]],
    device const int* table [[buffer(5)]],
    device const ulong* info [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sgi [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {{
    constexpr int D = {d};
    constexpr int QB = {QB};
    constexpr int C = {C};
    constexpr int NSG = 8;
    constexpr int NQ = QB / NSG;
    constexpr int NCL = C / 32;
    constexpr bool FINAL = {fin};
    constexpr bool DIRECT = {direct};
    const int nh = (int)info[0];
    const int grp = (int)info[1];
    const int sq = (int)info[2];
    const int nkv = (int)info[3];
    const int kx = (int)info[4];
    const float scale = as_type<float>((uint)info[5]) * M_LOG2E_F;
    const int pt = (int)info[6];
    const int maxp = (int)info[7];
    const int h = (int)tg.x;
    const int b = (int)tg.z;
    const int hk = h / grp;
    const int i0 = (int)(tgs.y - 1 - tg.y) * QB;
    alignas(16) threadgroup half sqm[QB * D];
    alignas(16) threadgroup float ss[QB * C];
    alignas(16) threadgroup half sp[QB * C];
    threadgroup float sr[QB];
    threadgroup int sf[1];
    const ulong qrow0 = (ulong)(b * nh + h) * (ulong)sq;
    for (int e = tid; e < QB * D / 4; e += 256) {{
        const int r = e / (D / 4);
        float4 v = float4(0.0f);
        if (i0 + r < sq) {{
            v = ((device const float4*)(q + (qrow0 + (ulong)(i0 + r)) * D))[e % (D / 4)];
        }}
        ((threadgroup half4*)sqm)[e] = half4(v * scale);
    }}
    int lo[NQ];
    int hi[NQ];
    float M[NQ];
    float L[NQ];
    int jlo = 0x7fffffff;
    int jhi = 0;
    #pragma unroll
    for (int jj = 0; jj < NQ; jj++) {{
        const int i = i0 + jj * NSG + (int)sgi;
        lo[jj] = 0;
        hi[jj] = 0;
        if (i < sq) {{
            lo[jj] = ranges[(b * sq + i) * 2];
            hi[jj] = max(ranges[(b * sq + i) * 2 + 1], lo[jj]);
        }}
        M[jj] = -FLT_MAX / 2;
        L[jj] = 0.0f;
    }}
    for (int r = 0; r < QB; r++) {{
        const int i = i0 + r;
        if (i < sq) {{
            const int a = ranges[(b * sq + i) * 2];
            const int z = ranges[(b * sq + i) * 2 + 1];
            if (a < z) {{ jlo = min(jlo, a); jhi = max(jhi, z); }}
        }}
    }}
    if (tid == 0) {{ sf[0] = 0; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const half* kb = kh + (DIRECT ? 0 : (ulong)(b * nkv + hk) * (ulong)kx * D);
    device const half* vb = vh + (DIRECT ? 0 : (ulong)(b * nkv + hk) * (ulong)kx * D);
    auto tq = tensor(sqm, dextents<int32_t, 2>(D, QB));
    auto ts = tensor(ss, dextents<int32_t, 2>(C, QB));
    auto tp = tensor(sp, dextents<int32_t, 2>(C, QB));
    matmul2d<matmul2d_descriptor(QB, C, {inner}, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<NSG>> mm_qk;
    matmul2d<matmul2d_descriptor(QB, D, C, false, false, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<NSG>> mm_pv;
    auto tv0 = tensor((device half*)vb, dextents<int32_t, 2>(D, C), array<int, 2>({{1, D}}));
    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
    #pragma unroll
    for (int i = 0; i < co.get_capacity(); ++i) {{
        if (co.is_valid_element(i)) {{ co[i] = 0.0f; }}
    }}
    int it = 0;
    for (int ic = (jlo / C) * C; ic < jhi; ic += C, ++it) {{
        {{
            auto tk = tensor((device half*)(kb + kvoff(ic)), dextents<int32_t, 2>(D, C), array<int, 2>({{1, D}}));
            mm_qk.run(tq, tk, ts);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
    for (int jj = 0; jj < NQ; jj++) {{
            const int r = jj * NSG + (int)sgi;
            float s[NCL];
            float m = M[jj];
            const bool full = lo[jj] <= ic && ic + C <= hi[jj];
            #pragma unroll
            for (int u = 0; u < NCL; u++) {{
                const int j = ic + u * 32 + (int)lane;
                s[u] = full ? ss[r * C + u * 32 + lane] : ((j >= lo[jj] && j < hi[jj]) ? ss[r * C + u * 32 + lane] : -INFINITY);
                m = max(m, s[u]);
            }}
            m = simd_max(m);
            float ms = 1.0f;
            if (m > M[jj] + 11.0f) {{
                ms = exp2(M[jj] - m);
                M[jj] = m;
                if (lane == 0) {{ sf[0] = it + 1; }}
            }}
            float sum = 0.0f;
            #pragma unroll
            for (int u = 0; u < NCL; u++) {{
                const half p = half(exp2(s[u] - M[jj]));
                sp[r * C + u * 32 + lane] = p;
                sum += float(p);
            }}
            L[jj] = L[jj] * ms + simd_sum(sum);
            if (lane == 0) {{ sr[r] = ms; }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sf[0] == it + 1) {{
            #pragma unroll
    for (int i = 0; i < co.get_capacity(); ++i) {{
                if (co.is_valid_element(i)) {{ co[i] *= sr[co.get_multidimensional_index(i)[1]]; }}
            }}
        }}
        {{
            auto tv = tensor((device half*)(vb + kvoff(ic)), dextents<int32_t, 2>(D, C), array<int, 2>({{1, D}}));
            mm_pv.run(tp, tv, co);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    if (FINAL) {{
        #pragma unroll
        for (int jj = 0; jj < NQ; jj++) {{
            const int r = jj * NSG + (int)sgi;
            if (lane == 0) {{ sr[r] = L[jj] == 0.0f ? 0.0f : 1.0f / L[jj]; }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int i = 0; i < co.get_capacity(); ++i) {{
            if (co.is_valid_element(i)) {{ co[i] *= sr[co.get_multidimensional_index(i)[1]]; }}
        }}
        if (i0 < sq) {{
            device float* pdst = out + ((ulong)(b * sq + i0) * (ulong)nh + (ulong)h) * D;
            auto td = tensor(pdst, dextents<int32_t, 2>(D, sq - i0), array<int, 2>({{1, nh * D}}));
            co.store(td);
        }}
    }} else {{
        if (i0 < sq) {{
            device float* pdst = out + (qrow0 + (ulong)i0) * (ulong)(D + 2);
            auto td = tensor(pdst, dextents<int32_t, 2>(D, sq - i0), array<int, 2>({{1, D + 2}}));
            co.store(td);
        }}
        for (int jj = 0; jj < NQ; jj++) {{
            const int i = i0 + jj * NSG + (int)sgi;
            if (lane == 0 && i < sq) {{
                out[(qrow0 + (ulong)i) * (ulong)(D + 2) + D] = M[jj] * M_LN2_F;
                out[(qrow0 + (ulong)i) * (ulong)(D + 2) + D + 1] = L[jj];
            }}
        }}
    }}
}}
"#
    );
    (entry, src)
}
/// The `flash_partials` result `[b·hq·sq, 1, d + 2]` (see the module docs); `dims` as
/// [`crate::msl_fa::partials`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn partials(
    q: CubeTensor,
    k_pool: CubeTensor,
    v_pool: CubeTensor,
    table: CubeTensor,
    ranges: CubeTensor,
    scale: f32,
    dims: [u32; 9],
    batch: usize,
) -> CubeTensor {
    launch(q, k_pool, v_pool, table, ranges, scale, dims, batch, false)
}
/// The attention output `[b·sq·n_head·d]` (token-major, normalised: what `flash_combine`
/// returns), in one pass without partials; `dims` as [`partials`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn output(
    q: CubeTensor,
    k_pool: CubeTensor,
    v_pool: CubeTensor,
    table: CubeTensor,
    ranges: CubeTensor,
    scale: f32,
    dims: [u32; 9],
    batch: usize,
) -> CubeTensor {
    launch(q, k_pool, v_pool, table, ranges, scale, dims, batch, true)
}
#[allow(clippy::too_many_arguments)]
fn launch(
    q: CubeTensor,
    k_pool: CubeTensor,
    v_pool: CubeTensor,
    table: CubeTensor,
    ranges: CubeTensor,
    scale: f32,
    dims: [u32; 9],
    batch: usize,
    fin: bool,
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
    let d = head_dim as usize;
    let rows = batch * (n_head * seq_q) as usize;
    let kx = (key_extent as usize).div_ceil(cb()).max(1) * cb();
    let client = q.client.clone();
    let direct = in_place(&k_pool, page_tokens);
    let (kh, vh) = if direct {
        (k_pool, v_pool)
    } else {
        let kv_shape = burn::tensor::Shape::new([batch * n_head_kv as usize * kx * d]);
        let kh = konyok_backend::kernel_output(
            client.clone(),
            q.device.clone(),
            kv_shape.clone(),
            burn::tensor::DType::F16,
        );
        let vh = konyok_backend::kernel_output(
            client.clone(),
            q.device.clone(),
            kv_shape,
            burn::tensor::DType::F16,
        );
        let total = batch * n_head_kv as usize * kx * d / 4;
        let (g_entry, g_source) = gather_source(d, crate::msl_fa_tile::kv_type(&k_pool));
        let info: Vec<u64> = vec![
            n_head_kv as u64,
            page_tokens as u64,
            max_pages as u64,
            kx as u64,
            key_extent as u64,
            total as u64,
        ];
        let args = KernelArguments::new()
            .with_buffer(k_pool.handle.clone().binding())
            .with_buffer(v_pool.handle.clone().binding())
            .with_buffer(table.handle.clone().binding())
            .with_buffer(kh.handle.clone().binding())
            .with_buffer(vh.handle.clone().binding());
        client.launch(
            Box::new(MslKernel {
                name: "konyok_kv_half",
                entry: g_entry,
                source: g_source,
                threads: 256,
            }),
            CubeCount::Static(total.div_ceil(256) as u32, 1, 1),
            args.with_info(MetadataBindingInfo::custom(info)),
        );
        (kh, vh)
    };
    let shape = if fin {
        burn::tensor::Shape::new([rows * d])
    } else {
        burn::tensor::Shape::new([rows, 1, d + 2])
    };
    let out = konyok_backend::kernel_output(client.clone(), q.device.clone(), shape, q.dtype);
    let info: Vec<u64> = vec![
        n_head as u64,
        group as u64,
        seq_q as u64,
        n_head_kv as u64,
        kx as u64,
        scale.to_bits() as u64,
        page_tokens as u64,
        max_pages as u64,
    ];
    let args = KernelArguments::new()
        .with_buffer(q.handle.clone().binding())
        .with_buffer(kh.handle.clone().binding())
        .with_buffer(vh.handle.clone().binding())
        .with_buffer(ranges.handle.clone().binding())
        .with_buffer(out.handle.clone().binding())
        .with_buffer(table.handle.clone().binding());
    launch_mma(
        &client,
        (d, fin, direct),
        CubeCount::Static(n_head, (seq_q as usize).div_ceil(qb()) as u32, batch as u32),
        args.with_info(MetadataBindingInfo::custom(info)),
    );
    out
}
#[cfg(test)]
mod tests {
    use super::*;
    /// The head widths of the vision files whose headers the fixtures hold.
    fn vision_widths() -> std::collections::BTreeSet<usize> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/headers");
        let mut widths = std::collections::BTreeSet::new();
        for file in std::fs::read_dir(dir).unwrap() {
            let path = file.unwrap().path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            if !name.starts_with("mmproj-") {
                continue;
            }
            let header: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
            let count = |key: &str| {
                let value = &header["metadata"][format!("clip.vision.{key}")];
                value
                    .as_u64()
                    .unwrap_or_else(|| panic!("{name}: {key} is {value}")) as usize
            };
            widths.insert(count("embedding_length") / count("attention.head_count"));
        }
        widths
    }
    /// The device builds every form of the kernel for the heads of the vision files and for 88, a
    /// multiple of 8 but not of 16. It refuses 90 and 100 (`matmul2d` writes only widths that are
    /// multiples of 8) and 1024 (threadgroup memory); [`builds`] answers that, so another kernel
    /// runs.
    #[test]
    fn builds_the_vision_widths() {
        let Ok((dev, _)) = konyok_backend::open_with_caps(&"metal:0".parse().unwrap()) else {
            return;
        };
        let client = burn::tensor::Tensor::<1>::zeros([1], &dev)
            .try_into_primitive::<burn_cubecl::CubeBackend>()
            .unwrap()
            .client;
        if !has_tensor_ops(&client) {
            return;
        }
        let widths = vision_widths();
        assert!(!widths.is_empty(), "no vision headers");
        for d in widths.into_iter().chain([88]) {
            for (fin, direct) in [(false, false), (true, false), (false, true), (true, true)] {
                assert!(
                    builds(&client, d, fin, direct),
                    "d {d} fin {fin} direct {direct}"
                );
            }
        }
        for d in [90, 100, 1024] {
            assert!(!builds(&client, d, true, false), "d {d}");
        }
        assert!(!width_ok(8, false) && !width_ok(72, true));
    }
}