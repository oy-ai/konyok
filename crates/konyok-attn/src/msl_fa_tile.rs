// SPDX-License-Identifier: Apache-2.0

//! Tiled prefill flash attention on Metal's simdgroup matrices, half operands (hand-written MSL
//! through CubeCL's precompiled-kernel path, as [`crate::msl_fa`]); the `flash_partials` contract
//! (`[rows, splits, d + 2]`: per key split the unnormalised accumulator, the running max and the
//! sum, merged by `flash_combine_kernel`).
//!
//! **Tile.** A threadgroup is 8 simdgroups: 4 query heads of one KV group (`group % 4 == 0`) × 2
//! blocks of 8 consecutive queries, so every staged K / V block serves 64 query rows ([`layout`]:
//! 2 or 1 heads for smaller groups; 12 simdgroups of 6 heads at d 256 for groups of 6, Qwen3.6 /
//! 3.8-27B). Keys go in
//! blocks of `BK` = 16, staged once per threadgroup as half.
//!
//! **Per key block**, per simdgroup: `S = Q·Kᵀ` on `simdgroup_half8x8` operands with
//! `simdgroup_float8x8` accumulators, the scale, the key-range mask and the online softmax in
//! f32 in the lanes, then `O = diag(corr)·O + P·V`. `P` is rounded to half for the multiply, and the
//! diagonal rescale is skipped while no row's max moved. `O`, `m` and `l` stay f32.
//!
//! **Masks / skips.** The host's per-query key interval `[lo, hi)` (causal, sliding window, key
//! lengths) gives the threadgroup's key range (the blocks outside it are never loaded) and each
//! simdgroup's (blocks outside it skip the multiplies).
//!
//! **Precision.** Q, K, V and P are rounded to half. K and V are exact when the cache stores F16,
//! the default `kv_dtype`. Q is rounded from f32, as llama.cpp's Metal FA does. Scores, the softmax
//! and every accumulation are f32. The test bound vs the f64 softmax of the f32 inputs is
//! `|err| ≤ 1e-3 · max|v|` (measured: see the test's eprintln). Selection: [`applies`],
//! `KONYOK_FA_TILE=0` turns it off (back to [`crate::msl_fa`] / the vec kernel).

use burn_cubecl::tensor::CubeTensor;
use cubecl::ir::{UIntKind, metadata::Info, settings::Dim3};
use cubecl::prelude::*;
use cubecl::server::{KernelArguments, MetadataBindingInfo};
use konyok_backend::{burn_cubecl, cubecl};

struct MslKernel {
    entry: String,
    source: String,
    /// Threads per threadgroup (32 per simdgroup of the [`Layout`]).
    threads: u32,
}

impl KernelMetadata for MslKernel {
    fn name(&self) -> &'static str {
        "konyok_fa_tile"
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

/// `KONYOK_FA_TILE` (read once): `0` off; otherwise the minimum query count (default 16).
/// [`with_tile`] overrides it per thread.
fn min_queries() -> usize {
    if let Some(on) = TILE.with(std::cell::Cell::get) {
        return if on { 16 } else { 0 };
    }
    crate::knobs::fa::get().tile
}

thread_local! {
    static TILE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Run `f` with this kernel forced on or off on this thread (benches, A/B tests).
pub fn with_tile<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TILE.with(|c| c.replace(Some(on)));
    let r = f();
    TILE.with(|c| c.set(prev));
    r
}

/// Key block for head dim `d` (`KONYOK_FA_TILE_BK` = 8 / 16 / 32 where it fits 32 KiB).
fn bk(d: usize) -> usize {
    match crate::knobs::fa::get()
        .tile_bk
        .filter(|v| *v == 8 || *v == 16 || *v == 32)
    {
        Some(v) if v * d <= 4096 => v,
        _ => 16,
    }
}

/// Whether [`partials`] takes this shape.
pub(crate) fn applies(
    client: &cubecl::client::Client,
    seq_q: usize,
    head_dim: usize,
    group: usize,
) -> bool {
    let min = min_queries();
    min > 0
        && seq_q >= min
        && client.name() == "wgpu<msl>"
        && head_dim.is_multiple_of(16)
        && (32..=256).contains(&head_dim)
        && group > 0
}

/// A threadgroup's work: `hpt` query heads of one KV group × `dh` head-dim halves × `qblk` blocks
/// of 8 queries, one simdgroup each (`nsg = hpt · dh · qblk`). Every staged K / V block serves
/// `8 · hpt · qblk` query rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Layout {
    hpt: usize,
    dh: usize,
    qblk: usize,
}

impl Layout {
    fn nsg(self) -> usize {
        self.hpt * self.dh * self.qblk
    }
    /// Queries per threadgroup.
    fn qb(self) -> usize {
        8 * self.qblk
    }
}

/// The layout for head dim `d` and GQA group `group`.
/// - 8 simdgroups with `hpt` 4 where the group allows, else 2 or 1 (Qwen3-Embedding-0.6B: group 2).
/// - Groups divisible by 3 (Qwen3.6 / 3.8-27B: 24 / 4 heads, d 256): 12 simdgroups of 6 heads × 2
///   halves × 1 query block, 48 rows per K / V block instead of the 32 of `hpt` 2. `KONYOK_FA_TILE_HPT`
///   / `KONYOK_FA_TILE_QBLK` override (benches).
fn layout(d: usize, group: usize) -> Layout {
    let (eh, eq) = (
        crate::knobs::fa::get().tile_hpt,
        crate::knobs::fa::get().tile_qblk,
    );
    let dh = halves(d);
    let small = if group.is_multiple_of(2) { 2 } else { 1 };
    let def = if group.is_multiple_of(4) {
        4
    } else if group.is_multiple_of(6) && dh == 2 {
        6
    } else {
        small
    };
    let hpt = eh
        .filter(|&h| h > 0 && group.is_multiple_of(h))
        .unwrap_or(def);
    let blocks = |hpt: usize| (8 / (hpt * dh)).max(1);
    let l = Layout {
        hpt,
        dh,
        qblk: eq.filter(|&q| q > 0).unwrap_or_else(|| blocks(hpt)),
    };
    if l.nsg() <= 16 && smem(d, l) <= 32_768 {
        l
    } else {
        Layout {
            hpt: small,
            dh,
            qblk: blocks(small),
        }
    }
}

/// Threadgroup bytes of [`source`]: K and V blocks (half), per simdgroup an 8-row score block (f32),
/// its P (half) and the 8×8 rescale diagonal (f32).
fn smem(d: usize, l: Layout) -> usize {
    let bk = bk(d);
    2 * 2 * bk * d + l.nsg() * (8 * bk * (4 + 2) + 64 * 4)
}

/// Head-dim halves per query block: 2 for `d > 128` (two simdgroups share 8 queries × 1 head,
/// each holds half of Q's columns and half of O's; the partial scores are summed through
/// threadgroup memory), 1 otherwise. Keeps a simdgroup's Q + O fragments at d 128's count:
/// at d 256 with one simdgroup per row block they spill (283 vs 96 ms for the vec kernel, Dory
/// s 4096).
fn halves(d: usize) -> usize {
    match crate::knobs::fa::get()
        .tile_dh
        .filter(|v| *v == 1 || *v == 2)
    {
        Some(v) => v,
        None if d > 128 => 2,
        None => 1,
    }
}

/// The MSL element type of a KV pool: `half` for a half pool (`konyok_ops::tensor::half_kv_pool`).
pub(crate) fn kv_type(pool: &CubeTensor) -> &'static str {
    if pool.dtype == burn::tensor::DType::F16 {
        "half"
    } else {
        "float"
    }
}

fn source(d: usize, l: Layout, kt: &str) -> (String, String) {
    let bk = bk(d);
    let Layout { hpt, dh, qblk } = l;
    let nsg = l.nsg();
    let threads = 32 * nsg;
    let entry = format!("konyok_fa_tile_d{d}_k{bk}_h{dh}_g{hpt}_q{qblk}_{kt}");
    let src = format!(
        r#"
#include <metal_stdlib>
using namespace metal;
[[max_total_threads_per_threadgroup({threads})]] [[kernel]] void {entry}(
    device const float* q [[buffer(0)]],
    device const {kt}* kp [[buffer(1)]],
    device const {kt}* vp [[buffer(2)]],
    device const int* table [[buffer(3)]],
    device const int* ranges [[buffer(4)]],
    device float* out [[buffer(5)]],
    device const ulong* info [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sgi [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {{
    constexpr int D = {d};
    constexpr int DH = {dh};
    constexpr int HPT = {hpt};
    constexpr int NCS = D / 8 / DH;
    constexpr int BK = {bk};
    constexpr int NKB = BK / 8;
    constexpr int CPL = BK / 4;
    constexpr int QBLK = {qblk};
    constexpr int NSG = {nsg};
    constexpr int NT = {threads};
    constexpr int QB = 8 * QBLK;
    constexpr int NR = 8 * HPT * QBLK;
    const int nh = (int)info[0];
    const int grp = (int)info[1];
    const int sq = (int)info[2];
    const int nkv = (int)info[3];
    const int pt = (int)info[4];
    const int maxp = (int)info[5];
    const float scale = as_type<float>((uint)info[6]);
    const int ns = (int)info[7];
    const int sp = (int)tg.z % ns;
    const int s0 = sp * (int)info[8];
    const int s1 = s0 + (int)info[8];
    const int b = (int)tg.z / ns;
    const int hl = (int)sgi % HPT;
    const int dhi = ((int)sgi / HPT) % DH;
    const int qb = (int)sgi / (HPT * DH);
    const int c0 = dhi * NCS;
    const int h = (int)tg.x * HPT + hl;
    const int hk = ((int)tg.x * HPT) / grp;
    const int q0 = (int)(tgs.y - 1 - tg.y) * QB;
    const int i0 = q0 + qb * 8;
    const int rb = qb * HPT + hl;
    threadgroup half tk[BK * D];
    threadgroup half tv[BK * D];
    threadgroup float tss[NSG * 8 * BK];
    threadgroup half tps[NSG * 8 * BK];
    threadgroup float tds[NSG * 64];
    threadgroup float* ss = tss + sgi * 8 * BK;
    threadgroup float* ssp = tss + (DH == 2 ? (dhi == 0 ? (int)sgi + HPT : (int)sgi - HPT) : (int)sgi) * 8 * BK;
    threadgroup half* ps_ = tps + sgi * 8 * BK;
    threadgroup float* sd = tds + sgi * 64;
    const ulong qrow0 = (ulong)(b * nh + h) * (ulong)sq;
    simdgroup_half8x8 Q[NCS];
    for (int p0 = 0; p0 < NR; p0 += BK) {{
        for (int e = tid; e < BK * D; e += NT) {{
            const int rr = p0 + e / D;
            const int r8 = rr / 8;
            const int hh = (int)tg.x * HPT + r8 % HPT;
            const int i = q0 + (r8 / HPT) * 8 + rr % 8;
            tk[e] = (rr < NR && i < sq) ? half(q[((ulong)(b * nh + hh) * (ulong)sq + (ulong)i) * D + (e % D)]) : half(0.0h);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rb * 8 >= p0 && rb * 8 < p0 + BK) {{
            #pragma unroll
            for (int c = 0; c < NCS; c++) {{
                simdgroup_load(Q[c], tk + (rb * 8 - p0) * D + (c0 + c) * 8, D);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    simdgroup_float8x8 O[NCS];
    #pragma unroll
    for (int c = 0; c < NCS; c++) {{
        O[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }}
    const int my_r = lane / 4;
    const int cb = (lane % 4) * CPL;
    const int my_i = i0 + my_r;
    int lo = 0;
    int hi = 0;
    if (my_i < sq) {{
        lo = max(ranges[(b * sq + my_i) * 2], s0);
        hi = min(ranges[(b * sq + my_i) * 2 + 1], s1);
        hi = max(hi, lo);
    }}
    const int sjlo = simd_min(lo < hi ? lo : 0x7fffffff);
    const int sjhi = simd_max(lo < hi ? hi : 0);
    int jlo = 0x7fffffff;
    int jhi = 0;
    for (int r = 0; r < QB; r++) {{
        const int i = q0 + r;
        if (i < sq) {{
            const int a = max(ranges[(b * sq + i) * 2], s0);
            const int z = min(ranges[(b * sq + i) * 2 + 1], s1);
            if (a < z) {{ jlo = min(jlo, a); jhi = max(jhi, z); }}
        }}
    }}
    float m = -3.0e38f;
    float l = 0.0f;
    for (int j0 = (jlo / BK) * BK; j0 < jhi; j0 += BK) {{
        for (int e = tid; e < BK * D / 4; e += NT) {{
            const int r = e / (D / 4);
            const int j = j0 + r;
            float4 kv = float4(0.0f);
            float4 vv = float4(0.0f);
            if (j < jhi) {{
                const int page = table[b * maxp + j / pt];
                const ulong at = ((ulong)(page * nkv + hk) * (ulong)pt + (ulong)(j % pt)) * D + (ulong)(e % (D / 4)) * 4;
                kv = float4(*(device const {kt}4*)(kp + at));
                vv = float4(*(device const {kt}4*)(vp + at));
            }}
            ((threadgroup half4*)tk)[e] = half4(kv);
            ((threadgroup half4*)tv)[e] = half4(vv);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool live = j0 < sjhi && j0 + BK > sjlo;
        if (live) {{
            simdgroup_float8x8 S[NKB];
            #pragma unroll
            for (int kb = 0; kb < NKB; kb++) {{
                S[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }}
            #pragma unroll
            for (int c = 0; c < NCS; c++) {{
                #pragma unroll
                for (int kb = 0; kb < NKB; kb++) {{
                    simdgroup_half8x8 K;
                    simdgroup_load(K, tk + kb * 8 * D + (c0 + c) * 8, D, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(S[kb], Q[c], K, S[kb]);
                }}
            }}
            #pragma unroll
            for (int kb = 0; kb < NKB; kb++) {{
                simdgroup_store(S[kb], ss + kb * 8, BK);
            }}
        }}
        if (DH == 2) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }} else {{
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }}
        if (live) {{
            float sv[CPL];
            float mx = -3.0e38f;
            #pragma unroll
            for (int t = 0; t < CPL; t++) {{
                const int j = j0 + cb + t;
                float x = ss[my_r * BK + cb + t];
                if (DH == 2) {{ x += ssp[my_r * BK + cb + t]; }}
                sv[t] = x * scale;
                if (j >= lo && j < hi) {{ mx = max(mx, sv[t]); }} else {{ sv[t] = -INFINITY; }}
            }}
            mx = max(mx, simd_shuffle_xor(mx, 1));
            mx = max(mx, simd_shuffle_xor(mx, 2));
            const float mn = max(m, mx);
            const float corr = exp(m - mn);
            float psum = 0.0f;
            #pragma unroll
            for (int t = 0; t < CPL; t++) {{
                const float pv = exp(sv[t] - mn);
                ps_[my_r * BK + cb + t] = half(pv);
                psum += pv;
            }}
            psum += simd_shuffle_xor(psum, 1);
            psum += simd_shuffle_xor(psum, 2);
            l = l * corr + psum;
            m = mn;
            if (!simd_all(corr == 1.0f)) {{
                #pragma unroll
                for (int e = lane; e < 64; e += 32) {{
                    const float cr = simd_shuffle(corr, (ushort)((e / 8) * 4));
                    sd[e] = (e / 8 == e % 8) ? cr : 0.0f;
                }}
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_float8x8 Dg;
                simdgroup_load(Dg, sd, 8);
                #pragma unroll
                for (int c = 0; c < NCS; c++) {{
                    simdgroup_multiply(O[c], Dg, O[c]);
                }}
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int kb = 0; kb < NKB; kb++) {{
                simdgroup_half8x8 P;
                simdgroup_load(P, ps_ + kb * 8, BK);
                #pragma unroll
                for (int c = 0; c < NCS; c++) {{
                    simdgroup_half8x8 V;
                    simdgroup_load(V, tv + kb * 8 * D + (c0 + c) * 8, D);
                    simdgroup_multiply_accumulate(O[c], P, V, O[c]);
                }}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    const ulong ostride = (ulong)ns * (ulong)(D + 2);
    device float* orow = out + ((qrow0 + (ulong)i0) * (ulong)ns + (ulong)sp) * (ulong)(D + 2) + c0 * 8;
    if (i0 + 8 <= sq) {{
        #pragma unroll
        for (int c = 0; c < NCS; c++) {{
            simdgroup_store(O[c], orow + c * 8, ostride);
        }}
    }} else if (i0 < sq) {{
        for (int c = 0; c < NCS; c++) {{
            simdgroup_store(O[c], ss, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = lane; e < 64; e += 32) {{
                if (i0 + e / 8 < sq) {{ orow[(ulong)(e / 8) * ostride + c * 8 + e % 8] = ss[e]; }}
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}
    if (dhi == 0 && lane % 4 == 0 && my_i < sq) {{
        out[((qrow0 + (ulong)my_i) * (ulong)ns + (ulong)sp) * (D + 2) + D] = m;
        out[((qrow0 + (ulong)my_i) * (ulong)ns + (ulong)sp) * (D + 2) + D + 1] = l;
    }}
}}
"#
    );
    (entry, src)
}
/// The key-split choice of [`partials`]'s tiled branch (`dims` as [`crate::msl_fa::partials`]),
/// shared with [`partials_into`], which must write to the offsets the allocated `out` has.
pub(crate) fn splits(dims: [u32; 9], batch: usize) -> (usize, usize) {
    let [n_head, group, seq_q, _, _, _, _, key_extent, head_dim] = dims;
    let l = layout(head_dim as usize, group as usize);
    let target = crate::knobs::fa::get().tile_tgs;
    let base = (seq_q as usize).div_ceil(l.qb()) * (n_head as usize / l.hpt) * batch;
    let splits = target
        .div_ceil(base.max(1))
        .clamp(1, (key_extent as usize / 128).max(1));
    let split_len = (key_extent as usize).div_ceil(splits).max(1);
    (splits, split_len)
}
/// The key-split choice of [`partials_into`]'s [`crate::msl_fa_wide`] branch (`dims` as
/// [`crate::msl_fa::partials`]), shared with [`wide_into`]: key splits as [`splits`]: about
/// KONYOK_FA_TILE_TGS (256) threadgroups, no split under 128 keys.
pub(crate) fn wide_splits(dims: [u32; 9], batch: usize) -> (usize, usize) {
    let [n_head, _, seq_q, _, _, _, _, key_extent, _] = dims;
    use crate::msl_fa_wide::QB;
    let target = crate::knobs::fa::get().tile_tgs;
    let base = (seq_q as usize).div_ceil(QB) * n_head as usize * batch;
    let splits = target
        .div_ceil(base.max(1))
        .clamp(1, (key_extent as usize / 128).max(1));
    let split_len = (key_extent as usize).div_ceil(splits).max(1);
    (splits, split_len)
}
/// The `flash_partials` result `[b·hq·sq, splits, d + 2]` (see the module docs); `dims` as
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
    let [n_head, _, seq_q, _, page_tokens, max_pages, _, _, head_dim] = dims;
    let d = head_dim as usize;
    let rows = batch * (n_head * seq_q) as usize;
    let wide = crate::msl_fa_wide::applies(
        d,
        k_pool.dtype == burn::tensor::DType::F16 && v_pool.dtype == burn::tensor::DType::F16,
        page_tokens as usize,
        max_pages as usize,
    );
    let (splits, _) = if wide {
        wide_splits(dims, batch)
    } else {
        splits(dims, batch)
    };
    let out = konyok_backend::kernel_output(
        q.client.clone(),
        q.device.clone(),
        burn::tensor::Shape::new([rows, splits, d + 2]),
        q.dtype,
    );
    partials_into(
        &q, &k_pool, &v_pool, &table, &ranges, scale, dims, batch, &out,
    );
    out
}
/// The launch of [`partials`] with the output passed in (launcher `attn.fa_tile`, `a` =
/// `[dims[0..9], scale.to_bits(), batch]`, 11 words): `out` has exactly the shape and dtype
/// [`partials`] allocates (`[b·hq·sq, splits, d + 2]`, both the tiled and the [`crate::msl_fa_wide`]
/// branch — the latter through [`wide_into`], under this scope); the split choices are [`splits`]
/// and [`wide_splits`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn partials_into(
    q: &CubeTensor,
    k_pool: &CubeTensor,
    v_pool: &CubeTensor,
    table: &CubeTensor,
    ranges: &CubeTensor,
    scale: f32,
    dims: [u32; 9],
    batch: usize,
    out: &CubeTensor,
) {
    let a: Vec<u32> = dims
        .into_iter()
        .chain([scale.to_bits(), batch as u32])
        .collect();
    let _t = konyok_backend::ltrace::scope("attn.fa_tile", &a);
    let [
        n_head,
        group,
        seq_q,
        n_head_kv,
        page_tokens,
        max_pages,
        _,
        _,
        head_dim,
    ] = dims;
    let d = head_dim as usize;
    if crate::msl_fa_wide::applies(
        d,
        k_pool.dtype == burn::tensor::DType::F16 && v_pool.dtype == burn::tensor::DType::F16,
        page_tokens as usize,
        max_pages as usize,
    ) {
        wide_into(q, k_pool, v_pool, table, ranges, scale, dims, batch, out);
        return;
    }
    let l = layout(d, group as usize);
    let hpt = l.hpt;
    let (splits, split_len) = splits(dims, batch);
    let (entry, source) = source(d, l, kv_type(k_pool));
    let client = q.client.clone();
    let info: Vec<u64> = vec![
        n_head as u64,
        group as u64,
        seq_q as u64,
        n_head_kv as u64,
        page_tokens as u64,
        max_pages as u64,
        scale.to_bits() as u64,
        splits as u64,
        split_len as u64,
    ];
    let args = KernelArguments::new()
        .with_buffer(q.handle.clone().binding())
        .with_buffer(k_pool.handle.clone().binding())
        .with_buffer(v_pool.handle.clone().binding())
        .with_buffer(table.handle.clone().binding())
        .with_buffer(ranges.handle.clone().binding())
        .with_buffer(out.handle.clone().binding());
    client.launch(
        Box::new(MslKernel {
            entry,
            source,
            threads: 32 * l.nsg() as u32,
        }),
        CubeCount::Static(
            n_head / hpt as u32,
            (seq_q as usize).div_ceil(l.qb()) as u32,
            (batch * splits) as u32,
        ),
        args.with_info(MetadataBindingInfo::custom(info)),
    );
}
/// The [`crate::msl_fa_wide`] launch of [`partials_into`]'s wide branch (into the `out`
/// [`partials`] allocates), under its `attn.fa_tile` scope (no scope of its own); the split choice
/// is [`wide_splits`].
#[allow(clippy::too_many_arguments)]
fn wide_into(
    q: &CubeTensor,
    k_pool: &CubeTensor,
    v_pool: &CubeTensor,
    table: &CubeTensor,
    ranges: &CubeTensor,
    scale: f32,
    dims: [u32; 9],
    batch: usize,
    out: &CubeTensor,
) {
    use crate::msl_fa_wide::QB;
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
    let (splits, split_len) = wide_splits(dims, batch);
    let nsg = crate::msl_fa_wide::nsg();
    let whole = max_pages == 1 || page_tokens.is_multiple_of(64);
    let (entry, source) = crate::msl_fa_wide::source(d, nsg, whole);
    let client = q.client.clone();
    let info: Vec<u64> = vec![
        n_head as u64,
        group as u64,
        seq_q as u64,
        n_head_kv as u64,
        page_tokens as u64,
        max_pages as u64,
        scale.to_bits() as u64,
        splits as u64,
        split_len as u64,
        key_extent as u64,
    ];
    let args = KernelArguments::new()
        .with_buffer(q.handle.clone().binding())
        .with_buffer(k_pool.handle.clone().binding())
        .with_buffer(v_pool.handle.clone().binding())
        .with_buffer(table.handle.clone().binding())
        .with_buffer(ranges.handle.clone().binding())
        .with_buffer(out.handle.clone().binding());
    client.launch(
        Box::new(MslKernel {
            entry,
            source,
            threads: (32 * nsg) as u32,
        }),
        CubeCount::Static(
            (seq_q as usize).div_ceil(QB) as u32,
            n_head,
            (batch * splits) as u32,
        ),
        args.with_info(MetadataBindingInfo::custom(info)),
    );
}
#[cfg(test)]
mod tests {
    use burn::tensor::{Tensor, TensorData};
    fn data(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (((i + seed) * 7919 % 1013) as f32) / 300.0 - 1.7)
            .collect()
    }
    /// Prefill through `FlashCubeAttention::forward_paged` (on Metal: this kernel, `KONYOK_FA_TILE`
    /// default) against an f64 softmax of the f32 inputs on the host: Dory's shape (16 / 4 heads,
    /// d 256), qwen3's (32 / 8, d 128), Qwen3-Embedding's (16 / 8, d 128) and groups 1 / 2, causal
    /// and sliding window; without a mask a vision tower's (16 / 16, d 72), 88, and widths the
    /// `matmul2d` kernel leaves to the next one (90, 100). Paged with a shuffled block table, ragged lengths (partial
    /// query blocks, cached prefixes). Bound
    /// `|err| ≤ 1e-3 · max|v|` (half Q, K, V, P; f32 scores, softmax and accumulation).
    #[test]
    fn tile_prefill_matches_f64_softmax() {
        use crate::{AttentionKernel, AttnParams, MaskSpec, PagedKv};
        const UNMASKED: [usize; 4] = [72, 88, 90, 100];
        let Ok((dev, caps)) = konyok_backend::open_with_caps(&"metal:0".parse().unwrap()) else {
            return;
        };
        let ctx = konyok_ops::kernel::KernelCtx {
            caps,
            numerics: konyok_ops::numerics::NumericsProfile::F32,
        };
        let table = [5usize, 0, 7, 2, 1, 6, 3, 4, 9, 8, 11, 10, 13, 12, 15, 14];
        let pages = table.len();
        let vmax = 1.7f64;
        for (nh, nkv, d, pt) in [
            (16usize, 4usize, 256usize, 16usize),
            (32, 8, 128, 32),
            (16, 8, 128, 32),
            (8, 8, 128, 16),
            (8, 4, 256, 16),
            (24, 4, 256, 16),
            (12, 2, 256, 16),
            (16, 4, 256, 64),
            (32, 8, 128, 64),
            (16, 16, 72, 16),
            (16, 16, 72, 64),
            (4, 4, 88, 64),
            (4, 4, 100, 64),
            (2, 2, 90, 64),
        ] {
            let causal = !UNMASKED.contains(&d);
            let grp = nh / nkv;
            let scale = 1.0 / (d as f32).sqrt();
            let params = AttnParams {
                n_head: nh,
                n_head_kv: nkv,
                head_dim: d,
                scale,
            };
            for (len, sq, window) in [
                (40usize, 40usize, None),
                (77, 45, None),
                (200, 200, Some(64usize)),
                (130, 17, None),
                (pt * pages - 3, 120, Some(100)),
            ] {
                let len = len.min(pt * pages);
                let window = window.filter(|_| causal);
                let kp = data(pages * nkv * pt * d, 11 + len);
                let vp = data(pages * nkv * pt * d, 13 + len);
                let qv = data(nh * sq * d, 17 + len);
                let t4 = |v: Vec<f32>, dims: [usize; 4]| {
                    Tensor::<4>::from_data(TensorData::new(v, dims), &dev)
                };
                let kv = PagedKv {
                    device_table: None,
                    page_tokens: pt,
                    len,
                    block_table: table.iter().map(|&p| p as u32).collect(),
                    k_pool: t4(kp.clone(), [pages, nkv, pt, d]),
                    v_pool: t4(vp.clone(), [pages, nkv, pt, d]),
                };
                let q = t4(qv.clone(), [1, nh, sq, d]);
                let off = len - sq;
                let mask = MaskSpec {
                    causal,
                    sliding_window: window,
                    key_lengths: None,
                    until: Vec::new(),
                };
                let kv16 = PagedKv {
                    k_pool: kv.k_pool.clone().cast(burn::tensor::FloatDType::F16),
                    v_pool: kv.v_pool.clone().cast(burn::tensor::FloatDType::F16),
                    block_table: kv.block_table.clone(),
                    page_tokens: kv.page_tokens,
                    len: kv.len,
                    device_table: None,
                };
                for (mma, half_pool) in [(true, false), (false, false), (true, true), (false, true)]
                {
                    let o = crate::msl_fa_mma::with_mma(mma, || {
                        super::super::cube::FlashCubeAttention.forward_paged(
                            &params,
                            &mask,
                            q.clone(),
                            if half_pool { &kv16 } else { &kv },
                            off,
                            &ctx,
                        )
                    })
                    .unwrap();
                    let got = konyok_ops::tensor::to_host(o.reshape([nh * sq * d])).unwrap();
                    let at = |pool: &[f32], j: usize, hk: usize, c: usize| {
                        pool[((table[j / pt] * nkv + hk) * pt + j % pt) * d + c] as f64
                    };
                    let mut worst = 0f64;
                    for h in 0..nh {
                        for i in 0..sq {
                            let p = off + i;
                            let j0 = window.map_or(0, |w| (p + 1).saturating_sub(w));
                            let last = if causal { p } else { len - 1 };
                            let qs = &qv[(h * sq + i) * d..(h * sq + i + 1) * d];
                            let s: Vec<f64> = (j0..=last)
                                .map(|j| {
                                    (0..d)
                                        .map(|c| qs[c] as f64 * at(&kp, j, h / grp, c))
                                        .sum::<f64>()
                                        * scale as f64
                                })
                                .collect();
                            let mx = s.iter().cloned().fold(f64::MIN, f64::max);
                            let w: Vec<f64> = s.iter().map(|x| (x - mx).exp()).collect();
                            let den: f64 = w.iter().sum();
                            for c in 0..d {
                                let want = (j0..=last)
                                    .zip(&w)
                                    .map(|(j, wj)| wj * at(&vp, j, h / grp, c))
                                    .sum::<f64>()
                                    / den;
                                let g = got[(h * sq + i) * d + c] as f64;
                                let err = (g - want).abs();
                                worst = worst.max(err);
                                assert!(
                                    err <= 1e-3 * vmax,
                                    "d {d} len {len} sq {sq} win {window:?} h {h} i {i} c {c}: {g} vs {want}"
                                );
                            }
                        }
                    }
                    let which = match (mma, half_pool) {
                        (true, false) => "mma",
                        (false, false) => "tile",
                        (true, true) => "mma half pool",
                        (false, true) => "tile half pool",
                    };
                    eprintln!(
                        "fa {which} d {d} len {len} sq {sq} window {window:?}: max |err| {worst:.3e} ({:.2e} of max|v|)",
                        worst / vmax
                    );
                }
            }
        }
    }
    /// The query heads per key head of real models: each shape has a split, so none falls back to the
    /// kernel that reads the keys once per query head.
    #[test]
    fn decode_kernel_takes_the_heads_of_real_models() {
        for (heads, kv_heads, head_dim, want) in [
            (16usize, 2usize, 256usize, 2usize),
            (24, 4, 256, 1),
            (32, 8, 128, 1),
            (16, 4, 256, 1),
        ] {
            let got = crate::msl_fa_dec::parts(heads / kv_heads, 1, head_dim);
            assert_eq!(
                got,
                Some(want),
                "{heads} heads on {kv_heads}, {head_dim} values"
            );
        }
    }
    /// Causal prefill attention timing, tile kernel vs the previous path (`with_tile(false)`: the vec
    /// kernel): qwen3-8b's shape (32 / 8 heads, d 128) at 4k / 16k, Dory's (16 / 4, d 256) at 512 /
    /// 4k; dense KV, f16-valued. `cargo test -p konyok-attn --release --lib fa_tile_bench -- --ignored`
    /// Decode (1 and 3 queries): the decode kernel (both pools) and the vec kernel on a half pool
    /// equal the vec kernel on the same F16-rounded values in an f32 pool (all compute in f32).
    #[test]
    fn decode_half_pool_matches_f32_pool() {
        use crate::{AttentionKernel, AttnParams, MaskSpec, PagedKv};
        let Ok((dev, caps)) = konyok_backend::open_with_caps(&"metal:0".parse().unwrap()) else {
            return;
        };
        let ctx = konyok_ops::kernel::KernelCtx {
            caps,
            numerics: konyok_ops::numerics::NumericsProfile::F32,
        };
        for (nh, nkv, d, pt) in [
            (16usize, 4usize, 256usize, 16usize),
            (16, 2, 256, 256),
            (32, 8, 128, 256),
            (24, 4, 256, 32),
            (32, 2, 256, 256),
            (32, 4, 256, 32),
            (32, 2, 128, 64),
        ] {
            let pages = 8;
            let len = pages * pt - 5;
            let params = AttnParams {
                n_head: nh,
                n_head_kv: nkv,
                head_dim: d,
                scale: 1.0 / (d as f32).sqrt(),
            };
            let t4 = |v: Vec<f32>, dims: [usize; 4]| {
                Tensor::<4>::from_data(TensorData::new(v, dims), &dev)
            };
            let f16 = |v: Vec<f32>| {
                v.into_iter()
                    .map(|x| half::f16::from_f32(x).to_f32())
                    .collect::<Vec<_>>()
            };
            let kv = PagedKv {
                page_tokens: pt,
                len,
                block_table: (0..pages as u32).rev().collect(),
                k_pool: t4(f16(data(pages * nkv * pt * d, 3)), [pages, nkv, pt, d]),
                v_pool: t4(f16(data(pages * nkv * pt * d, 5)), [pages, nkv, pt, d]),
                device_table: None,
            };
            let kv16 = PagedKv {
                k_pool: kv.k_pool.clone().cast(burn::tensor::FloatDType::F16),
                v_pool: kv.v_pool.clone().cast(burn::tensor::FloatDType::F16),
                block_table: kv.block_table.clone(),
                page_tokens: pt,
                len,
                device_table: None,
            };
            for sq in [1usize, 2, 3] {
                let q = t4(data(nh * sq * d, 7), [1, nh, sq, d]);
                let run = |pool: &PagedKv| {
                    let o = super::super::cube::FlashCubeAttention
                        .forward_paged(
                            &params,
                            &MaskSpec::causal(),
                            q.clone(),
                            pool,
                            len - sq,
                            &ctx,
                        )
                        .unwrap();
                    konyok_ops::tensor::to_host(o.reshape([nh * sq * d])).unwrap()
                };
                let want = crate::msl_fa_dec::with_dec(false, || run(&kv));
                for (label, got) in [
                    ("f32 pool", crate::msl_fa_dec::with_dec(true, || run(&kv))),
                    ("half pool", run(&kv16)),
                    (
                        "vec half pool",
                        crate::msl_fa_dec::with_dec(false, || run(&kv16)),
                    ),
                ] {
                    let worst = want
                        .iter()
                        .zip(&got)
                        .map(|(x, y)| (x - y).abs())
                        .fold(0f32, f32::max);
                    eprintln!(
                        "fa decode d {d} sq {sq} {label}: max |diff| vs vec f32 pool {worst:.2e}"
                    );
                    assert!(worst <= 1e-5, "d {d} sq {sq} {label}: {worst}");
                }
            }
        }
    }
    /// Decode at depth (`cargo test -p konyok-attn --release --lib fa_decode_bench -- --ignored
    /// --nocapture`): one query against a paged F16-valued KV of 4k / 16k / 32k tokens, qwen3-8b's
    /// shape (32 / 8 heads, d 128) and Dory's (16 / 4, d 256), `KONYOK_FA_BENCH_PT` (256, the engine's
    /// default) tokens per page; wall
    /// time per call over `KONYOK_FA_BENCH_REPS` (default 50) calls after a warm-up.
    #[test]
    #[ignore = "bench"]
    fn fa_decode_bench() {
        use crate::{AttentionKernel, AttnParams, MaskSpec, PagedKv};
        use burn::tensor::Distribution;
        let Ok((dev, caps)) = konyok_backend::open_with_caps(&"metal:0".parse().unwrap()) else {
            return;
        };
        let ctx = konyok_ops::kernel::KernelCtx {
            caps,
            numerics: konyok_ops::numerics::NumericsProfile::F32,
        };
        let reps: usize = crate::knobs::bench::get().reps.unwrap_or(50);
        let pt: usize = crate::knobs::bench::get().pt;
        for (name, nh, nkv, d) in [
            ("qwen3-8b", 32usize, 8usize, 128usize),
            ("16 heads of 256", 16, 4, 256),
            ("qwen3.6-27b", 24, 4, 256),
            ("qwen3.6-35b-a3b", 16, 2, 256),
        ] {
            let params = AttnParams {
                n_head: nh,
                n_head_kv: nkv,
                head_dim: d,
                scale: 1.0 / (d as f32).sqrt(),
            };
            for s in [4096usize, 16384, 32768, 131_072] {
                let pages = s / pt;
                let rnd = |dims: [usize; 4]| {
                    Tensor::<4>::random(dims, Distribution::Uniform(-1.0, 1.0), &dev)
                        .cast(burn::tensor::DType::F16)
                        .cast(burn::tensor::DType::F32)
                };
                let kv = PagedKv {
                    page_tokens: pt,
                    len: s,
                    block_table: (0..pages as u32).rev().collect(),
                    k_pool: rnd([pages, nkv, pt, d]),
                    v_pool: rnd([pages, nkv, pt, d]),
                    device_table: None,
                };
                let q = rnd([1, nh, 1, d]);
                let kv16 = PagedKv {
                    k_pool: kv.k_pool.clone().cast(burn::tensor::FloatDType::F16),
                    v_pool: kv.v_pool.clone().cast(burn::tensor::FloatDType::F16),
                    block_table: kv.block_table.clone(),
                    page_tokens: pt,
                    len: s,
                    device_table: None,
                };
                let mut line = format!("fa decode {name} kv {s}:");
                for (label, pool, bytes, dec) in [
                    ("vec f32 pool", &kv, 4.0, false),
                    ("vec half pool", &kv16, 2.0, false),
                    ("dec f32 pool", &kv, 4.0, true),
                    ("dec half pool", &kv16, 2.0, true),
                ] {
                    let run = || {
                        crate::msl_fa_dec::with_dec(dec, || {
                            super::super::cube::FlashCubeAttention
                                .forward_paged(
                                    &params,
                                    &MaskSpec::causal(),
                                    q.clone(),
                                    pool,
                                    s - 1,
                                    &ctx,
                                )
                                .unwrap()
                        })
                    };
                    drop(run());
                    dev.sync().unwrap();
                    let t0 = std::time::Instant::now();
                    for _ in 0..reps {
                        drop(run());
                    }
                    dev.sync().unwrap();
                    let us = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
                    let gbs = bytes * (2 * s * nkv * d) as f64 / (us * 1e-6) / 1e9;
                    if crate::knobs::bench::get().stamps && konyok_backend::stamps::begin() {
                        for _ in 0..reps {
                            drop(run());
                        }
                        let r =
                            konyok_backend::stamps::summarize(&konyok_backend::stamps::end(&dev));
                        eprintln!("{name} kv {s} {label}:\n{}", r.format(None));
                    }
                    line += &format!(" {label} {us:.1} us ({gbs:.0} GB/s)");
                }
                eprintln!("{line}");
            }
        }
    }
    /// Chunked prefill at depth (`cargo test -p konyok-attn --release --lib fa_depth_bench -- --ignored
    /// --nocapture --test-threads=1`): `KONYOK_FA_BENCH_SQ` (512) queries after `KONYOK_FA_BENCH_DEPTH`
    /// (7680) cached keys, Qwen3.6 / 3.8-27B's shape (24 / 4 heads, d 256); device time per call
    /// from the stamps (robust to host load), as llama-bench's `pp512 @ d7680`.
    #[test]
    #[ignore = "bench"]
    fn fa_depth_bench() {
        use crate::{AttentionKernel, AttnParams, MaskSpec, PagedKv};
        use burn::tensor::Distribution;
        let Ok((dev, caps)) = konyok_backend::open_with_caps(&"metal:0".parse().unwrap()) else {
            return;
        };
        let ctx = konyok_ops::kernel::KernelCtx {
            caps,
            numerics: konyok_ops::numerics::NumericsProfile::F32,
        };
        let b = crate::knobs::bench::get();
        let (reps, sq, depth, pt) = (b.reps.unwrap_or(20), b.sq, b.depth, b.pt);
        let (nh, nkv, d) = (24usize, 4usize, 256usize);
        let s = depth + sq;
        let pages = s.div_ceil(pt);
        let params = AttnParams {
            n_head: nh,
            n_head_kv: nkv,
            head_dim: d,
            scale: 1.0 / (d as f32).sqrt(),
        };
        let rnd =
            |dims: [usize; 4]| Tensor::<4>::random(dims, Distribution::Uniform(-1.0, 1.0), &dev);
        let kv = PagedKv {
            page_tokens: pt,
            len: s,
            block_table: (0..pages as u32).rev().collect(),
            k_pool: rnd([pages, nkv, pt, d]).cast(burn::tensor::FloatDType::F16),
            v_pool: rnd([pages, nkv, pt, d]).cast(burn::tensor::FloatDType::F16),
            device_table: None,
        };
        let q = rnd([1, nh, sq, d]);
        let run = || {
            super::super::cube::FlashCubeAttention
                .forward_paged(&params, &MaskSpec::causal(), q.clone(), &kv, depth, &ctx)
                .unwrap()
        };
        drop(run());
        dev.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            drop(run());
            dev.sync().unwrap();
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
        let flops =
            4.0 * d as f64 * (sq as f64 * depth as f64 + (sq * sq) as f64 / 2.0) * nh as f64;
        eprintln!(
            "fa depth sq {sq} depth {depth} pt {pt}: {ms:.3} ms/call ({:.2} TFLOPS)",
            flops / (ms * 1e-3) / 1e12
        );
    }
    /// Run with `--nocapture` (Metal).
    #[test]
    #[ignore]
    fn fa_tile_bench() {
        use crate::{AttentionKernel, AttnInputs, AttnParams, MaskSpec};
        use burn::tensor::Distribution;
        let Ok((dev, caps)) = konyok_backend::open_with_caps(&"metal:0".parse().unwrap()) else {
            return;
        };
        let ctx = konyok_ops::kernel::KernelCtx {
            caps,
            numerics: konyok_ops::numerics::NumericsProfile::F32,
        };
        let reps: usize = crate::knobs::bench::get().reps.unwrap_or(5);
        for (name, nh, nkv, d, s) in [
            ("qwen3-emb", 16usize, 8usize, 128usize, 2048usize),
            ("qwen3-8b", 32, 8, 128, 4096),
            ("qwen3-8b", 32, 8, 128, 16384),
            ("16 heads of 256", 16, 4, 256, 512),
            ("16 heads of 256", 16, 4, 256, 4096),
            ("qwen36-27b", 24, 4, 256, 512),
            ("qwen36-27b", 24, 4, 256, 8192),
        ] {
            let params = AttnParams {
                n_head: nh,
                n_head_kv: nkv,
                head_dim: d,
                scale: 1.0 / (d as f32).sqrt(),
            };
            let rnd = |dims: [usize; 4]| {
                Tensor::<4>::random(dims, Distribution::Uniform(-1.0, 1.0), &dev)
                    .cast(burn::tensor::DType::F16)
                    .cast(burn::tensor::DType::F32)
            };
            let (q, k, v) = (rnd([1, nh, s, d]), rnd([1, nkv, s, d]), rnd([1, nkv, s, d]));
            let mut line = format!("fa bench {name} s {s}:");
            for (label, mma, on) in [
                ("mma", true, true),
                ("tile", false, true),
                ("vec", false, false),
            ] {
                let run = || {
                    crate::msl_fa_mma::with_mma(mma, || {
                        super::with_tile(on, || {
                            super::super::cube::FlashCubeAttention
                                .forward(
                                    &params,
                                    &MaskSpec::causal(),
                                    AttnInputs {
                                        q: q.clone(),
                                        k: k.clone(),
                                        v: v.clone(),
                                        q_offset: 0,
                                    },
                                    &ctx,
                                )
                                .unwrap()
                        })
                    })
                };
                drop(run());
                dev.sync().unwrap();
                let t0 = std::time::Instant::now();
                for _ in 0..reps {
                    drop(run());
                }
                dev.sync().unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
                let tflops =
                    (2.0 * 2.0 * d as f64 * (s * s) as f64 / 2.0 * nh as f64) / (ms * 1e-3) / 1e12;
                line += &format!(" {label} {ms:.2} ms ({tflops:.2} TFLOPS)");
            }
            eprintln!("{line}");
        }
    }
}