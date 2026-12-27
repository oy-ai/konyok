// SPDX-License-Identifier: Apache-2.0

//! Wide-key prefill flash attention on Metal 3 simdgroup matrices for half KV pools (the
//! `flash_partials` contract of [`crate::msl_fa_tile`]): the structure of llama.cpp's
//! `kernel_flash_attn_ext` (half8x8 path), with this crate's per-query key ranges and paged pools.
//!
//! **Tile.** A threadgroup is 4 simdgroups on 8 queries of one head; keys go in blocks of 64.
//! Q is staged once as half; K and V are read straight from the pool by `simdgroup_load` (no
//! threadgroup staging, one barrier triple per 64 keys instead of per 16). Per block: each
//! simdgroup computes `S = Q·Kᵀ` for 2 of the 8 key sub-blocks (f32 accumulators) into threadgroup
//! memory; the online softmax runs on 2 rows per simdgroup (2 keys per lane, f32, P stays f32);
//! then each simdgroup accumulates `O += P·V` for its quarter of the head dim. `O` lives in
//! threadgroup memory as f32 and is rescaled there by the softmax step.
//!
//! **Bounds.** Rows at or past the pool's written length (`key_extent`) are never read from the
//! pool: the sub-blocks past it are skipped and the one that straddles it is staged zero-filled
//! (8 rows of K and V). Masked keys (outside a query's `[lo, hi)`) get `-inf` scores.
//!
//! **Precision.** Q, K, V rounded to half (the pools are half), scores / softmax / P / O f32: the
//! class of [`crate::msl_fa_tile`], with P in f32 instead of half.

/// Whether the wide kernel takes this call: half K and V pools, `d` a multiple of 64 up to 256,
/// pages that keep 8-row key sub-blocks whole. `KONYOK_FA_WIDE=0` turns it off (read once).
pub(crate) fn applies(d: usize, half_pools: bool, page_tokens: usize, max_pages: usize) -> bool {
    let on = crate::knobs::fa::get().wide;
    on && half_pools
        && d.is_multiple_of(64)
        && (64..=256).contains(&d)
        && (max_pages == 1 || page_tokens.is_multiple_of(8))
}

/// Queries per threadgroup.
pub(crate) const QB: usize = 8;
/// Simdgroups per threadgroup: 4 (llama.cpp's count below d 512); `KONYOK_FA_WIDE_NSG=8` (read once).
pub(crate) fn nsg() -> usize {
    crate::knobs::fa::get()
        .wide_nsg
        .filter(|v| *v == 4 || *v == 8)
        .unwrap_or(4)
}

/// The kernel for head dim `d` and `nsg` simdgroups: `(entry, source)`. Grid `(ceil(sq / 8), n_head,
/// batch · splits)`, `32 · nsg` threads; `info` is [`crate::msl_fa_tile`]'s plus `key_extent` at
/// index 9. `whole`: every 64-key block lies in one page (one pool, or pages a multiple of 64), so
/// the block's rows are addressed from one table lookup.
pub(crate) fn source(d: usize, nsg: usize, whole: bool) -> (String, String) {
    let entry = format!("konyok_fa_wide_d{d}_s{nsg}{}", if whole { "_w" } else { "" });
    let threads = 32 * nsg;
    let src = format!(
        r#"
#include <metal_stdlib>
using namespace metal;

constexpr constant int D = {d};
constexpr constant int Q = {QB};
constexpr constant int C = 64;
constexpr constant int NSG = {nsg};
constexpr constant bool WHOLE = {whole};
constexpr constant int NW = 32;
constexpr constant int NQ = Q / NSG;
constexpr constant int D4 = D / 4;
constexpr constant int D8 = D / 8;
constexpr constant int NO = D8 / NSG;
constexpr constant int NC = (C / 8) / NSG;

template <typename KP>
inline simdgroup_float8x8 qk8(threadgroup const half* sq, KP pk) {{
    simdgroup_float8x8 mqk = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_half8x8 mq[2];
    simdgroup_half8x8 mk[2];
    #pragma unroll
    for (short i = 0; i < D8 / 2; ++i) {{
        simdgroup_barrier(mem_flags::mem_none);
        simdgroup_load(mq[0], sq + 0 * 8 + 16 * i, D);
        simdgroup_load(mq[1], sq + 1 * 8 + 16 * i, D);
        simdgroup_load(mk[0], pk + 0 * 8 + 16 * i, D, ulong2(0, 0), true);
        simdgroup_load(mk[1], pk + 1 * 8 + 16 * i, D, ulong2(0, 0), true);
        simdgroup_barrier(mem_flags::mem_none);
        simdgroup_multiply_accumulate(mqk, mq[0], mk[0], mqk);
        simdgroup_multiply_accumulate(mqk, mq[1], mk[1], mqk);
    }}
    return mqk;
}}
template <typename VP>
inline void pv8(thread simdgroup_float8x8* lo, simdgroup_float8x8 vs, VP pv, ushort sgi) {{
    #pragma unroll
    for (short ii = 0; ii < NO; ++ii) {{
        simdgroup_half8x8 mv;
        simdgroup_load(mv, pv + 8 * (int)sgi + 8 * NSG * ii, D);
        simdgroup_multiply_accumulate(lo[ii], vs, mv, lo[ii]);
    }}
}}
[[max_total_threads_per_threadgroup({threads})]] [[kernel]] void {entry}(
    device const float* q [[buffer(0)]],
    device const half* kp [[buffer(1)]],
    device const half* vp [[buffer(2)]],
    device const int* table [[buffer(3)]],
    device const int* ranges [[buffer(4)]],
    device float* out [[buffer(5)]],
    device const ulong* info [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sgi [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {{
    const int nh = (int)info[0];
    const int grp = (int)info[1];
    const int sq = (int)info[2];
    const int nkv = (int)info[3];
    const int pt = (int)info[4];
    const int maxp = (int)info[5];
    const float scale = as_type<float>((uint)info[6]);
    const int ns = (int)info[7];
    const int kval = (int)info[9];
    const int sp = (int)tg.z % ns;
    const int b = (int)tg.z / ns;
    const int s0 = sp * (int)info[8];
    const int s1 = s0 + (int)info[8];
    const int h = (int)tg.y;
    const int hk = h / grp;
    const int iq1 = (int)(tgs.x - 1 - tg.x) * Q;
    const ulong qrow0 = (ulong)(b * nh + h) * (ulong)sq;
    threadgroup half sq_[Q * D];
    threadgroup float so[Q * D];
    threadgroup float ss[Q * C];
    threadgroup half sk8[8 * D];
    threadgroup half sv8[8 * D];
    threadgroup half4* sq4 = (threadgroup half4*)sq_;
    threadgroup float4* so4 = (threadgroup float4*)so;
    threadgroup float2* ss2 = (threadgroup float2*)ss;
    int lo[NQ];
    int hi[NQ];
    #pragma unroll
    for (short jj = 0; jj < NQ; ++jj) {{
        const int j = jj * NSG + (int)sgi;
        const int i = iq1 + j;
        device const float4* q4 = (device const float4*)(q + (qrow0 + (ulong)min(i, sq - 1)) * D);
        for (int c = lane; c < D4; c += NW) {{
            sq4[j * D4 + c] = i < sq ? half4(q4[c]) : half4(0.0h);
            so4[j * D4 + c] = float4(0.0f);
        }}
        lo[jj] = 0;
        hi[jj] = 0;
        if (i < sq) {{
            lo[jj] = max(ranges[(b * sq + i) * 2], s0);
            hi[jj] = max(min(ranges[(b * sq + i) * 2 + 1], s1), lo[jj]);
        }}
    }}
    int jlo = 0x7fffffff;
    int jhi = 0;
    for (int r = 0; r < Q; r++) {{
        const int i = iq1 + r;
        if (i < sq) {{
            const int a = max(ranges[(b * sq + i) * 2], s0);
            const int z = min(ranges[(b * sq + i) * 2 + 1], s1);
            if (a < z) {{ jlo = min(jlo, a); jhi = max(jhi, z); }}
        }}
    }}
    jhi = min(jhi, kval);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M[NQ];
    float S[NQ];
    #pragma unroll
    for (short jj = 0; jj < NQ; ++jj) {{
        M[jj] = -3.0e38f;
        S[jj] = 0.0f;
    }}
    for (int j0 = (jlo / C) * C; j0 < jhi; j0 += C) {{
        const int nv = min(C, kval - j0);
        const int sbs = (nv % 8 != 0) ? nv / 8 : -1;
        if (sbs >= 0) {{
            const int jb = j0 + 8 * sbs;
            const int page = table[b * maxp + jb / pt];
            const ulong at = ((ulong)(page * nkv + hk) * (ulong)pt + (ulong)(jb % pt)) * D;
            for (int e = tid; e < 8 * D4; e += NSG * NW) {{
                const bool ok = e / D4 < nv % 8;
                ((threadgroup half4*)sk8)[e] = ok ? *((device const half4*)(kp + at) + e) : half4(0.0h);
                ((threadgroup half4*)sv8)[e] = ok ? *((device const half4*)(vp + at) + e) : half4(0.0h);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        const ulong bbase = WHOLE ? ((ulong)(table[b * maxp + j0 / pt] * nkv + hk) * (ulong)pt + (ulong)(j0 % pt)) * D : 0;
        #pragma unroll
        for (short cc = 0; cc < NC; ++cc) {{
            const int sb = cc * NSG + (int)sgi;
            simdgroup_float8x8 mqk = make_filled_simdgroup_matrix<float, 8>(0.0f);
            if (sb == sbs) {{
                mqk = qk8(sq_, (threadgroup const half*)sk8);
            }} else if (8 * sb < nv) {{
                const int jb = j0 + 8 * sb;
                const ulong at = WHOLE ? bbase + (ulong)(8 * sb) * D : ((ulong)(table[b * maxp + jb / pt] * nkv + hk) * (ulong)pt + (ulong)(jb % pt)) * D;
                mqk = qk8(sq_, kp + at);
            }}
            simdgroup_store(mqk, ss + 8 * sb, C);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (short jj = 0; jj < NQ; ++jj) {{
            const int j = jj * NSG + (int)sgi;
            const int c = j0 + 2 * (int)lane;
            float2 s2 = ss2[j * C / 2 + lane] * scale;
            s2.x = (c >= lo[jj] && c < hi[jj]) ? s2.x : -INFINITY;
            s2.y = (c + 1 >= lo[jj] && c + 1 < hi[jj]) ? s2.y : -INFINITY;
            const float m = M[jj];
            M[jj] = simd_max(max(m, max(s2.x, s2.y)));
            const float ms = exp(m - M[jj]);
            const float2 vs2 = exp(s2 - M[jj]);
            S[jj] = S[jj] * ms + simd_sum(vs2.x + vs2.y);
            ss2[j * C / 2 + lane] = vs2;
            if (ms != 1.0f) {{
                for (int i = lane; i < D4; i += NW) {{
                    so4[j * D4 + i] *= ms;
                }}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {{
            simdgroup_float8x8 lo8[NO];
            #pragma unroll
            for (short ii = 0; ii < NO; ++ii) {{
                simdgroup_load(lo8[ii], so + 8 * (int)sgi + 8 * NSG * ii, D);
            }}
            if (nv == C) {{
                #pragma unroll
                for (short cc = 0; cc < C / 8; cc += 2) {{
                    simdgroup_float8x8 vs[2];
                    simdgroup_load(vs[0], ss + 8 * cc, C);
                    simdgroup_load(vs[1], ss + 8 * cc + 8, C);
                    const int jb = j0 + 8 * cc;
                    device const half* pv0 = vp + 8 * (int)sgi + (WHOLE ? bbase + (ulong)(8 * cc) * D : ((ulong)(table[b * maxp + jb / pt] * nkv + hk) * (ulong)pt + (ulong)(jb % pt)) * D);
                    device const half* pv1 = vp + 8 * (int)sgi + (WHOLE ? bbase + (ulong)(8 * cc + 8) * D : ((ulong)(table[b * maxp + (jb + 8) / pt] * nkv + hk) * (ulong)pt + (ulong)((jb + 8) % pt)) * D);
                    #pragma unroll
                    for (short ii = 0; ii < NO; ++ii) {{
                        simdgroup_half8x8 mv[2];
                        simdgroup_load(mv[0], pv0 + 8 * NSG * ii, D);
                        simdgroup_load(mv[1], pv1 + 8 * NSG * ii, D);
                        simdgroup_multiply_accumulate(lo8[ii], vs[0], mv[0], lo8[ii]);
                        simdgroup_multiply_accumulate(lo8[ii], vs[1], mv[1], lo8[ii]);
                    }}
                }}
            }} else {{
                for (short cc = 0; cc < C / 8; ++cc) {{
                    if (8 * cc >= nv) {{ break; }}
                    simdgroup_float8x8 vs;
                    simdgroup_load(vs, ss + 8 * cc, C);
                    if (cc == sbs) {{
                        pv8(lo8, vs, (threadgroup const half*)sv8, sgi);
                    }} else {{
                        const int jb = j0 + 8 * cc;
                        const int page = table[b * maxp + jb / pt];
                        pv8(lo8, vs, vp + ((ulong)(page * nkv + hk) * (ulong)pt + (ulong)(jb % pt)) * D, sgi);
                    }}
                }}
            }}
            #pragma unroll
            for (short ii = 0; ii < NO; ++ii) {{
                simdgroup_store(lo8[ii], so + 8 * (int)sgi + 8 * NSG * ii, D);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    #pragma unroll
    for (short jj = 0; jj < NQ; ++jj) {{
        const int j = jj * NSG + (int)sgi;
        const int i = iq1 + j;
        if (i < sq) {{
            device float* orow = out + ((qrow0 + (ulong)i) * (ulong)ns + (ulong)sp) * (ulong)(D + 2);
            for (int c = lane; c < D / 2; c += NW) {{
                ((device float2*)orow)[c] = ((threadgroup float2*)so)[j * D / 2 + c];
            }}
            if (lane == 0) {{
                orow[D] = M[jj];
                orow[D + 1] = S[jj];
            }}
        }}
    }}
}}
"#
    );
    (entry, src)
}