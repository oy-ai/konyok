// SPDX-License-Identifier: Apache-2.0

//! L-ds-07 (T-L, W3): the DeepSeek MMA prefill attention kernel, moved verbatim from
//! `ds:metal/msl.rs:2504–2652`: the raw MSL `ATTN_MMA` (`2508–2652`). The Rust wrapper
//! `attn_mma_src` (`2504–2506`) is not moved: the library is the concatenation of the parts in
//! `ord` order, and the `HELPERS` it joined come from `ds_base` (L-ds-01). One [`MslPart`],
//! `ord` = the first cited line.

use crate::plan::{LibFmts, MslPart, MslRegistry};

const ATTN_MMA: &str = r#"
[[max_total_threads_per_threadgroup(256)]] kernel void ds_attn_mma(
    device const float* q [[buffer(0)]], device const half* kc [[buffer(1)]], device const half* rows [[buffer(2)]],
    device const int* sel [[buffer(3)]], device const int* cnt [[buffer(4)]], device const float* sinks [[buffer(5)]],
    device float* out [[buffer(6)]], device half* qh [[buffer(7)]], constant ulong* info [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int nh = (int)info[0]; const int p0 = (int)info[1]; const int nswa = (int)info[2]; const int ratio = (int)info[3];
    const int mode = (int)info[4]; const int selmax = (int)info[5]; const int roww = (int)info[6];
    const float scale = as_type<float>((uint)info[7]);
    const DsRope rp = ds_rope_of(info + 8);
    constexpr int M = 32;
    constexpr int B = 16;
    constexpr int HD = 512;
    const int h0 = (int)tg.x * M; const int t = (int)tg.y; const int pos = p0 + t;
    const int nrot = rp.n_dims; const int nope = HD - nrot;
    alignas(16) threadgroup half kt[B * HD];
    alignas(16) threadgroup float ss[M * B];
    alignas(16) threadgroup half ph[M * B];
    alignas(16) threadgroup half pl[M * B];
    threadgroup float sm[M], sl[M], sc[M];
    threadgroup int koff[B];
    threadgroup float2 cs[64];
    if (tid < nrot / 2) { cs[tid] = ds_rope_cs(rp, (float)pos, tid, 1.0f); }
    if (tid < M) { sm[tid] = sinks[h0 + tid]; sl[tid] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float4* q4 = (device const float4*)(q + ((ulong)t * nh + h0) * HD);
    device half* qt = qh + ((ulong)t * nh + h0) * HD;
    for (int i = tid; i < M * HD / 4; i += 256) {
        float4 v = q4[i];
        const int d = (i * 4) % HD;
        if (info[15] != 0 && d >= nope) {
            const int pi = (d - nope) / 2;
            float2 c = cs[pi];
            float x0 = v.x, x1 = v.y;
            v.x = x0 * c.x - x1 * c.y; v.y = x0 * c.y + x1 * c.x;
            c = cs[pi + 1];
            x0 = v.z; x1 = v.w;
            v.z = x0 * c.x - x1 * c.y; v.w = x0 * c.y + x1 * c.x;
        }
        ((device half4*)qt)[i] = half4(v);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    const int lo = max(0, pos + 1 - nswa);
    const int nwin = pos - lo + 1;
    int ncomp = 0;
    if (ratio > 0) { ncomp = mode == 1 ? (pos + 1) / ratio : (mode == 2 ? cnt[t] : 0); }
    const int total = nwin + ncomp;
    auto tQ = tensor((device half*)qt, dextents<int32_t, 2>(HD, M), array<int, 2>({1, HD}));
    auto tK = tensor((threadgroup half*)kt, dextents<int32_t, 2>(HD, B), array<int, 2>({1, HD}));
    auto tS = tensor((threadgroup float*)ss, dextents<int32_t, 2>(B, M), array<int, 2>({1, B}));
    auto tPh = tensor((threadgroup half*)ph, dextents<int32_t, 2>(B, M), array<int, 2>({1, B}));
    auto tPl = tensor((threadgroup half*)pl, dextents<int32_t, 2>(B, M), array<int, 2>({1, B}));
    matmul2d<matmul2d_descriptor(M, B, HD, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<8>> mmS;
    matmul2d<matmul2d_descriptor(M, HD, B, false, false, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<8>> mmO;
    auto cO = mmO.template get_destination_cooperative_tensor<decltype(tPh), decltype(tK), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) { cO[i] = 0.0f; }
    }
    const int r = tid >> 3;
    const int c0 = (tid & 7) * 2;
    for (int j0 = 0; j0 < total; j0 += B) {
        const int nk = min(B, total - j0);
        if (tid < B) {
            const int j = j0 + tid;
            koff[tid] = tid >= nk ? 0x7fffffff : (j < nwin ? lo + j : -1 - (mode == 1 ? j - nwin : sel[(ulong)t * selmax + (j - nwin)]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int it = tid; it < B * HD / 8; it += 256) {
            const int kj = it / (HD / 8), c8 = it % (HD / 8);
            const int ko = koff[kj];
            uint4 v = uint4(0);
            if (ko != 0x7fffffff) {
                device const half* k = ko >= 0 ? kc + (ulong)ko * HD : rows + (ulong)(-1 - ko) * roww;
                v = ((device const uint4*)k)[c8];
            }
            ((threadgroup uint4*)kt)[it] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            auto cS = mmS.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
            mmS.run(tQ, tK, cS);
            cS.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const float s0 = c0 < nk ? ss[r * B + c0] * scale : -INFINITY;
            const float s1 = c0 + 1 < nk ? ss[r * B + c0 + 1] * scale : -INFINITY;
            float mx = max(s0, s1);
            mx = max(mx, simd_shuffle_xor(mx, 4));
            mx = max(mx, simd_shuffle_xor(mx, 2));
            mx = max(mx, simd_shuffle_xor(mx, 1));
            const float mold = sm[r];
            const float mn = max(mold, mx);
            const float e0 = c0 < nk ? exp(s0 - mn) : 0.f;
            const float e1 = c0 + 1 < nk ? exp(s1 - mn) : 0.f;
            float ps = e0 + e1;
            ps += simd_shuffle_xor(ps, 4);
            ps += simd_shuffle_xor(ps, 2);
            ps += simd_shuffle_xor(ps, 1);
            const half h0v = half(e0), h1v = half(e1);
            ph[r * B + c0] = h0v; ph[r * B + c0 + 1] = h1v;
            pl[r * B + c0] = half(e0 - float(h0v)); pl[r * B + c0 + 1] = half(e1 - float(h1v));
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if ((tid & 7) == 0) {
                const float c = exp(mold - mn);
                sm[r] = mn; sl[r] = sl[r] * c + ps; sc[r] = c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto id = cO.get_multidimensional_index(i);
                cO[i] *= sc[id[1]];
            }
        }
        mmO.run(tPh, tK, cO);
        mmO.run(tPl, tK, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto id = cO.get_multidimensional_index(i);
            cO[i] /= sl[id[1]];
        }
    }
    device float* ot = out + ((ulong)t * nh + h0) * HD;
    auto tO = tensor(ot, dextents<int32_t, 2>(HD, M), array<int, 2>({1, HD}));
    cO.store(tO);
    threadgroup_barrier(mem_flags::mem_device);
    for (int i = tid; i < M * (nrot / 2); i += 256) {
        const int hh = i / (nrot / 2), p = i % (nrot / 2);
        device float* o = ot + hh * HD + nope + 2 * p;
        const float2 c = cs[p];
        const float x0 = o[0], x1 = o[1];
        o[0] = x0 * c.x + x1 * c.y; o[1] = -x0 * c.y + x1 * c.x;
    }
}
"#;
struct Part {
    id: &'static str,
    ord: u32,
    text: &'static str,
}
impl konyok_core::Plugin for Part {
    fn id(&self) -> &'static str {
        self.id
    }
}
impl MslPart for Part {
    fn flavor(&self) -> &'static str {
        "ds"
    }
    fn ord(&self) -> u32 {
        self.ord
    }
    fn src(&self, _f: &LibFmts) -> String {
        self.text.to_string()
    }
}
static ATTN_MMA_PART: Part = Part {
    id: "ds_attn_mma:2504",
    ord: 2504,
    text: ATTN_MMA,
};
konyok_core::register!(MslRegistry, ATTN_MMA_PART);