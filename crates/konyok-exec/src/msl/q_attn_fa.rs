// SPDX-License-Identifier: Apache-2.0

//! L-q-12 (W3, T-L): MSL moved verbatim from the old engine ( §3.3). One
//! [`MslPart`] per cited range, id `q_attn_fa:<ord>`, `ord` = the range's first line at `4c1df10`.
//! A range runs to the line before the next part's first line (the next kernel's lead comment
//! included), so the graph parts of a flavor, by `ord`, rebuild its `GRAPH` string exactly.

use crate::plan::{LibFmts, MslPart, MslRegistry};

/// `q:metal/msl.rs` `ATTN_FA` (compiled on its own by `attn_fa_src`).
const S2054: &str = r#"
[[max_total_threads_per_threadgroup(256)]] kernel void q_attn_fa(
    device const half* qh [[buffer(0)]], device const half* kc [[buffer(1)]], device const half* vc [[buffer(2)]],
    device const float* qf [[buffer(3)]], device float* out [[buffer(4)]], device const uchar* keep [[buffer(5)]], constant ulong* info [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int M = 64;
    constexpr int B = 16;
    constexpr int HD = 256;
    const int T = (int)info[0]; const int nh = (int)info[1]; const int nkv = (int)info[2]; const int p0 = (int)info[3];
    const float scale = as_type<float>((uint)info[4]);
    const int t0 = (int)tg.x * M; const int h = (int)tg.y; const int hk = h / (nh / nkv);
    const int mrows = min(M, T - t0);
    alignas(16) threadgroup half kt[B * HD];
    alignas(16) threadgroup half vt[B * HD];
    alignas(16) threadgroup float ss[M * B];
    alignas(16) threadgroup half ph[M * B];
    alignas(16) threadgroup half pl[M * B];
    threadgroup float sm[M], sl[M], sc[M];
    if (tid < M) { sm[tid] = -INFINITY; sl[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong rs = (ulong)nh * HD;
    auto tQ = tensor((device half*)qh + ((ulong)t0 * nh + h) * HD, dextents<int32_t, 2>(HD, M), array<int, 2>({1, (int)rs}));
    auto tK = tensor((threadgroup half*)kt, dextents<int32_t, 2>(HD, B), array<int, 2>({1, HD}));
    auto tV = tensor((threadgroup half*)vt, dextents<int32_t, 2>(HD, B), array<int, 2>({1, HD}));
    auto tS = tensor((threadgroup float*)ss, dextents<int32_t, 2>(B, M), array<int, 2>({1, B}));
    auto tPh = tensor((threadgroup half*)ph, dextents<int32_t, 2>(B, M), array<int, 2>({1, B}));
    auto tPl = tensor((threadgroup half*)pl, dextents<int32_t, 2>(B, M), array<int, 2>({1, B}));
    matmul2d<matmul2d_descriptor(M, B, HD, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<8>> mmS;
    matmul2d<matmul2d_descriptor(M, HD, B, false, false, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<8>> mmO;
    auto cO = mmO.template get_destination_cooperative_tensor<decltype(tPh), decltype(tV), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) { cO[i] = 0.0f; }
    }
    const int r = tid >> 2;
    const int c0 = (tid & 3) * 4;
    const int qpos = p0 + t0 + r;
    const int nkeys = p0 + t0 + mrows;
    const bool sel = info[5] != 0; const int kp = (int)info[6];
    device const uchar* krow = keep + (ulong)min(t0 + r, T - 1) * info[7];
    const int full = sel ? ((qpos + 1) / kp) * kp : 0;
    for (int j0 = 0; j0 < nkeys; j0 += B) {
        const int nk = min(B, nkeys - j0);
        for (int it = tid; it < B * HD / 8; it += 256) {
            const int kj = it / (HD / 8), c8 = it % (HD / 8);
            uint4 kv = uint4(0), vv = uint4(0);
            if (kj < nk) {
                const ulong o = ((ulong)(j0 + kj) * nkv + hk) * HD;
                kv = ((device const uint4*)(kc + o))[c8];
                vv = ((device const uint4*)(vc + o))[c8];
            }
            ((threadgroup uint4*)kt)[it] = kv;
            ((threadgroup uint4*)vt)[it] = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            auto cS = mmS.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
            mmS.run(tQ, tK, cS);
            cS.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            float sv[4];
            float mx = -INFINITY;
            for (int q = 0; q < 4; q++) {
                const int j = j0 + c0 + q;
                const bool vis = c0 + q < nk && j <= qpos && (j >= full || krow[j / kp] != 0);
                sv[q] = vis ? ss[r * B + c0 + q] * scale : -INFINITY;
                mx = max(mx, sv[q]);
            }
            mx = max(mx, simd_shuffle_xor(mx, 2));
            mx = max(mx, simd_shuffle_xor(mx, 1));
            const float mold = sm[r];
            const float mn = max(mold, mx);
            float ps = 0.f;
            for (int q = 0; q < 4; q++) {
                const float e = sv[q] == -INFINITY ? 0.f : exp(sv[q] - mn);
                ps += e;
                const half hv = half(e);
                ph[r * B + c0 + q] = hv;
                pl[r * B + c0 + q] = half(e - float(hv));
            }
            ps += simd_shuffle_xor(ps, 2);
            ps += simd_shuffle_xor(ps, 1);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if ((tid & 3) == 0) {
                const float c = mn == -INFINITY ? 1.0f : exp(mold - mn);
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
        mmO.run(tPh, tV, cO);
        if (info[8] != 0) { mmO.run(tPl, tV, cO); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto id = cO.get_multidimensional_index(i);
            const float l = sl[id[1]];
            cO[i] = l > 0.f ? cO[i] / l : 0.f;
        }
    }
    device float* ot = out + ((ulong)t0 * nh + h) * HD;
    auto tO = tensor(ot, dextents<int32_t, 2>(HD, mrows), array<int, 2>({1, (int)rs}));
    cO.store(tO);
    threadgroup_barrier(mem_flags::mem_device);
    for (int i = tid; i < mrows * HD; i += 256) {
        const int rr = i / HD, d = i % HD;
        const ulong t = (ulong)(t0 + rr);
        device float* o = out + (t * nh + h) * HD + d;
        *o = *o * q_sigmoid(qf[(t * nh + h) * 2 * HD + HD + d]);
    }
}
template<int BK>
static inline void q_attn_fa2_body(
    device const half* qh, device const half* kc, device const half* vc, device const float* qf, device float* out,
    device const uchar* keep, constant ulong* info, uint3 tg, ushort tid,
    threadgroup float* ss, threadgroup half* ph, threadgroup float* sm, threadgroup float* sl, threadgroup float* sc) {
    constexpr int M = 64;
    constexpr int HD = 256;
    constexpr int KPT = BK / 4;
    const int T = (int)info[0]; const int nh = (int)info[1]; const int nkv = (int)info[2]; const int p0 = (int)info[3];
    const float scale = as_type<float>((uint)info[4]);
    const int t0 = (int)tg.x * M; const int h = (int)tg.y; const int hk = h / (nh / nkv);
    const int mrows = min(M, T - t0);
    if (tid < M) { sm[tid] = -INFINITY; sl[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong rs = (ulong)nh * HD;
    const int ks = nkv * HD;
    auto tQ = tensor((device half*)qh + ((ulong)t0 * nh + h) * HD, dextents<int32_t, 2>(HD, M), array<int, 2>({1, (int)rs}));
    auto tS = tensor((threadgroup float*)ss, dextents<int32_t, 2>(BK, M), array<int, 2>({1, BK}));
    auto tPh = tensor((threadgroup half*)ph, dextents<int32_t, 2>(BK, M), array<int, 2>({1, BK}));
    matmul2d<matmul2d_descriptor(M, BK, HD, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<8>> mmS;
    matmul2d<matmul2d_descriptor(M, HD, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<8>> mmO;
    auto tV0 = tensor((device half*)vc + hk * HD, dextents<int32_t, 2>(HD, BK), array<int, 2>({1, ks}));
    auto cO = mmO.template get_destination_cooperative_tensor<decltype(tPh), decltype(tV0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) { cO[i] = 0.0f; }
    }
    const int r = tid >> 2;
    const int c0 = (tid & 3) * KPT;
    const int qpos = p0 + t0 + r;
    const int nkeys = p0 + t0 + mrows;
    const bool sel = info[5] != 0; const int kp = (int)info[6];
    device const uchar* krow = keep + (ulong)min(t0 + r, T - 1) * info[7];
    const int full = sel ? ((qpos + 1) / kp) * kp : 0;
    for (int j0 = 0; j0 < nkeys; j0 += BK) {
        const int nk = min(BK, nkeys - j0);
        auto tK = tensor((device half*)kc + ((ulong)j0 * nkv + hk) * HD, dextents<int32_t, 2>(HD, nk), array<int, 2>({1, ks}));
        auto tV = tensor((device half*)vc + ((ulong)j0 * nkv + hk) * HD, dextents<int32_t, 2>(HD, nk), array<int, 2>({1, ks}));
        {
            auto cS = mmS.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
            mmS.run(tQ, tK, cS);
            cS.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            float sv[KPT];
            float mx = -INFINITY;
            for (int q = 0; q < KPT; q++) {
                const int j = j0 + c0 + q;
                const bool vis = c0 + q < nk && j <= qpos && (j >= full || krow[j / kp] != 0);
                sv[q] = vis ? ss[r * BK + c0 + q] * scale : -INFINITY;
                mx = max(mx, sv[q]);
            }
            mx = max(mx, simd_shuffle_xor(mx, 2));
            mx = max(mx, simd_shuffle_xor(mx, 1));
            const float mold = sm[r];
            const float mn = max(mold, mx);
            float ps = 0.f;
            for (int q = 0; q < KPT; q++) {
                const float e = sv[q] == -INFINITY ? 0.f : exp(sv[q] - mn);
                ps += e;
                ph[r * BK + c0 + q] = half(e);
            }
            ps += simd_shuffle_xor(ps, 2);
            ps += simd_shuffle_xor(ps, 1);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if ((tid & 3) == 0) {
                const float c = mn == -INFINITY ? 1.0f : exp(mold - mn);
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
        mmO.run(tPh, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto id = cO.get_multidimensional_index(i);
            const float l = sl[id[1]];
            cO[i] = l > 0.f ? cO[i] / l : 0.f;
        }
    }
    device float* ot = out + ((ulong)t0 * nh + h) * HD;
    auto tO = tensor(ot, dextents<int32_t, 2>(HD, mrows), array<int, 2>({1, (int)rs}));
    cO.store(tO);
    threadgroup_barrier(mem_flags::mem_device);
    for (int i = tid; i < mrows * HD; i += 256) {
        const int rr = i / HD, d = i % HD;
        const ulong t = (ulong)(t0 + rr);
        device float* o = out + (t * nh + h) * HD + d;
        *o = *o * q_sigmoid(qf[(t * nh + h) * 2 * HD + HD + d]);
    }
}
[[max_total_threads_per_threadgroup(256)]] kernel void q_attn_fa2_32(
    device const half* qh [[buffer(0)]], device const half* kc [[buffer(1)]], device const half* vc [[buffer(2)]],
    device const float* qf [[buffer(3)]], device float* out [[buffer(4)]], device const uchar* keep [[buffer(5)]], constant ulong* info [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup float ss[64 * 32];
    alignas(16) threadgroup half ph[64 * 32];
    threadgroup float sm[64], sl[64], sc[64];
    q_attn_fa2_body<32>(qh, kc, vc, qf, out, keep, info, tg, tid, ss, ph, sm, sl, sc);
}
[[max_total_threads_per_threadgroup(256)]] kernel void q_attn_fa2_64(
    device const half* qh [[buffer(0)]], device const half* kc [[buffer(1)]], device const half* vc [[buffer(2)]],
    device const float* qf [[buffer(3)]], device float* out [[buffer(4)]], device const uchar* keep [[buffer(5)]], constant ulong* info [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup float ss[64 * 64];
    alignas(16) threadgroup half ph[64 * 64];
    threadgroup float sm[64], sl[64], sc[64];
    q_attn_fa2_body<64>(qh, kc, vc, qf, out, keep, info, tg, tid, ss, ph, sm, sl, sc);
}
"#;
/// `q:metal/msl.rs` `ATTN_FA_SG` (`@m 2228–2372`).
const S2228: &str = r#"
[[max_total_threads_per_threadgroup(256)]] kernel void q_attn_fa_sg(
    device const half* qh [[buffer(0)]], device const half* kc [[buffer(1)]], device const half* vc [[buffer(2)]],
    device const float* qf [[buffer(3)]], device float* out [[buffer(4)]], device const uchar* keep [[buffer(5)]], constant ulong* info [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort sgi [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int M = 32;
    constexpr int B = 32;
    constexpr int HD = 256;
    const int T = (int)info[0]; const int nh = (int)info[1]; const int nkv = (int)info[2]; const int p0 = (int)info[3];
    const float scale = as_type<float>((uint)info[4]);
    const int t0 = (int)tg.x * M; const int h = (int)tg.y; const int hk = h / (nh / nkv);
    const int mrows = min(M, T - t0);
    alignas(16) threadgroup float ss[M * B];
    alignas(16) threadgroup half ph[M * B];
    alignas(16) threadgroup float dg[4 * 64];
    threadgroup float sm[M], sl[M], sc[M];
    if (tid < M) { sm[tid] = -INFINITY; sl[tid] = 0.0f; }
    const ulong rs = (ulong)nh * HD;
    const ulong ks = (ulong)nkv * HD;
    const int rg = (int)sgi % 4;
    const int hh = (int)sgi / 4;
    device const half* qb = qh + ((ulong)(t0 + rg * 8) * nh + h) * HD;
    device const half* kb = kc + (ulong)hk * HD;
    device const half* vb = vc + (ulong)hk * HD + hh * 128;
    simdgroup_float8x8 O[16];
    #pragma unroll
    for (int c = 0; c < 16; c++) { O[c] = make_filled_simdgroup_matrix<float, 8>(0.0f); }
    const int r = tid >> 3;
    const int c0 = (tid & 7) * 4;
    const int qpos = p0 + t0 + r;
    const int nkeys = p0 + t0 + mrows;
    const bool sel = info[5] != 0; const int kp = (int)info[6];
    device const uchar* krow = keep + (ulong)min(t0 + r, T - 1) * info[7];
    const int full = sel ? ((qpos + 1) / kp) * kp : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j0 = 0; j0 < nkeys; j0 += B) {
        {
            simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
            simdgroup_float8x8 S1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
            device const half* k0p = kb + (ulong)(j0 + hh * 16) * ks;
            #pragma unroll(4)
            for (int d = 0; d < HD; d += 8) {
                simdgroup_half8x8 Qf, K0, K1;
                simdgroup_load(Qf, qb + d, rs);
                simdgroup_load(K0, k0p + d, ks, ulong2(0, 0), true);
                simdgroup_load(K1, k0p + 8 * ks + d, ks, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S0, Qf, K0, S0);
                simdgroup_multiply_accumulate(S1, Qf, K1, S1);
            }
            simdgroup_store(S0, ss + rg * 8 * B + hh * 16, B);
            simdgroup_store(S1, ss + rg * 8 * B + hh * 16 + 8, B);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const int nk = min(B, nkeys - j0);
            float sv[4];
            float mx = -INFINITY;
            for (int q = 0; q < 4; q++) {
                const int j = j0 + c0 + q;
                const bool vis = r < mrows && c0 + q < nk && j <= qpos && (j >= full || krow[j / kp] != 0);
                sv[q] = vis ? ss[r * B + c0 + q] * scale : -INFINITY;
                mx = max(mx, sv[q]);
            }
            mx = max(mx, simd_shuffle_xor(mx, 4));
            mx = max(mx, simd_shuffle_xor(mx, 2));
            mx = max(mx, simd_shuffle_xor(mx, 1));
            const float mold = sm[r];
            const float mn = max(mold, mx);
            float ps = 0.f;
            for (int q = 0; q < 4; q++) {
                const float e = sv[q] == -INFINITY ? 0.f : exp(sv[q] - mn);
                ps += e;
                ph[r * B + c0 + q] = half(e);
            }
            ps += simd_shuffle_xor(ps, 4);
            ps += simd_shuffle_xor(ps, 2);
            ps += simd_shuffle_xor(ps, 1);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if ((tid & 7) == 0) {
                const float c = mn == -INFINITY ? 1.0f : exp(mold - mn);
                sm[r] = mn; sl[r] = sl[r] * c + ps; sc[r] = c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const int g = tid / 64, e = tid % 64;
            dg[tid] = (e / 8 == e % 8) ? sc[g * 8 + e / 8] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            simdgroup_float8x8 D;
            simdgroup_load(D, dg + rg * 64, 8);
            #pragma unroll
            for (int c = 0; c < 16; c++) { simdgroup_multiply(O[c], D, O[c]); }
            #pragma unroll
            for (int jj = 0; jj < B; jj += 8) {
                simdgroup_half8x8 P;
                simdgroup_load(P, ph + rg * 8 * B + jj, B);
                device const half* vr = vb + (ulong)(j0 + jj) * ks;
                #pragma unroll
                for (int c = 0; c < 16; c++) {
                    simdgroup_half8x8 V;
                    simdgroup_load(V, vr + 8 * c, ks);
                    simdgroup_multiply_accumulate(O[c], P, V, O[c]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    {
        const int g = tid / 64, e = tid % 64;
        const float l = sl[g * 8 + e / 8];
        dg[tid] = (e / 8 == e % 8) ? (l > 0.f ? 1.0f / l : 0.0f) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 D;
    simdgroup_load(D, dg + rg * 64, 8);
    device float* ob = out + ((ulong)(t0 + rg * 8) * nh + h) * HD + hh * 128;
    const bool whole = rg * 8 + 8 <= mrows;
    threadgroup float* scs = ss + (int)sgi * 64;
    for (int c = 0; c < 16; c++) {
        simdgroup_multiply(O[c], D, O[c]);
        if (whole) {
            simdgroup_store(O[c], ob + 8 * c, rs);
        } else {
            simdgroup_store(O[c], scs, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = lane; i < 64; i += 32) {
                const int rr = i / 8;
                if (rg * 8 + rr < mrows) { ob[(ulong)rr * rs + 8 * c + i % 8] = scs[i]; }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (int i = tid; i < mrows * HD; i += 256) {
        const int rr = i / HD, d = i % HD;
        const ulong t = (ulong)(t0 + rr);
        device float* o = out + (t * nh + h) * HD + d;
        *o = *o * q_sigmoid(qf[(t * nh + h) * 2 * HD + HD + d]);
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
        "q"
    }
    fn ord(&self) -> u32 {
        self.ord
    }
    fn src(&self, _f: &LibFmts) -> String {
        self.text.to_string()
    }
}
static P2054: Part = Part {
    id: "q_attn_fa:2054",
    ord: 2054,
    text: S2054,
};
konyok_core::register!(MslRegistry, P2054);
static P2228: Part = Part {
    id: "q_attn_fa:2228",
    ord: 2228,
    text: S2228,
};
konyok_core::register!(MslRegistry, P2228);