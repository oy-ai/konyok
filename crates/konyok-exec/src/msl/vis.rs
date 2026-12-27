// SPDX-License-Identifier: Apache-2.0

//! V10a (W3, T-L): MSL moved verbatim from the old engine ( §3.3). One
//! [`MslPart`] per cited range, id `vis:<ord>`, `ord` = the range's first line at `4c1df10`.
//! A range runs to the line before the next part's first line (the next kernel's lead comment
//! included), so the graph parts of a flavor, by `ord`, rebuild its `GRAPH` string exactly.

use crate::plan::{LibFmts, MslPart, MslRegistry};

/// `ds:vision/msl.rs:11–283` (`SRC`, compiled on its own).
const S11: &str = r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

static inline float v_tg_sum(float v, threadgroup float* sh, ushort tid) {
    v = simd_sum(v);
    if ((tid & 31) == 0) { sh[tid >> 5] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.f;
    for (ushort j = 0; j < 8; j++) { t += sh[j]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

kernel void v_im2col(device const float* img [[buffer(0)]], device half* a [[buffer(1)]], constant ulong* info [[buffer(2)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int w = (int)info[0], npx = (int)info[1], kp = (int)info[2], ps = (int)info[3];
    const int t = (int)tg.y, i = (int)tg.x * 256 + tid;
    if (i >= kp) { return; }
    const int pp = ps * ps;
    float v = 0.f;
    if (i < 3 * pp) {
        const int c = i / pp, ky = (i % pp) / ps, kx = i % ps;
        const int py = t / npx, px = t % npx;
        v = img[((ulong)(py * ps + ky) * w + (px * ps + kx)) * 3 + c];
    }
    a[(ulong)t * kp + i] = (half)v;
}
[[max_total_threads_per_threadgroup(128)]] kernel void v_gemm(
    device const half* w [[buffer(0)]], device const half* x [[buffer(1)]], device float* out [[buffer(2)]],
    device const float* bias [[buffer(3)]], device const float* res [[buffer(4)]], constant ulong* info [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    const int K = (int)info[0], N = (int)info[1], R = (int)info[2];
    const uint flags = (uint)info[3];
    const int r0 = (int)tg.y * 64, t0 = (int)tg.x * 64;
    auto tX = tensor((device half*)x + (ulong)t0 * K, dextents<int32_t, 2>(K, N - t0), array<int, 2>({1, K}));
    auto tW = tensor((device half*)w + (ulong)r0 * K, dextents<int32_t, 2>(K, R - r0), array<int, 2>({1, K}));
    matmul2d<matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false,
             matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    mm.run(tX, tW, cT);
    if (flags != 0) {
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto id = cT.get_multidimensional_index(i);
                const int r = r0 + id[0], t = t0 + id[1];
                if (r < R && t < N) {
                    float v = cT[i];
                    if (flags & 1u) { v += bias[r]; }
                    if (flags & 2u) { v += res[(ulong)t * R + r]; }
                    cT[i] = v;
                }
            }
        }
    }
    auto tD = tensor(out, dextents<int32_t, 2>(R, N), array<int, 2>({1, R}));
    cT.store(tD.slice(r0, t0));
}
kernel void v_rms(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device void* y [[buffer(2)]],
                  constant ulong* info [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int n = (int)info[0];
    const float eps = as_type<float>((uint)info[1]);
    const bool hy = info[2] != 0;
    device const float4* xv = (device const float4*)(x + (ulong)tg.x * n);
    threadgroup float sh[8];
    float ss = 0.f;
    for (int i = tid; i < n / 4; i += 256) { const float4 a = xv[i]; ss += dot(a, a); }
    ss = v_tg_sum(ss, sh, tid);
    const float sc = 1.0f / sqrt(ss / (float)n + eps);
    device const float4* wv = (device const float4*)w;
    if (hy) {
        device half4* yv = (device half4*)((device half*)y + (ulong)tg.x * n);
        for (int i = tid; i < n / 4; i += 256) { yv[i] = half4((xv[i] * sc) * wv[i]); }
    } else {
        device float4* yv = (device float4*)((device float*)y + (ulong)tg.x * n);
        for (int i = tid; i < n / 4; i += 256) { yv[i] = (xv[i] * sc) * wv[i]; }
    }
}
kernel void v_rope(device float* qkv [[buffer(0)]], device half* kh [[buffer(1)]], device half* vh [[buffer(2)]],
                   constant ulong* info [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort i [[thread_index_in_threadgroup]]) {
    const int D = (int)info[0], npx = (int)info[1];
    const float base = as_type<float>((uint)info[2]);
    const int t = (int)tg.x, h = (int)tg.y;
    const float inv_ndims = -1.f / 32.f;
    float p, tb;
    if (i < 16) { p = (float)i; tb = (float)(t / npx); } else { p = (float)i - 16.f; tb = (float)(t % npx); }
    const float theta = tb * pow(base, 2.0f * inv_ndims * p);
    const float c = cos(theta), s = sin(theta);
    device float* row = qkv + (ulong)t * 3 * D;
    device float* q = row + h * 64;
    device float* k = row + D + h * 64;
    device const float* v = row + 2 * D + h * 64;
    const float q0 = q[i], q1 = q[i + 32];
    q[i] = q0 * c - q1 * s;
    q[i + 32] = q0 * s + q1 * c;
    const float k0 = k[i], k1 = k[i + 32];
    device half* ko = kh + (ulong)t * D + h * 64;
    ko[i] = (half)(k0 * c - k1 * s);
    ko[i + 32] = (half)(k0 * s + k1 * c);
    device half* vo = vh + (ulong)t * D + h * 64;
    vo[i] = (half)v[i];
    vo[i + 32] = (half)v[i + 32];
}
constant short FQ = 32;
constant short FC = 64;
constant short FNSG = 8;
constant short FDK = 64;
[[max_total_threads_per_threadgroup(256)]] kernel void v_attn(
    device const float* qkv [[buffer(0)]], device const half* kh [[buffer(1)]], device const half* vh [[buffer(2)]],
    device float* out [[buffer(3)]], constant ulong* info [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NW = 32;
    constexpr short NT = NW * FNSG;
    constexpr short NQ = FQ / FNSG;
    constexpr short NC = FC / NW;
    const int P = (int)info[0], D = (int)info[1];
    const float scale = as_type<float>((uint)info[2]);
    const int iq2 = tgpig[1];
    const int iq1 = tgpig[0] * FQ;
    const short tiitg = sgitg * NW + tiisg;
    threadgroup half sq[FQ * FDK];
    threadgroup float ss[FQ * FC];
    threadgroup half sp[FQ * FC];
    threadgroup float sr[FQ];
    threadgroup int sf[1];
    for (int i = tiitg; i < FQ * FDK / 4; i += NT) {
        const int j = i / (FDK / 4);
        float4 q4 = 0.0f;
        if (iq1 + j < P) {
            q4 = ((device const float4*)(qkv + (ulong)(iq1 + j) * 3 * D + iq2 * FDK))[i % (FDK / 4)];
        }
        ((threadgroup half4*)sq)[i] = (half4)(q4 * scale);
    }
    float M[NQ];
    float S[NQ];
    for (short jj = 0; jj < NQ; ++jj) { M[jj] = -FLT_MAX / 2; S[jj] = 0.0f; }
    device const half* k = kh + iq2 * FDK;
    device const half* v = vh + iq2 * FDK;
    auto tq = tensor(sq, dextents<int32_t, 2>(FDK, FQ));
    auto ts = tensor(ss, dextents<int32_t, 2>(FC, FQ));
    auto tp = tensor(sp, dextents<int32_t, 2>(FC, FQ));
    matmul2d<matmul2d_descriptor(FQ, FC, FDK, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<FNSG>> mm_qk;
    matmul2d<matmul2d_descriptor(FQ, FDK, FC, false, false, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<FNSG>> mm_pv;
    auto tv0 = tensor((device half*)v, dextents<int32_t, 2>(FDK, FC), array<int, 2>({1, D}));
    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
    for (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) { co[i] = 0.0f; }
    }
    if (tiitg == 0) { sf[0] = 0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int ic0 = 0, ic = 0; ic < P; ++ic0, ic += FC) {
        {
            auto tk = tensor((device half*)(k + (ulong)ic * D), dextents<int32_t, 2>(FDK, FC), array<int, 2>({1, D}));
            mm_qk.run(tq, tk, ts);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short jj = 0; jj < NQ; ++jj) {
            const short j = jj * FNSG + sgitg;
            float s[NC];
            for (short ii = 0; ii < NC; ++ii) {
                s[ii] = ss[j * FC + ii * NW + tiisg];
                if (ic + ii * NW + tiisg >= P) { s[ii] = -INFINITY; }
            }
            float m = M[jj];
            for (short ii = 0; ii < NC; ++ii) { m = max(m, s[ii]); }
            m = simd_max(m);
            float ms = 1.0f;
            if (m > M[jj] + 8.0f) {
                ms = exp(M[jj] - m);
                M[jj] = m;
                if (tiisg == 0) { sf[0] = ic0 + 1; }
            }
            float sum = 0.0f;
            for (short ii = 0; ii < NC; ++ii) {
                const half p = (half)exp(s[ii] - M[jj]);
                sp[j * FC + ii * NW + tiisg] = p;
                sum += (float)p;
            }
            S[jj] = S[jj] * ms + simd_sum(sum);
            if (tiisg == 0) { sr[j] = ms; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sf[0] == ic0 + 1) {
            for (short i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) { co[i] *= sr[co.get_multidimensional_index(i)[1]]; }
            }
        }
        {
            auto tv = tensor((device half*)(v + (ulong)ic * D), dextents<int32_t, 2>(FDK, FC), array<int, 2>({1, D}));
            mm_pv.run(tp, tv, co);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (short jj = 0; jj < NQ; ++jj) {
        const short j = jj * FNSG + sgitg;
        if (tiisg == 0) { sr[j] = S[jj] == 0.0f ? 0.0f : 1.0f / S[jj]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) { co[i] *= sr[co.get_multidimensional_index(i)[1]]; }
    }
    device float* pdst = out + (ulong)iq1 * D + iq2 * FDK;
    auto td = tensor(pdst, dextents<int32_t, 2>(FDK, P - iq1), array<int, 2>({1, D}));
    co.store(td);
}
kernel void v_to_half(device const float* x [[buffer(0)]], device half* y [[buffer(1)]], constant ulong* info [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
    if (gid < info[0]) { y[gid] = (half)x[gid]; }
}
kernel void v_swiglu(device const float* g [[buffer(0)]], device const float* u [[buffer(1)]], device half* y [[buffer(2)]],
                     constant ulong* info [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= info[0]) { return; }
    const float a = g[gid];
    y[gid] = (half)(a / (1.0f + exp(-a)) * u[gid]);
}
kernel void v_gelu_erf(device const float* x [[buffer(0)]], device half* y [[buffer(1)]], constant ulong* info [[buffer(2)]],
                       uint gid [[thread_position_in_grid]]) {
    if (gid >= info[0]) { return; }
    const float v = x[gid];
    float z = v * 0.70710678118654752440084436210484f;
    const float sg = sign(z);
    z = fabs(z);
    const float t = 1.0f / (1.0f + 0.3275911f * z);
    const float e = 1.0f - (((((1.061405429f * t + -1.453152027f) * t) + 1.421413741f) * t + -0.284496736f) * t + 0.254829592f) * t * exp(-z * z);
    y[gid] = (half)(0.5f * v * (1.0f + sg * e));
}
kernel void v_merge(device const float* x [[buffer(0)]], device half* a [[buffer(1)]], constant ulong* info [[buffer(2)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int D = (int)info[0], npx = (int)info[1], npy = (int)info[2], cw = (int)info[3];
    const int cell = (int)tg.y, i = (int)tg.x * 256 + tid;
    if (i >= 9 * D) { return; }
    const int c = i / 9, k = i % 9;
    const int py = (cell / cw) * 3 + k / 3, px = (cell % cw) * 3 + k % 3;
    float v = 0.f;
    if (py < npy && px < npx) { v = x[((ulong)py * npx + px) * D + c]; }
    a[(ulong)cell * 9 * D + i] = (half)v;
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
        "vis"
    }
    fn ord(&self) -> u32 {
        self.ord
    }
    fn src(&self, _f: &LibFmts) -> String {
        self.text.to_string()
    }
}
static P11: Part = Part {
    id: "vis:11",
    ord: 11,
    text: S11,
};
konyok_core::register!(MslRegistry, P11);