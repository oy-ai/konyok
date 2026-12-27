// SPDX-License-Identifier: Apache-2.0

//! L-q-08 (W3, T-L): MSL moved verbatim from the old engine ( §3.3). One
//! [`MslPart`] per cited range, id `q_idx:<ord>`, `ord` = the range's first line at `4c1df10`.
//! A range runs to the line before the next part's first line (the next kernel's lead comment
//! included), so the graph parts of a flavor, by `ord`, rebuild its `GRAPH` string exactly.

use crate::plan::{LibFmts, MslPart, MslRegistry};

/// `q:metal/msl.rs` `GRAPH` from line 1518 (at `4c1df10`; lines 1626–1810 of the current plugin file).
const S1518: &str = r#"kernel void q_idx_store(device const float* ik [[buffer(0)]], device float* ikr [[buffer(1)]], constant ulong* info [[buffer(2)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const ulong D = info[1]; const ulong t = tg.x;
    for (ulong i = tid; i < D; i += 128) { ikr[(info[0] + t) * D + i] = ik[t * D + i]; }
}

static inline float q_rope128(threadgroup float* xs, int tid, float pos, int nrot, float base) {
    const int half_rot = nrot / 2;
    float v = xs[tid];
    if (tid < nrot) {
        const int i = tid < half_rot ? tid : tid - half_rot;
        const float theta = pos * pow(base, -2.0f * (float)i / (float)nrot);
        const float c = cos(theta), s = sin(theta);
        const float x0 = xs[i], x1 = xs[i + half_rot];
        v = tid < half_rot ? x0 * c - x1 * s : x0 * s + x1 * c;
    }
    return v;
}
kernel void q_idx_pool(device const float* ikr [[buffer(0)]], device const float* kn [[buffer(1)]], device float* pk [[buffer(2)]],
                       constant ulong* info [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float xs[256];
    threadgroup float red[8];
    const ulong j = info[0] + tg.x; const int kp = (int)info[1]; const int D = (int)info[2];
    const float eps = as_type<float>((uint)info[3]); const int nrot = (int)info[4]; const float base = as_type<float>((uint)info[5]);
    float v = ikr[(j * kp) * D + tid];
    for (int k = 1; k < kp; k++) { v += ikr[(j * kp + k) * D + tid]; }
    v *= 1.0f / (float)kp;
    const float ss = simd_sum(v * v);
    if (lane == 0) { red[sg] = ss; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rs = 0.f;
    for (int i = 0; i < D / 32; i++) { rs += red[i]; }
    const float sc = 1.0f / sqrt(rs / (float)D + eps);
    xs[tid] = (v * sc) * kn[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pk[j * D + tid] = q_rope128(xs, tid, (float)(j * kp), nrot, base);
}
kernel void q_idx_q(device const float* iq [[buffer(0)]], device const float* qn [[buffer(1)]], device float* qo [[buffer(2)]],
                    constant ulong* info [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float xs[256];
    threadgroup float red[8];
    const int nhi = (int)info[0]; const int D = (int)info[1]; const float eps = as_type<float>((uint)info[2]);
    const int nrot = (int)info[3]; const float base = as_type<float>((uint)info[4]);
    const ulong t = tg.y; const int h = (int)tg.x;
    const ulong o = (t * nhi + h) * D + tid;
    const float v = iq[o];
    const float ss = simd_sum(v * v);
    if (lane == 0) { red[sg] = ss; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rs = 0.f;
    for (int i = 0; i < D / 32; i++) { rs += red[i]; }
    const float sc = 1.0f / sqrt(rs / (float)D + eps);
    xs[tid] = (v * sc) * qn[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qo[o] = q_rope128(xs, tid, (float)(info[5] + t), nrot, base);
}
kernel void q_idx_score(device const float* qi [[buffer(0)]], device const float* pk [[buffer(1)]], device float* score [[buffer(2)]],
                        constant ulong* info [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 qs[1024];
    const int nhi = (int)info[0]; const int D = (int)info[1]; const int kp = (int)info[2];
    const ulong t = tg.y; const int pos = (int)(info[3] + t); const int nmax = (int)info[4];
    const float scale = as_type<float>((uint)info[5]);
    for (int i = tid; i < nhi * D / 4; i += 256) { qs[i] = ((device const float4*)(qi + t * (ulong)(nhi * D)))[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int j = (int)tg.x * 256 + tid;
    const int nv = (pos + 1) / kp;
    if (j >= nmax) { return; }
    float sc = -INFINITY;
    if (j < nv) {
        device const float4* k4 = (device const float4*)(pk + (ulong)j * D);
        sc = 0.f;
        for (int h = 0; h < nhi; h++) {
            float d = 0.f;
            for (int i = 0; i < D / 4; i++) { d += dot(qs[h * (D / 4) + i], k4[i]); }
            sc += max(d, 0.f);
        }
        sc *= scale;
    }
    score[t * (ulong)nmax + j] = sc;
}
static inline uint q_fkey(float f) { const uint u = as_type<uint>(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
kernel void q_topk_keep(device const float* score [[buffer(0)]], device uchar* keep [[buffer(1)]],
                        constant ulong* info [[buffer(2)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int K = (int)info[0]; const int p0 = (int)info[1]; const int kp = (int)info[2]; const int nmax = (int)info[3];
    const int t = (int)tg.x; const int nv = (p0 + t + 1) / kp;
    device uchar* out = keep + (ulong)t * nmax;
    if (nv <= K) {
        for (int j = tid; j < nmax; j += 1024) { out[j] = j < nv ? 1 : 0; }
        return;
    }
    device const float* sc = score + (ulong)t * nmax;
    const ushort lane = tid & 31, sg = tid >> 5;
    threadgroup uint hist[8 * 256];
    threadgroup uint red[64];
    threadgroup uint pre_s[2];
    uint kmx = 0u, kmn = 0xffffffffu;
    for (int j = tid; j < nv; j += 1024) { const uint key = q_fkey(sc[j]); kmx = max(kmx, key); kmn = min(kmn, key); }
    kmx = simd_max(kmx); kmn = simd_min(kmn);
    if (lane == 0) { red[sg] = kmx; red[32 + sg] = kmn; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const uint a = simd_max(red[lane]); const uint b = simd_min(red[32 + lane]);
        if (lane == 0) { pre_s[0] = a; pre_s[1] = b; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    kmx = pre_s[0]; kmn = pre_s[1];
    const uint diff = kmx ^ kmn;
    int top = diff == 0u ? -1 : 31 - (int)clz(diff);
    uint pmask = top < 0 ? 0xffffffffu : (top >= 31 ? 0u : ~((2u << top) - 1u));
    uint prefix = kmx & pmask;
    int need = K;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    while (top >= 0) {
        const int sh = max(top - 7, 0);
        for (int i = tid; i < 8 * 256; i += 1024) { hist[i] = 0u; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup atomic_uint* hc = (threadgroup atomic_uint*)(hist + (sg & 7) * 256);
        for (int j = tid; j < nv; j += 1024) {
            const uint key = q_fkey(sc[j]);
            if ((key & pmask) == prefix) { atomic_fetch_add_explicit(hc + ((key >> sh) & 255u), 1u, memory_order_relaxed); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            uint h[8]; uint s = 0u;
            for (int b = 0; b < 8; b++) {
                uint v = 0u;
                for (int c = 0; c < 8; c++) { v += hist[c * 256 + lane * 8 + b]; }
                h[b] = v; s += v;
            }
            const uint total = simd_sum(s);
            uint acc = total - simd_prefix_inclusive_sum(s);
            for (int b = 7; b >= 0; b--) {
                if (acc < (uint)need && acc + h[b] >= (uint)need) { pre_s[0] = (uint)(lane * 8 + b); pre_s[1] = (uint)need - acc; }
                acc += h[b];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= pre_s[0] << sh; pmask |= 255u << sh; need = (int)pre_s[1];
        top = sh - 1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint thr = prefix;
    const int per = (nv + 1023) / 1024;
    const int j0 = min(tid * per, nv), j1 = min(j0 + per, nv);
    uint eq = 0;
    for (int j = j0; j < j1; j++) { eq += q_fkey(sc[j]) == thr ? 1u : 0u; }
    const uint xe = simd_prefix_exclusive_sum(eq);
    const uint te = simd_sum(eq);
    if (lane == 0) { red[32 + sg] = te; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const uint e = red[32 + lane];
        const uint ex = simd_prefix_exclusive_sum(e);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        red[32 + lane] = ex;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pe = red[32 + sg] + xe;
    for (int j = j0; j < j1; j++) {
        const uint key = q_fkey(sc[j]);
        uchar k = 0;
        if (key > thr) { k = 1; }
        else if (key == thr) { k = pe < (uint)need ? 1 : 0; pe++; }
        out[j] = k;
    }
    for (int j = nv + tid; j < nmax; j += 1024) { out[j] = 0; }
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
static P1518: Part = Part {
    id: "q_idx:1518",
    ord: 1518,
    text: S1518,
};
konyok_core::register!(MslRegistry, P1518);