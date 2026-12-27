// SPDX-License-Identifier: Apache-2.0

//! L-hy-04 (W3, T-L): MSL moved verbatim from the old engine ( §3.3). One
//! [`MslPart`] per cited range, id `hy_idx:<ord>`, `ord` = the range's first line at `4c1df10`.
//! A range runs to the line before the next part's first line (the next kernel's lead comment
//! included), so the graph parts of a flavor, by `ord`, rebuild its `GRAPH` string exactly.

use crate::plan::{LibFmts, MslPart, MslRegistry};

/// `hy:msl.rs` `HY` from line 354 (lines 354–563).
const S354: &str = r#"kernel void hy_route(device const float* lg [[buffer(0)]], device const float* bias [[buffer(1)]], device int* ids [[buffer(2)]],
                     device float* wts [[buffer(3)]], constant ulong* info [[buffer(4)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int ne = (int)info[0]; const int k = (int)info[1]; const bool norm = info[2] != 0;
    const float wscale = as_type<float>((uint)info[3]);
    const ulong t = tg.x;
    threadgroup float pr[512];
    threadgroup float sel[512];
    threadgroup float bv[8]; threadgroup int bi[8];
    threadgroup float picked[16];
    for (int e = tid; e < ne; e += 256) {
        const float p = 1.0f / (1.0f + exp(-lg[t * ne + e]));
        pr[e] = p;
        sel[e] = p + bias[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int s = 0; s < k; s++) {
        float v = -INFINITY; int vi = 0x7fffffff;
        for (int e = tid; e < ne; e += 256) { if (sel[e] > v) { v = sel[e]; vi = e; } }
        float gv = simd_max(v);
        int gi = simd_min(v == gv ? vi : 0x7fffffff);
        if (lane == 0) { bv[sg] = gv; bi[sg] = gi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float b = bv[0]; int x = bi[0];
            for (int i = 1; i < 8; i++) { if (bv[i] > b || (bv[i] == b && bi[i] < x)) { b = bv[i]; x = bi[i]; } }
            const bool ok = x >= 0 && x < ne;
            ids[t * k + s] = ok ? x : 0;
            picked[s] = ok ? pr[x] : 0.f;
            if (ok) { sel[x] = -INFINITY; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float sum = 0.f;
        for (int s = 0; s < k; s++) { sum += picked[s]; }
        sum = max(sum, 6.103515625e-5f);
        for (int s = 0; s < k; s++) { wts[t * k + s] = (norm ? picked[s] / sum : picked[s]) * wscale; }
    }
}
kernel void hy_idx_k(device const float* ik [[buffer(0)]], device const float* w [[buffer(1)]], device const float* b [[buffer(2)]],
                     device half* kci [[buffer(3)]], constant ulong* info [[buffer(4)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int D = (int)info[0]; const int nr = (int)info[1]; const float eps = as_type<float>((uint)info[2]);
    const ulong p0 = info[3]; const float base = as_type<float>((uint)info[4]);
    const ulong t = tg.x;
    threadgroup float sh[4]; threadgroup float v[128];
    const float x = tid < (ushort)D ? ik[t * D + tid] : 0.f;
    float s = simd_sum(x);
    if (lane == 0) { sh[sg] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = (sh[0] + sh[1] + sh[2] + sh[3]) / (float)D;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float dx = tid < (ushort)D ? x - mean : 0.f;
    s = simd_sum(dx * dx);
    if (lane == 0) { sh[sg] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float var = (sh[0] + sh[1] + sh[2] + sh[3]) / (float)D;
    if (tid < (ushort)D) { v[tid] = dx / sqrt(var + eps) * w[tid] + b[tid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= (ushort)D) { return; }
    const int off = D - nr;
    float y = v[tid];
    if (tid >= off) {
        const int i = tid - off; const int hh = nr / 2;
        const int pi = i % hh;
        const float2 cs = hy_rope_cs((float)(p0 + t), pi, nr, base);
        const float x0 = v[off + pi], x1 = v[off + pi + hh];
        y = i < hh ? x0 * cs.x - x1 * cs.y : x0 * cs.y + x1 * cs.x;
    }
    kci[(p0 + t) * D + tid] = (half)y;
}
kernel void hy_idx_score(device const float* iq [[buffer(0)]], device const float* iw [[buffer(1)]], device const half* kci [[buffer(2)]],
                         device float* score [[buffer(3)]], constant ulong* info [[buffer(4)]],
                         uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int H = (int)info[0]; const int D = (int)info[1]; const int nr = (int)info[2];
    const ulong p0 = info[3]; const float base = as_type<float>((uint)info[4]); const float scale = as_type<float>((uint)info[5]);
    const ulong ldk = info[6];
    const ulong t = tg.y;
    const int nk = (int)(p0 + t) + 1;
    threadgroup float qs[32][129];
    for (int e = tid; e < H * D; e += 256) {
        const int h = e / D, d = e % D;
        const int off = D - nr, hh = nr / 2;
        float v = iq[(t * H + h) * D + d];
        if (d >= off) {
            const int i = d - off, pi = i % hh;
            const float2 cs = hy_rope_cs((float)(p0 + t), pi, nr, base);
            const float x0 = iq[(t * H + h) * D + off + pi], x1 = iq[(t * H + h) * D + off + pi + hh];
            v = i < hh ? x0 * cs.x - x1 * cs.y : x0 * cs.y + x1 * cs.x;
        }
        qs[h][d] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float wh = lane < (ushort)H ? iw[t * H + lane] * scale : 0.f;
    const int j0 = (int)tg.x * 256 + sg * 32;
    for (int jj = 0; jj < 32; jj++) {
        const int j = j0 + jj;
        if (j >= nk) {
            if (lane == 0 && (ulong)j < ldk) { score[t * ldk + j] = -INFINITY; }
            continue;
        }
        device const half4* kr = (device const half4*)(kci + (ulong)j * D);
        float a = 0.f;
        if (lane < (ushort)H) {
            for (int d4 = 0; d4 < D / 4; d4++) {
                const float4 k4 = float4(kr[d4]);
                a += qs[lane][4 * d4] * k4.x + qs[lane][4 * d4 + 1] * k4.y + qs[lane][4 * d4 + 2] * k4.z + qs[lane][4 * d4 + 3] * k4.w;
            }
        }
        const float sc = simd_sum(max(a, 0.f) * wh);
        if (lane == 0) { score[t * ldk + j] = sc; }
    }
}
static inline uint hy_fkey(float f) { const uint u = as_type<uint>(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
kernel void hy_topk(device const float* score [[buffer(0)]], device int* sel [[buffer(1)]], device int* cnt [[buffer(2)]],
                    constant ulong* info [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int K = (int)info[0]; const ulong p0 = info[1]; const ulong ldk = info[2];
    const ulong t = tg.x;
    const int nk = (int)(p0 + t) + 1;
    device int* out = sel + t * (ulong)K;
    if (nk <= K) {
        for (int j = tid; j < nk; j += 1024) { out[j] = j; }
        if (tid == 0) { cnt[t] = nk; }
        return;
    }
    device const float* sc = score + t * ldk;
    threadgroup uint red[32];
    threadgroup uint tot;
    uint thr = 0;
    for (int b = 31; b >= 0; b--) {
        const uint cand = thr | (1u << b);
        uint c = 0;
        for (int j = tid; j < nk; j += 1024) { c += hy_fkey(sc[j]) >= cand ? 1u : 0u; }
        c = simd_sum(c);
        if (lane == 0) { red[sg] = c; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) { uint a = 0; for (int i = 0; i < 32; i++) { a += red[i]; } tot = a; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tot >= (uint)K) { thr = cand; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int per = (nk + 1023) / 1024;
    const int j0 = min((int)tid * per, nk), j1 = min(j0 + per, nk);
    uint gt = 0, eq = 0;
    for (int j = j0; j < j1; j++) { const uint k = hy_fkey(sc[j]); gt += k > thr ? 1u : 0u; eq += k == thr ? 1u : 0u; }
    threadgroup uint sgt[32], seq[32];
    const uint gx = simd_prefix_exclusive_sum(gt), ex = simd_prefix_exclusive_sum(eq);
    if (lane == 31) { sgt[sg] = gx + gt; seq[sg] = ex + eq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gbase = 0, ebase = 0, gall = 0;
    for (int i = 0; i < 32; i++) { if (i < (int)sg) { gbase += sgt[i]; ebase += seq[i]; } gall += sgt[i]; }
    uint g = gbase + gx, e = ebase + ex;
    const uint need_eq = (uint)K - gall;
    uint pos = g + min(e, need_eq);
    for (int j = j0; j < j1; j++) {
        const uint k = hy_fkey(sc[j]);
        if (k > thr) { out[pos++] = j; }
        else if (k == thr) { if (e < need_eq) { out[pos++] = j; } e++; }
    }
    if (tid == 0) { cnt[t] = K; }
}
kernel void hy_to_half_scaled(device const float* x [[buffer(0)]], device half* xa [[buffer(1)]], device float* sc [[buffer(2)]],
                              constant ulong* info [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const ulong K = info[0], xs = info[1]; const ulong t = tg.x;
    device const float* r = x + t * xs;
    float m = 0.f;
    for (ulong k = tid; k < K; k += 256) { m = max(m, fabs(r[k])); }
    m = simd_max(m);
    threadgroup float sh[8];
    if (lane == 0) { sh[sg] = m; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = 0.f;
    for (int i = 0; i < 8; i++) { m = max(m, sh[i]); }
    const float s = m > 32768.f ? m / 32768.f : 1.f;
    const float inv = 1.f / s;
    for (ulong k = tid; k < K; k += 256) { xa[t * K + k] = (half)(r[k] * inv); }
    if (tid == 0) { sc[t] = s; }
}
kernel void hy_row_unscale(device float* out [[buffer(0)]], device const float* sc [[buffer(1)]], constant ulong* info [[buffer(2)]],
                           uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const ulong rows = info[0]; const ulong t = tg.y; const ulong r = tg.x * 256 + tid;
    const float s = sc[t];
    if (r < rows && s != 1.f) { out[t * rows + r] *= s; }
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
        "hy"
    }
    fn ord(&self) -> u32 {
        self.ord
    }

    fn src(&self, _f: &LibFmts) -> String {
        self.text.to_string()
    }
}
static P354: Part = Part {
    id: "hy_idx:354",
    ord: 354,
    text: S354,
};
konyok_core::register!(MslRegistry, P354);