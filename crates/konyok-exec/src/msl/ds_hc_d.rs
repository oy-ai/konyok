// SPDX-License-Identifier: Apache-2.0

//! L-ds-04 (T-L, W3): the DeepSeek hc-mix device kernels, moved verbatim from `ds:metal/msl.rs:1375–1728`
//! (`ds_mix_cols`, `ds_mix_reduce`, `ds_hc_post_d`, `ds_hc_post_dn`, `ds_hc_pre_norm_p`; the comment
//! of `ds_gemv_f32ks` at `1727–1728` included). One [`MslPart`], `ord` = its first line.

use crate::plan::{LibFmts, MslPart, MslRegistry};

const HC_D: &str = r#"static inline void ds_mix_cols(device const float* part, ulong t, ushort tid, threadgroup float* sm) {
    if (tid < 25) {
        device const float* pp = part + t * DS_P * 25 + tid;
        float v = 0.f;
        for (int p = 0; p < DS_P; p++) { v += pp[p * 25]; }
        sm[tid] = v;
    }
}
static inline void ds_mix_reduce(device const float* part, ulong t, int D, float eps, thread float* m) {
    device const float* pp = part + t * DS_P * 25;
    float ss = 0.f;
    for (int p = 0; p < DS_P; p++) { ss += pp[p * 25 + 24]; }
    const float sc = 1.0f / sqrt(ss / (float)D + eps);
    for (int j = 0; j < 24; j++) {
        float d = 0.f;
        for (int p = 0; p < DS_P; p++) { d += pp[p * 25 + j]; }
        m[j] = d * sc;
    }
}
kernel void ds_hc_post_d(device const float* xin [[buffer(0)]], device const float* cur [[buffer(1)]], device const float* part_cur [[buffer(2)]],
                         device const float* scale [[buffer(3)]], device const float* base [[buffer(4)]], device float* xout [[buffer(5)]],
                         device const float* fnn [[buffer(6)]], device float* part_next [[buffer(7)]], constant ulong* info [[buffer(8)]],
                         uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int n = (int)info[0]; const float eps = as_type<float>((uint)info[1]); const float heps = as_type<float>((uint)info[2]);
    const int iters = (int)info[3]; const bool post = info[4] != 0; const bool has_next = info[5] != 0;
    const ulong t = tg.y; const int i = (int)tg.x * 256 + tid;
    const int jg = (int)tg.z;
    float xs[4];
    if (post) {
        threadgroup float mx[20];
        threadgroup float sm[25];
        ds_mix_cols(part_cur, t, tid, sm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifndef DS_PAR_SINKHORN
        if (tid == 0) {
            float m[24];
            const float scl = 1.0f / sqrt(sm[24] / (float)(4 * n) + eps);
            for (int j = 0; j < 24; j++) { m[j] = sm[j] * scl; }
            float pst[4], c[16];
            for (int h = 0; h < 4; h++) { pst[h] = ds_sigmoid(m[4 + h] * scale[1] + base[4 + h]) * 2.0f; }
            for (int s2 = 0; s2 < 4; s2++) {
                float mxv = -INFINITY;
                for (int d = 0; d < 4; d++) { const int idx = d + 4 * s2; c[idx] = m[8 + idx] * scale[2] + base[8 + idx]; mxv = max(mxv, c[idx]); }
                float sum = 0.f;
                for (int d = 0; d < 4; d++) { const int idx = d + 4 * s2; c[idx] = exp(c[idx] - mxv); sum += c[idx]; }
                const float inv = 1.0f / sum;
                for (int d = 0; d < 4; d++) { const int idx = d + 4 * s2; c[idx] = c[idx] * inv + heps; }
            }
            for (int it = 0; it < iters; it++) {
                if (it > 0) {
                    for (int s2 = 0; s2 < 4; s2++) {
                        float sum = heps;
                        for (int d = 0; d < 4; d++) { sum += c[d + 4 * s2]; }
                        const float inv = 1.0f / sum;
                        for (int d = 0; d < 4; d++) { c[d + 4 * s2] *= inv; }
                    }
                }
                for (int d = 0; d < 4; d++) {
                    float sum = heps;
                    for (int s2 = 0; s2 < 4; s2++) { sum += c[d + 4 * s2]; }
                    const float inv = 1.0f / sum;
                    for (int s2 = 0; s2 < 4; s2++) { c[d + 4 * s2] *= inv; }
                }
            }
            for (int h = 0; h < 4; h++) { mx[h] = pst[h]; }
            for (int j = 0; j < 16; j++) { mx[4 + j] = c[j]; }
        }
#else
        if (tid < 16) {
            const ushort L = tid; const ushort d = L % 4, s2 = L / 4;
            const float scl = 1.0f / sqrt(sm[24] / (float)(4 * n) + eps);
            if (L < 4) { mx[L] = ds_sigmoid(sm[4 + L] * scl * scale[1] + base[4 + L]) * 2.0f; }
            float c = (sm[8 + L] * scl) * scale[2] + base[8 + L];
            const ushort r0 = 4 * s2;
            float mxv = -INFINITY;
            for (ushort q = 0; q < 4; q++) { mxv = max(mxv, simd_shuffle(c, (ushort)(r0 + q))); }
            c = exp(c - mxv);
            float sum = 0.f;
            for (ushort q = 0; q < 4; q++) { sum += simd_shuffle(c, (ushort)(r0 + q)); }
            float inv = 1.0f / sum;
            c = c * inv + heps;
            for (int it = 0; it < iters; it++) {
                if (it > 0) {
                    sum = heps;
                    for (ushort q = 0; q < 4; q++) { sum += simd_shuffle(c, (ushort)(r0 + q)); }
                    inv = 1.0f / sum;
                    c *= inv;
                }
                sum = heps;
                for (ushort q = 0; q < 4; q++) { sum += simd_shuffle(c, (ushort)(d + 4 * q)); }
                inv = 1.0f / sum;
                c *= inv;
            }
            mx[4 + L] = c;
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float cv = cur[t * n + i];
        float xi[4];
        for (int s2 = 0; s2 < 4; s2++) { xi[s2] = xin[(t * 4 + s2) * n + i]; }
        for (int d = 0; d < 4; d++) {
            float o = cv * mx[d];
            for (int s2 = 0; s2 < 4; s2++) { o += xi[s2] * mx[4 + d + 4 * s2]; }
            xs[d] = o;
            if (jg == 0) { xout[(t * 4 + d) * n + i] = o; }
        }
    } else {
        for (int d = 0; d < 4; d++) { xs[d] = xin[(t * 4 + d) * n + i]; }
    }
    if (!has_next) { return; }
    float acc[7];
    acc[6] = xs[0] * xs[0] + xs[1] * xs[1] + xs[2] * xs[2] + xs[3] * xs[3];
    const ulong D = 4 * (ulong)n;
    for (int jj = 0; jj < 6; jj++) {
        device const float* f = fnn + (ulong)(6 * jg + jj) * D + i;
        acc[jj] = xs[0] * f[0] + xs[1] * f[n] + xs[2] * f[2 * n] + xs[3] * f[3 * n];
    }
    threadgroup float sh[8 * 7];
    for (int j = 0; j < 7; j++) { const float v = simd_sum(acc[j]); if (lane == 0) { sh[sg * 7 + j] = v; } }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 7 && (tid < 6 || jg == 0)) {
        float v = 0.f;
        for (int g = 0; g < 8; g++) { v += sh[g * 7 + tid]; }
        part_next[(t * DS_P + tg.x) * 25 + (tid < 6 ? 6 * jg + tid : 24)] = v;
    }
}
kernel void ds_hc_post_dn(device const float* xin [[buffer(0)]], device const float* cur [[buffer(1)]], device const float* part_cur [[buffer(2)]],
                         device const float* scale [[buffer(3)]], device const float* base [[buffer(4)]], device float* xout [[buffer(5)]],
                         device const float* fnn [[buffer(6)]], device float* part_next [[buffer(7)]],
                         device atomic_uint* cnt [[buffer(8)]], device const float* nscale [[buffer(9)]], device const float* nbase [[buffer(10)]],
                         device const float* nw [[buffer(11)]], device float* ncur [[buffer(12)]], device const float* ppre [[buffer(13)]],
                         constant ulong* info [[buffer(14)]],
                         uint3 tg [[threadgroup_position_in_grid]], uint3 ntg [[threadgroups_per_grid]], ushort tid [[thread_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int n = (int)info[0]; const float eps = as_type<float>((uint)info[1]); const float heps = as_type<float>((uint)info[2]);
    const int iters = (int)info[3]; const bool post = info[4] != 0; const bool has_next = info[5] != 0;
    const ulong t = tg.y; const int i = (int)tg.x * 256 + tid;
    const int jg = (int)tg.z;
    float xs[4];
    if (post) {
        threadgroup float mx[20];
        threadgroup float sm[25];
        ds_mix_cols(part_cur, t, tid, sm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifndef DS_PAR_SINKHORN
        if (tid == 0) {
            float m[24];
            const float scl = 1.0f / sqrt(sm[24] / (float)(4 * n) + eps);
            for (int j = 0; j < 24; j++) { m[j] = sm[j] * scl; }
            float pst[4], c[16];
            for (int h = 0; h < 4; h++) { pst[h] = ds_sigmoid(m[4 + h] * scale[1] + base[4 + h]) * 2.0f; }
            for (int s2 = 0; s2 < 4; s2++) {
                float mxv = -INFINITY;
                for (int d = 0; d < 4; d++) { const int idx = d + 4 * s2; c[idx] = m[8 + idx] * scale[2] + base[8 + idx]; mxv = max(mxv, c[idx]); }
                float sum = 0.f;
                for (int d = 0; d < 4; d++) { const int idx = d + 4 * s2; c[idx] = exp(c[idx] - mxv); sum += c[idx]; }
                const float inv = 1.0f / sum;
                for (int d = 0; d < 4; d++) { const int idx = d + 4 * s2; c[idx] = c[idx] * inv + heps; }
            }
            for (int it = 0; it < iters; it++) {
                if (it > 0) {
                    for (int s2 = 0; s2 < 4; s2++) {
                        float sum = heps;
                        for (int d = 0; d < 4; d++) { sum += c[d + 4 * s2]; }
                        const float inv = 1.0f / sum;
                        for (int d = 0; d < 4; d++) { c[d + 4 * s2] *= inv; }
                    }
                }
                for (int d = 0; d < 4; d++) {
                    float sum = heps;
                    for (int s2 = 0; s2 < 4; s2++) { sum += c[d + 4 * s2]; }
                    const float inv = 1.0f / sum;
                    for (int s2 = 0; s2 < 4; s2++) { c[d + 4 * s2] *= inv; }
                }
            }
            for (int h = 0; h < 4; h++) { mx[h] = pst[h]; }
            for (int j = 0; j < 16; j++) { mx[4 + j] = c[j]; }
        }
#else
        if (tid < 16) {
            const ushort L = tid; const ushort d = L % 4, s2 = L / 4;
            const float scl = 1.0f / sqrt(sm[24] / (float)(4 * n) + eps);
            if (L < 4) { mx[L] = ds_sigmoid(sm[4 + L] * scl * scale[1] + base[4 + L]) * 2.0f; }
            float c = (sm[8 + L] * scl) * scale[2] + base[8 + L];
            const ushort r0 = 4 * s2;
            float mxv = -INFINITY;
            for (ushort q = 0; q < 4; q++) { mxv = max(mxv, simd_shuffle(c, (ushort)(r0 + q))); }
            c = exp(c - mxv);
            float sum = 0.f;
            for (ushort q = 0; q < 4; q++) { sum += simd_shuffle(c, (ushort)(r0 + q)); }
            float inv = 1.0f / sum;
            c = c * inv + heps;
            for (int it = 0; it < iters; it++) {
                if (it > 0) {
                    sum = heps;
                    for (ushort q = 0; q < 4; q++) { sum += simd_shuffle(c, (ushort)(r0 + q)); }
                    inv = 1.0f / sum;
                    c *= inv;
                }
                sum = heps;
                for (ushort q = 0; q < 4; q++) { sum += simd_shuffle(c, (ushort)(d + 4 * q)); }
                inv = 1.0f / sum;
                c *= inv;
            }
            mx[4 + L] = c;
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float cv = cur[t * n + i];
        float xi[4];
        for (int s2 = 0; s2 < 4; s2++) { xi[s2] = xin[(t * 4 + s2) * n + i]; }
        for (int d = 0; d < 4; d++) {
            float o = cv * mx[d];
            for (int s2 = 0; s2 < 4; s2++) { o += xi[s2] * mx[4 + d + 4 * s2]; }
            xs[d] = o;
            if (jg == 0) { atomic_store_explicit((device atomic_float*)&xout[(t * 4 + d) * n + i], o, memory_order_relaxed); }
        }
    } else {
        for (int d = 0; d < 4; d++) { xs[d] = xin[(t * 4 + d) * n + i]; }
    }
    if (!has_next) { return; }
    float acc[7];
    acc[6] = xs[0] * xs[0] + xs[1] * xs[1] + xs[2] * xs[2] + xs[3] * xs[3];
    const ulong D = 4 * (ulong)n;
    for (int jj = 0; jj < 6; jj++) {
        device const float* f = fnn + (ulong)(6 * jg + jj) * D + i;
        acc[jj] = xs[0] * f[0] + xs[1] * f[n] + xs[2] * f[2 * n] + xs[3] * f[3 * n];
    }
    threadgroup float sh[8 * 7];
    for (int j = 0; j < 7; j++) { const float v = simd_sum(acc[j]); if (lane == 0) { sh[sg * 7 + j] = v; } }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 7 && (tid < 6 || jg == 0)) {
        float v = 0.f;
        for (int g = 0; g < 8; g++) { v += sh[g * 7 + tid]; }
        atomic_store_explicit((device atomic_float*)&part_next[(t * DS_P + tg.x) * 25 + (tid < 6 ? 6 * jg + tid : 24)], v, memory_order_relaxed);
    }
    threadgroup uint lastf;
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        lastf = atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed) == ntg.x * ntg.y * ntg.z - 1 ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lastf == 0u) { return; }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup float sm2[25];
    threadgroup float pre[4];
    for (ulong tt = 0; tt < ntg.y; tt++) {
        if (tid < 25) {
            device atomic_float* pp = (device atomic_float*)(ppre + tt * DS_P * 25 + tid);
            float v = 0.f;
            for (int p = 0; p < DS_P; p++) { v += atomic_load_explicit(pp + p * 25, memory_order_relaxed); }
            sm2[tid] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 4) {
            const float scl = 1.0f / sqrt(sm2[24] / (float)(4 * n) + eps);
            pre[tid] = ds_sigmoid(sm2[tid] * scl * nscale[0] + nbase[tid]) + heps;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float p0 = pre[0], p1 = pre[1], p2 = pre[2], p3 = pre[3];
        device atomic_float* xt = (device atomic_float*)(xout + tt * 4 * (ulong)n);
        device float* o = ncur + tt * (ulong)n;
        float v[24];
        threadgroup float shv[32];
        for (int q = 0; q < 4; q++) {
            const int vt = tid + 256 * q;
            float ss = 0.f;
            int c = 0;
            for (int ii = vt; ii < n; ii += 1024, c++) {
                float a = atomic_load_explicit(xt + ii, memory_order_relaxed) * p0;
                a += atomic_load_explicit(xt + n + ii, memory_order_relaxed) * p1;
                a += atomic_load_explicit(xt + 2 * n + ii, memory_order_relaxed) * p2;
                a += atomic_load_explicit(xt + 3 * n + ii, memory_order_relaxed) * p3;
                v[q * 6 + c] = a;
                ss += a * a;
            }
            ss = simd_sum(ss);
            if (lane == 0) { shv[sg + 8 * q] = ss; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.f;
        for (int g = 0; g < 32; g++) { tot += shv[g]; }
        const float sc = 1.0f / sqrt(tot / (float)n + eps);
        for (int q = 0; q < 4; q++) {
            int c = 0;
            for (int ii = tid + 256 * q; ii < n; ii += 1024, c++) { o[ii] = v[q * 6 + c] * sc * nw[ii]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) { atomic_store_explicit(cnt, 0u, memory_order_relaxed); }
}
kernel void ds_hc_pre_norm_p(device const float* x [[buffer(0)]], device const float* part [[buffer(1)]], device const float* scale [[buffer(2)]],
                             device const float* base [[buffer(3)]], device const float* w [[buffer(4)]], device float* out [[buffer(5)]],
                             constant ulong* info [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int n = (int)info[0]; const float eps = as_type<float>((uint)info[1]); const int mode = (int)info[2];
    const float heps = as_type<float>((uint)info[3]);
    const ulong t = tg.x;
    threadgroup float pre[4];
    threadgroup float sh[32];
    threadgroup float sm[25];
    if (mode != 0) { ds_mix_cols(part, t, tid, sm); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4) {
        if (mode != 0) {
            const float scl = 1.0f / sqrt(sm[24] / (float)(4 * n) + eps);
            pre[tid] = ds_sigmoid(sm[tid] * scl * scale[0] + base[tid]) + heps;
        } else { pre[tid] = tid == 0 ? 1.f : 0.f; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float p0 = pre[0], p1 = pre[1], p2 = pre[2], p3 = pre[3];
    device const float* xt = x + t * 4 * (ulong)n;
    device float* o = out + t * (ulong)n;
    float v[8];
    float ss = 0.f;
    int c = 0;
    for (int i = tid; i < n; i += 1024, c++) {
        float a;
        if (mode == 0) { a = xt[i]; } else { a = xt[i] * p0; a += xt[n + i] * p1; a += xt[2 * n + i] * p2; a += xt[3 * n + i] * p3; }
        v[c] = a;
        ss += a * a;
    }
    ss = simd_sum(ss);
    if (lane == 0) { sh[sg] = ss; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.f;
    for (int g = 0; g < 32; g++) { tot += sh[g]; }
    const float sc = 1.0f / sqrt(tot / (float)n + eps);
    c = 0;
    for (int i = tid; i < n; i += 1024, c++) { o[i] = v[c] * sc * w[i]; }
}
"#;
struct HcD;
impl konyok_core::Plugin for HcD {
    fn id(&self) -> &'static str {
        "ds_hc_d:1375"
    }
}
impl MslPart for HcD {
    fn flavor(&self) -> &'static str {
        "ds"
    }

    fn ord(&self) -> u32 {
        1375
    }

    fn src(&self, _f: &LibFmts) -> String {
        HC_D.to_string()
    }
}
static PART: HcD = HcD;
konyok_core::register!(MslRegistry, PART);