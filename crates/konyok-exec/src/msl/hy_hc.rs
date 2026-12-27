// SPDX-License-Identifier: Apache-2.0

//! L-hy-02 (W3, T-L): MSL moved verbatim from the old engine ( §3.3). One
//! [`MslPart`] per cited range, id `hy_hc:<ord>`, `ord` = the range's first line at `4c1df10`.
//! A range runs to the line before the next part's first line (the next kernel's lead comment
//! included), so the graph parts of a flavor, by `ord`, rebuild its `GRAPH` string exactly.

use crate::plan::{LibFmts, MslPart, MslRegistry};

/// `hy:msl.rs` `HY` from line 35 (lines 36–203).
const S35: &str = r#"
kernel void hy_hc_pre(device const float* x [[buffer(0)]], device const uchar* fnw [[buffer(1)]], device const float* scale [[buffer(2)]],
                      device const float* base [[buffer(3)]], device const float* nw [[buffer(4)]], device float* cur [[buffer(5)]],
                      device float* post [[buffer(6)]], constant ulong* info [[buffer(7)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int n = (int)info[0]; const int hc = (int)info[1]; const int nm = (int)info[2]; const ulong rb = info[3];
    const float eps = as_type<float>((uint)info[4]); const float heps = as_type<float>((uint)info[5]);
    const float mag = as_type<float>((uint)info[6]); const bool head = info[7] != 0;
    const ulong t = tg.x;
    const int D = hc * n;
    device const float* xr = x + t * (ulong)D;
    float ss = 0.f;
    float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int b = tid; b < D / 32; b += 256) {
        device const float4* xv = (device const float4*)(xr + b * 32);
        float4 xs[8];
        for (int i = 0; i < 8; i++) { xs[i] = xv[i]; ss += dot(xs[i], xs[i]); }
        for (int j = 0; j < nm; j++) {
            device const uchar* blk = fnw + (ulong)j * rb + (ulong)b * 34;
            const float dj = (float)(*(device const half*)blk);
            device const char* q = (device const char*)(blk + 2);
            float s = 0.f;
            for (int i = 0; i < 8; i++) { s += dot(float4((float)q[4 * i], (float)q[4 * i + 1], (float)q[4 * i + 2], (float)q[4 * i + 3]), xs[i]); }
            d[j] += dj * s;
        }
    }
    threadgroup float sh[8][9];
    ss = simd_sum(ss);
    for (int j = 0; j < nm; j++) { d[j] = simd_sum(d[j]); }
    if (lane == 0) { sh[sg][8] = ss; for (int j = 0; j < nm; j++) { sh[sg][j] = d[j]; } }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.f;
    for (int j = 0; j < nm; j++) { d[j] = 0.f; }
    for (int s = 0; s < 8; s++) { ss += sh[s][8]; for (int j = 0; j < nm; j++) { d[j] += sh[s][j]; } }
    const float rs = 1.0f / sqrt(ss / (float)D + eps);
    float pre[8];
    for (int h = 0; h < hc; h++) { pre[h] = 1.0f / (1.0f + exp(-(d[h] * rs * scale[0] + base[h]))) + heps; }
    if (!head && tid < (ushort)hc) {
        const int h = tid;
        post[t * hc + h] = mag / (1.0f + exp(-(d[hc + h] * rs * scale[1] + base[hc + h]))) + heps;
    }
    device float* o = cur + t * (ulong)n;
    float s2 = 0.f;
    for (int i = tid; i < n; i += 256) {
        float v = 0.f;
        for (int h = 0; h < hc; h++) { v += xr[h * n + i] * pre[h]; }
        o[i] = v;
        s2 += v * v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s2 = simd_sum(s2);
    if (lane == 0) { sh[sg][0] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s2 = 0.f;
    for (int s = 0; s < 8; s++) { s2 += sh[s][0]; }
    const float r2 = 1.0f / sqrt(s2 / (float)n + eps);
    for (int i = tid; i < n; i += 256) { o[i] = o[i] * r2 * nw[i]; }
}
kernel void hy_hc_post_dots(device float* x [[buffer(0)]], device const float* c [[buffer(1)]], device const float* post [[buffer(2)]],
                            device const uchar* fnw [[buffer(3)]], device float* part [[buffer(4)]], constant ulong* info [[buffer(5)]],
                            uint3 tg [[threadgroup_position_in_grid]], uint3 ntg [[threadgroups_per_grid]], ushort tid [[thread_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int n = (int)info[0]; const int hc = (int)info[1]; const int nm = (int)info[2]; const ulong rb = info[3]; const bool add = info[4] == 0;
    const ulong t = tg.y; const int i = (int)tg.x * 256 + tid;
    float ss = 0.f;
    float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (i < n) {
        const float cv = add ? c[t * n + i] : 0.f;
        for (int h = 0; h < hc; h++) {
            device float* xp = x + (t * hc + h) * n + i;
            float v = *xp;
            if (add) { v += cv * post[t * hc + h]; *xp = v; }
            ss += v * v;
            const int f = h * n + i;
            for (int j = 0; j < nm; j++) {
                device const uchar* blk = fnw + (ulong)j * rb + (ulong)(f / 32) * 34;
                d[j] += (float)(*(device const half*)blk) * (float)((device const char*)(blk + 2))[f % 32] * v;
            }
        }
    }
    threadgroup float sh[8][9];
    ss = simd_sum(ss);
    for (int j = 0; j < nm; j++) { d[j] = simd_sum(d[j]); }
    if (lane == 0) { sh[sg][8] = ss; for (int j = 0; j < nm; j++) { sh[sg][j] = d[j]; } }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 9 && (tid == 8 || (int)tid < nm)) {
        float a = 0.f;
        for (int s = 0; s < 8; s++) { a += sh[s][tid]; }
        part[(t * ntg.x + tg.x) * 9 + tid] = a;
    }
}
kernel void hy_hc_mix(device const float* x [[buffer(0)]], device const float* part [[buffer(1)]], device const float* scale [[buffer(2)]],
                      device const float* base [[buffer(3)]], device float* cur [[buffer(4)]], device float* post [[buffer(5)]],
                      device float* ssp [[buffer(6)]], constant ulong* info [[buffer(7)]],
                      uint3 tg [[threadgroup_position_in_grid]], uint3 ntg [[threadgroups_per_grid]], ushort tid [[thread_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int n = (int)info[0]; const int hc = (int)info[1]; const int nm = (int)info[2]; const int np = (int)info[3];
    const float eps = as_type<float>((uint)info[4]); const float heps = as_type<float>((uint)info[5]);
    const float mag = as_type<float>((uint)info[6]); const bool head = info[7] != 0;
    const ulong t = tg.y; const int i = (int)tg.x * 256 + tid;
    threadgroup float tot[9];
    threadgroup float sh[8];
    if (tid < 9) {
        float a = 0.f;
        for (int p = 0; p < np; p++) { a += part[(t * np + p) * 9 + tid]; }
        tot[tid] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int D = hc * n;
    const float rs = 1.0f / sqrt(tot[8] / (float)D + eps);
    float v = 0.f;
    if (i < n) {
        for (int h = 0; h < hc; h++) {
            const float pre = 1.0f / (1.0f + exp(-(tot[h] * rs * scale[0] + base[h]))) + heps;
            v += x[(t * hc + h) * n + i] * pre;
        }
        cur[t * n + i] = v;
    }
    if (!head && tg.x == 0 && (int)tid < hc) {
        const int h = tid;
        post[t * hc + h] = mag / (1.0f + exp(-(tot[hc + h] * rs * scale[1] + base[hc + h]))) + heps;
    }
    float s2 = simd_sum(v * v);
    if (lane == 0) { sh[sg] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float a = 0.f;
        for (int s = 0; s < 8; s++) { a += sh[s]; }
        ssp[t * ntg.x + tg.x] = a;
    }
}
kernel void hy_hc_norm(device float* cur [[buffer(0)]], device const float* ssp [[buffer(1)]], device const float* nw [[buffer(2)]],
                       constant ulong* info [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int n = (int)info[0]; const int np = (int)info[1]; const float eps = as_type<float>((uint)info[2]);
    const ulong t = tg.y; const int i = (int)tg.x * 256 + tid;
    if (i >= n) { return; }
    float a = 0.f;
    for (int p = 0; p < np; p++) { a += ssp[t * np + p]; }
    cur[t * n + i] *= nw[i] / sqrt(a / (float)n + eps);
}
kernel void hy_hc_post(device float* x [[buffer(0)]], device const float* c [[buffer(1)]], device const float* post [[buffer(2)]],
                       constant ulong* info [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int n = (int)info[0]; const int hc = (int)info[1];
    const ulong t = tg.y; const int i = (int)tg.x * 256 + tid;
    if (i >= n) { return; }
    const float v = c[t * n + i];
    for (int h = 0; h < hc; h++) { x[(t * hc + h) * n + i] += v * post[t * hc + h]; }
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
static P35: Part = Part {
    id: "hy_hc:35",
    ord: 35,
    text: S35,
};
konyok_core::register!(MslRegistry, P35);