// SPDX-License-Identifier: Apache-2.0

//! L-ds-03 (W3, T-L): MSL moved verbatim from the old engine ( §3.3). One
//! [`MslPart`] per cited range, id `ds_hc:<ord>`, `ord` = the range's first line at `4c1df10`.
//! A range runs to the line before the next part's first line (the next kernel's lead comment
//! included), so the graph parts of a flavor, by `ord`, rebuild its `GRAPH` string exactly.

use crate::plan::{LibFmts, MslPart, MslRegistry};

/// `ds:metal/msl.rs` `GRAPH` from line 139 at `4c1df10` (lines 143–219 of the current plugin file).
const S139: &str = r#"kernel void ds_hc_dots(device const float* x [[buffer(0)]], device const float* fnw [[buffer(1)]], device float* m [[buffer(2)]],
                       constant ulong* info [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int D = (int)info[0]; const float eps = as_type<float>((uint)info[1]); const int nm = (int)info[2];
    const int j = (int)tg.x; const int t = (int)tg.y;
    device const float4* xv = (device const float4*)(x + (ulong)t * D);
    device const float4* fv = (device const float4*)(fnw + (ulong)j * D);
    float ss = 0.f, d = 0.f;
    for (int i = tid; i < D / 4; i += 256) { const float4 a = xv[i]; ss += dot(a, a); d += dot(a, fv[i]); }
    threadgroup float sh[8];
    ss = ds_tg_sum256(ss, sh, tid);
    d = ds_tg_sum256(d, sh, tid);
    if (tid == 0) { m[(ulong)t * nm + j] = d / sqrt(ss / (float)D + eps); }
}

kernel void ds_hc_finish(device const float* m [[buffer(0)]], device const float* scale [[buffer(1)]], device const float* base [[buffer(2)]],
                         device float* mix [[buffer(3)]], constant ulong* info [[buffer(4)]], uint t [[thread_position_in_grid]]) {
    const uint T = (uint)info[0]; const float heps = as_type<float>((uint)info[1]); const int iters = (int)info[2];
    if (t >= T) { return; }
    device const float* mt = m + t * 24;
    device float* o = mix + t * 24;
    for (int h = 0; h < 4; h++) {
        o[h] = ds_sigmoid(mt[h] * scale[0] + base[h]) + heps;
        o[4 + h] = ds_sigmoid(mt[4 + h] * scale[1] + base[4 + h]) * 2.0f;
    }
    float c[16];
    for (int s = 0; s < 4; s++) {
        float mx = -INFINITY;
        for (int d = 0; d < 4; d++) { const int idx = d + 4 * s; c[idx] = mt[8 + idx] * scale[2] + base[8 + idx]; mx = max(mx, c[idx]); }
        float sum = 0.f;
        for (int d = 0; d < 4; d++) { const int idx = d + 4 * s; c[idx] = exp(c[idx] - mx); sum += c[idx]; }
        const float inv = 1.0f / sum;
        for (int d = 0; d < 4; d++) { const int idx = d + 4 * s; c[idx] = c[idx] * inv + heps; }
    }
    for (int it = 0; it < iters; it++) {
        if (it > 0) {
            for (int s = 0; s < 4; s++) {
                float sum = heps;
                for (int d = 0; d < 4; d++) { sum += c[d + 4 * s]; }
                const float inv = 1.0f / sum;
                for (int d = 0; d < 4; d++) { c[d + 4 * s] *= inv; }
            }
        }
        for (int d = 0; d < 4; d++) {
            float sum = heps;
            for (int s = 0; s < 4; s++) { sum += c[d + 4 * s]; }
            const float inv = 1.0f / sum;
            for (int s = 0; s < 4; s++) { c[d + 4 * s] *= inv; }
        }
    }
    for (int i = 0; i < 16; i++) { o[8 + i] = c[i]; }
}
kernel void ds_hc_pre_norm(device const float* x [[buffer(0)]], device const float* mix [[buffer(1)]], device const float* w [[buffer(2)]],
                           device float* out [[buffer(3)]], constant ulong* info [[buffer(4)]],
                           uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int n = (int)info[0]; const float eps = as_type<float>((uint)info[1]); const int mode = (int)info[2];
    const ulong t = tg.x;
    float p[4] = { 1.f, 0.f, 0.f, 0.f };
    if (mode != 0) { for (int h = 0; h < 4; h++) { p[h] = mix[t * 24 + h]; } }
    device const float* xt = x + t * 4 * (ulong)n;
    device float* o = out + t * (ulong)n;
    float ss = 0.f;
    for (int i = tid; i < n; i += 256) {
        float v;
        if (mode == 0) { v = xt[i]; } else { v = xt[i] * p[0]; v += xt[n + i] * p[1]; v += xt[2 * n + i] * p[2]; v += xt[3 * n + i] * p[3]; }
        o[i] = v;
        ss += v * v;
    }
    threadgroup float sh[8];
    ss = ds_tg_sum256(ss, sh, tid);
    const float sc = 1.0f / sqrt(ss / (float)n + eps);
    for (int i = tid; i < n; i += 256) { o[i] = o[i] * sc * w[i]; }
}
"#;

/// `ds:metal/msl.rs` `GRAPH` from line 629 at `4c1df10` (lines 633–651 of the current plugin file).
const S629: &str = r#"kernel void ds_hc_post(device const float* xin [[buffer(0)]], device const float* cur [[buffer(1)]], device const float* mix [[buffer(2)]],
                       device float* xout [[buffer(3)]], constant ulong* info [[buffer(4)]],
                       uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int n = (int)info[0];
    const ulong t = tg.y; const int i = (int)tg.x * 256 + tid;
    if (i >= n) { return; }
    device const float* mx = mix + t * 24;
    const float c = cur[t * n + i];
    float xs[4];
    for (int s = 0; s < 4; s++) { xs[s] = xin[(t * 4 + s) * n + i]; }
    for (int d = 0; d < 4; d++) {
        float o = c * mx[4 + d];
        for (int s = 0; s < 4; s++) { o += xs[s] * mx[8 + d + 4 * s]; }
        xout[(t * 4 + d) * n + i] = o;
    }
}
"#;
/// `ds:metal/msl.rs` `GRAPH` from line 1249 at `4c1df10` (lines 1253–1335 of the current plugin file).
const S1249: &str = r#"static inline float ds_pre(device const float* mt, device const float* scale, device const float* base, int h, float heps) {
    return ds_sigmoid(mt[h] * scale[0] + base[h]) + heps;
}
static inline void ds_post_comb(device const float* mt, device const float* scale, device const float* base, float heps, int iters,
                                thread float* post, thread float* c) {
    for (int h = 0; h < 4; h++) { post[h] = ds_sigmoid(mt[4 + h] * scale[1] + base[4 + h]) * 2.0f; }
    for (int s = 0; s < 4; s++) {
        float mx = -INFINITY;
        for (int d = 0; d < 4; d++) { const int idx = d + 4 * s; c[idx] = mt[8 + idx] * scale[2] + base[8 + idx]; mx = max(mx, c[idx]); }
        float sum = 0.f;
        for (int d = 0; d < 4; d++) { const int idx = d + 4 * s; c[idx] = exp(c[idx] - mx); sum += c[idx]; }
        const float inv = 1.0f / sum;
        for (int d = 0; d < 4; d++) { const int idx = d + 4 * s; c[idx] = c[idx] * inv + heps; }
    }
    for (int it = 0; it < iters; it++) {
        if (it > 0) {
            for (int s = 0; s < 4; s++) {
                float sum = heps;
                for (int d = 0; d < 4; d++) { sum += c[d + 4 * s]; }
                const float inv = 1.0f / sum;
                for (int d = 0; d < 4; d++) { c[d + 4 * s] *= inv; }
            }
        }
        for (int d = 0; d < 4; d++) {
            float sum = heps;
            for (int s = 0; s < 4; s++) { sum += c[d + 4 * s]; }
            const float inv = 1.0f / sum;
            for (int s = 0; s < 4; s++) { c[d + 4 * s] *= inv; }
        }
    }
}
kernel void ds_hc_pre_norm_m(device const float* x [[buffer(0)]], device const float* m [[buffer(1)]], device const float* scale [[buffer(2)]],
                             device const float* base [[buffer(3)]], device const float* w [[buffer(4)]], device float* out [[buffer(5)]],
                             constant ulong* info [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int n = (int)info[0]; const float eps = as_type<float>((uint)info[1]); const int mode = (int)info[2];
    const float heps = as_type<float>((uint)info[3]);
    const ulong t = tg.x;
    float p[4] = { 1.f, 0.f, 0.f, 0.f };
    if (mode != 0) { for (int h = 0; h < 4; h++) { p[h] = ds_pre(m + t * 24, scale, base, h, heps); } }
    device const float* xt = x + t * 4 * (ulong)n;
    device float* o = out + t * (ulong)n;
    float ss = 0.f;
    for (int i = tid; i < n; i += 256) {
        float v;
        if (mode == 0) { v = xt[i]; } else { v = xt[i] * p[0]; v += xt[n + i] * p[1]; v += xt[2 * n + i] * p[2]; v += xt[3 * n + i] * p[3]; }
        o[i] = v;
        ss += v * v;
    }
    threadgroup float sh[8];
    ss = ds_tg_sum256(ss, sh, tid);
    const float sc = 1.0f / sqrt(ss / (float)n + eps);
    for (int i = tid; i < n; i += 256) { o[i] = o[i] * sc * w[i]; }
}
kernel void ds_hc_post_m(device const float* xin [[buffer(0)]], device const float* cur [[buffer(1)]], device const float* m [[buffer(2)]],
                         device const float* scale [[buffer(3)]], device const float* base [[buffer(4)]], device float* xout [[buffer(5)]],
                         constant ulong* info [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int n = (int)info[0]; const float heps = as_type<float>((uint)info[1]); const int iters = (int)info[2];
    const ulong t = tg.y; const int i = (int)tg.x * 256 + tid;
    threadgroup float mx[20];
    if (tid == 0) {
        float post[4], c[16];
        ds_post_comb(m + t * 24, scale, base, heps, iters, post, c);
        for (int h = 0; h < 4; h++) { mx[h] = post[h]; }
        for (int j = 0; j < 16; j++) { mx[4 + j] = c[j]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i >= n) { return; }
    const float cv = cur[t * n + i];
    float xs[4];
    for (int s = 0; s < 4; s++) { xs[s] = xin[(t * 4 + s) * n + i]; }
    for (int d = 0; d < 4; d++) {
        float o = cv * mx[d];
        for (int s = 0; s < 4; s++) { o += xs[s] * mx[4 + d + 4 * s]; }
        xout[(t * 4 + d) * n + i] = o;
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

static P139: Part = Part {
    id: "ds_hc:139",
    ord: 139,
    text: S139,
};
konyok_core::register!(MslRegistry, P139);
static P629: Part = Part {
    id: "ds_hc:629",
    ord: 629,
    text: S629,
};
konyok_core::register!(MslRegistry, P629);
static P1249: Part = Part {
    id: "ds_hc:1249",
    ord: 1249,
    text: S1249,
};
konyok_core::register!(MslRegistry, P1249);