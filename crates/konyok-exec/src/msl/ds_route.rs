// SPDX-License-Identifier: Apache-2.0

//! L-ds-08 (W3, T-L): MSL moved verbatim from the old engine ( §3.3). One
//! [`MslPart`] per cited range, id `ds_route:<ord>`, `ord` = the range's first line at `4c1df10`.
//! A range runs to the line before the next part's first line (the next kernel's lead comment
//! included), so the graph parts of a flavor, by `ord`, rebuild its `GRAPH` string exactly.

use crate::plan::{LibFmts, MslPart, MslRegistry};

/// `ds:metal/msl.rs` `GRAPH` from line 648 at `4c1df10` (lines 652–688 of the current plugin file).
const S648: &str = r#"kernel void ds_route(device const float* lg [[buffer(0)]], device const float* bias [[buffer(1)]], device int* ids [[buffer(2)]],
                     device float* wts [[buffer(3)]], constant ulong* info [[buffer(4)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int E = (int)info[0]; const int k = (int)info[1]; const bool norm = info[2] != 0;
    const float scale = as_type<float>((uint)info[3]);
    const ulong t = tg.x;
    device const float* row = lg + t * (ulong)E;
    float p[16], sc[16];
    int n = 0;
    for (int i = lane; i < E; i += 32, n++) {
        const float v = row[i];
        p[n] = precise::sqrt(v > 20.0f ? v : precise::log(1.0f + precise::exp(v)));
        sc[n] = p[n] + bias[i];
    }
    float sel = 0.f, wsum = 0.f;
    for (int r = 0; r < k; r++) {
        float bv = -INFINITY; int bi = 0x7fffffff; float bp = 0.f;
        for (int j = 0; j < n; j++) { if (sc[j] > bv) { bv = sc[j]; bi = lane + 32 * j; bp = p[j]; } }
        const float gv = simd_max(bv);
        const int gi = simd_min(bv == gv ? bi : 0x7fffffff);
        const bool ok = gi < E;
        const float gp = ok ? simd_shuffle(bp, (ushort)(gi % 32)) : 0.f;
        if (ok && lane == gi % 32) { sc[gi / 32] = -INFINITY; }
        if (lane == r) { sel = gp; }
        wsum += gp;
        if (lane == 0) { ids[t * k + r] = ok ? gi : 0; }
    }
    if (lane < k) {
        float w = sel;
        if (norm) { w = w / (wsum + 1e-20f); }
        wts[t * k + lane] = w * scale;
    }
}
"#;
/// `ds:metal/msl.rs` `GRAPH` from line 1729 at `4c1df10` (lines 1733–1850 of the current plugin file).
const S1729: &str = r#"kernel void ds_gemv_f32ks(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]], device float* out [[buffer(2)]],
                          constant ulong* info [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],
                          ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int K = (int)info[0]; const int rows = (int)info[1]; const ulong rb = info[2];
    const ulong t = tg.z; const int r0 = (int)tg.x * 2;
    device const float4* y4 = (device const float4*)(x + t * info[3]);
    device const float4* w0 = (device const float4*)(w + (ulong)min(r0, rows - 1) * rb);
    device const float4* w1 = (device const float4*)(w + (ulong)min(r0 + 1, rows - 1) * rb);
    float s0 = 0.f, s1 = 0.f;
    for (int i = sg * 32 + lane; i < K / 4; i += 128) { const float4 yv = y4[i]; s0 += dot(w0[i], yv); s1 += dot(w1[i], yv); }
    s0 = simd_sum(s0); s1 = simd_sum(s1);
    threadgroup float sh[8];
    if (lane == 0) { sh[sg] = s0; sh[4 + sg] = s1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < 2) {
        const float v = lane == 0 ? sh[0] + sh[1] + sh[2] + sh[3] : sh[4] + sh[5] + sh[6] + sh[7];
        if (r0 + lane < rows) { out[t * info[4] + r0 + lane] = v; }
    }
}
static inline void ds_route_tg(threadgroup const float* lgs, device const float* bias, device int* ids, device float* wts,
                               int E, int k, bool norm, float scale, ushort tid, ushort lane, ushort sg,
                               threadgroup float* cv, threadgroup int* ci, threadgroup float* cp) {
    float p[3], sc[3];
    for (int j = 0; j < 3; j++) {
        const int i = tid + 128 * j;
        if (i < E) {
            const float v = lgs[i];
            p[j] = precise::sqrt(v > 20.0f ? v : precise::log(1.0f + precise::exp(v)));
            sc[j] = p[j] + bias[i];
        } else { p[j] = 0.f; sc[j] = -INFINITY; }
    }
    float sel = 0.f, wsum = 0.f;
    for (int r = 0; r < k; r++) {
        float bv = -INFINITY; int bi = 0x7fffffff; float bp = 0.f;
        for (int j = 0; j < 3; j++) { if (sc[j] > bv) { bv = sc[j]; bi = tid + 128 * j; bp = p[j]; } }
        const float gv = simd_max(bv);
        const int gi = simd_min(bv == gv ? bi : 0x7fffffff);
        const int b = (r & 1) * 4;
        if (lane == (ushort)(gi % 32) && gi != 0x7fffffff) { cv[b + sg] = gv; ci[b + sg] = gi; cp[b + sg] = bp; }
        if (gi == 0x7fffffff && lane == 0) { cv[b + sg] = -INFINITY; ci[b + sg] = 0x7fffffff; cp[b + sg] = 0.f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float wv = cv[b]; int wi = ci[b]; float wp = cp[b];
        for (int g = 1; g < 4; g++) {
            const float v = cv[b + g]; const int ii = ci[b + g];
            if (v > wv || (v == wv && ii < wi)) { wv = v; wi = ii; wp = cp[b + g]; }
        }
        const bool ok = wi < E;
        if (ok && wi % 128 == tid) { sc[wi / 128] = -INFINITY; }
        if (r == (int)tid) { sel = wp; }
        wsum += wp;
        if (tid == 0) { ids[r] = ok ? wi : 0; }
    }
    if ((int)tid < k) {
        float w = sel;
        if (norm) { w = w / (wsum + 1e-20f); }
        wts[tid] = w * scale;
    }
}
kernel void ds_route_p(device const float* lg [[buffer(0)]], device const float* bias [[buffer(1)]], device int* ids [[buffer(2)]],
                       device float* wts [[buffer(3)]], constant ulong* info [[buffer(4)]],
                       uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int E = (int)info[0]; const int k = (int)info[1];
    const ulong t = tg.x;
    threadgroup float lgs[384];
    threadgroup float cv[8]; threadgroup int ci[8]; threadgroup float cp[8];
    for (int i = tid; i < E; i += 128) { lgs[i] = lg[t * (ulong)E + i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ds_route_tg(lgs, bias, ids + t * k, wts + t * k, E, k, info[2] != 0, as_type<float>((uint)info[3]), tid, lane, sg, cv, ci, cp);
}
kernel void ds_router_route(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]], device atomic_float* lg [[buffer(2)]],
                            device const float* bias [[buffer(3)]], device int* ids [[buffer(4)]], device float* wts [[buffer(5)]],
                            device atomic_uint* cnt [[buffer(6)]], constant ulong* info [[buffer(7)]],
                            uint3 tg [[threadgroup_position_in_grid]], uint3 ntg [[threadgroups_per_grid]],
                            ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int K = (int)info[0]; const int rows = (int)info[1]; const ulong rb = info[2];
    const int r0 = (int)tg.x * 2;
    device const float4* y4 = (device const float4*)x;
    device const float4* w0 = (device const float4*)(w + (ulong)min(r0, rows - 1) * rb);
    device const float4* w1 = (device const float4*)(w + (ulong)min(r0 + 1, rows - 1) * rb);
    float s0 = 0.f, s1 = 0.f;
    for (int i = sg * 32 + lane; i < K / 4; i += 128) { const float4 yv = y4[i]; s0 += dot(w0[i], yv); s1 += dot(w1[i], yv); }
    s0 = simd_sum(s0); s1 = simd_sum(s1);
    threadgroup float sh[8];
    threadgroup uint last;
    if (lane == 0) { sh[sg] = s0; sh[4 + sg] = s1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        if (r0 < rows) { atomic_store_explicit(&lg[r0], sh[0] + sh[1] + sh[2] + sh[3], memory_order_relaxed); }
        if (r0 + 1 < rows) { atomic_store_explicit(&lg[r0 + 1], sh[4] + sh[5] + sh[6] + sh[7], memory_order_relaxed); }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        last = atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed) == ntg.x - 1 ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (last == 0u) { return; }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup float lgs[384];
    threadgroup float cv[8]; threadgroup int ci[8]; threadgroup float cp[8];
    for (int i = sg * 32 + lane; i < rows; i += 128) { lgs[i] = atomic_load_explicit(&lg[i], memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ushort tid = sg * 32 + lane;
    ds_route_tg(lgs, bias, ids, wts, rows, (int)info[3], info[4] != 0, as_type<float>((uint)info[5]), tid, lane, sg, cv, ci, cp);
    if (tid == 0) { atomic_store_explicit(cnt, 0u, memory_order_relaxed); }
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
static P648: Part = Part {
    id: "ds_route:648",
    ord: 648,
    text: S648,
};
konyok_core::register!(MslRegistry, P648);
static P1729: Part = Part {
    id: "ds_route:1729",
    ord: 1729,
    text: S1729,
};
konyok_core::register!(MslRegistry, P1729);