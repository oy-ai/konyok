// SPDX-License-Identifier: Apache-2.0

//! L-ds-13 (W3, T-L): MSL moved verbatim from the old engine ( §3.3). One
//! [`MslPart`] per cited range, id `ds_pick:<ord>`, `ord` = the range's first line at `4c1df10`.
//! A range runs to the line before the next part's first line (the next kernel's lead comment
//! included), so the graph parts of a flavor, by `ord`, rebuild its `GRAPH` string exactly.

use crate::plan::{LibFmts, MslPart, MslRegistry};

/// `ds:metal/msl.rs` `GRAPH` from line 1847 at `4c1df10` (lines 1851–2054 of the current plugin file).
const S1847: &str = r#"kernel void ds_nop(device int* out [[buffer(0)]], constant ulong* info [[buffer(1)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    if (tid == 0 && info[0] == 0x7fffffffull) { out[tg.x] = (int)tg.x; }
}

kernel void ds_argmax(device const float* lg [[buffer(0)]], device int* out [[buffer(1)]], constant ulong* info [[buffer(2)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int n = (int)info[0];
    device const float* r = lg + tg.x * (ulong)n;
    float bv = -INFINITY; int bi = 0x7fffffff;
    for (int i = tid; i < n; i += 1024) { const float v = r[i]; if (v > bv) { bv = v; bi = i; } }
    float gv = simd_max(bv);
    int gi = simd_min(bv == gv ? bi : 0x7fffffff);
    threadgroup float sv[32]; threadgroup int si[32];
    if (lane == 0) { sv[sg] = gv; si[sg] = gi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        bv = sv[lane]; bi = si[lane];
        gv = simd_max(bv);
        gi = simd_min(bv == gv ? bi : 0x7fffffff);
        if (lane == 0) { out[tg.x] = gi < n ? gi : 0; }
    }
}
static inline float ds_tg_scan(float x, threadgroup float* tot, ushort lane, ushort sg, threadgroup float* all) {
    const float in_sg = simd_prefix_inclusive_sum(x);
    if (lane == 31) { tot[sg] = in_sg; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float t = tot[lane];
        const float ex = simd_prefix_exclusive_sum(t);
        const float sum = simd_sum(t);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        tot[lane] = ex;
        if (lane == 0) { all[0] = sum; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = in_sg + tot[sg];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}
kernel void ds_sample(device const float* lg [[buffer(0)]], device int* out [[buffer(1)]], device const float* uni [[buffer(2)]],
                      device const int* dr [[buffer(3)]], device int* acc [[buffer(4)]], constant ulong* info [[buffer(5)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int nv = (int)info[0];
    const int K = clamp((int)info[1], 1, min(1024, nv));
    const float top_p = as_type<float>((uint)info[2]); const float min_p = as_type<float>((uint)info[3]);
    const float temp = as_type<float>((uint)info[4]);
    const int row = (int)tg.x;
    const int draft = info[5] != 0 ? dr[row] : -1;
    const float u = uni[2 * row], v = uni[2 * row + 1];
    device const float* sc = lg + (ulong)row * nv;
    const ushort lane = tid & 31, sg = tid >> 5;
    threadgroup uint hist[8 * 256];
    threadgroup uint red[64];
    threadgroup uint pre_s[2];
    threadgroup float cl[1024];
    threadgroup int ci[1024];
    threadgroup float tot[32];
    threadgroup float all[2];
    threadgroup atomic_int cut[3];
    cl[tid] = -INFINITY; ci[tid] = 0x7fffffff;
    if (tid < 3) { atomic_store_explicit(&cut[tid], 0x7fffffff, memory_order_relaxed); }
    uint kmx = 0u, kmn = 0xffffffffu;
    for (int j = tid; j < nv; j += 1024) { const uint key = ds_fkey(sc[j]); kmx = max(kmx, key); kmn = min(kmn, key); }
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
            const uint key = ds_fkey(sc[j]);
            if ((key & pmask) == prefix) { atomic_fetch_add_explicit(hc + ((key >> sh) & 255u), 1u, memory_order_relaxed); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            uint h[8]; uint s = 0u;
            for (int b = 0; b < 8; b++) {
                uint x = 0u;
                for (int c = 0; c < 8; c++) { x += hist[c * 256 + lane * 8 + b]; }
                h[b] = x; s += x;
            }
            const uint total = simd_sum(s);
            uint a = total - simd_prefix_inclusive_sum(s);
            for (int b = 7; b >= 0; b--) {
                if (a < (uint)need && a + h[b] >= (uint)need) { pre_s[0] = (uint)(lane * 8 + b); pre_s[1] = (uint)need - a; }
                a += h[b];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= pre_s[0] << sh; pmask |= 255u << sh; need = (int)pre_s[1];
        top = sh - 1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint thr = prefix;
    const int per = (nv + 1023) / 1024;
    const int j0 = min((int)tid * per, nv), j1 = min(j0 + per, nv);
    uint gt = 0, eq = 0;
    for (int j = j0; j < j1; j++) { const uint key = ds_fkey(sc[j]); gt += key > thr ? 1u : 0u; eq += key == thr ? 1u : 0u; }
    const uint xg = simd_prefix_exclusive_sum(gt), xe = simd_prefix_exclusive_sum(eq);
    const uint tg_ = simd_sum(gt), te = simd_sum(eq);
    if (lane == 0) { red[sg] = tg_; red[32 + sg] = te; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const uint a = red[lane], e = red[32 + lane];
        const uint ax = simd_prefix_exclusive_sum(a), ex = simd_prefix_exclusive_sum(e), at = simd_sum(a);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        red[lane] = ax; red[32 + lane] = ex;
        if (lane == 0) { pre_s[0] = at; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total_gt = pre_s[0];
    uint pg = red[sg] + xg, pe = total_gt + red[32 + sg] + xe;
    for (int j = j0; j < j1; j++) {
        const float f = sc[j];
        const uint key = ds_fkey(f);
        if (key > thr) { if (pg < 1024u) { cl[pg] = f; ci[pg] = j; } pg++; }
        else if (key == thr) { if (pe < total_gt + (uint)need && pe < 1024u) { cl[pe] = f; ci[pe] = j; } pe++; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 2; k <= 1024; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            const uint i = tid, l = tid ^ j;
            if (l > i) {
                const float a = cl[i], b = cl[l]; const int ia = ci[i], ib = ci[l];
                const bool b_first = b > a || (b == a && ib < ia);
                const bool a_first = a > b || (a == b && ia < ib);
                if ((i & k) == 0 ? b_first : a_first) { cl[i] = b; cl[l] = a; ci[i] = ib; ci[l] = ia; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const float l0 = cl[0];
    const float my = cl[tid];
    if (top_p < 1.0f) {
        const float e = (int)tid < K ? exp(my - l0) : 0.0f;
        const float cs = ds_tg_scan(e, tot, lane, sg, all);
        const float Z = all[0];
        if ((int)tid < K && cs / Z >= top_p) { atomic_fetch_min_explicit(&cut[0], (int)tid + 1, memory_order_relaxed); }
    }
    if (min_p > 0.0f) {
        const float ml = l0 + log(min_p);
        if (tid >= 1 && (int)tid < K && my < ml) { atomic_fetch_min_explicit(&cut[1], (int)tid, memory_order_relaxed); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int n = min(K, min(atomic_load_explicit(&cut[0], memory_order_relaxed), atomic_load_explicit(&cut[1], memory_order_relaxed)));
    const float w = (int)tid < n ? exp(my / temp - l0 / temp) : 0.0f;
    const float W = ds_tg_scan(w, tot, lane, sg, all);
    const float S = all[0];
    threadgroup float wd_s[1];
    threadgroup int jd_s[1];
    if (tid == 0) { wd_s[0] = 0.0f; jd_s[0] = 0x7fffffff; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (draft >= 0 && (int)tid < n && ci[tid] == draft) { wd_s[0] = w; jd_s[0] = (int)tid; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float wd = wd_s[0]; const int jd = jd_s[0];
    if (draft >= 0 && u * S < wd) {
        if (tid == 0) { out[row] = draft; acc[row] = 1; }
        return;
    }
    const float target = draft >= 0 ? v * (S - wd) : u * S;
    const float Wr = W - ((int)tid >= jd ? wd : 0.0f);
    if ((int)tid < n && (int)tid != jd && Wr >= target) { atomic_fetch_min_explicit(&cut[2], (int)tid, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int sel = atomic_load_explicit(&cut[2], memory_order_relaxed);
        if (sel >= n) { sel = (n - 1 == jd && n > 1) ? n - 2 : n - 1; }
        sel = max(sel, 0);
        const int pick = ci[sel];
        out[row] = (draft >= 0 && S - wd <= 0.0f) ? draft : (pick >= 0 && pick < nv ? pick : 0);
        if (draft >= 0) { acc[row] = 0; }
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
static P1847: Part = Part {
    id: "ds_pick:1847",
    ord: 1847,
    text: S1847,
};
konyok_core::register!(MslRegistry, P1847);
