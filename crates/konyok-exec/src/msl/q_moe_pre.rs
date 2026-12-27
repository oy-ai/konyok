// SPDX-License-Identifier: Apache-2.0

//! L-q-09 (W3, T-L): MSL moved verbatim from the old engine ( §3.3). One
//! [`MslPart`] per cited range, id `q_moe_pre:<ord>`, `ord` = the range's first line at `4c1df10`.
//! A range runs to the line before the next part's first line (the next kernel's lead comment
//! included), so the graph parts of a flavor, by `ord`, rebuild its `GRAPH` string exactly.

use crate::plan::{LibFmts, MslPart, MslRegistry};

/// `q:metal/msl.rs` `GRAPH` from line 583 (at `4c1df10`; lines 587–600 of the current plugin file).
const S583: &str = r#"kernel void q_splitk_reduce(device const float* part [[buffer(0)]], device float* out [[buffer(1)]], constant ulong* info [[buffer(2)]],
                            uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const ulong rows = info[0], T = info[1]; const int nc = (int)info[2];
    const ulong r = tg.x * 256 + tid; const ulong t = tg.y;
    if (r >= rows) { return; }
    float a = 0.f;
    for (int c = 0; c < nc; c++) { a += part[((ulong)c * T + t) * rows + r]; }
    out[t * rows + r] = info[3] != 0 ? q_silu(a * as_type<float>((uint)info[4])) : a;
}

"#;
/// `q:metal/msl.rs` `GRAPH` from line 1511 (at `4c1df10`; lines 1619–1625 of the current plugin file).
const S1511: &str = r#"kernel void q_act(device float* x [[buffer(0)]], constant ulong* info [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if ((ulong)i >= info[0]) { return; }
    x[i] = q_silu(x[i] * as_type<float>((uint)info[1]));
}
"#;
/// `q:metal/msl.rs` `GRAPH` from line 1699 (at `4c1df10`; lines 1811–1884 of the current plugin file).
const S1699: &str = r#"kernel void q_copy(device const float* a [[buffer(0)]], device float* b [[buffer(1)]], constant ulong* info [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if ((ulong)i < info[0]) { b[i] = a[i]; }
}
kernel void q_to_half(device const float* x [[buffer(0)]], device half* xa [[buffer(1)]], constant ulong* info [[buffer(2)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const ulong K = info[0], xs = info[2];
    const ulong t = tg.y; const ulong k = tg.x * 256 + tid;
    if (k >= K) { return; }
    xa[t * K + k] = (half)x[t * xs + k];
}
kernel void q_gather_half(device const float* x [[buffer(0)]], device const int* xrows [[buffer(1)]], device half* xa [[buffer(2)]],
                          constant ulong* info [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const ulong K = info[0]; const ulong i = tg.y; const ulong k = tg.x * 256 + tid;
    if (k >= K) { return; }
    xa[i * K + k] = (half)x[(ulong)xrows[i] * K + k];
}

kernel void q_swiglu(device const float* g [[buffer(0)]], device const float* u [[buffer(1)]], device half* oh [[buffer(2)]],
                     device float* of [[buffer(3)]], constant ulong* info [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if ((ulong)i >= info[0]) { return; }
    const float r = q_silu(g[i]) * u[i];
    if (info[1] == 0) { oh[i] = (half)r; } else { of[i] = r; }
}
kernel void q_swiglu_cat(device const float* gu [[buffer(0)]], device float* o [[buffer(1)]], constant ulong* info [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    if ((ulong)i >= info[1]) { return; }
    const ulong ff = info[0]; const ulong t = (ulong)i / ff, j = (ulong)i % ff;
    o[i] = q_silu(gu[t * 2 * ff + j]) * gu[t * 2 * ff + ff + j];
}
kernel void q_moe_tiles(device const uint* tab [[buffer(0)]], device uint* tl [[buffer(1)]], constant ulong* info [[buffer(2)]],
                        ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint part[32];
    const uint ne = (uint)info[0]; const uint rt = (uint)info[1];
    const uint cnt = tid < ne ? tab[3 * tid + 2] : 0u;
    const uint n = (cnt + rt - 1) / rt;
    const uint ex = simd_prefix_exclusive_sum(n);
    if (lane == 31) { part[sg] = ex + n; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint off = 0, tot = 0;
    for (ushort j = 0; j < 32; j++) { const uint v = part[j]; off += j < sg ? v : 0u; tot += v; }
    off += ex;
    for (uint j = 0; j < n; j++) { tl[2 + 2 * (off + j)] = tid; tl[3 + 2 * (off + j)] = j * rt; }
    if (tid == 0) { tl[0] = tot; }
}
kernel void q_combine(device const float* yg [[buffer(0)]], device const int* inv [[buffer(1)]], device const float* w [[buffer(2)]],
                      device const float* sh [[buffer(3)]], device const float* sgate [[buffer(4)]], device float* out [[buffer(5)]],
                      constant ulong* info [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const ulong n = info[0]; const int k = (int)info[1];
    const ulong t = tg.y; const ulong i = tg.x * 256 + tid;
    if (i >= n) { return; }
    float acc = 0.f;
    for (int s = 0; s < k; s++) { const ulong z = t * k + s; acc += yg[(ulong)inv[z] * n + i] * w[z]; }
    out[t * n + i] = acc + sh[t * n + i] * sgate[t];
}
kernel void q_vmap(device int* am [[buffer(0)]], device const uint* map [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) { am[0] = (int)map[am[0]]; }
}
"#;
/// `q:metal/msl.rs` `MOE_STAGE` (not in the library: the prefill GEMM sources include it).
const S2308: &str = r#"
static inline uint q_u32(device const ushort* p) { return (uint)p[0] | ((uint)p[1] << 16); }
static inline void qst16_q4k(device const uchar* w, int k0, threadgroup half* dst) {
    device const uchar* b = w + (k0 / 256) * 144;
    const int kb = k0 % 256;
    const int j = kb / 32;
    const uchar2 sm = kq_sm(j, b + 4);
    const float d1 = kq_h(b) * (float)sm.x;
    const float m1 = kq_h(b + 2) * (float)sm.y;
    device const uint* q = (device const uint*)(b + 16 + 32 * (kb / 64) + (kb % 32));
    const uint sh = (j & 1) * 4;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const uchar4 u = as_type<uchar4>((q[i] >> sh) & 0x0F0F0F0Fu);
        *(threadgroup half4*)(dst + 4 * i) = half4(d1 * float4(u) - m1);
    }
}
static inline void qst16_q5k(device const uchar* w, int k0, threadgroup half* dst) {
    device const uchar* b = w + (k0 / 256) * 176;
    const int kb = k0 % 256;
    const int j = kb / 32;
    const uchar2 sm = kq_sm(j, b + 4);
    const float d1 = kq_h(b) * (float)sm.x;
    const float m1 = kq_h(b + 2) * (float)sm.y;
    device const uint* q = (device const uint*)(b + 48 + 32 * (kb / 64) + (kb % 32));
    device const uint* h = (device const uint*)(b + 16 + (kb % 32));
    const uint sh = (j & 1) * 4;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const uchar4 u = as_type<uchar4>(((q[i] >> sh) & 0x0F0F0F0Fu) | (((h[i] >> (uint)j) & 0x01010101u) << 4));
        *(threadgroup half4*)(dst + 4 * i) = half4(d1 * float4(u) - m1);
    }
}
static inline void qst16_q51(device const uchar* w, int k0, threadgroup half* dst) {
    device const uchar* b = w + (k0 / 32) * 24;
    const float d = kq_h(b), m = kq_h(b + 2);
    const uint qh = q_u32((device const ushort*)(b + 4));
    const int hf = (k0 % 32) / 16;
    device const uint* q = (device const uint*)(b + 8);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const uint lo = (q[i] >> (4 * hf)) & 0x0F0F0F0Fu;
        const uint hb = (qh >> (16 * hf + 4 * i));
        const uint hi = ((hb & 1u) | ((hb & 2u) << 7) | ((hb & 4u) << 14) | ((hb & 8u) << 21)) << 4;
        const uchar4 u = as_type<uchar4>(lo | hi);
        *(threadgroup half4*)(dst + 4 * i) = half4(float4(u) * d + m);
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
static P583: Part = Part {
    id: "q_moe_pre:583",
    ord: 583,
    text: S583,
};
konyok_core::register!(MslRegistry, P583);
static P1511: Part = Part {
    id: "q_moe_pre:1511",
    ord: 1511,
    text: S1511,
};
konyok_core::register!(MslRegistry, P1511);
static P1699: Part = Part {
    id: "q_moe_pre:1699",
    ord: 1699,
    text: S1699,
};
konyok_core::register!(MslRegistry, P1699);
static P2308: Part = Part {
    id: "q_moe_pre:2308",
    ord: 2308,
    text: S2308,
};
konyok_core::register!(MslRegistry, P2308);