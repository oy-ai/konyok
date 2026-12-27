// SPDX-License-Identifier: Apache-2.0

//! L-q-01 (T-L, W3): the qwen4exp MSL base, moved verbatim from `q:metal/msl.rs:53–92`
//! (`BF16_BODY`, `HELPERS`). One [`MslPart`], `ord` = its first line; its text is `HELPERS` then
//! `BF16_BODY`, the order in which the old `library` joins them.

use crate::plan::{LibFmts, MslPart, MslRegistry};

const BF16_BODY: &str = r#"
static inline float4 q_bf4(ushort4 u) {
    return float4(as_type<float>((uint)u.x << 16), as_type<float>((uint)u.y << 16), as_type<float>((uint)u.z << 16), as_type<float>((uint)u.w << 16));
}
static inline float4 q_round_bf16(float4 v) {
    uint4 u = as_type<uint4>(v);
    u = (u + (0x7fffu + ((u >> 16) & 1u))) & 0xffff0000u;
    return as_type<float4>(u);
}
template<int NR>
static inline void mv_bf16(device const uchar* w, ulong rb, int rows, int r0, device const float* y, int K, ushort tiisg, thread float* res) {
    device const ushort4* rp[NR];
    for (short r = 0; r < NR; r++) { rp[r] = (device const ushort4*)(w + (ulong)min(r0 + r, rows - 1) * rb); }
    float sumf[NR] = { 0.f };
    device const float4* y4 = (device const float4*)y;
    const int n4 = K / 4;
    for (int i = tiisg; i < n4; i += 32) {
        float4 yv = y4[i];
        for (short r = 0; r < NR; r++) { sumf[r] += dot(q_bf4(rp[r][i]), yv); }
    }
    for (short r = 0; r < NR; r++) { res[r] = simd_sum(sumf[r]); }
}
"#;

const HELPERS: &str = r#"
static inline float q_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float q_silu(float x) { return x / (1.0f + exp(-x)); }
static inline float q_softplus(float x) { return x > 20.0f ? x : log(1.0f + exp(x)); }
static inline float q_tg_sum256(float v, threadgroup float* sh, ushort tid) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31) == 0) { sh[tid >> 5] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.f;
    for (int i = 0; i < 8; i++) { s += sh[i]; }
    return s;
}
"#;
struct Base;
impl konyok_core::Plugin for Base {
    fn id(&self) -> &'static str {
        "q_base:53"
    }
}
impl MslPart for Base {
    fn flavor(&self) -> &'static str {
        "q"
    }
    fn ord(&self) -> u32 {
        53
    }
    fn src(&self, _f: &LibFmts) -> String {
        format!("{HELPERS}{BF16_BODY}")
    }
}
static BASE: Base = Base;
konyok_core::register!(MslRegistry, BASE);