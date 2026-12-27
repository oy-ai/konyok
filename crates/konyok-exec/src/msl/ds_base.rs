// SPDX-License-Identifier: Apache-2.0

//! L-ds-01 (T-L, W3): the DeepSeek MSL base, moved verbatim from `ds:metal/msl.rs:55–75`
//! (`BF16_BODY`) and `76–120` (`HELPERS`). One [`MslPart`] per range, `ord` = its first line.

use crate::plan::{LibFmts, MslPart, MslRegistry};

const BF16_BODY: &str = r#"
static inline float4 ds_bf4(ushort4 u) {
    return float4(as_type<float>((uint)u.x << 16), as_type<float>((uint)u.y << 16), as_type<float>((uint)u.z << 16), as_type<float>((uint)u.w << 16));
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
        yv = ds_round_bf16(yv);
        for (short r = 0; r < NR; r++) { sumf[r] += dot(ds_bf4(rp[r][i]), yv); }
    }
    for (short r = 0; r < NR; r++) { res[r] = simd_sum(sumf[r]); }
}
"#;
const HELPERS: &str = r#"
static inline float4 ds_round_bf16(float4 v) {
    uint4 u = as_type<uint4>(v);
    u = (u + (0x7fffu + ((u >> 16) & 1u))) & 0xffff0000u;
    return as_type<float4>(u);
}
static inline float ds_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
struct DsRope { float base; float fs; float ext; float af; float c0; float c1; int n_dims; };
static inline DsRope ds_rope_of(constant ulong* p) {
    DsRope r;
    r.base = as_type<float>((uint)p[0]); r.fs = as_type<float>((uint)p[1]); r.ext = as_type<float>((uint)p[2]);
    r.af = as_type<float>((uint)p[3]); r.c0 = as_type<float>((uint)p[4]); r.c1 = as_type<float>((uint)p[5]);
    r.n_dims = (int)p[6];
    return r;
}
static inline float2 ds_rope_cs(DsRope r, float pos, int i, float sign) {
    const float extrap = pos * exp2(log2(r.base) * (-2.0f * (float)i / (float)r.n_dims));
    const float interp = r.fs * extrap;
    float t = interp;
    float ms = r.af;
    if (r.ext != 0.0f) {
        const float y = ((float)i - r.c0) / max(0.001f, r.c1 - r.c0);
        const float ramp = 1.0f - min(1.0f, max(0.0f, y));
        const float mix = ramp * r.ext;
        t = interp * (1.0f - mix) + extrap * mix;
        ms *= 1.0f + 0.1f * log(1.0f / r.fs);
    }
    return float2(precise::cos(t) * ms, precise::sin(t) * ms * sign);
}
static inline float ds_tg_sum256(float v, threadgroup float* sh, ushort tid) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31) == 0) { sh[tid >> 5] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.f;
    for (int i = 0; i < 8; i++) { s += sh[i]; }
    return s;
}
"#;
struct Base {
    id: &'static str,
    ord: u32,
    text: &'static str,
}
impl konyok_core::Plugin for Base {
    fn id(&self) -> &'static str {
        self.id
    }
}
impl MslPart for Base {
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
static BF16: Base = Base {
    id: "ds_base:55",
    ord: 55,
    text: BF16_BODY,
};
static HELPERS_PART: Base = Base {
    id: "ds_base:76",
    ord: 76,
    text: HELPERS,
};
konyok_core::register!(MslRegistry, BF16);
konyok_core::register!(MslRegistry, HELPERS_PART);