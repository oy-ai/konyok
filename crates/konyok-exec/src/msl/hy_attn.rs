// SPDX-License-Identifier: Apache-2.0

//! L-hy-03 (W3, T-L): MSL moved verbatim from the old engine ( §3.3). One
//! [`MslPart`] per cited range, id `hy_attn:<ord>`, `ord` = the range's first line at `4c1df10`.
//! A range runs to the line before the next part's first line (the next kernel's lead comment
//! included), so the graph parts of a flavor, by `ord`, rebuild its `GRAPH` string exactly.

use crate::plan::{LibFmts, MslPart, MslRegistry};

/// `hy:msl.rs` `HY` from line 204 (lines 204–353).
const S204: &str = r#"static inline float2 hy_rope_cs(float pos, int i, int n, float base) {
    const float th = pos * exp2(log2(base) * (-2.0f * (float)i / (float)n));
    return float2(precise::cos(th), precise::sin(th));
}

kernel void hy_qkv(device float* qa [[buffer(0)]], device const float* qnw [[buffer(1)]], device const float* kv [[buffer(2)]],
                   device const float* kvnw [[buffer(3)]], device half* kc [[buffer(4)]], constant ulong* info [[buffer(5)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int ql = (int)info[0]; const int kvl = (int)info[1]; const int nr = (int)info[2];
    const float eps = as_type<float>((uint)info[3]); const ulong p0 = info[4]; const float base = as_type<float>((uint)info[5]);
    const ulong t = tg.y;
    threadgroup float sh[8];
    if (tg.x == 0) {
        device float* r = qa + t * (ulong)ql;
        float ss = 0.f;
        for (int i = tid; i < ql; i += 256) { ss += r[i] * r[i]; }
        ss = ds_tg_sum256(ss, sh, tid);
        const float sc = 1.0f / sqrt(ss / (float)ql + eps);
        for (int i = tid; i < ql; i += 256) { r[i] = r[i] * sc * qnw[i]; }
        return;
    }
    const int row = kvl + nr;
    device const float* r = kv + t * (ulong)row;
    device half* o = kc + (p0 + t) * (ulong)row;
    float ss = 0.f;
    for (int i = tid; i < kvl; i += 256) { ss += r[i] * r[i]; }
    ss = ds_tg_sum256(ss, sh, tid);
    const float sc = 1.0f / sqrt(ss / (float)kvl + eps);
    for (int i = tid; i < kvl; i += 256) { o[i] = (half)(r[i] * sc * kvnw[i]); }
    if (tid < (ushort)(nr / 2)) {
        const int i = tid;
        const float2 cs = hy_rope_cs((float)(p0 + t), i, nr, base);
        const float x0 = r[kvl + i], x1 = r[kvl + i + nr / 2];
        o[kvl + i] = (half)(x0 * cs.x - x1 * cs.y);
        o[kvl + i + nr / 2] = (half)(x0 * cs.y + x1 * cs.x);
    }
}
kernel void hy_qrope(device float* q [[buffer(0)]], constant ulong* info [[buffer(1)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int nh = (int)info[0]; const int hk = (int)info[1]; const int nr = (int)info[2];
    const ulong p0 = info[3]; const float base = as_type<float>((uint)info[4]);
    const ulong t = tg.y;
    device float* r = q + (t * nh + tg.x) * (ulong)hk + (hk - nr);
    for (int i = tid; i < nr / 2; i += 32) {
        const float2 cs = hy_rope_cs((float)(p0 + t), i, nr, base);
        const float x0 = r[i], x1 = r[i + nr / 2];
        r[i] = x0 * cs.x - x1 * cs.y;
        r[i + nr / 2] = x0 * cs.y + x1 * cs.x;
    }
}
kernel void hy_attn(device const float* q [[buffer(0)]], device const float* qr [[buffer(1)]], device const half* kc [[buffer(2)]],
                    device const float* sinks [[buffer(3)]], device float* o [[buffer(4)]], device float* ml [[buffer(5)]],
                    device const int* sel [[buffer(6)]], device const int* scnt [[buffer(7)]], constant ulong* info [[buffer(8)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int nh = (int)info[0]; const int hk = (int)info[1]; const ulong p0 = info[2];
    const float scale = as_type<float>((uint)info[3]); const int nsplit = (int)info[4]; const int chunk = (int)info[5];
    const int h = (int)tg.x * 4 + sg;
    const ulong t = tg.y;
    const int K = (int)info[7];
    const int nk = K > 0 ? scnt[t] : (int)(p0 + t) + 1;
    device const int* lst = sel + t * (ulong)max(K, 1);
    const int kb = nsplit > 1 ? (int)tg.z * chunk : 0;
    const int ke = nsplit > 1 ? min(nk, kb + chunk) : nk;
    device const float4* qv = (device const float4*)(q + (t * nh + h) * 512ul + lane * 16);
    float4 ql[4];
    for (int i = 0; i < 4; i++) { ql[i] = qv[i] * scale; }
    device const float* qp = qr + (t * nh + h) * (ulong)hk + (hk - 64);
    const float2 cs = hy_rope_cs((float)(p0 + t), lane, 64, as_type<float>((uint)info[6]));
    const float q0 = qp[lane], q1 = qp[lane + 32];
    const float2 qpe = float2(q0 * cs.x - q1 * cs.y, q0 * cs.y + q1 * cs.x) * scale;
    float m = nsplit > 1 ? -INFINITY : sinks[h];
    float l = nsplit > 1 ? 0.f : 1.f;
    float4 acc[4] = {float4(0.f), float4(0.f), float4(0.f), float4(0.f)};
    for (int jj = kb; jj < ke; jj++) {
        const int j = K > 0 ? lst[jj] : jj;
        device const half* kr = kc + (ulong)j * 576;
        device const half4* kv = (device const half4*)(kr + lane * 16);
        float4 v[4];
        float s = 0.f;
        for (int i = 0; i < 4; i++) { v[i] = float4(kv[i]); s += dot(ql[i], v[i]); }
        s += qpe.x * (float)kr[512 + lane] + qpe.y * (float)kr[544 + lane];
        s = simd_sum(s);
        if (s > m) {
            const float c = exp(m - s);
            l = l * c + 1.f;
            for (int i = 0; i < 4; i++) { acc[i] = acc[i] * c + v[i]; }
            m = s;
        } else {
            const float p = exp(s - m);
            l += p;
            for (int i = 0; i < 4; i++) { acc[i] += p * v[i]; }
        }
    }
    if (nsplit > 1) {
        device float4* out = (device float4*)(o + ((t * nsplit + tg.z) * nh + h) * 512ul + lane * 16);
        for (int i = 0; i < 4; i++) { out[i] = acc[i]; }
        if (lane == 0) { device float* mlr = ml + ((t * nsplit + tg.z) * nh + h) * 2; mlr[0] = m; mlr[1] = l; }
        return;
    }
    const float il = 1.0f / l;
    device float4* out = (device float4*)(o + (t * nh + h) * 512ul + lane * 16);
    for (int i = 0; i < 4; i++) { out[i] = acc[i] * il; }
}
kernel void hy_attn_comb(device const float* part [[buffer(0)]], device const float* ml [[buffer(1)]], device const float* sinks [[buffer(2)]],
                         device float* o [[buffer(3)]], device const int* scnt [[buffer(4)]], constant ulong* info [[buffer(5)]],
                         uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int nh = (int)info[0]; const int ns = (int)info[1]; const int chunk = (int)info[2]; const ulong p0 = info[3];
    const int h = (int)tg.x; const ulong t = tg.y;
    const int nk = info[4] > 0 ? scnt[t] : (int)(p0 + t) + 1;
    const int used = min(ns, (nk + chunk - 1) / chunk);
    float m = sinks[h];
    for (int s = 0; s < used; s++) { m = max(m, ml[((t * ns + s) * nh + h) * 2]); }
    float l = exp(sinks[h] - m);
    float4 acc = float4(0.f);
    for (int s = 0; s < used; s++) {
        device const float* mlr = ml + ((t * ns + s) * nh + h) * 2;
        const float c = exp(mlr[0] - m);
        l += mlr[1] * c;
        acc += c * ((device const float4*)(part + ((t * ns + s) * nh + h) * 512ul))[tid];
    }
    ((device float4*)(o + (t * nh + h) * 512ul))[tid] = acc / l;
}
kernel void hy_gate_mul(device float* a [[buffer(0)]], device const float* g [[buffer(1)]], constant ulong* info [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    if ((ulong)i >= info[0]) { return; }
    a[i] *= 1.0f / (1.0f + exp(-g[i]));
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
static P204: Part = Part {
    id: "hy_attn:204",
    ord: 204,
    text: S204,
};
konyok_core::register!(MslRegistry, P204);