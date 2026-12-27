// SPDX-License-Identifier: Apache-2.0

//! L-q-05 (W3, T-L): MSL moved verbatim from the old engine ( §3.3). One
//! [`MslPart`] per cited range, id `q_attn:<ord>`, `ord` = the range's first line at `4c1df10`.
//! A range runs to the line before the next part's first line (the next kernel's lead comment
//! included), so the graph parts of a flavor, by `ord`, rebuild its `GRAPH` string exactly.

use crate::plan::{LibFmts, MslPart, MslRegistry};

/// `q:metal/msl.rs` `GRAPH` from line 597 (at `4c1df10`; lines 601–835 of the current plugin file).
const S597: &str = r#"kernel void q_attn_prep(device const float* qf [[buffer(0)]], device const float* kin [[buffer(1)]], device const float* vin [[buffer(2)]],
                        device const float* qn [[buffer(3)]], device const float* kn [[buffer(4)]], device float* q [[buffer(5)]],
                        device half* kc [[buffer(6)]], device half* vc [[buffer(7)]], device half* qh [[buffer(8)]], constant ulong* info [[buffer(9)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[8];
    threadgroup float xs[256];
    const int nh = (int)info[0]; const int nkv = (int)info[1]; const int hd = (int)info[2]; const int nrot = (int)info[3];
    const float base = as_type<float>((uint)info[4]); const float eps = as_type<float>((uint)info[5]);
    const ulong t = tg.y; const int h = (int)tg.x + (int)info[7];
    const ulong pos = info[6] + t;
    const bool isq = h < nh;
    const int hh = isq ? h : h - nh;
    float v = isq ? qf[(t * nh + hh) * 2 * hd + tid] : kin[(t * nkv + hh) * hd + tid];
    const float ss = q_tg_sum256(v * v, sh, tid);
    const float sc = 1.0f / sqrt(ss / (float)hd + eps);
    v = (v * sc) * (isq ? qn[tid] : kn[tid]);
    xs[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int half_rot = nrot / 2;
    if (tid < nrot) {
        const int i = tid < half_rot ? tid : tid - half_rot;
        const float theta = (float)pos * pow(base, -2.0f * (float)i / (float)nrot);
        const float c = cos(theta), s = sin(theta);
        const float x0 = xs[i], x1 = xs[i + half_rot];
        v = tid < half_rot ? x0 * c - x1 * s : x0 * s + x1 * c;
    }
    if (isq) {
        q[(t * nh + hh) * hd + tid] = v;
        qh[(t * nh + hh) * hd + tid] = (half)v;
    } else {
        kc[(pos * nkv + hh) * hd + tid] = (half)v;
        vc[(pos * nkv + hh) * hd + tid] = (half)vin[(t * nkv + hh) * hd + tid];
    }
}

kernel void q_attn(device const float* q [[buffer(0)]], device const half* kc [[buffer(1)]], device const half* vc [[buffer(2)]],
                   device const float* qf [[buffer(3)]], device float* out [[buffer(4)]], device const uchar* keep [[buffer(5)]], constant ulong* info [[buffer(6)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int HD = 256;
    threadgroup float sm[8], sl[8];
    threadgroup float so[8][HD];
    const int nh = (int)info[0]; const int nkv = (int)info[1]; const ulong pos0 = info[2];
    const float scale = as_type<float>((uint)info[3]);
    const int h = (int)tg.x; const ulong t = tg.y;
    const int hk = h / (nh / nkv);
    const int nk = (int)(pos0 + t) + 1;
    device const float* qr = q + (t * nh + h) * HD + lane * 8;
    float4 q0 = *(device const float4*)qr * scale;
    float4 q1 = *(device const float4*)(qr + 4) * scale;
    float m = -INFINITY, l = 0.f;
    float4 o0 = 0.f, o1 = 0.f;
    const bool sel = info[4] != 0; const int kp = (int)info[5];
    device const uchar* kt = keep + t * info[6];
    const int full = sel ? (nk / kp) * kp : 0;
    for (int j = sg; j < nk; j += 8) {
        if (j < full && kt[j / kp] == 0) { continue; }
        device const half* kr = kc + ((ulong)j * nkv + hk) * HD + lane * 8;
        const float4 k0 = float4(*(device const half4*)kr), k1 = float4(*(device const half4*)(kr + 4));
        const float s = simd_sum(dot(q0, k0) + dot(q1, k1));
        const float mn = max(m, s);
        const float c = exp(m - mn), p = exp(s - mn);
        device const half* vr = vc + ((ulong)j * nkv + hk) * HD + lane * 8;
        const float4 v0 = float4(*(device const half4*)vr), v1 = float4(*(device const half4*)(vr + 4));
        o0 = o0 * c + v0 * p; o1 = o1 * c + v1 * p;
        l = l * c + p;
        m = mn;
    }
    if (lane == 0) { sm[sg] = m; sl[sg] = l; }
    for (int i = 0; i < 4; i++) { so[sg][lane * 8 + i] = o0[i]; so[sg][lane * 8 + 4 + i] = o1[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) { return; }
    float M = sm[0];
    for (int g = 1; g < 8; g++) { M = max(M, sm[g]); }
    float L = 0.f;
    float acc[8] = { 0.f };
    for (int g = 0; g < 8; g++) {
        const float c = sm[g] == -INFINITY ? 0.f : exp(sm[g] - M);
        L += sl[g] * c;
        for (int i = 0; i < 8; i++) { acc[i] += so[g][lane * 8 + i] * c; }
    }
    device const float* gr = qf + (t * nh + h) * 2 * HD + HD + lane * 8;
    device float* orow = out + (t * nh + h) * HD + lane * 8;
    for (int i = 0; i < 8; i++) { orow[i] = acc[i] / L * q_sigmoid(gr[i]); }
}
kernel void q_attn2(device const float* q [[buffer(0)]], device const half* kc [[buffer(1)]], device const half* vc [[buffer(2)]],
                    device const float* qf [[buffer(3)]], device float* out [[buffer(4)]], device const uchar* keep [[buffer(5)]], constant ulong* info [[buffer(6)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int HD = 256;
    threadgroup float4 qs[HD / 4];
    threadgroup float sm[8], sl[8];
    threadgroup float so[8][HD];
    const int nh = (int)info[0]; const int nkv = (int)info[1]; const ulong pos0 = info[2];
    const float scale = as_type<float>((uint)info[3]);
    const int h = (int)tg.x; const ulong t = tg.y;
    const int hk = h / (nh / nkv);
    const int nk = (int)(pos0 + t) + 1;
    const bool sel = info[4] != 0; const int kp = (int)info[5];
    device const uchar* kt = keep + t * info[6];
    const int full = sel ? (nk / kp) * kp : 0;
    if (tid < HD / 4) { qs[tid] = ((device const float4*)(q + (t * nh + h) * HD))[tid] * scale; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = -INFINITY, l = 0.f;
    float4 o0 = 0.f, o1 = 0.f;
    const ulong ks = (ulong)nkv * HD;
    for (int j0 = sg * 32; j0 < nk; j0 += 8 * 32) {
        const int j = j0 + lane;
        float sc = -INFINITY;
        if (j < nk && (j >= full || kt[j / kp] != 0)) {
            device const half4* kr = (device const half4*)(kc + (ulong)j * ks + (ulong)hk * HD);
            float a = 0.f;
            for (int i = 0; i < HD / 4; i++) { a += dot(float4(kr[i]), qs[i]); }
            sc = a;
        }
        const float mx = simd_max(sc);
        if (mx == -INFINITY) { continue; }
        const float mn = max(m, mx);
        const float c = exp(m - mn);
        const float p = sc == -INFINITY ? 0.f : exp(sc - mn);
        l = l * c + simd_sum(p);
        o0 *= c; o1 *= c;
        const int nj = min(32, nk - j0);
        for (int u = 0; u < nj; u++) {
            const float pu = simd_shuffle(p, (ushort)u);
            if (pu == 0.f) { continue; }
            device const half* vr = vc + (ulong)(j0 + u) * ks + (ulong)hk * HD + lane * 8;
            o0 += float4(*(device const half4*)vr) * pu;
            o1 += float4(*(device const half4*)(vr + 4)) * pu;
        }
        m = mn;
    }
    if (lane == 0) { sm[sg] = m; sl[sg] = l; }
    for (int i = 0; i < 4; i++) { so[sg][lane * 8 + i] = o0[i]; so[sg][lane * 8 + 4 + i] = o1[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) { return; }
    float M = sm[0];
    for (int g = 1; g < 8; g++) { M = max(M, sm[g]); }
    float L = 0.f;
    float acc[8] = { 0.f };
    for (int g = 0; g < 8; g++) {
        const float c = sm[g] == -INFINITY ? 0.f : exp(sm[g] - M);
        L += sl[g] * c;
        for (int i = 0; i < 8; i++) { acc[i] += so[g][lane * 8 + i] * c; }
    }
    device const float* gr = qf + (t * nh + h) * 2 * HD + HD + lane * 8;
    device float* orow = out + (t * nh + h) * HD + lane * 8;
    for (int i = 0; i < 8; i++) { orow[i] = acc[i] / L * q_sigmoid(gr[i]); }
}
kernel void q_attn_split(device const float* q [[buffer(0)]], device const half* kc [[buffer(1)]], device const half* vc [[buffer(2)]],
                         device float* part [[buffer(3)]], device const uchar* keep [[buffer(4)]], constant ulong* info [[buffer(5)]],
                         uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int HD = 256;
    threadgroup float sm[8], sl[8];
    threadgroup float so[8][HD];
    const int nh = (int)info[0]; const int nkv = (int)info[1]; const ulong pos0 = info[2];
    const float scale = as_type<float>((uint)info[3]);
    const int h = (int)tg.x; const ulong t = tg.y; const int z = (int)tg.z;
    const int chunk = (int)info[7]; const int nz = (int)info[8];
    const int hk = h / (nh / nkv);
    const int nk = (int)(pos0 + t) + 1;
    const int ja = z * chunk, jb = min(nk, ja + chunk);
    device const float* qr = q + (t * nh + h) * HD + lane * 8;
    const float4 q0 = *(device const float4*)qr * scale;
    const float4 q1 = *(device const float4*)(qr + 4) * scale;
    const bool sel = info[4] != 0; const int kp = (int)info[5];
    device const uchar* kt = keep + t * info[6];
    const int full = sel ? (nk / kp) * kp : 0;
    float m = -INFINITY, l = 0.f;
    float4 o0 = 0.f, o1 = 0.f;
    for (int j = ja + sg; j < jb; j += 8) {
        if (j < full && kt[j / kp] == 0) { continue; }
        device const half* kr = kc + ((ulong)j * nkv + hk) * HD + lane * 8;
        const float4 k0 = float4(*(device const half4*)kr), k1 = float4(*(device const half4*)(kr + 4));
        const float s = simd_sum(dot(q0, k0) + dot(q1, k1));
        const float mn = max(m, s);
        const float c = exp(m - mn), p = exp(s - mn);
        device const half* vr = vc + ((ulong)j * nkv + hk) * HD + lane * 8;
        const float4 v0 = float4(*(device const half4*)vr), v1 = float4(*(device const half4*)(vr + 4));
        o0 = o0 * c + v0 * p; o1 = o1 * c + v1 * p;
        l = l * c + p;
        m = mn;
    }
    if (lane == 0) { sm[sg] = m; sl[sg] = l; }
    for (int i = 0; i < 4; i++) { so[sg][lane * 8 + i] = o0[i]; so[sg][lane * 8 + 4 + i] = o1[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) { return; }
    float M = sm[0];
    for (int g = 1; g < 8; g++) { M = max(M, sm[g]); }
    float L = 0.f;
    float acc[8] = { 0.f };
    for (int g = 0; g < 8; g++) {
        const float c = sm[g] == -INFINITY ? 0.f : exp(sm[g] - M);
        L += sl[g] * c;
        for (int i = 0; i < 8; i++) { acc[i] += so[g][lane * 8 + i] * c; }
    }
    device float* pr = part + ((t * nh + h) * nz + z) * (HD + 2);
    if (lane == 0) { pr[0] = M; pr[1] = L; }
    for (int i = 0; i < 8; i++) { pr[2 + lane * 8 + i] = acc[i]; }
}
kernel void q_attn_comb(device const float* part [[buffer(0)]], device const float* qf [[buffer(1)]], device float* out [[buffer(2)]],
                        constant ulong* info [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int HD = 256;
    const int nh = (int)info[0]; const int nz = (int)info[1];
    const int h = (int)tg.x; const ulong t = tg.y;
    device const float* p0 = part + (t * nh + h) * nz * (HD + 2);
    float M = -INFINITY;
    for (int z = 0; z < nz; z++) { M = max(M, p0[z * (HD + 2)]); }
    float L = 0.f, a = 0.f;
    for (int z = 0; z < nz; z++) {
        device const float* pz = p0 + z * (HD + 2);
        const float c = pz[0] == -INFINITY ? 0.f : exp(pz[0] - M);
        L += pz[1] * c; a += pz[2 + tid] * c;
    }
    out[(t * nh + h) * HD + tid] = a / L * q_sigmoid(qf[(t * nh + h) * 2 * HD + HD + tid]);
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
static P597: Part = Part {
    id: "q_attn:597",
    ord: 597,
    text: S597,
};
konyok_core::register!(MslRegistry, P597);
