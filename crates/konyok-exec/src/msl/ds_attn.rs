// SPDX-License-Identifier: Apache-2.0

//! L-ds-06 (W3, T-L): MSL moved verbatim from the old engine ( §3.3). One
//! [`MslPart`] per cited range, id `ds_attn:<ord>`, `ord` = the range's first line at `4c1df10`.
//! A range runs to the line before the next part's first line (the next kernel's lead comment
//! included), so the graph parts of a flavor, by `ord`, rebuild its `GRAPH` string exactly.

use crate::plan::{LibFmts, MslPart, MslRegistry};

/// `ds:metal/msl.rs` `GRAPH` from line 272 at `4c1df10` (lines 276–632 of the current plugin file).
const S272: &str = r#"kernel void ds_attn(device const float* q [[buffer(0)]], device const half* kc [[buffer(1)]], device const half* rows [[buffer(2)]],
                    device const int* sel [[buffer(3)]], device const int* cnt [[buffer(4)]], device const float* sinks [[buffer(5)]],
                    device float* out [[buffer(6)]], constant ulong* info [[buffer(7)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int nh = (int)info[0]; const int p0 = (int)info[1]; const int nswa = (int)info[2]; const int ratio = (int)info[3];
    const int mode = (int)info[4]; const int selmax = (int)info[5]; const int roww = (int)info[6];
    const float scale = as_type<float>((uint)info[7]);
    const DsRope rp = ds_rope_of(info + 8);
    const int h = (int)tg.x; const int t = (int)tg.y; const int pos = p0 + t;
    const int HD = 512;
    device const float* qh = q + ((ulong)t * nh + h) * HD + lane * 16;
    float qv[16];
    for (int i = 0; i < 16; i++) { qv[i] = qh[i]; }
    if (info[15] != 0 && lane * 16 >= HD - rp.n_dims) {
        for (int pp = 0; pp < 8; pp++) {
            const float2 cs = ds_rope_cs(rp, (float)pos, (lane * 16 - (HD - rp.n_dims)) / 2 + pp, 1.0f);
            const float x0 = qv[2 * pp], x1 = qv[2 * pp + 1];
            qv[2 * pp] = x0 * cs.x - x1 * cs.y; qv[2 * pp + 1] = x0 * cs.y + x1 * cs.x;
        }
    }
    for (int i = 0; i < 16; i++) { qv[i] = (float)(half)qv[i]; }
    const int pend = info[16] > 0 ? p0 + (int)info[16] - 1 : pos;
    const int lo = max(0, pend + 1 - nswa);
    const int nwin = pend - lo + 1;
    int ncomp = 0;
    if (ratio > 0) { ncomp = mode == 1 ? (pos + 1) / ratio : (mode == 2 ? cnt[t] : 0); }
    const int total = nwin + ncomp;
    float m = -INFINITY, l = 0.f;
    float acc[16];
    for (int i = 0; i < 16; i++) { acc[i] = 0.f; }
    int j = sg;
    for (; j + 24 < total; j += 32) {
        float4 kv[4][4];
        float sc[4];
        for (int u = 0; u < 4; u++) {
            const int jj = j + 8 * u;
            device const half* k;
            if (jj < nwin) { k = kc + (ulong)(lo + jj) * HD; }
            else { const int r = mode == 1 ? jj - nwin : sel[(ulong)t * selmax + (jj - nwin)]; k = rows + (ulong)r * roww; }
            device const half4* k4 = (device const half4*)(k + lane * 16);
            float d = 0.f;
            for (int i = 0; i < 4; i++) {
                kv[u][i] = float4(k4[i]);
                d += dot(kv[u][i], float4(qv[4 * i], qv[4 * i + 1], qv[4 * i + 2], qv[4 * i + 3]));
            }
            sc[u] = d;
        }
        for (int u = 0; u < 4; u++) { sc[u] = simd_sum(sc[u]) * scale; }
        const float mn = max(max(m, max(sc[0], sc[1])), max(sc[2], sc[3]));
        const float c = exp(m - mn);
        float p[4];
        for (int u = 0; u < 4; u++) { p[u] = exp(sc[u] - mn); }
        l = l * c + (p[0] + p[1]) + (p[2] + p[3]);
        for (int i = 0; i < 4; i++) {
            const float4 a = float4(acc[4 * i], acc[4 * i + 1], acc[4 * i + 2], acc[4 * i + 3]) * c + p[0] * kv[0][i] + p[1] * kv[1][i] + p[2] * kv[2][i] + p[3] * kv[3][i];
            acc[4 * i] = a.x; acc[4 * i + 1] = a.y; acc[4 * i + 2] = a.z; acc[4 * i + 3] = a.w;
        }
        m = mn;
    }
    for (; j < total; j += 8) {
        device const half* k;
        if (j < nwin) { k = kc + (ulong)(lo + j) * HD; }
        else { const int r = mode == 1 ? j - nwin : sel[(ulong)t * selmax + (j - nwin)]; k = rows + (ulong)r * roww; }
        device const half4* k4 = (device const half4*)(k + lane * 16);
        float4 kv[4];
        float s = 0.f;
        for (int i = 0; i < 4; i++) {
            kv[i] = float4(k4[i]);
            s += dot(kv[i], float4(qv[4 * i], qv[4 * i + 1], qv[4 * i + 2], qv[4 * i + 3]));
        }
        s = simd_sum(s) * scale;
        const float mn = max(m, s);
        const float c = exp(m - mn);
        const float p = exp(s - mn);
        l = l * c + p;
        for (int i = 0; i < 4; i++) {
            acc[4 * i] = acc[4 * i] * c + p * kv[i].x; acc[4 * i + 1] = acc[4 * i + 1] * c + p * kv[i].y;
            acc[4 * i + 2] = acc[4 * i + 2] * c + p * kv[i].z; acc[4 * i + 3] = acc[4 * i + 3] * c + p * kv[i].w;
        }
        m = mn;
    }
    threadgroup float sm[8], sl[8];
    threadgroup float sa[8 * 512];
    if (lane == 0) { sm[sg] = m; sl[sg] = l; }
    for (int i = 0; i < 16; i++) { sa[sg * HD + lane * 16 + i] = acc[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sink = sinks[h];
    float M = sink;
    for (int g = 0; g < 8; g++) { M = max(M, sm[g]); }
    float L = exp(sink - M);
    float f[8];
    for (int g = 0; g < 8; g++) { f[g] = sm[g] == -INFINITY ? 0.f : exp(sm[g] - M); L += sl[g] * f[g]; }
    const float inv = 1.0f / L;
    threadgroup float ov[512];
    for (int d = tid; d < HD; d += 256) {
        float o = 0.f;
        for (int g = 0; g < 8; g++) { o += sa[g * HD + d] * f[g]; }
        ov[d] = o * inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int nrot = rp.n_dims;
    const int nope = HD - nrot;
    device float* oh = out + ((ulong)t * nh + h) * HD;
    for (int d = tid; d < HD; d += 256) {
        float o = ov[d];
        if (d >= nope) {
            const int i = (d - nope) / 2;
            const float2 cs = ds_rope_cs(rp, (float)pos, i, -1.0f);
            const float x0 = ov[nope + 2 * i], x1 = ov[nope + 2 * i + 1];
            o = ((d - nope) & 1) == 0 ? x0 * cs.x - x1 * cs.y : x0 * cs.y + x1 * cs.x;
        }
        oh[d] = o;
    }
}
static inline float ds_sum8x32(thread const float* v, ushort lane) {
    const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0, b2 = (lane & 4) != 0;
    float w[4];
    for (int k = 0; k < 4; k++) { const float snd = b4 ? v[k] : v[k + 4]; w[k] = (b4 ? v[k + 4] : v[k]) + simd_shuffle_xor(snd, 16); }
    float u[2];
    for (int k = 0; k < 2; k++) { const float snd = b3 ? w[k] : w[k + 2]; u[k] = (b3 ? w[k + 2] : w[k]) + simd_shuffle_xor(snd, 8); }
    float z = (b2 ? u[1] : u[0]) + simd_shuffle_xor(b2 ? u[0] : u[1], 4);
    z += simd_shuffle_xor(z, 2);
    z += simd_shuffle_xor(z, 1);
    return z;
}
kernel void ds_attn_fd(device const float* q [[buffer(0)]], device const half* kc [[buffer(1)]], device const half* rows [[buffer(2)]],
                       device const int* sel [[buffer(3)]], device const int* cnt [[buffer(4)]], device const float* sinks [[buffer(5)]],
                       device float* out [[buffer(6)]], device float* part [[buffer(7)]],
                       constant ulong* info [[buffer(8)]],
                       uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int nh = (int)info[0]; const int p0 = (int)info[1]; const int nswa = (int)info[2]; const int ratio = (int)info[3];
    const int mode = (int)info[4]; const int selmax = (int)info[5]; const int roww = (int)info[6];
    const float scale = as_type<float>((uint)info[7]);
    const DsRope rp = ds_rope_of(info + 8);
    const int CH = (int)info[16]; const int nsplit = (int)info[17]; const int T = (int)info[18];
    const int h0 = (int)tg.x * 8; const int s = (int)tg.y; const int t = (int)tg.z; const int pos = p0 + t;
    const int HD = 512;
    const int nrot = rp.n_dims; const int nope = HD - nrot;
    threadgroup float2 cs[64];
    threadgroup half qs[8 * 512];
    threadgroup float pt[64 * 8];
    threadgroup int koff[64];
    threadgroup float hm[8], hl[8];
    const int lo = max(0, pos + 1 - nswa);
    const int nwin = pos - lo + 1;
    int ncomp = 0;
    if (ratio > 0) { ncomp = mode == 1 ? (pos + 1) / ratio : (mode == 2 ? cnt[t] : 0); }
    const int total = nwin + ncomp;
    const int j0 = s * CH;
    const int nk = clamp(total - j0, 0, CH);
    if (tid < nrot / 2) { cs[tid] = ds_rope_cs(rp, (float)pos, tid, 1.0f); }
    if (tid < nk) {
        const int j = j0 + tid;
        koff[tid] = j < nwin ? lo + j : -1 - (mode == 1 ? j - nwin : sel[(ulong)t * selmax + (j - nwin)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 acc[8];
    for (int hh = 0; hh < 8; hh++) { acc[hh] = float2(0.f); }
    if (nk > 0) {
        device const float4* q4 = (device const float4*)(q + ((ulong)t * nh + h0) * HD);
        for (int i = tid; i < 8 * HD / 4; i += 256) {
            float4 v = q4[i];
            const int d = (i * 4) % HD;
            if (info[15] != 0 && d >= nope) {
                const int pi = (d - nope) / 2;
                float2 c = cs[pi];
                float x0 = v.x, x1 = v.y;
                v.x = x0 * c.x - x1 * c.y; v.y = x0 * c.y + x1 * c.x;
                c = cs[pi + 1];
                x0 = v.z; x1 = v.w;
                v.z = x0 * c.x - x1 * c.y; v.w = x0 * c.y + x1 * c.x;
            }
            ((threadgroup half4*)qs)[i] = half4(v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int hsel = ((lane & 16) ? 4 : 0) + ((lane & 8) ? 2 : 0) + ((lane & 4) ? 1 : 0);
        for (int jj = sg; jj < nk; jj += 16) {
            const bool two = jj + 8 < nk;
            const int ka = koff[jj], kb = two ? koff[jj + 8] : ka;
            device const half4* pa = (device const half4*)((ka >= 0 ? kc + (ulong)ka * HD : rows + (ulong)(-1 - ka) * roww) + lane * 16);
            device const half4* pb = (device const half4*)((kb >= 0 ? kc + (ulong)kb * HD : rows + (ulong)(-1 - kb) * roww) + lane * 16);
            float4 a[4], b[4];
            for (int i = 0; i < 4; i++) { a[i] = float4(pa[i]); b[i] = float4(pb[i]); }
            float va[8], vb[8];
            for (int hh = 0; hh < 8; hh++) {
                threadgroup const half4* qh = (threadgroup const half4*)(qs + hh * HD + lane * 16);
                float da = 0.f, db = 0.f;
                for (int i = 0; i < 4; i++) { const float4 qq = float4(qh[i]); da += dot(a[i], qq); db += dot(b[i], qq); }
                va[hh] = da; vb[hh] = db;
            }
            const float za = ds_sum8x32(va, lane);
            const float zb = ds_sum8x32(vb, lane);
            if ((lane & 3) == 0) {
                pt[jj * 8 + hsel] = za * scale;
                if (two) { pt[(jj + 8) * 8 + hsel] = zb * scale; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const float s0 = lane < nk ? pt[lane * 8 + sg] : -INFINITY;
            const float s1 = lane + 32 < nk ? pt[(lane + 32) * 8 + sg] : -INFINITY;
            const float m = simd_max(max(s0, s1));
            const float e0 = lane < nk ? exp(s0 - m) : 0.f;
            const float e1 = lane + 32 < nk ? exp(s1 - m) : 0.f;
            const float l = simd_sum(e0 + e1);
            if (lane < nk) { pt[lane * 8 + sg] = e0; }
            if (lane + 32 < nk) { pt[(lane + 32) * 8 + sg] = e1; }
            if (lane == 0) { hm[sg] = m; hl[sg] = l; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float4* p4 = (threadgroup const float4*)pt;
        int jj = 0;
        for (; jj + 4 <= nk; jj += 4) {
            float2 vv[4];
            for (int u = 0; u < 4; u++) {
                const int ko = koff[jj + u];
                device const half* k = ko >= 0 ? kc + (ulong)ko * HD : rows + (ulong)(-1 - ko) * roww;
                vv[u] = float2(((device const half2*)k)[tid]);
            }
            for (int u = 0; u < 4; u++) {
                const float4 pa = p4[(jj + u) * 2], pb = p4[(jj + u) * 2 + 1];
                acc[0] += pa.x * vv[u]; acc[1] += pa.y * vv[u]; acc[2] += pa.z * vv[u]; acc[3] += pa.w * vv[u];
                acc[4] += pb.x * vv[u]; acc[5] += pb.y * vv[u]; acc[6] += pb.z * vv[u]; acc[7] += pb.w * vv[u];
            }
        }
        for (; jj < nk; jj++) {
            const int ko = koff[jj];
            device const half* k = ko >= 0 ? kc + (ulong)ko * HD : rows + (ulong)(-1 - ko) * roww;
            const float2 vv = float2(((device const half2*)k)[tid]);
            const float4 pa = p4[jj * 2], pb = p4[jj * 2 + 1];
            acc[0] += pa.x * vv; acc[1] += pa.y * vv; acc[2] += pa.z * vv; acc[3] += pa.w * vv;
            acc[4] += pb.x * vv; acc[5] += pb.y * vv; acc[6] += pb.z * vv; acc[7] += pb.w * vv;
        }
    } else {
        if (tid < 8) { hm[tid] = -INFINITY; hl[tid] = 0.f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int d = 2 * tid;
    if (nsplit == 1) {
        float2 c = float2(1.f, 0.f);
        if (d >= nope) { c = cs[(d - nope) / 2]; c.y = -c.y; }
        for (int hh = 0; hh < 8; hh++) {
            const float sink = sinks[h0 + hh];
            const float M = max(sink, hm[hh]);
            const float f = hm[hh] == -INFINITY ? 0.f : exp(hm[hh] - M);
            const float L = exp(sink - M) + hl[hh] * f;
            const float2 o = acc[hh] * (f / L);
            float2 r = o;
            if (d >= nope) { r = float2(o.x * c.x - o.y * c.y, o.x * c.y + o.y * c.x); }
            ((device float2*)(out + ((ulong)t * nh + h0 + hh) * HD))[tid] = r;
        }
    } else {
        device float* po = part + (((ulong)t * nsplit + s) * nh + h0) * HD;
        for (int hh = 0; hh < 8; hh++) { ((device float2*)(po + hh * HD))[tid] = acc[hh]; }
        device float2* ml = (device float2*)(part + (ulong)T * nsplit * nh * HD);
        if (tid < 8) { ml[((ulong)t * nsplit + s) * nh + h0 + tid] = float2(hm[tid], hl[tid]); }
    }
}
kernel void ds_attn_comb(device const float* part [[buffer(0)]], device const float* sinks [[buffer(1)]], device float* out [[buffer(2)]],
                         constant ulong* info [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int nh = (int)info[0]; const int p0 = (int)info[1];
    const DsRope rp = ds_rope_of(info + 8);
    const int nsplit = (int)info[17]; const int T = (int)info[18];
    const int h = (int)tg.x; const int t = (int)tg.y; const int pos = p0 + t;
    const int HD = 512; const int nope = HD - rp.n_dims;
    device const float2* ml = (device const float2*)(part + (ulong)T * nsplit * nh * HD) + (ulong)t * nsplit * nh + h;
    const float sink = sinks[h];
    float M = sink;
    for (int s = 0; s < nsplit; s++) { M = max(M, ml[(ulong)s * nh].x); }
    float L = exp(sink - M);
    float2 o = float2(0.f);
    device const float2* p2 = (device const float2*)(part + ((ulong)t * nsplit * nh + h) * HD) + tid;
    for (int s = 0; s < nsplit; s++) {
        const float2 v = ml[(ulong)s * nh];
        const float f = v.x == -INFINITY ? 0.f : exp(v.x - M);
        L += v.y * f;
        o += f * p2[(ulong)s * nh * HD / 2];
    }
    o /= L;
    const int d = 2 * tid;
    if (d >= nope) {
        const float2 c = ds_rope_cs(rp, (float)pos, (d - nope) / 2, -1.0f);
        o = float2(o.x * c.x - o.y * c.y, o.x * c.y + o.y * c.x);
    }
    ((device float2*)(out + ((ulong)t * nh + h) * HD))[tid] = o;
}
"#;
/// `ds:metal/msl.rs` `GRAPH` from line 1160 at `4c1df10` (lines 1164–1252 of the current plugin file).
const S1160: &str = r#"kernel void ds_attn_mh(device const float* q [[buffer(0)]], device const half* kc [[buffer(1)]], device const half* rows [[buffer(2)]],
                       device const int* sel [[buffer(3)]], device const int* cnt [[buffer(4)]], device const float* sinks [[buffer(5)]],
                       device float* out [[buffer(6)]], constant ulong* info [[buffer(7)]],
                       uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int nh = (int)info[0]; const int p0 = (int)info[1]; const int nswa = (int)info[2]; const int ratio = (int)info[3];
    const int mode = (int)info[4]; const int selmax = (int)info[5]; const int roww = (int)info[6];
    const float scale = as_type<float>((uint)info[7]);
    const DsRope rp = ds_rope_of(info + 8);
    const int h = (int)tg.x * 8 + sg; const int t = (int)tg.y; const int pos = p0 + t;
    const int HD = 512;
    device const float* qh = q + ((ulong)t * nh + h) * HD + lane * 16;
    float qf[16];
    for (int i = 0; i < 16; i++) { qf[i] = qh[i]; }
    if (info[15] != 0 && lane * 16 >= HD - rp.n_dims) {
        for (int pp = 0; pp < 8; pp++) {
            const float2 cs = ds_rope_cs(rp, (float)pos, (lane * 16 - (HD - rp.n_dims)) / 2 + pp, 1.0f);
            const float x0 = qf[2 * pp], x1 = qf[2 * pp + 1];
            qf[2 * pp] = x0 * cs.x - x1 * cs.y; qf[2 * pp + 1] = x0 * cs.y + x1 * cs.x;
        }
    }
    float4 qv[4];
    for (int i = 0; i < 4; i++) { qv[i] = float4(half4(float4(qf[4 * i], qf[4 * i + 1], qf[4 * i + 2], qf[4 * i + 3]))); }
    const int lo = max(0, pos + 1 - nswa);
    const int nwin = pos - lo + 1;
    int ncomp = 0;
    if (ratio > 0) { ncomp = mode == 1 ? (pos + 1) / ratio : (mode == 2 ? cnt[t] : 0); }
    const int total = nwin + ncomp;
    float m = sinks[h], l = 1.0f;
    float4 acc[4] = { float4(0.f), float4(0.f), float4(0.f), float4(0.f) };
    int j = 0;
    for (; j + 4 <= total; j += 4) {
        float4 kv[4][4];
        float sc[4];
        for (int u = 0; u < 4; u++) {
            const int jj = j + u;
            device const half* k;
            if (jj < nwin) { k = kc + (ulong)(lo + jj) * HD; }
            else { const int r = mode == 1 ? jj - nwin : sel[(ulong)t * selmax + (jj - nwin)]; k = rows + (ulong)r * roww; }
            device const half4* k4 = (device const half4*)(k + lane * 16);
            float d = 0.f;
            for (int i = 0; i < 4; i++) { kv[u][i] = float4(k4[i]); d += dot(kv[u][i], qv[i]); }
            sc[u] = d;
        }
        for (int u = 0; u < 4; u++) { sc[u] = simd_sum(sc[u]) * scale; }
        const float mn = max(max(m, max(sc[0], sc[1])), max(sc[2], sc[3]));
        const float c = exp(m - mn);
        float p[4];
        for (int u = 0; u < 4; u++) { p[u] = exp(sc[u] - mn); }
        l = l * c + (p[0] + p[1]) + (p[2] + p[3]);
        for (int i = 0; i < 4; i++) { acc[i] = acc[i] * c + p[0] * kv[0][i] + p[1] * kv[1][i] + p[2] * kv[2][i] + p[3] * kv[3][i]; }
        m = mn;
    }
    for (; j < total; j++) {
        device const half* k;
        if (j < nwin) { k = kc + (ulong)(lo + j) * HD; }
        else { const int r = mode == 1 ? j - nwin : sel[(ulong)t * selmax + (j - nwin)]; k = rows + (ulong)r * roww; }
        device const half4* k4 = (device const half4*)(k + lane * 16);
        float4 kv[4];
        float s2 = 0.f;
        for (int i = 0; i < 4; i++) { kv[i] = float4(k4[i]); s2 += dot(kv[i], qv[i]); }
        s2 = simd_sum(s2) * scale;
        const float mn = max(m, s2);
        const float c = exp(m - mn);
        const float p = exp(s2 - mn);
        l = l * c + p;
        for (int i = 0; i < 4; i++) { acc[i] = acc[i] * c + p * kv[i]; }
        m = mn;
    }
    const float inv = 1.0f / l;
    float o[16];
    for (int i = 0; i < 4; i++) { o[4 * i] = acc[i].x * inv; o[4 * i + 1] = acc[i].y * inv; o[4 * i + 2] = acc[i].z * inv; o[4 * i + 3] = acc[i].w * inv; }
    const int nope = HD - rp.n_dims;
    const int d0 = lane * 16;
    if (d0 >= nope) {
        for (int pp = 0; pp < 8; pp++) {
            const int i = (d0 - nope) / 2 + pp;
            const float2 cs = ds_rope_cs(rp, (float)pos, i, -1.0f);
            const float x0 = o[2 * pp], x1 = o[2 * pp + 1];
            o[2 * pp] = x0 * cs.x - x1 * cs.y; o[2 * pp + 1] = x0 * cs.y + x1 * cs.x;
        }
    }
    device float4* oh = (device float4*)(out + ((ulong)t * nh + h) * HD + d0);
    for (int i = 0; i < 4; i++) { oh[i] = float4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]); }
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
static P272: Part = Part {
    id: "ds_attn:272",
    ord: 272,
    text: S272,
};
konyok_core::register!(MslRegistry, P272);

static P1160: Part = Part {
    id: "ds_attn:1160",
    ord: 1160,
    text: S1160,
};
konyok_core::register!(MslRegistry, P1160);