// SPDX-License-Identifier: Apache-2.0

//! L-q-04 (W3, T-L): MSL moved verbatim from the old engine ( §3.3). One
//! [`MslPart`] per cited range, id `q_gdn:<ord>`, `ord` = the range's first line at `4c1df10`.
//! A range runs to the line before the next part's first line (the next kernel's lead comment
//! included), so the graph parts of a flavor, by `ord`, rebuild its `GRAPH` string exactly.

use crate::plan::{LibFmts, MslPart, MslRegistry};

/// `q:metal/msl.rs` `GRAPH` from line 179 (at `4c1df10`; lines 183–586 of the current plugin file).
const S179: &str = r#"kernel void q_gdn_conv_p(device const float* x [[buffer(0)]], device const float* st_in [[buffer(1)]], device float* st_out [[buffer(2)]],
                         device const float* w [[buffer(3)]], device float* out [[buffer(4)]], constant ulong* info [[buffer(5)]],
                         uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const ulong ch = info[0]; const int T = (int)info[1]; const ulong xs = info[2];
    const ulong c = tg.x * 256 + tid; const int t = (int)tg.y;
    if (c >= ch) { return; }
    float acc = 0.f;
    for (int k = 0; k < 4; k++) {
        const int j = t - 3 + k;
        const float raw = j >= 0 ? x[(ulong)j * xs + c] : st_in[(ulong)(3 + j) * ch + c];
        acc += raw * w[c * 4 + k];
    }
    out[(ulong)t * ch + c] = q_silu(acc);
    if (t == T - 1) {
        for (int r = 0; r < 3; r++) {
            const int j = T - 3 + r;
            st_out[(ulong)r * ch + c] = j >= 0 ? x[(ulong)j * xs + c] : st_in[(ulong)(3 + j) * ch + c];
        }
    }
}

kernel void q_gdn_seq(device const float* qkv [[buffer(0)]], device const float* ab [[buffer(1)]],
                      device const float* dt [[buffer(2)]], device const float* av [[buffer(3)]], device float* state [[buffer(4)]],
                      device float* out [[buffer(5)]], constant ulong* info [[buffer(6)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int S = 128;
    const int T = (int)info[0]; const int Hk = (int)info[1]; const int Hv = (int)info[2]; const ulong ch = info[3];
    const float eps = as_type<float>((uint)info[4]); const ulong abs_ = info[5];
    const int h = (int)tg.y; const int r = (int)tg.x * 4 + sg;
    const int hk = h % Hk;
    device float* srow = state + ((ulong)h * S + r) * S + lane * 4;
    float4 ls = *(device float4*)srow;
    const float scale = 1.0f / sqrt((float)S);
    const float dth = dt[h], ah = av[h];
    for (int t = 0; t < T; t++) {
        device const float* row = qkv + (ulong)t * ch;
        float4 q = *(device const float4*)(row + hk * S + lane * 4);
        float4 k = *(device const float4*)(row + Hk * S + hk * S + lane * 4);
        const float v = row[2 * Hk * S + h * S + r];
        q = q * (1.0f / sqrt(simd_sum(dot(q, q)) + eps));
        k = k * (1.0f / sqrt(simd_sum(dot(k, k)) + eps));
        const float g = exp(q_softplus(ab[(ulong)t * abs_ + Hv + h] + dth) * ah);
        const float b = q_sigmoid(ab[(ulong)t * abs_ + h]);
        ls *= g;
        const float sk = simd_sum(dot(ls, k));
        const float d = (v - sk) * b;
        ls += k * d;
        const float y = simd_sum(dot(ls, q));
        if (lane == 0) { out[((ulong)t * Hv + h) * S + r] = y * scale; }
    }
    *(device float4*)srow = ls;
}
kernel void q_gdn_conv_n(device const float* x [[buffer(0)]], device const float* st_in [[buffer(1)]], device float* st_out [[buffer(2)]],
                         device const float* w [[buffer(3)]], device float* out [[buffer(4)]], device const float* ab [[buffer(5)]],
                         device const float* dt [[buffer(6)]], device const float* av [[buffer(7)]], device float2* gb [[buffer(8)]],
                         constant ulong* info [[buffer(9)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int S = 128;
    threadgroup float red[4];
    const ulong ch = info[0]; const int T = (int)info[1]; const ulong xs = info[2]; const int Hk = (int)info[3]; const int Hv = (int)info[4];
    const float eps = as_type<float>((uint)info[5]);
    const int b = (int)tg.x; const int t = (int)tg.y;
    const ulong c = (ulong)b * S + tid;
    float acc = 0.f;
    for (int k = 0; k < 4; k++) {
        const int j = t - 3 + k;
        const float raw = j >= 0 ? x[(ulong)j * xs + c] : st_in[(ulong)(3 + j) * ch + c];
        acc += raw * w[c * 4 + k];
    }
    float v = q_silu(acc);
    if (b < 2 * Hk) {
        const float ss = simd_sum(v * v);
        if (lane == 0) { red[sg] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = v * (1.0f / sqrt(red[0] + red[1] + red[2] + red[3] + eps));
    } else if (tid == 0) {
        const int h = b - 2 * Hk;
        const float lg = q_softplus(ab[(ulong)t * 2 * Hv + Hv + h] + dt[h]) * av[h];
        gb[(ulong)t * Hv + h] = float2(lg, q_sigmoid(ab[(ulong)t * 2 * Hv + h]));
    }
    out[(ulong)t * ch + c] = v;
    if (t == T - 1) {
        for (int r = 0; r < 3; r++) {
            const int j = T - 3 + r;
            st_out[(ulong)r * ch + c] = j >= 0 ? x[(ulong)j * xs + c] : st_in[(ulong)(3 + j) * ch + c];
        }
    }
}
kernel void q_gdn_seq2(device const float* qkv [[buffer(0)]], device const float2* gb [[buffer(1)]],
                       device float* state [[buffer(2)]], device float* out [[buffer(3)]], constant ulong* info [[buffer(4)]],
                       uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int S = 128;
    const int T = (int)info[0]; const int Hk = (int)info[1]; const int Hv = (int)info[2]; const ulong ch = info[3];
    const int h = (int)tg.y; const int r = (int)tg.x * 8 + 2 * sg;
    const int hk = h % Hk;
    device float* s0 = state + ((ulong)h * S + r) * S + lane * 4;
    float4 l0 = *(device float4*)s0;
    float4 l1 = *(device float4*)(s0 + S);
    const float scale = 1.0f / sqrt((float)S);
    for (int t = 0; t < T; t++) {
        device const float* row = qkv + (ulong)t * ch;
        const float4 q = *(device const float4*)(row + hk * S + lane * 4);
        const float4 k = *(device const float4*)(row + Hk * S + hk * S + lane * 4);
        const float2 v = *(device const float2*)(row + 2 * Hk * S + h * S + r);
        const float2 g = gb[(ulong)t * Hv + h];
        const float gx = exp(g.x);
        l0 *= gx; l1 *= gx;
        const float sk0 = simd_sum(dot(l0, k)), sk1 = simd_sum(dot(l1, k));
        l0 += k * ((v.x - sk0) * g.y);
        l1 += k * ((v.y - sk1) * g.y);
        const float y0 = simd_sum(dot(l0, q)), y1 = simd_sum(dot(l1, q));
        if (lane == 0) { *(device float2*)(out + ((ulong)t * Hv + h) * S + r) = float2(y0, y1) * scale; }
    }
    *(device float4*)s0 = l0;
    *(device float4*)(s0 + S) = l1;
}
constant constexpr int GC = 64;
constant constexpr ulong GBLK = 2 * 64 * 128 + 64 * 64 + 2 * 64 + 64;
[[max_total_threads_per_threadgroup(256)]]
kernel void q_gdn_chunk_a(device const float* qkv [[buffer(0)]], device const float2* gb [[buffer(1)]],
                          device float* ck [[buffer(2)]], constant ulong* info [[buffer(3)]],
                          uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int S = 128;
    const int T = (int)info[0]; const int Hk = (int)info[1]; const int Hv = (int)info[2]; const ulong ch = info[3];
    const int c = (int)tg.x, h = (int)tg.y, hk = h % Hk;
    const int c0 = c * GC; const int n = min(GC, T - c0);
    const float scale = 1.0f / sqrt((float)S);
    threadgroup float L[GC], B[GC];
    threadgroup float M[GC * GC];
    device float* blk = ck + ((ulong)c * Hv + h) * GBLK;
    device float* W = blk; device float* U0 = blk + GC * S; device float* P = blk + 2 * GC * S;
    if (tid < GC) {
        float lg = 0.f, be = 0.f;
        if ((int)tid < n) { const float2 v = gb[(ulong)(c0 + tid) * Hv + h]; lg = v.x; be = v.y; }
        L[tid] = simd_prefix_inclusive_sum(lg); B[tid] = be;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 32 && tid < GC) { L[tid] += L[31]; }
    device const float* kb0 = qkv + (ulong)c0 * ch + Hk * S + hk * S;
    device const float* qb0 = qkv + (ulong)c0 * ch + hk * S;
    {
        const int i = sg;
        for (int jt = 0; jt <= i; jt++) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
            for (int kb = 0; kb < S / 8; kb++) {
                simdgroup_float8x8 a, b;
                simdgroup_load(a, kb0 + (ulong)i * 8 * ch + kb * 8, ch);
                simdgroup_load(b, kb0 + (ulong)jt * 8 * ch + kb * 8, ch, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
            simdgroup_store(acc, M + i * 8 * GC + jt * 8, GC);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = tid; e < GC * GC; e += 256) {
        const int i = e / GC, j = e % GC;
        M[e] = (j < i && i < n) ? -(B[i] * exp(L[i] - L[j]) * M[e]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float Ti[8 * 64];
    threadgroup float Dv[8 * 64];
    threadgroup float Dk[8 * 64];
    if (tid < 64) {
        const int bi = tid / 8, j = tid % 8;
        float x[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            float r = i == j ? 1.0f : 0.0f;
            #pragma unroll
            for (int m = 0; m < i; m++) { r += M[(bi * 8 + i) * GC + bi * 8 + m] * x[m]; }
            x[i] = r;
        }
        #pragma unroll
        for (int i = 0; i < 8; i++) { Ti[bi * 64 + i * 8 + j] = x[i]; }
    }
    for (int e = tid; e < 8 * 64; e += 256) {
        const int bi = e / 64, i = (e / 8) % 8, j = e % 8;
        const float be = B[bi * 8 + i];
        Dv[e] = i == j ? be : 0.0f;
        Dk[e] = i == j ? be * exp(L[bi * 8 + i]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const bool isv = sg < 4;
        const int ct0 = (sg % 4) * 4;
        device const float* src = qkv + (ulong)c0 * ch + (isv ? (ulong)(2 * Hk * S + h * S) : (ulong)(Hk * S + hk * S));
        device float* dst = isv ? U0 : W;
        threadgroup const float* D = isv ? Dv : Dk;
        #pragma unroll(1)
        for (int q = 0; q < 4; q++) {
            simdgroup_float8x8 X[8];
            #pragma unroll
            for (int I = 0; I < 8; I++) {
                simdgroup_float8x8 d, ti, r, acc;
                simdgroup_load(d, D + I * 64, 8);
                simdgroup_load(r, src + (ulong)I * 8 * ch + (ct0 + q) * 8, ch);
                simdgroup_multiply(acc, d, r);
                #pragma unroll
                for (int J = 0; J < I; J++) {
                    simdgroup_float8x8 na;
                    simdgroup_load(na, M + I * 8 * GC + J * 8, GC);
                    simdgroup_multiply_accumulate(acc, na, X[J], acc);
                }
                simdgroup_load(ti, Ti + I * 64, 8);
                simdgroup_multiply(X[I], ti, acc);
                simdgroup_store(X[I], dst + I * 8 * S + (ct0 + q) * 8, S);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const int i = sg;
        for (int jt = 0; jt <= i; jt++) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
            for (int kb = 0; kb < S / 8; kb++) {
                simdgroup_float8x8 a, b;
                simdgroup_load(a, qb0 + (ulong)i * 8 * ch + kb * 8, ch);
                simdgroup_load(b, kb0 + (ulong)jt * 8 * ch + kb * 8, ch, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
            simdgroup_store(acc, M + i * 8 * GC + jt * 8, GC);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float Ll = L[max(n - 1, 0)];
    for (int e = tid; e < GC * GC; e += 256) {
        const int i = e / GC, j = e % GC;
        P[e] = (j <= i && i < n) ? exp(L[i] - L[j]) * M[e] * scale : 0.0f;
    }
    if (tid < GC) {
        const bool ok = (int)tid < n;
        P[GC * GC + 1 + tid] = ok ? exp(Ll - L[tid]) : 0.0f;
        P[GC * GC + 1 + GC + tid] = ok ? exp(L[tid]) * scale : 0.0f;
    }
    if (tid == 0) { P[GC * GC] = exp(Ll); }
}
template<int R>
static inline void gdn_chunk_b(device const float* ck, device float* state, device float* out, device const float* qkv, constant ulong* info,
                               uint3 tg, ushort tid, ushort sg, threadgroup float* Ss, threadgroup float* Us, threadgroup float* De, threadgroup float* Dq) {
    constexpr int S = 128;
    constexpr int NC = R / 8;
    constexpr int SPR = 64 / R;
    constexpr int NQ = R / 4;
    const int T = (int)info[0]; const int Hk = (int)info[1]; const int Hv = (int)info[2]; const ulong ch = info[3];
    const int rb = (int)tg.x, h = (int)tg.y, hk = h % Hk;
    const int nch = (T + GC - 1) / GC;
    device float* st = state + ((ulong)h * S + rb * R) * S;
    for (int e = tid; e < R * S; e += 256) { Ss[e] = st[e]; }
    const ulong os = (ulong)Hv * S;
    const simdgroup_float8x8 negI = simdgroup_float8x8(-1.0f);
    const int i = sg;
    const int rt = sg / SPR, kt0 = (sg % SPR) * NQ;
    for (int c = 0; c < nch; c++) {
        device const float* blk = ck + ((ulong)c * Hv + h) * GBLK;
        device const float* W = blk; device const float* U0 = blk + GC * S; device const float* P = blk + 2 * GC * S;
        device const float* qc = qkv + (ulong)c * GC * ch + hk * S;
        device const float* kc = qkv + (ulong)c * GC * ch + Hk * S + hk * S;
        const float gC = P[GC * GC];
        for (int e = tid; e < 8 * 64; e += 256) {
            const int bi = e / 64, ii = (e / 8) % 8, jj = e % 8;
            De[e] = ii == jj ? P[GC * GC + 1 + bi * 8 + ii] : 0.0f;
            Dq[e] = ii == jj ? P[GC * GC + 1 + GC + bi * 8 + ii] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 acc[NC];
        for (int cc = 0; cc < NC; cc++) { acc[cc] = make_filled_simdgroup_matrix<float, 8, 8>(0.f); }
        for (int kb = 0; kb < S / 8; kb++) {
            simdgroup_float8x8 a;
            simdgroup_load(a, W + i * 8 * S + kb * 8, S);
            for (int cc = 0; cc < NC; cc++) {
                simdgroup_float8x8 b;
                simdgroup_load(b, Ss + cc * 8 * S + kb * 8, S, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[cc], a, b, acc[cc]);
            }
        }
        for (int cc = 0; cc < NC; cc++) {
            simdgroup_float8x8 u0;
            simdgroup_load(u0, U0 + i * 8 * S + rb * R + cc * 8, S);
            simdgroup_multiply_accumulate(u0, negI, acc[cc], u0);
            simdgroup_store(u0, Us + i * 8 * R + cc * 8, R);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int cc = 0; cc < NC; cc++) { acc[cc] = make_filled_simdgroup_matrix<float, 8, 8>(0.f); }
        for (int kb = 0; kb < S / 8; kb++) {
            simdgroup_float8x8 a;
            simdgroup_load(a, qc + (ulong)i * 8 * ch + kb * 8, ch);
            for (int cc = 0; cc < NC; cc++) {
                simdgroup_float8x8 b;
                simdgroup_load(b, Ss + cc * 8 * S + kb * 8, S, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[cc], a, b, acc[cc]);
            }
        }
        {
            simdgroup_float8x8 dq;
            simdgroup_load(dq, Dq + i * 64, 8);
            for (int cc = 0; cc < NC; cc++) { simdgroup_float8x8 t0 = acc[cc]; simdgroup_multiply(acc[cc], dq, t0); }
        }
        for (int jb = 0; jb <= i; jb++) {
            simdgroup_float8x8 p;
            simdgroup_load(p, P + i * 8 * GC + jb * 8, GC);
            for (int cc = 0; cc < NC; cc++) {
                simdgroup_float8x8 u;
                simdgroup_load(u, Us + jb * 8 * R + cc * 8, R);
                simdgroup_multiply_accumulate(acc[cc], p, u, acc[cc]);
            }
        }
        for (int cc = 0; cc < NC; cc++) {
            simdgroup_store(acc[cc], out + (ulong)(c * GC + i * 8) * os + (ulong)h * S + rb * R + cc * 8, os);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const simdgroup_float8x8 gI = simdgroup_float8x8(gC);
        simdgroup_float8x8 sacc[NQ];
        for (int q = 0; q < NQ; q++) {
            simdgroup_float8x8 s0;
            simdgroup_load(s0, Ss + rt * 8 * S + (kt0 + q) * 8, S);
            simdgroup_multiply(sacc[q], gI, s0);
        }
        for (int tb = 0; tb < GC / 8; tb++) {
            simdgroup_float8x8 ut, de, ue;
            simdgroup_load(ut, Us + tb * 8 * R + rt * 8, R, ulong2(0, 0), true);
            simdgroup_load(de, De + tb * 64, 8);
            simdgroup_multiply(ue, ut, de);
            for (int q = 0; q < NQ; q++) {
                simdgroup_float8x8 kd;
                simdgroup_load(kd, kc + (ulong)tb * 8 * ch + (kt0 + q) * 8, ch);
                simdgroup_multiply_accumulate(sacc[q], ue, kd, sacc[q]);
            }
        }
        for (int q = 0; q < NQ; q++) { simdgroup_store(sacc[q], Ss + rt * 8 * S + (kt0 + q) * 8, S); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int e = tid; e < R * S; e += 256) { st[e] = Ss[e]; }
}
#define GDN_CHUNK_B(RR) \
[[max_total_threads_per_threadgroup(256)]] \
kernel void q_gdn_chunk_b##RR(device const float* ck [[buffer(0)]], device float* state [[buffer(1)]], device float* out [[buffer(2)]], \
                              device const float* qkv [[buffer(3)]], constant ulong* info [[buffer(4)]], \
                              uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], \
                              ushort sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float Ss[RR * 128]; threadgroup float Us[GC * RR]; threadgroup float De[8 * 64]; threadgroup float Dq[8 * 64]; \
    gdn_chunk_b<RR>(ck, state, out, qkv, info, tg, tid, sg, Ss, Us, De, Dq); \
}
GDN_CHUNK_B(16)
GDN_CHUNK_B(32)
kernel void q_gnorm(device const float* o [[buffer(0)]], device const float* z [[buffer(1)]], device const float* w [[buffer(2)]],
                    device float* y [[buffer(3)]], constant ulong* info [[buffer(4)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[4];
    constexpr int S = 128;
    const int Hv = (int)info[0]; const ulong zs = info[1]; const float eps = as_type<float>((uint)info[2]);
    const int h = (int)tg.x; const ulong t = tg.y;
    const ulong i = (t * Hv + h) * S + tid;
    const float v = o[i];
    float ss = simd_sum(v * v);
    if (lane == 0) { sh[sg] = ss; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = sh[0] + sh[1] + sh[2] + sh[3];
    const float sc = 1.0f / sqrt(ss / (float)S + eps);
    y[i] = ((v * sc) * w[tid]) * q_sigmoid(z[t * zs + (ulong)h * S + tid]);
}
"#;
/// `q:metal/msl.rs` `GRAPH` from line 1393 (at `4c1df10`; lines 1501–1618 of the current plugin file).
const S1393: &str = r#"kernel void q_gdn_fused(device const float* qkv [[buffer(0)]], device const float* z [[buffer(1)]], device const float* beta [[buffer(2)]],
                        device const float* alpha [[buffer(3)]], device const float* cw [[buffer(4)]], device const float* st_in [[buffer(5)]],
                        device float* st_out [[buffer(6)]], device const float* dt [[buffer(7)]], device const float* av [[buffer(8)]],
                        device float* state [[buffer(9)]], device const float* nw [[buffer(10)]], device float* y [[buffer(11)]],
                        device const float* wb [[buffer(12)]], device const float* wa [[buffer(13)]], device const float* cur [[buffer(14)]],
                        device float* qsave [[buffer(15)]], device float* sslot [[buffer(16)]], constant ulong* info [[buffer(17)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int S = 128;
    threadgroup float qs[S], ks[S], vs[S], ys[S], red[4];
    const int T = (int)info[0]; const int Hk = (int)info[1]; const int Hv = (int)info[2]; const ulong ch = info[3];
    const float eps = as_type<float>((uint)info[4]); const ulong xs = info[5]; const ulong zs = info[6];
    const int h = (int)tg.x; const int hk = h % Hk;
    const int which = tid / S; const int j = tid % S;
    const ulong c = which == 0 ? (ulong)(hk * S + j) : (which == 1 ? (ulong)(Hk * S + hk * S + j) : (ulong)(2 * Hk * S + h * S + j));
    float w4[4];
    if (tid < 3 * S) { for (int k = 0; k < 4; k++) { w4[k] = cw[c * 4 + k]; } }
    device float* srow = state + ((ulong)h * S + 4 * sg) * S + lane * 4;
    float4 ls[4];
    for (int r = 0; r < 4; r++) { ls[r] = *(device float4*)(srow + r * S); }
    const float scale = 1.0f / sqrt((float)S);
    const float dth = dt[h], ah = av[h];
    threadgroup float abt[2][8];
    threadgroup float abr[2][32];
    const bool own_ab = info[7] != 0;
    if (own_ab) {
        const int nn = (int)info[8];
        device const float4* wb4 = (device const float4*)(wb + (ulong)h * nn);
        device const float4* wa4 = (device const float4*)(wa + (ulong)h * nn);
        for (int t = 0; t < T; t++) {
            device const float4* c4 = (device const float4*)(cur + (ulong)t * nn);
            float sb = 0.f, sa = 0.f;
            for (int i = tid; i < nn / 4; i += 1024) { const float4 cv = c4[i]; sb += dot(wb4[i], cv); sa += dot(wa4[i], cv); }
            sb = simd_sum(sb); sa = simd_sum(sa);
            if (lane == 0) { abr[0][sg] = sb; abr[1][sg] = sa; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float b0 = 0.f, a0 = 0.f;
                for (int g = 0; g < 32; g++) { b0 += abr[0][g]; a0 += abr[1][g]; }
                abt[0][t] = b0; abt[1][t] = a0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (int t = 0; t < T; t++) {
        if (tid < 3 * S) {
            float acc = 0.f;
            for (int k = 0; k < 4; k++) {
                const int jt = t - 3 + k;
                const float raw = jt >= 0 ? qkv[(ulong)jt * xs + c] : st_in[(ulong)(3 + jt) * ch + c];
                acc += raw * w4[k];
            }
            const float v = q_silu(acc);
            if (which == 0) { qs[j] = v; } else if (which == 1) { ks[j] = v; } else { vs[j] = v; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 2) {
            const float4 v4 = *(threadgroup float4*)((sg == 0 ? qs : ks) + lane * 4);
            const float ss = simd_sum(dot(v4, v4));
            if (lane == 0) { red[sg] = ss; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float4 q4 = *(threadgroup float4*)(qs + lane * 4) * (1.0f / sqrt(red[0] + eps));
        const float4 k4 = *(threadgroup float4*)(ks + lane * 4) * (1.0f / sqrt(red[1] + eps));
        const float g = exp(q_softplus((own_ab ? abt[1][t] : alpha[(ulong)t * Hv + h]) + dth) * ah);
        const float b = q_sigmoid(own_ab ? abt[0][t] : beta[(ulong)t * Hv + h]);
        for (int r = 0; r < 4; r++) {
            const int row = 4 * sg + r;
            ls[r] *= g;
            const float sk = simd_sum(dot(ls[r], k4));
            const float d = (vs[row] - sk) * b;
            ls[r] += k4 * d;
            const float yv = simd_sum(dot(ls[r], q4));
            if (lane == 0) { ys[row] = yv * scale; }
        }
        if (info[9] != 0 && t < T - 1) {
            device float* so = sslot + (ulong)t * info[10] + ((ulong)h * S + 4 * sg) * S + lane * 4;
            for (int r = 0; r < 4; r++) { *(device float4*)(so + r * S) = ls[r]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const float4 v4 = *(threadgroup float4*)(ys + lane * 4);
            const float ss = simd_sum(dot(v4, v4));
            if (lane == 0) { red[2] = ss; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < S) {
            const float sc = 1.0f / sqrt(red[2] / (float)S + eps);
            y[((ulong)t * Hv + h) * S + tid] = ((ys[tid] * sc) * nw[tid]) * q_sigmoid(z[(ulong)t * zs + (ulong)h * S + tid]);
        }
    }
    for (int r = 0; r < 4; r++) { *(device float4*)(srow + r * S) = ls[r]; }
    if (tid < 3 * S && (which == 2 || h < Hk)) {
        for (int r = 0; r < 3; r++) {
            const int jt = T - 3 + r;
            st_out[(ulong)r * ch + c] = jt >= 0 ? qkv[(ulong)jt * xs + c] : st_in[(ulong)(3 + jt) * ch + c];
        }
        if (info[9] != 0) {
            for (int t = 0; t < T; t++) { qsave[(ulong)t * ch + c] = qkv[(ulong)t * xs + c]; }
        }
    }
}
kernel void q_gdn_conv_rb(device const float* st_old [[buffer(0)]], device const float* qsave [[buffer(1)]], device float* st_new [[buffer(2)]],
                          constant ulong* info [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    const ulong ch = info[0]; const int m = (int)info[1];
    if ((ulong)gid >= ch) { return; }
    for (int r = 0; r < 3; r++) {
        const int j = m - 3 + r;
        st_new[(ulong)r * ch + gid] = j >= 0 ? qsave[(ulong)j * ch + gid] : st_old[(ulong)(3 + j) * ch + gid];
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

static P179: Part = Part {
    id: "q_gdn:179",
    ord: 179,
    text: S179,
};
konyok_core::register!(MslRegistry, P179);
static P1393: Part = Part {
    id: "q_gdn:1393",
    ord: 1393,
    text: S1393,
};
konyok_core::register!(MslRegistry, P1393);