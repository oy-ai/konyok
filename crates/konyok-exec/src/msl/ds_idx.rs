// SPDX-License-Identifier: Apache-2.0

//! L-ds-11 (T-L): `ds:metal/msl.rs:774–1112` at 4c1df10, the indexer kernels `ds_idx_score`, `ds_idx_qh`,
//! `ds_idx_score_mm`, `ds_topk`, `ds_topk_v0`, `ds_cand_*` (the range also ends with the to_half comment).
//! Part `ds_idx:774`.

use crate::plan::{LibFmts, MslPart, MslRegistry};
use konyok_core::Plugin;

/// The cited MSL lines, verbatim.
const SRC: &str = r#"kernel void ds_idx_score(device const float* iq [[buffer(0)]], device const float* iw [[buffer(1)]], device const half* rows [[buffer(2)]],
                         device float* score [[buffer(3)]], constant ulong* info [[buffer(4)]],
                         uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int ih = (int)info[0]; const int idim = (int)info[1]; const int nrot = (int)info[2]; const int p0 = (int)info[3];
    const int ratio = (int)info[4]; const int nmax = (int)info[5]; const int hd = (int)info[6]; const int roww = (int)info[7];
    const float wscale = as_type<float>((uint)info[8]);
    const DsRope rp = ds_rope_of(info + 9);
    const int t = (int)tg.y; const int pos = p0 + t;
    const int nv = (pos + 1) / ratio;
    threadgroup float qs[32 * 128];
    threadgroup float ws[32];
    device const float* qt = iq + (ulong)t * ih * idim;
    for (int i = tid; i < ih * idim; i += 256) { qs[i] = qt[i]; }
    if (tid < ih) { ws[tid] = iw[(ulong)t * ih + tid] * wscale; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < ih * (nrot / 2); i += 256) {
        const int h = i / (nrot / 2), p = i % (nrot / 2);
        const float2 cs = ds_rope_cs(rp, (float)pos, p, 1.0f);
        const int a = h * idim + idim - nrot + 2 * p;
        const float x0 = qs[a], x1 = qs[a + 1];
        qs[a] = x0 * cs.x - x1 * cs.y; qs[a + 1] = x0 * cs.y + x1 * cs.x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int j0 = (int)tg.x * 64;
    for (int jj = sg; jj < 64; jj += 8) {
        const int j = j0 + jj;
        if (j >= nmax) { break; }
        if (j >= nv) { if (lane == 0) { score[(ulong)t * nmax + j] = -INFINITY; } continue; }
        device const half4* k4 = (device const half4*)(rows + (ulong)j * roww + hd + lane * 4);
        const float4 kv = float4(k4[0]);
        float acc = 0.f;
        for (int h = 0; h < ih; h++) {
            const float d = simd_sum(dot(kv, float4(qs[h * idim + lane * 4], qs[h * idim + lane * 4 + 1], qs[h * idim + lane * 4 + 2], qs[h * idim + lane * 4 + 3])));
            acc += max(d, 0.0f) * ws[h];
        }
        if (lane == 0) { score[(ulong)t * nmax + j] = acc; }
    }
}

kernel void ds_idx_qh(device const float* iq [[buffer(0)]], device half* iqh [[buffer(1)]], constant ulong* info [[buffer(2)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int ih = (int)info[0]; const int idim = (int)info[1]; const int nrot = (int)info[2]; const int p0 = (int)info[3];
    const DsRope rp = ds_rope_of(info + 4);
    const int h = (int)tg.x; const int t = (int)tg.y;
    device const float* q = iq + ((ulong)t * ih + h) * idim;
    device half* o = iqh + ((ulong)t * ih + h) * idim;
    const int r0 = idim - nrot;
    for (int d = tid; d < idim; d += 128) {
        float v;
        if (d < r0) {
            v = q[d];
        } else {
            const int p = (d - r0) / 2;
            const float2 cs = ds_rope_cs(rp, (float)(p0 + t), p, 1.0f);
            const float x0 = q[r0 + 2 * p], x1 = q[r0 + 2 * p + 1];
            v = (d - r0) % 2 == 0 ? x0 * cs.x - x1 * cs.y : x0 * cs.y + x1 * cs.x;
        }
        o[d] = (half)v;
    }
}
kernel void ds_idx_score_mm(device const half* iqh [[buffer(0)]], device const float* iw [[buffer(1)]], device const half* rows [[buffer(2)]],
                            device float* score [[buffer(3)]], device const uchar* keep [[buffer(4)]], constant ulong* info [[buffer(5)]],
                            uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int ih = (int)info[0]; const int idim = (int)info[1]; const int p0 = (int)info[2]; const int ratio = (int)info[3];
    const int nmax = (int)info[4]; const int hd = (int)info[5]; const int roww = (int)info[6]; const int T = (int)info[7];
    const float wscale = as_type<float>((uint)info[8]); const bool cand = info[9] != 0; const int bs = (int)info[10];
    const int nblk = (int)info[11];
    threadgroup float scr[8][32 * 8];
    const int t = (int)tg.y * 4 + sg / 2;
    const int jb = (int)tg.x * 64 + (sg % 2) * 32;
    if (t >= T || jb >= nmax) { return; }
    const int nv = (p0 + t + 1) / ratio;
    device float* out = score + (ulong)t * nmax;
    bool any = jb < nv;
    if (any && cand) {
        any = false;
        device const uchar* kp = keep + (ulong)t * nblk;
        for (int b = jb / bs; b <= (jb + 31) / bs; b++) { any = any || kp[b] != 0; }
    }
    if (!any) {
        if (jb + lane < nmax) { out[jb + lane] = -INFINITY; }
        return;
    }
    simdgroup_float8x8 acc[4][4];
    for (int a = 0; a < 4; a++) { for (int b = 0; b < 4; b++) { acc[a][b] = simdgroup_float8x8(0.0f); } }
    device const half* qt = iqh + (ulong)t * ih * idim;
    device const half* kt = rows + (ulong)jb * roww + hd;
    for (int k = 0; k < idim; k += 8) {
        simdgroup_half8x8 qa[4], kb[4];
        for (int a = 0; a < 4; a++) { simdgroup_load(qa[a], qt + a * 8 * idim + k, idim); }
        for (int b = 0; b < 4; b++) { simdgroup_load(kb[b], kt + (ulong)b * 8 * roww + k, roww, ulong2(0, 0), true); }
        for (int a = 0; a < 4; a++) {
            for (int b = 0; b < 4; b++) { simdgroup_multiply_accumulate(acc[a][b], qa[a], kb[b], acc[a][b]); }
        }
    }
    threadgroup float* sc = scr[sg];
    const float w = iw[(ulong)t * ih + (lane % 32)] * wscale;
    for (int b = 0; b < 4; b++) {
        for (int a = 0; a < 4; a++) { simdgroup_store(acc[a][b], sc + a * 64, 8); }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float v[8];
        for (int c = 0; c < 8; c++) { v[c] = max(sc[lane * 8 + c], 0.0f) * w; }
        for (int c = 0; c < 8; c++) {
            const float s = simd_sum(v[c]);
            const int j = jb + b * 8 + c;
            if (lane == 0 && j < nmax) {
                bool ok = j < nv;
                if (ok && cand) { ok = keep[(ulong)t * nblk + j / bs] != 0; }
                out[j] = ok ? s : -INFINITY;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
static inline uint ds_fkey(float f) { const uint u = as_type<uint>(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
kernel void ds_topk(device const float* score [[buffer(0)]], device int* sel [[buffer(1)]], device int* cnt [[buffer(2)]],
                    constant ulong* info [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int K = (int)info[0]; const int p0 = (int)info[1]; const int ratio = (int)info[2]; const int nmax = (int)info[3];
    const int unit = (int)info[4];
    const int t = (int)tg.x; const int nv = ((p0 + t + 1) / ratio + unit - 1) / unit;
    device int* out = sel + (ulong)t * K;
    if (nv <= K) {
        for (int j = tid; j < nv; j += 1024) { out[j] = j; }
        if (tid == 0) { cnt[t] = nv; }
        return;
    }
    device const float* sc = score + (ulong)t * nmax;
    const ushort lane = tid & 31, sg = tid >> 5;
    threadgroup uint hist[8 * 256];
    threadgroup uint red[64];
    threadgroup uint pre_s[2];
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
                uint v = 0u;
                for (int c = 0; c < 8; c++) { v += hist[c * 256 + lane * 8 + b]; }
                h[b] = v; s += v;
            }
            const uint total = simd_sum(s);
            uint acc = total - simd_prefix_inclusive_sum(s);
            for (int b = 7; b >= 0; b--) {
                if (acc < (uint)need && acc + h[b] >= (uint)need) { pre_s[0] = (uint)(lane * 8 + b); pre_s[1] = (uint)need - acc; }
                acc += h[b];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= pre_s[0] << sh; pmask |= 255u << sh; need = (int)pre_s[1];
        top = sh - 1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint thr = prefix;
    const int per = (nv + 1023) / 1024;
    const int j0 = min(tid * per, nv), j1 = min(j0 + per, nv);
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
        const uint key = ds_fkey(sc[j]);
        if (key > thr) { out[pg++] = j; }
        else if (key == thr) { if (pe < total_gt + (uint)need) { out[pe] = j; } pe++; }
    }
    if (tid == 0) { cnt[t] = K; }
}
kernel void ds_topk_v0(device const float* score [[buffer(0)]], device int* sel [[buffer(1)]], device int* cnt [[buffer(2)]],
                    constant ulong* info [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int K = (int)info[0]; const int p0 = (int)info[1]; const int ratio = (int)info[2]; const int nmax = (int)info[3];
    const int t = (int)tg.x; const int nv = (p0 + t + 1) / ratio;
    device int* out = sel + (ulong)t * K;
    if (nv <= K) {
        for (int j = tid; j < nv; j += 1024) { out[j] = j; }
        if (tid == 0) { cnt[t] = nv; }
        return;
    }
    device const float* sc = score + (ulong)t * nmax;
    threadgroup uint hist[256];
    threadgroup uint pre_s[2];
    uint prefix = 0, pmask = 0;
    int need = K;
    for (int pass = 0; pass < 4; pass++) {
        const int shift = 24 - 8 * pass;
        for (int i = tid; i < 256; i += 1024) { hist[i] = 0; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = tid; j < nv; j += 1024) {
            const uint key = ds_fkey(sc[j]);
            if ((key & pmask) == prefix) { atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist[(key >> shift) & 255u], 1u, memory_order_relaxed); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int acc = 0; int b = 255;
            for (; b >= 0; b--) { if (acc + (int)hist[b] >= need) { break; } acc += (int)hist[b]; }
            pre_s[0] = (uint)b; pre_s[1] = (uint)(need - acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= pre_s[0] << shift; pmask |= 255u << shift; need = (int)pre_s[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint thr = prefix;
    const int per = (nv + 1023) / 1024;
    const int j0 = min(tid * per, nv), j1 = min(j0 + per, nv);
    uint gt = 0, eq = 0;
    for (int j = j0; j < j1; j++) { const uint key = ds_fkey(sc[j]); gt += key > thr ? 1u : 0u; eq += key == thr ? 1u : 0u; }
    threadgroup uint sgt[1024], seq[1024];
    sgt[tid] = gt; seq[tid] = eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup uint bgt[32], beq[32];
    if (tid < 32) {
        uint a = 0, e = 0;
        for (int i = 0; i < 32; i++) { a += sgt[tid * 32 + i]; e += seq[tid * 32 + i]; }
        bgt[tid] = a; beq[tid] = e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ogt = 0, oeq = 0, total_gt = 0;
    for (int i = 0; i < 32; i++) { total_gt += bgt[i]; if (i < (int)(tid / 32)) { ogt += bgt[i]; oeq += beq[i]; } }
    for (int i = (int)(tid / 32) * 32; i < (int)tid; i++) { ogt += sgt[i]; oeq += seq[i]; }
    uint pg = ogt, pe = total_gt + oeq;
    for (int j = j0; j < j1; j++) {
        const uint key = ds_fkey(sc[j]);
        if (key > thr) { out[pg++] = j; }
        else if (key == thr) { if (pe < total_gt + (uint)need) { out[pe] = j; } pe++; }
    }
    if (tid == 0) { cnt[t] = K; }
}
kernel void ds_cand_bmax(device const float* score [[buffer(0)]], device float* bsc [[buffer(1)]], constant ulong* info [[buffer(2)]],
                         uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int p0 = (int)info[0]; const int ratio = (int)info[1]; const int nmax = (int)info[2]; const int bs = (int)info[3];
    const int nblk = (int)info[4];
    const int t = (int)tg.y; const int b = (int)tg.x * 256 + tid;
    if (b >= nblk) { return; }
    const int nv = (p0 + t + 1) / ratio;
    const int nb = (nv + bs - 1) / bs;
    if (b >= nb) { bsc[(ulong)t * nblk + b] = -INFINITY; return; }
    device const float* sc = score + (ulong)t * nmax;
    float m = -INFINITY;
    const int j1 = min((b + 1) * bs, nv);
    for (int j = b * bs; j < j1; j++) { m = max(m, sc[j]); }
    if (b == (nv - 1) / bs) { m += 1e30f; }
    bsc[(ulong)t * nblk + b] = m;
}
kernel void ds_cand_bits(device const int* sel [[buffer(0)]], device const int* cnt [[buffer(1)]], device uchar* keep [[buffer(2)]],
                         constant ulong* info [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int K = (int)info[0]; const int p0 = (int)info[1]; const int ratio = (int)info[2]; const int bs = (int)info[3];
    const int nblk = (int)info[4];
    const int t = (int)tg.x;
    const int nv = (p0 + t + 1) / ratio;
    const int nb = (nv + bs - 1) / bs;
    device uchar* k = keep + (ulong)t * nblk;
    for (int b = tid; b < nb; b += 1024) { k[b] = 0; }
    threadgroup_barrier(mem_flags::mem_device);
    const int c = cnt[t];
    for (int i = tid; i < c; i += 1024) { k[sel[(ulong)t * K + i]] = 1; }
}
kernel void ds_cand_apply(device float* score [[buffer(0)]], device const uchar* keep [[buffer(1)]], constant ulong* info [[buffer(2)]],
                          uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int p0 = (int)info[0]; const int ratio = (int)info[1]; const int nmax = (int)info[2]; const int bs = (int)info[3];
    const int nblk = (int)info[4];
    const int t = (int)tg.y; const int j = (int)tg.x * 256 + tid;
    const int nv = (p0 + t + 1) / ratio;
    if (j >= nv) { return; }
    if (keep[(ulong)t * nblk + j / bs] == 0) { score[(ulong)t * nmax + j] = -INFINITY; }
}

"#;
struct Part;
impl Plugin for Part {
    fn id(&self) -> &'static str {
        "ds_idx:774"
    }
}
impl MslPart for Part {
    fn flavor(&self) -> &'static str {
        "ds"
    }
    fn ord(&self) -> u32 {
        774
    }
    fn src(&self, _: &LibFmts) -> String {
        SRC.to_string()
    }
}
static PART: Part = Part;
konyok_core::register!(MslRegistry, PART);