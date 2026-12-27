// SPDX-License-Identifier: Apache-2.0
static inline half mx_dq1(uint n) {
    const half c = as_type<half>(ushort((n & 7) << 9));
    return (n & 8) ? -c : c;
}
static inline float4 mx_lo4(uint w) { return float4(mx_dq1(w), mx_dq1(w >> 8), mx_dq1(w >> 16), mx_dq1(w >> 24)); }
static inline float4 mx_hi4(uint w) { return float4(mx_dq1(w >> 4), mx_dq1(w >> 12), mx_dq1(w >> 20), mx_dq1(w >> 28)); }
static inline float mx_scale(uchar e) { return as_type<float>((uint)(e + 14) << 23); }

template<int R>
static inline void mv_mxfp4(device const uchar* w, ulong rb, int rows, int r0, device const float* y, int K, ushort tiisg, thread float* res) {
    constexpr int RL = (R + 1) / 2;
    const short hl = tiisg & 15;
    const short hr = tiisg >> 4;
    const int nh = K / 16;
    device const uchar* rp[RL];
    for (short r = 0; r < RL; r++) { rp[r] = w + (ulong)min(r0 + 2 * r + hr, rows - 1) * rb; }
    float sumf[RL] = { 0.f };
    for (int h = hl; h < nh; h += 16) {
        const int ib = h >> 1;
        const int it = h & 1;
        device const float4* y4 = (device const float4*)(y + 32 * ib + 8 * it);
        const float4 y0 = y4[0];
        const float4 y1 = y4[1];
        const float4 y2 = y4[4];
        const float4 y3 = y4[5];
        for (short r = 0; r < RL; r++) {
            device const uchar* blk = rp[r] + 17 * ib;
            device const uchar* q = blk + 1 + 8 * it;
            device const uint* pw = (device const uint*)((ulong)q & ~3ul);
            const uint sh = ((uint)(ulong)q & 3u) * 8;
            const uint a = pw[0];
            const uint b = pw[1];
            const uint c = pw[sh ? 2 : 1];
            const uint w0 = (a >> sh) | ((b << 1) << (31 - sh));
            const uint w1 = (b >> sh) | ((c << 1) << (31 - sh));
            float4 acc = y0 * mx_lo4(w0) + y1 * mx_lo4(w1);
            acc += y2 * mx_hi4(w0) + y3 * mx_hi4(w1);
            sumf[r] += mx_scale(blk[0]) * ((acc.x + acc.y) + (acc.z + acc.w));
        }
    }
    for (short r = 0; r < RL; r++) {
        float s = sumf[r];
        s += simd_shuffle_xor(s, 8);
        s += simd_shuffle_xor(s, 4);
        s += simd_shuffle_xor(s, 2);
        s += simd_shuffle_xor(s, 1);
        res[2 * r] = simd_shuffle(s, 0);
        if (2 * r + 1 < R) { res[2 * r + 1] = simd_shuffle(s, 16); }
    }
}

static inline void dq16_mxfp4(device const uchar* w, int k0, thread float* v) {
    device const uchar* b = w + (k0 >> 5) * 17;
    device const uchar* q = b + 1;
    device const uint* pw = (device const uint*)((ulong)q & ~3ul);
    const uint sh = ((uint)(ulong)q & 3u) * 8;
    const uint a0 = pw[0], a1 = pw[1], a2 = pw[2], a3 = pw[3], a4 = pw[sh ? 4 : 3];
    const uint hs = (k0 & 16) >> 2;
    const uint ww[4] = {
        ((a0 >> sh) | ((a1 << 1) << (31 - sh))) >> hs,
        ((a1 >> sh) | ((a2 << 1) << (31 - sh))) >> hs,
        ((a2 >> sh) | ((a3 << 1) << (31 - sh))) >> hs,
        ((a3 >> sh) | ((a4 << 1) << (31 - sh))) >> hs,
    };
    const float d = mx_scale(b[0]);
    for (int j = 0; j < 4; j++) {
        const float4 t = mx_lo4(ww[j]) * d;
        v[4 * j] = t.x; v[4 * j + 1] = t.y; v[4 * j + 2] = t.z; v[4 * j + 3] = t.w;
    }
}
