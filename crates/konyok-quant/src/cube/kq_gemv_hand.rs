// SPDX-License-Identifier: Apache-2.0

//! The hand-written MSL decode GEMVs for Q8_0 and Q6_K of the `dsk-kernels` branch (commit
//! 21a57ec "dsk-q6k-q3k-q8", `cube::kq`: `mv_q8_ks` / `mv_q8_ksl` and `mv_q6k`, the bodies at or
//! above llama.cpp on the DeepSeek shapes), copied verbatim as the reference the `#[cube]` port
//! ([`super::kq_gemv_cube`]) is checked and measured against. This branch's own `kq` GEMV keeps
//! its older bodies; these run only through [`gemv`] (tests, `cargo bench`).
//!
//! Launch: one weight per call, `tokens` grid layers (z), the defaults of `dsk-kernels`
//! (`KONYOK_KQ_NR_Q8` = 2 rows per threadgroup with `KONYOK_KQ_NSG_KS` = 4 simdgroups splitting K and
//! `KQ_Q8_LPB` = 2 lanes per block; `KONYOK_KQ_NR_Q6K` = 1 row per simdgroup, `KONYOK_KQ_NSG` = 2).

use super::tensor_ops::{self, MslKernel};
use super::u32_of;
use cubecl::prelude::*;
use cubecl::server::{Handle, KernelArguments, MetadataBindingInfo};
use konyok_backend::cubecl;
use konyok_core::{Error, Result};

/// The formats with a hand GEMV here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HandFmt {
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
}

impl HandFmt {
    /// Values per block.
    pub const fn qk(self) -> usize {
        match self {
            HandFmt::Q8_0 => 32,
            HandFmt::Q4K | HandFmt::Q5K | HandFmt::Q6K => 256,
        }
    }
    /// Bytes per block.
    pub const fn block_bytes(self) -> usize {
        match self {
            HandFmt::Q8_0 => 34,
            HandFmt::Q4K => 144,
            HandFmt::Q5K => 176,
            HandFmt::Q6K => 210,
        }
    }
    /// Bytes per row of `k` values.
    pub const fn row_bytes(self, k: usize) -> usize {
        k / self.qk() * self.block_bytes()
    }
}

/// Rows per threadgroup (Q8_0, K split over the simdgroups) / per simdgroup (Q6_K).
pub const NR_Q8: usize = 2;
pub const NR_Q6K: usize = 1;
/// Rows per simdgroup of this branch's `kq` Q4_K / Q5_K GEMVs (`KONYOK_KQ_NR_Q4K` = 2,
/// `KONYOK_KQ_NR_Q5K` = 1 by default; `KONYOK_KQ_NSG` = 2 simdgroups).
pub const NR_Q4K: usize = 2;
pub const NR_Q5K: usize = 1;
pub const NSG_K45: usize = 2;
/// Simdgroups per threadgroup.
pub const NSG_Q8: usize = 4;
pub const NSG_Q6K: usize = 2;

const BODIES: &str = r#"
#include <metal_stdlib>
using namespace metal;
#define KQ_SH 64
#define KQ_Q8_LPB 2
static inline float kq_h(device const uchar* p) { return (float)as_type<half>(*(device const ushort*)p); }
static inline uint kq_ld4(device const uchar* p) {
    device const ushort* s = (device const ushort*)p;
    return (uint)s[0] | ((uint)s[1] << 16);
}
template<int NR>
static inline void mv_q6k(device const uchar* w, ulong rb, int rows, int r0, device const float* yy, int K, ushort tiisg, thread float* res) {
    const short ix = tiisg % 4;
    const short tid = tiisg / 4;
    const short ip = tid / 4;
    const short il = tid % 4;
    const short l0 = 8 * il;
    const short is = 8 * ip + il / 2;
    const short y_offset = 128 * ip + l0;
    const short q_offset_l = 64 * ip + l0;
    const short q_offset_h = 128 + 32 * ip + l0;
    const int nb = K / 256;
    device const uchar* rp[NR];
    for (short r = 0; r < NR; r++) { rp[r] = w + (ulong)min(r0 + r, rows - 1) * rb; }
    float sumf[NR] = { 0.f };
    for (int i = ix; i < nb; i += 4) {
        device const float4* y = (device const float4*)(yy + i * 256 + y_offset);
        const float4 ya0 = y[0], ya1 = y[1];
        const float4 yb0 = y[8], yb1 = y[9];
        const float4 yc0 = y[16], yc1 = y[17];
        const float4 yd0 = y[24], yd1 = y[25];
        for (short r = 0; r < NR; r++) {
            device const uchar* blk = rp[r] + (ulong)i * 210;
            const uchar4 q1a = as_type<uchar4>(kq_ld4(blk + q_offset_l));
            const uchar4 q1b = as_type<uchar4>(kq_ld4(blk + q_offset_l + 4));
            const uchar4 q2a = as_type<uchar4>(kq_ld4(blk + q_offset_l + 32));
            const uchar4 q2b = as_type<uchar4>(kq_ld4(blk + q_offset_l + 36));
            const uchar4 qha = as_type<uchar4>(kq_ld4(blk + q_offset_h));
            const uchar4 qhb = as_type<uchar4>(kq_ld4(blk + q_offset_h + 4));
            device const char* sc = (device const char*)(blk + 192) + is;
            const float d = kq_h(blk + 208);
            const float s0 = dot(ya0, float4(char4((q1a & 0xF) | ((qha & 0x03) << 4)) - 32)) + dot(ya1, float4(char4((q1b & 0xF) | ((qhb & 0x03) << 4)) - 32));
            const float s1 = dot(yb0, float4(char4((q2a & 0xF) | ((qha & 0x0C) << 2)) - 32)) + dot(yb1, float4(char4((q2b & 0xF) | ((qhb & 0x0C) << 2)) - 32));
            const float s2 = dot(yc0, float4(char4((q1a >> 4) | (qha & 0x30)) - 32)) + dot(yc1, float4(char4((q1b >> 4) | (qhb & 0x30)) - 32));
            const float s3 = dot(yd0, float4(char4((q2a >> 4) | ((qha & 0xC0) >> 2)) - 32)) + dot(yd1, float4(char4((q2b >> 4) | ((qhb & 0xC0) >> 2)) - 32));
            sumf[r] += d * (s0 * sc[0] + s1 * sc[2] + s2 * sc[4] + s3 * sc[6]);
        }
    }
    for (short r = 0; r < NR; r++) { res[r] = simd_sum(sumf[r]); }
}
template<int NR, int NSG, int LPB>
static inline void mv_q8_ksl(device const uchar* w, ulong rb, int rows, int r0, device const float* y, int K, ushort tiisg, ushort sgitg, threadgroup float* sh, thread float* res) {
    constexpr short NQ = 32 / LPB;
    constexpr short BPS = 32 / LPB;
    const short ix = tiisg / LPB;
    const short il = tiisg % LPB;
    const int nb = K / 32;
    device const uchar* rp[NR];
    for (short r = 0; r < NR; r++) { rp[r] = w + (ulong)min(r0 + r, rows - 1) * rb; }
    float sumf[NR] = { 0.f };
    for (int ib = sgitg * BPS + ix; ib < nb; ib += NSG * BPS) {
        device const float4* yb = (device const float4*)(y + ib * 32 + il * NQ);
        float4 yl[NQ / 4];
        for (short j = 0; j < NQ / 4; j++) { yl[j] = yb[j]; }
        for (short r = 0; r < NR; r++) {
            device const uchar* blk = rp[r] + ib * 34;
            device const ushort* qs = (device const ushort*)(blk + 2 + il * NQ);
            float sumq = 0.f;
            for (short j = 0; j < NQ / 4; j++) {
                const char4 q = as_type<char4>((uint)qs[2 * j] | ((uint)qs[2 * j + 1] << 16));
                sumq += dot(yl[j], float4(q));
            }
            sumf[r] += sumq * kq_h(blk);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short r = 0; r < NR; r++) {
        const float s = simd_sum(sumf[r]);
        if (tiisg == 0) { sh[r * NSG + sgitg] = s; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short r = 0; r < NR; r++) {
        float t = 0.f;
        for (short g = 0; g < NSG; g++) { t += sh[r * NSG + g]; }
        res[r] = t;
    }
}
template<int NR, int NSG>
static inline void mv_q8_ks(device const uchar* w, ulong rb, int rows, int r0, device const float* y, int K, ushort tiisg, ushort sgitg, threadgroup float* sh, thread float* res) {
    mv_q8_ksl<NR, NSG, KQ_Q8_LPB>(w, rb, rows, r0, y, K, tiisg, sgitg, sh, res);
}
template<int NR>
static inline void mv_q4k(device const uchar* w, ulong rb, int rows, int r0, device const float* y, int K, ushort tiisg, thread float* res) {
    constexpr ushort kmask1 = 0x3f3f;
    constexpr ushort kmask2 = 0x0f0f;
    constexpr ushort kmask3 = 0xc0c0;
    const short ix = tiisg / 8;
    const short it = tiisg % 8;
    const short iq = it / 4;
    const short ir = it % 4;
    const int nb = K / 256;
    device const uchar* rp[NR];
    for (short r = 0; r < NR; r++) { rp[r] = w + (ulong)min(r0 + r, rows - 1) * rb; }
    float yl[16];
    float yh[16];
    float sumf[NR] = { 0.f };
    device const float* y4 = y + ix * 256 + 64 * iq + 8 * ir;
    ushort sc16[4];
    thread const uchar* sc8 = (thread const uchar*)sc16;
    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = { 0.f, 0.f, 0.f, 0.f };
        for (short i = 0; i < 8; ++i) {
            yl[i + 0] = y4[i + 0];   sumy[0] += yl[i + 0];
            yl[i + 8] = y4[i + 32];  sumy[1] += yl[i + 8];
            yh[i + 0] = y4[i + 128]; sumy[2] += yh[i + 0];
            yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
        }
        for (short r = 0; r < NR; r++) {
            device const uchar* blk = rp[r] + (ulong)ib * 144;
            device const ushort* sc = (device const ushort*)(blk + 4) + iq;
            device const ushort* q1 = (device const ushort*)(blk + 16) + 16 * iq + 4 * ir;
            device const half* dh = (device const half*)blk;
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
            device const ushort* q2 = q1 + 32;
            float4 acc1 = { 0.f, 0.f, 0.f, 0.f };
            float4 acc2 = { 0.f, 0.f, 0.f, 0.f };
            for (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2 * i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2 * i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2 * i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2 * i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2 * i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2 * i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2 * i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2 * i + 9] * (q2[i] & 0xF000);
            }
            sumf[r] += (float)dh[0] * ((acc1[0] + 1.f / 256.f * acc1[1]) * sc8[0] +
                                       (acc1[2] + 1.f / 256.f * acc1[3]) * sc8[1] * 1.f / 16.f +
                                       (acc2[0] + 1.f / 256.f * acc2[1]) * sc8[4] +
                                       (acc2[2] + 1.f / 256.f * acc2[3]) * sc8[5] * 1.f / 16.f) -
                       (float)dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
        }
        y4 += 4 * 256;
    }
    for (short r = 0; r < NR; r++) { res[r] = simd_sum(sumf[r]); }
}
template<int NR>
static inline void mv_q5k(device const uchar* w, ulong rb, int rows, int r0, device const float* yy, int K, ushort tiisg, thread float* res) {
    constexpr ushort kmask1 = 0x3f3f;
    constexpr ushort kmask2 = 0x0f0f;
    constexpr ushort kmask3 = 0xc0c0;
    const short tid = tiisg / 4;
    const short ix = tiisg % 4;
    const short iq = tid / 4;
    const short ir = tid % 4;
    const short l0 = 8 * ir;
    const short q_offset = 32 * iq + l0;
    const short y_offset = 64 * iq + l0;
    const uchar hm1 = 1u << (2 * iq);
    const uchar hm2 = hm1 << 1;
    const uchar hm3 = hm1 << 4;
    const uchar hm4 = hm2 << 4;
    const int nb = K / 256;
    device const uchar* rp[NR];
    for (short r = 0; r < NR; r++) { rp[r] = w + (ulong)min(r0 + r, rows - 1) * rb; }
    float sumf[NR] = { 0.f };
    float yl[16];
    float yh[16];
    ushort sc16[4];
    thread const uchar* sc8 = (thread const uchar*)sc16;
    device const float* y1 = yy + ix * 256 + y_offset;
    for (int i = ix; i < nb; i += 4) {
        device const float* y2 = y1 + 128;
        float4 sumy = { 0.f, 0.f, 0.f, 0.f };
        for (short l = 0; l < 8; ++l) {
            yl[l + 0] = y1[l + 0];  sumy[0] += yl[l + 0];
            yl[l + 8] = y1[l + 32]; sumy[1] += yl[l + 8];
            yh[l + 0] = y2[l + 0];  sumy[2] += yh[l + 0];
            yh[l + 8] = y2[l + 32]; sumy[3] += yh[l + 8];
        }
        for (short r = 0; r < NR; r++) {
            device const uchar* blk = rp[r] + (ulong)i * 176;
            device const uchar* q1 = blk + 48 + q_offset;
            device const uchar* qh = blk + 16 + l0;
            device const half* dh = (device const half*)blk;
            device const ushort* a = (device const ushort*)(blk + 4) + iq;
            device const uchar* q2 = q1 + 64;
            sc16[0] = a[0] & kmask1;
            sc16[1] = a[2] & kmask1;
            sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
            sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);
            float4 acc1 = { 0.f, 0.f, 0.f, 0.f };
            float4 acc2 = { 0.f, 0.f, 0.f, 0.f };
            for (short l = 0; l < 8; ++l) {
                const uchar h = qh[l];
                acc1[0] += yl[l + 0] * (q1[l] & 0x0F);
                acc1[1] += yl[l + 8] * (q1[l] & 0xF0);
                acc1[2] += yh[l + 0] * (q2[l] & 0x0F);
                acc1[3] += yh[l + 8] * (q2[l] & 0xF0);
                acc2[0] += h & hm1 ? yl[l + 0] : 0.f;
                acc2[1] += h & hm2 ? yl[l + 8] : 0.f;
                acc2[2] += h & hm3 ? yh[l + 0] : 0.f;
                acc2[3] += h & hm4 ? yh[l + 8] : 0.f;
            }
            sumf[r] += (float)dh[0] * (sc8[0] * (acc1[0] + 16.f * acc2[0]) +
                                       sc8[1] * (acc1[1] / 16.f + 16.f * acc2[1]) +
                                       sc8[4] * (acc1[2] + 16.f * acc2[2]) +
                                       sc8[5] * (acc1[3] / 16.f + 16.f * acc2[3])) -
                       (float)dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
        }
        y1 += 4 * 256;
    }
    for (short r = 0; r < NR; r++) { res[r] = simd_sum(sumf[r]); }
}
"#;
fn source(fmt: HandFmt) -> (String, String, usize, usize) {
    let (entry, body, nr, nsg) = match fmt {
        HandFmt::Q8_0 => (
            format!("konyok_hand_gemv_q8_r{NR_Q8}_s{NSG_Q8}"),
            format!(
                "    const int r0 = ty * {NR_Q8};\n    float res[{NR_Q8}];\n    mv_q8_ks<{NR_Q8}, {NSG_Q8}>(w, rb, rows, r0, y, K, tiisg, sgitg, kq_sh, res);\n    if (tiisg == 0 && sgitg == 0) {{ for (int r = 0; r < {NR_Q8}; r++) {{ if (r0 + r < rows) {{ o[r0 + r] = res[r]; }} }} }}\n"
            ),
            NR_Q8,
            NSG_Q8,
        ),
        HandFmt::Q4K | HandFmt::Q5K => {
            let (tag, nr) = if fmt == HandFmt::Q4K {
                ("q4k", NR_Q4K)
            } else {
                ("q5k", NR_Q5K)
            };
            (
                format!("konyok_hand_gemv_{tag}_r{nr}_s{NSG_K45}"),
                format!(
                    "    const int r0 = (ty * {NSG_K45} + (int)sgitg) * {nr};\n    float res[{nr}];\n    mv_{tag}<{nr}>(w, rb, rows, r0, y, K, tiisg, res);\n    if (tiisg == 0) {{ for (int r = 0; r < {nr}; r++) {{ if (r0 + r < rows) {{ o[r0 + r] = res[r]; }} }} }}\n"
                ),
                nr,
                NSG_K45,
            )
        }
        HandFmt::Q6K => (
            format!("konyok_hand_gemv_q6k_r{NR_Q6K}_s{NSG_Q6K}"),
            format!(
                "    const int r0 = (ty * {NSG_Q6K} + (int)sgitg) * {NR_Q6K};\n    float res[{NR_Q6K}];\n    mv_q6k<{NR_Q6K}>(w, rb, rows, r0, y, K, tiisg, res);\n    if (tiisg == 0) {{ for (int r = 0; r < {NR_Q6K}; r++) {{ if (r0 + r < rows) {{ o[r0 + r] = res[r]; }} }} }}\n"
            ),
            NR_Q6K,
            NSG_Q6K,
        ),
    };
    let src = format!(
        r#"{BODIES}
[[max_total_threads_per_threadgroup({threads})]] [[kernel]] void {entry}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    device const ulong* info [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]) {{
    threadgroup float kq_sh[KQ_SH];
    const int K = (int)info[0];
    const int rows = (int)info[1];
    const ulong rb = info[2];
    const int tiles = (int)info[3];
    const int ty = (int)(tg.y * tgs.x + tg.x);
    if (ty >= tiles) {{ return; }}
    const int tok = (int)tg.z;
    device const float* y = x + (ulong)tok * (ulong)K;
    device float* o = out + (ulong)tok * (ulong)rows;
{body}}}
"#,
        threads = 32 * nsg,
    );
    (entry, src, nr, nsg)
}
/// Row tiles (threadgroups) of one launch over `rows` rows.
pub fn tiles(fmt: HandFmt, rows: usize) -> usize {
    match fmt {
        HandFmt::Q8_0 => rows.div_ceil(NR_Q8),
        HandFmt::Q4K => rows.div_ceil(NR_Q4K * NSG_K45),
        HandFmt::Q5K => rows.div_ceil(NR_Q5K * NSG_K45),
        HandFmt::Q6K => rows.div_ceil(NR_Q6K * NSG_Q6K),
    }
}
/// `out[t·rows + r] = Σ_k W[r, k]·x[t, k]` on the hand MSL GEMV of `fmt`: `w` the weight bytes
/// (row r at byte `r·row_bytes(k)`, from [`super::upload_words`]), `x` contiguous `[tokens, k]`
/// f32, `out` `[tokens, rows]` f32. Metal (MSL) only; `k` a multiple of the block size.
#[allow(clippy::too_many_arguments)]
pub fn gemv(
    client: &cubecl::client::Client,
    fmt: HandFmt,
    w: &Handle,
    x: &Handle,
    out: &Handle,
    rows: usize,
    k: usize,
    tokens: usize,
) -> Result<()> {
    if !tensor_ops::runs_msl(client) {
        return Err(Error::Unsupported(
            "hand MSL GEMV: needs Metal with MSL".into(),
        ));
    }
    if k == 0 || !k.is_multiple_of(fmt.qk()) || rows == 0 || tokens == 0 {
        return Err(Error::InvalidInput(format!(
            "hand {fmt:?} GEMV: {rows} x {k}, {tokens} tokens"
        )));
    }
    let (entry, source, _nr, nsg) = source(fmt);
    let tiles = tiles(fmt, rows);
    let info = vec![k as u64, rows as u64, fmt.row_bytes(k) as u64, tiles as u64];
    let args = KernelArguments::new()
        .with_buffer(w.clone().binding())
        .with_buffer(x.clone().binding())
        .with_buffer(out.clone().binding());
    let kernel = MslKernel {
        name: "konyok_hand_gemv",
        entry,
        source,
        threads: u32_of(32 * nsg, "threads")?,
    };
    let gx = tiles.min(32_768);
    client.launch(
        Box::new(kernel),
        CubeCount::Static(
            u32_of(gx, "row tiles")?,
            u32_of(tiles.div_ceil(gx), "row tiles")?,
            u32_of(tokens, "tokens")?,
        ),
        args.with_info(MetadataBindingInfo::custom(info)),
    );
    Ok(())
}