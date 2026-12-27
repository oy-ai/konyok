// SPDX-License-Identifier: Apache-2.0

//! The hand-written MSL decode GEMVs of the `dsk-kernels` branch (3aaf25d, `cube::kq`) for
//! DeepSeek V4.1 Flash's formats: Q3_K (`mv_q3k`, llama.cpp's structure), the dedicated i-quant
//! bodies ([`super::kq::IQ_GEMV_SRC`]: IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S) and MXFP4
//! (`dsk_mxfp4.metal`). Their prelude is `super::kq`'s, shared not copied: the generic `g8_`
//! decoders ([`super::kq::GEN_SRC`]), the i-quant bodies, the `mv_*` GEMV bodies
//! ([`super::kq::GEMV_SHARED`] + [`super::kq::GEMV_SHARED_TAIL`]) and [`crate::ggml_tables::MSL`]
//! after this module's own mv_q8 head and `COMMON`. They are the reference the `#[cube]` ports
//! ([`super::kq_gemv_iq`]) are checked and measured against; this branch routes no weight to them.
//!
//! Wrappers (written here, the bodies' calling convention of dsk's `gemv_source` / moe `gemv_id`):
//! a dense GEMV (one weight, `tokens` grid layers) and a GEMV-id (an expert bank, `k` routed
//! experts per token, one launch). `NR` = 2 rows per simdgroup, 2 simdgroups (dsk's defaults).
#![allow(dead_code)]

use super::kq::{
    GEMV_SHARED, GEMV_SHARED_TAIL, GEN_DQ_TEMPLATE, GEN_SRC, GEN_TEMPLATE, IQ_GEMV_SRC,
};
use super::tensor_ops::MslKernel;
use super::u32_of;
use cubecl::prelude::*;
use cubecl::server::{Handle, KernelArguments, MetadataBindingInfo};
use konyok_backend::cubecl;
use konyok_core::Result;

const COMMON: &str = r#"
#include <metal_stdlib>
using namespace metal;
#define KQ_SH 64
#define KQ_Q8_LPB 2
static inline float kq_h(device const uchar* p) { return (float)as_type<half>(*(device const ushort*)p); }
static inline uchar2 kq_sm(int j, device const uchar* q) {
    return j < 4 ? uchar2(q[j] & 63, q[j + 4] & 63)
                 : uchar2((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4));
}
static inline void dq16_q8(device const uchar* w, int k0, thread float* v) {
    device const uchar* b = w + (k0 / 32) * 34;
    const float d = kq_h(b);
    device const char* q = (device const char*)(b + 2 + (k0 % 32));
    for (int i = 0; i < 16; i++) { v[i] = (float)q[i] * d; }
}
static inline void dq16_q4k(device const uchar* w, int k0, thread float* v) {
    device const uchar* b = w + (k0 / 256) * 144;
    const int kb = k0 % 256;
    const int j = kb / 32;
    const uchar2 sm = kq_sm(j, b + 4);
    const float d1 = kq_h(b) * (float)sm.x;
    const float m1 = kq_h(b + 2) * (float)sm.y;
    device const uchar* q = b + 16 + 32 * (kb / 64) + (kb % 32);
    const int sh = (j & 1) * 4;
    for (int i = 0; i < 16; i++) { v[i] = d1 * (float)((q[i] >> sh) & 0xF) - m1; }
}
static inline void dq16_q5k(device const uchar* w, int k0, thread float* v) {
    device const uchar* b = w + (k0 / 256) * 176;
    const int kb = k0 % 256;
    const int j = kb / 32;
    const uchar2 sm = kq_sm(j, b + 4);
    const float d1 = kq_h(b) * (float)sm.x;
    const float m1 = kq_h(b + 2) * (float)sm.y;
    device const uchar* q = b + 48 + 32 * (kb / 64) + (kb % 32);
    device const uchar* h = b + 16 + (kb % 32);
    const int sh = (j & 1) * 4;
    for (int i = 0; i < 16; i++) { v[i] = d1 * (float)(((q[i] >> sh) & 0xF) | (((h[i] >> j) & 1) << 4)) - m1; }
}
static inline void dq16_q6k(device const uchar* w, int k0, thread float* v) {
    device const uchar* b = w + (k0 / 256) * 210;
    const int kb = k0 % 256;
    const int n = kb / 128;
    const int qt = (kb % 128) / 32;
    const int l = kb % 32;
    device const uchar* ql = b + 64 * n + l + (qt & 1) * 32;
    device const uchar* qh = b + 128 + 32 * n + l;
    const int shl = (qt >> 1) * 4;
    const int shh = 2 * qt;
    const float ds = kq_h(b + 208) * (float)((device const char*)b)[192 + 8 * n + l / 16 + 2 * qt];
    for (int i = 0; i < 16; i++) { v[i] = ds * (float)((int)(((ql[i] >> shl) & 0xF) | (((qh[i] >> shh) & 3) << 4)) - 32); }
}
"#;
/// This module's own mv_q8 head: the plain load (no KQ_Q8V switch). The body's shared tail and the
/// bodies after it are `super::kq`'s ([`super::kq::GEMV_SHARED`], [`super::kq::GEMV_SHARED_TAIL`]).
const GEMV_Q8_HEAD: &str = r#"
template<int NR>
static inline void mv_q8(device const uchar* w, ulong rb, int rows, int r0, device const float* y, int K, ushort tiisg, thread float* res) {
    const short ix = tiisg / 4;
    const short il = tiisg % 4;
    const int nb = K / 32;
    device const uchar* rp[NR];
    for (short r = 0; r < NR; r++) { rp[r] = w + (ulong)min(r0 + r, rows - 1) * rb; }
    float sumf[NR] = { 0.f };
    for (int ib = ix; ib < nb; ib += 8) {
        float yl[8];
        device const float4* yb = (device const float4*)(y + ib * 32 + il * 8);
        const float4 y0 = yb[0];
        const float4 y1 = yb[1];
        yl[0] = y0.x; yl[1] = y0.y; yl[2] = y0.z; yl[3] = y0.w;
        yl[4] = y1.x; yl[5] = y1.y; yl[6] = y1.z; yl[7] = y1.w;
        for (short r = 0; r < NR; r++) {
            device const uchar* blk = rp[r] + ib * 34;
            device const char* qs = (device const char*)(blk + 2) + il * 8;"#;
/// MXFP4's own GEMV body and GEMM staging (`mv_mxfp4`, `dq16_mxfp4`): DeepSeek V4.1 Flash's
/// expert down projections (67 GiB). Tuned against llama.cpp's `kernel_mul_mv_mxfp4_f32` /
/// `kernel_mul_mv_id_mxfp4_f32` with `tools/mxfp4-bench` (device-timed, same buffers).
const MXFP4_SRC: &str = include_str!("dsk_mxfp4.metal");
/// The formats with a dsk hand GEMV here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DskFmt {
    Q3K,
    Iq2Xxs,
    Iq2Xs,
    Iq2S,
    Iq3Xxs,
    Iq3S,
    Mxfp4,
}
impl DskFmt {
    pub const ALL: [DskFmt; 7] = [
        DskFmt::Q3K,
        DskFmt::Iq2Xxs,
        DskFmt::Iq2Xs,
        DskFmt::Iq2S,
        DskFmt::Iq3Xxs,
        DskFmt::Iq3S,
        DskFmt::Mxfp4,
    ];
    pub const fn tag(self) -> &'static str {
        match self {
            DskFmt::Q3K => "q3k",
            DskFmt::Iq2Xxs => "iq2xxs",
            DskFmt::Iq2Xs => "iq2xs",
            DskFmt::Iq2S => "iq2s",
            DskFmt::Iq3Xxs => "iq3xxs",
            DskFmt::Iq3S => "iq3s",
            DskFmt::Mxfp4 => "mxfp4",
        }
    }
    /// Values per block.
    pub const fn qk(self) -> usize {
        match self {
            DskFmt::Mxfp4 => 32,
            _ => 256,
        }
    }
    /// Bytes per block.
    pub const fn block_bytes(self) -> usize {
        match self {
            DskFmt::Q3K => 110,
            DskFmt::Iq2Xxs => 66,
            DskFmt::Iq2Xs => 74,
            DskFmt::Iq2S => 82,
            DskFmt::Iq3Xxs => 98,
            DskFmt::Iq3S => 110,
            DskFmt::Mxfp4 => 17,
        }
    }
}
/// Rows per simdgroup and simdgroups per threadgroup (dsk's defaults for these formats).
const NR: usize = 2;
const NSG: usize = 2;
/// dsk's `gen_src()` prelude: COMMON, the tables, the generic decoders and bodies (the generic
/// GEMV of the formats with a dedicated body renamed `mv_<tag>_g8`, as there), MXFP4, the shared
/// GEMV bodies after this module's mv_q8 head.
fn prelude() -> &'static str {
    static SRC: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    SRC.get_or_init(|| {
        let mut s = String::from(COMMON);
        s += crate::ggml_tables::MSL;
        s += GEN_SRC;
        s += IQ_GEMV_SRC;
        for (tag, iq, hand) in [
            ("q2k", false, false),
            ("q3k", false, true),
            ("iq2xxs", true, false),
            ("iq2xs", true, false),
            ("iq2s", true, false),
            ("iq3xxs", true, false),
            ("iq3s", true, false),
            ("iq4nl", false, false),
            ("iq4xs", false, false),
            ("q40", false, false),
            ("q41", false, false),
            ("q50", false, false),
            ("q51", false, false),
        ] {
            if !iq {
                let t = GEN_TEMPLATE.replace("TAG", tag);
                s += &if hand {
                    t.replace(&format!("mv_{tag}("), &format!("mv_{tag}_g8("))
                } else {
                    t
                };
            }
            s += &GEN_DQ_TEMPLATE.replace("TAG", tag);
        }
        s += MXFP4_SRC;
        s += GEMV_Q8_HEAD;
        s += GEMV_SHARED;
        s += GEMV_SHARED_TAIL;
        s
    })
}
/// Dense GEMV: `out[t·rows + r] = Σ_c W[r, c]·x[t, c]`. Buffers w, x, out, info (K, rows, rb).
/// Grid (row tiles, 1, tokens).
fn dense_source(f: DskFmt) -> (String, String) {
    let tag = f.tag();
    let entry = format!("konyok_dsk_gemv_{tag}");
    let src = format!(
        r#"{pre}
[[max_total_threads_per_threadgroup({threads})]] [[kernel]] void {entry}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    device const ulong* info [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]) {{
    const int K = (int)info[0];
    const int rows = (int)info[1];
    const ulong rb = info[2];
    const int tok = (int)tg.z;
    const int r0 = ((int)tg.x * {NSG} + (int)sgitg) * {NR};
    float res[{NR}];
    mv_{tag}<{NR}>(w, rb, rows, r0, x + (ulong)tok * (ulong)K, K, tiisg, res);
    if (tiisg == 0) {{
        for (int r = 0; r < {NR}; r++) {{ if (r0 + r < rows) {{ out[(ulong)tok * (ulong)rows + r0 + r] = res[r]; }} }}
    }}
}}
"#,
        pre = prelude(),
        threads = 32 * NSG,
    );
    (entry, src)
}
/// GEMV-id: expert bank `w` (`experts` matrices of `rows × K`, contiguous), `ids[t·k + j]` the
/// j-th expert of token t; `out[(t·k + j)·rows + r] = Σ_c W_{ids[t·k+j]}[r, c]·x[t, c]`. Buffers
/// w, x, ids, out, info (K, rows, rb, k). Grid (row tiles, k, tokens).
fn id_source(f: DskFmt) -> (String, String) {
    let tag = f.tag();
    let entry = format!("konyok_dsk_gemv_id_{tag}");
    let src = format!(
        r#"{pre}
[[max_total_threads_per_threadgroup({threads})]] [[kernel]] void {entry}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const int* ids [[buffer(2)]],
    device float* out [[buffer(3)]],
    device const ulong* info [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]) {{
    const int K = (int)info[0];
    const int rows = (int)info[1];
    const ulong rb = info[2];
    const int k = (int)info[3];
    const int tok = (int)tg.z;
    const int slot = tok * k + (int)tg.y;
    const int e = ids[slot];
    device const uchar* we = w + (ulong)e * (ulong)rows * rb;
    const int r0 = ((int)tg.x * {NSG} + (int)sgitg) * {NR};
    float res[{NR}];
    mv_{tag}<{NR}>(we, rb, rows, r0, x + (ulong)tok * (ulong)K, K, tiisg, res);
    if (tiisg == 0) {{
        for (int r = 0; r < {NR}; r++) {{ if (r0 + r < rows) {{ out[(ulong)slot * (ulong)rows + r0 + r] = res[r]; }} }}
    }}
}}
"#,
        pre = prelude(),
        threads = 32 * NSG,
    );
    (entry, src)
}
/// The MSL of both wrappers for `f` (compile checks, dumps).
pub fn sources(f: DskFmt) -> [(String, String); 2] {
    [dense_source(f), id_source(f)]
}
fn row_bytes(f: DskFmt, k: usize) -> usize {
    k / f.qk() * f.block_bytes()
}
/// Dense GEMV on raw buffers: `w` the weight bytes (row r at `r·rb`), `x` `[tokens, k]` f32,
/// `out` `[tokens, rows]` f32.
#[allow(clippy::too_many_arguments)]
pub fn gemv(
    client: &cubecl::client::Client,
    f: DskFmt,
    w: &Handle,
    x: &Handle,
    out: &Handle,
    rows: usize,
    k: usize,
    tokens: usize,
) -> Result<()> {
    let (entry, source) = dense_source(f);
    let info = vec![k as u64, rows as u64, row_bytes(f, k) as u64];
    let kernel = MslKernel {
        name: "konyok_dsk_gemv",
        entry,
        source,
        threads: u32_of(32 * NSG, "threads")?,
    };
    client.launch(
        Box::new(kernel),
        CubeCount::Static(
            u32_of(rows.div_ceil(NR * NSG), "row tiles")?,
            1,
            u32_of(tokens, "tokens")?,
        ),
        KernelArguments::new()
            .with_buffer(w.clone().binding())
            .with_buffer(x.clone().binding())
            .with_buffer(out.clone().binding())
            .with_info(MetadataBindingInfo::custom(info)),
    );
    Ok(())
}
/// GEMV-id on raw buffers: `w` the expert bank (expert e at `e·rows·rb`), `x` `[tokens, k_dim]`,
/// `ids` `[tokens, k]` i32, `out` `[tokens, k, rows]` f32.
#[allow(clippy::too_many_arguments)]
pub fn gemv_id(
    client: &cubecl::client::Client,
    f: DskFmt,
    w: &Handle,
    x: &Handle,
    ids: &Handle,
    out: &Handle,
    rows: usize,
    k_dim: usize,
    k: usize,
    tokens: usize,
) -> Result<()> {
    let (entry, source) = id_source(f);
    let info = vec![
        k_dim as u64,
        rows as u64,
        row_bytes(f, k_dim) as u64,
        k as u64,
    ];
    let kernel = MslKernel {
        name: "konyok_dsk_gemv_id",
        entry,
        source,
        threads: u32_of(32 * NSG, "threads")?,
    };
    client.launch(
        Box::new(kernel),
        CubeCount::Static(
            u32_of(rows.div_ceil(NR * NSG), "row tiles")?,
            u32_of(k, "experts per token")?,
            u32_of(tokens, "tokens")?,
        ),
        KernelArguments::new()
            .with_buffer(w.clone().binding())
            .with_buffer(x.clone().binding())
            .with_buffer(ids.clone().binding())
            .with_buffer(out.clone().binding())
            .with_info(MetadataBindingInfo::custom(info)),
    );
    Ok(())
}