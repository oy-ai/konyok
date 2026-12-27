// SPDX-License-Identifier: Apache-2.0

//! L-ds-14 (W3, T-L): the deepseek41 GEMV generators, moved verbatim from `ds:metal/msl.rs` at
//! `4c1df10` ( §3.3): `2055–2094` (`gemv_kernel`), `2174–2218` (`gemv2_kernel`),
//! `2269–2357` (`Q8_MT_BODY`, `Q8_MT_NS_BODY`), `2408–2460` (`gemvt_q8_kernel`). One [`MslPart`]
//! per range, id `ds_gemv:<ord>`. A generator part's `src(f)` is its generator over `f`'s lists in
//! the old `library`'s order; `2269` and `2408` do not depend on the formats (`2408`: the runs for
//! `t` in `2..=8`; the library interleaves them with `ds_glu:2358`'s, `plan::lib` cuts them).
//! The text that `ds_glu.rs`, `hy_gemv.rs` and `q_gemv.rs` emit identically is here too, once.

use crate::metal::fmt::{Fmt, NSG, NSG_KS};
use crate::plan::{LibFmts, MslPart, MslRegistry};
use konyok_quant::cube::kq::KqFmt;

/// The shared prologue of the two Q8_0 multi-token bodies: block count, per-row weight pointers
/// and the sum accumulators.
macro_rules! q8_prologue {
    () => {
        r#"    const int nb = K / 32;
    device const uchar* rp[NR];
    for (short r = 0; r < NR; r++) { rp[r] = w + (ulong)min(r0 + r, rows - 1) * rb; }
    float sumf[NR][T];
    for (short r = 0; r < NR; r++) { for (short t = 0; t < T; t++) { sumf[r][t] = 0.f; } }
"#
    };
}

/// The grouped-input rows of a single GEMV: the `gr` read and the `y` pointer of the ds and hy
/// gemv kernels.
pub(crate) const GROUP_LINES: &str = concat!(
    "const int gr = (int)info[5];\n",
    "    device const float* y = x + t * info[3] + (gr > 0 ? (ulong)(r0 / gr) * info[6] : 0ul);\n",
    "    "
);

/// The paired-weight selection of the two-GEMV kernels: `second`, `ty`, `w`, `out`, `rows` and
/// `rb` for the bank the threadgroup lands on.
pub(crate) const SECOND_TILE: &str = concat!(
    "const int K = (int)info[0];\n",
    "    const bool second = (int)tg.x >= (int)info[5];\n",
    "    const int ty = second ? (int)tg.x - (int)info[5] : (int)tg.x;\n",
    "    device const uchar* w = second ? w1 : w0;\n",
    "    device float* out = second ? out1 : out0;\n",
    "    const int rows = (int)(second ? info[2] : info[1]);\n",
    "    const ulong rb = second ? info[4] : info[3];"
);

/// Header of a single GEMV kernel: signature, threadgroup memory, the info reads, the token row,
/// `r0` and its bound check. `name` is the full kernel name, `row` the rendered row-start
/// expression, `threads` the threadgroup size.
pub(crate) fn gemv_head(name: &str, row: &str, threads: usize) -> String {
    format!(
        r#"
[[max_total_threads_per_threadgroup({threads})]] kernel void {name}(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]], constant ulong* info [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {{
    threadgroup float kq_sh[KQ_SH];
    const int K = (int)info[0]; const int rows = (int)info[1]; const ulong rb = info[2];
    const ulong t = tg.z;
    const int r0 = {row};
    if (r0 >= rows) {{ return; }}"#
    )
}

/// The one-line store of a single GEMV: writes `res` rows to `out` under the lane guard `lead`.
pub(crate) fn gemv_store(lead: &str, nr: usize) -> String {
    format!(
        concat!(
            "if ({lead}) {{ device float* o = out + t * info[4]; for (int r = 0; r < {nr}; r++) {{ ",
            "if (r0 + r < rows) {{ o[r0 + r] = res[r]; }} }} }}"
        ),
        lead = lead,
        nr = nr
    )
}

/// The row start, kernel call, lane lead and thread count of one GEMV tile. `tile` is the
/// threadgroup index expression of the caller (`"(int)tg.x"` for a standalone GEMV, `"ty"` for the
/// paired one); k-split formats take the `mv_*_ks` path, the rest the plain `mv_*` path.
pub(crate) fn tile_call(format: Fmt, tile: &str) -> (String, String, &'static str, usize) {
    let (tag, nr) = (format.tag(), format.nr());
    if format.ksplit() {
        (
            format!("{tile} * {nr}"),
            format!(
                "mv_{tag}_ks<{nr}, {NSG_KS}>(w, rb, rows, r0, y, K, tiisg, sgitg, kq_sh, res);"
            ),
            "tiisg == 0 && sgitg == 0",
            32 * NSG_KS,
        )
    } else {
        (
            format!("({tile} * {NSG} + (int)sgitg) * {nr}"),
            format!("mv_{tag}<{nr}>(w, rb, rows, r0, y, K, tiisg, res);"),
            "tiisg == 0",
            32 * NSG,
        )
    }
}

/// Two GEMVs of one format over the same input in one launch (tiles of `w0`, then of `w1`):
/// buffers w0, w1, x, out0, out1, info (K, rows0, rows1, rb0, rb1, tiles0, xs). grid (tiles0 + tiles1, 1, T).
/// `prefix` is the kernel-name prefix of the flavor (`ds_gemv2` or `q_gemv2`).
pub(crate) fn gemv_pair_text(prefix: &str, format: Fmt) -> String {
    let (tag, nr) = (format.tag(), format.nr());
    let (row, call, lead, threads) = tile_call(format, "ty");
    format!(
        r#"
[[max_total_threads_per_threadgroup({threads})]] kernel void {prefix}_{tag}(device const uchar* w0 [[buffer(0)]], device const uchar* w1 [[buffer(1)]],
    device const float* x [[buffer(2)]], device float* out0 [[buffer(3)]], device float* out1 [[buffer(4)]], constant ulong* info [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {{
    threadgroup float kq_sh[KQ_SH];
    {SECOND_TILE}
    const ulong t = tg.z;
    const int r0 = {row};
    if (r0 >= rows) {{ return; }}
    device const float* y = x + t * info[6];
    float res[{nr}];
    {call}
    if ({lead}) {{ device float* o = out + t * (ulong)rows; for (int r = 0; r < {nr}; r++) {{ if (r0 + r < rows) {{ o[r0 + r] = res[r]; }} }} }}
}}
"#
    )
}

/// The clamped SwiGLU store of a glu kernel: per row, gate and up are clamped to ±lim when lim is
/// set, then `silu(g) * u` is written to `out`. `nr` is the rows-per-call width.
pub(crate) fn clamped_swiglu_store(nr: usize) -> String {
    format!(
        concat!(
            "for (int r = 0; r < {nr}; r++) {{\n",
            "            if (r0 + r < rows) {{\n",
            "                float g = rg[r], u = ru[r];\n",
            "                if (lim > 1e-6f) {{ g = min(g, lim); u = clamp(u, -lim, lim); }}\n",
            "                o[r0 + r] = g / (1.0f + exp(-g)) * u;\n",
            "            }}\n",
            "        }}"
        ),
        nr = nr
    )
}

/// The routed part of a down kernel: the per-token loop over the k routed experts, their weighted
/// GEMVs accumulated into `acc`. `routed_tag` is the routed format's kernel tag.
pub(crate) fn down_routed_text(routed_tag: &str, nr: usize) -> String {
    format!(
        r#"uint3 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {{
    const int K = (int)info[0]; const int rows = (int)info[1]; const int k = (int)info[4]; const int Ks = (int)info[5];
    const ulong t = tg.z;
    const int r0 = ((int)tg.x * {NSG} + (int)sgitg) * {nr};
    if (r0 >= rows) {{ return; }}
    float acc[{nr}], res[{nr}];
    for (int s = 0; s < k; s++) {{
        const ulong z = t * (ulong)k + s;
        mv_{routed_tag}<{nr}>(w + (ulong)ids[z] * info[3], info[2], rows, r0, mid + z * (ulong)K, K, tiisg, res);
        const float ww = wts[z];
        for (int r = 0; r < {nr}; r++) {{ acc[r] = s == 0 ? res[r] * ww : acc[r] + res[r] * ww; }}
    }}"#
    )
}

/// Standalone GEMV `out[t][r] = W[r] . x[t (+ group)]`: buffers w, x, out, info
/// (K, rows, rb, xs, os, grp_rows, grp_k). grid (tiles, 1, T).
fn gemv_kernel(f: Fmt) -> String {
    let (row, call, lead, threads) = tile_call(f, "(int)tg.x");
    let (tag, nr) = (f.tag(), f.nr());
    format!(
        r#"{head}
    {group}float res[{nr}];
    {call}
    {store}
}}
"#,
        head = gemv_head(&format!("ds_gemv_{tag}"), &row, threads),
        group = GROUP_LINES,
        store = gemv_store(lead, nr)
    )
}

/// Q8_0 K-split GEMV over `T` tokens with one read of the weights: per token exactly the
/// arithmetic of `mv_q8_ksl` (same K partition over lanes and simdgroups, same `sumq` chain, same
/// simd_sum and threadgroup reduction order), so each token's row sums are bit-identical to a
/// one-token GEMV. The quants of a block are converted once for all tokens.
const Q8_MT_BODY: &str = concat!(
    r#"
template<int NR, int NSG, int LPB, int T>
static inline void mv_q8_ksl_mt(device const uchar* w, ulong rb, int rows, int r0, device const float* y, ulong ys, int K,
                                ushort tiisg, ushort sgitg, threadgroup float* sh, thread float* res) {
    constexpr short NQ = 32 / LPB;
    constexpr short BPS = 32 / LPB;
    const short ix = tiisg / LPB;
    const short il = tiisg % LPB;
"#,
    q8_prologue!(),
    r#"    for (int ib = sgitg * BPS + ix; ib < nb; ib += NSG * BPS) {
        for (short r = 0; r < NR; r++) {
            device const uchar* blk = rp[r] + ib * 34;
            device const ushort* qs = (device const ushort*)(blk + 2 + il * NQ);
            float4 qf[NQ / 4];
            for (short j = 0; j < NQ / 4; j++) { qf[j] = float4(as_type<char4>((uint)qs[2 * j] | ((uint)qs[2 * j + 1] << 16))); }
            const float d = kq_h(blk);
            for (short t = 0; t < T; t++) {
                device const float4* yb = (device const float4*)(y + t * ys + ib * 32 + il * NQ);
                float4 yl[NQ / 4];
                for (short j = 0; j < NQ / 4; j++) { yl[j] = yb[j]; }
                float sumq = 0.f;
                for (short j = 0; j < NQ / 4; j++) { sumq += dot(yl[j], qf[j]); }
                sumf[r][t] += sumq * d;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short t = 0; t < T; t++) {
        for (short r = 0; r < NR; r++) {
            const float s = simd_sum(sumf[r][t]);
            if (tiisg == 0) { sh[(t * NR + r) * NSG + sgitg] = s; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short t = 0; t < T; t++) {
        for (short r = 0; r < NR; r++) {
            float a = 0.f;
            for (short g = 0; g < NSG; g++) { a += sh[(t * NR + r) * NSG + g]; }
            res[t * NR + r] = a;
        }
    }
}
"#
);

/// The non-K-split Q8_0 body (`mv_q8`) over `T` tokens with one weight read; per token the
/// arithmetic of `mv_q8` (rows are independent, so the row tiling does not matter).
const Q8_MT_NS_BODY: &str = concat!(
    r#"
template<int NR, int T>
static inline void mv_q8_mt(device const uchar* w, ulong rb, int rows, int r0, device const float* y, ulong ys, int K, ushort tiisg, thread float* res) {
    const short ix = tiisg / 4;
    const short il = tiisg % 4;
"#,
    q8_prologue!(),
    r#"    for (int ib = ix; ib < nb; ib += 8) {
        for (short r = 0; r < NR; r++) {
            device const uchar* blk = rp[r] + ib * 34;
            device const char* qs = (device const char*)(blk + 2) + il * 8;
            float qf[8];
            for (short i = 0; i < 8; i++) { qf[i] = (float)qs[i]; }
            const float d = kq_h(blk);
            for (short t = 0; t < T; t++) {
                device const float4* yb = (device const float4*)(y + t * ys + ib * 32 + il * 8);
                const float4 y0 = yb[0];
                const float4 y1 = yb[1];
                float yl[8];
                yl[0] = y0.x; yl[1] = y0.y; yl[2] = y0.z; yl[3] = y0.w;
                yl[4] = y1.x; yl[5] = y1.y; yl[6] = y1.z; yl[7] = y1.w;
                float sumq = 0.f;
                for (short i = 0; i < 8; i++) { sumq += qf[i] * yl[i]; }
                sumf[r][t] += sumq * d;
            }
        }
    }
    for (short t = 0; t < T; t++) { for (short r = 0; r < NR; r++) { res[t * NR + r] = simd_sum(sumf[r][t]); } }
}
"#
);

/// Multi-token Q8_0 GEMV (`T` tokens, one weight read): buffers w, x, out, info
/// (K, rows, rb, xs, os, grp_rows, grp_k), grid (rows / nr, 1, 1). Bit-identical per token to
/// `ds_gemv_q8` (see [`Q8_MT_BODY`]).
fn gemvt_q8_kernel(t: usize) -> String {
    let nr = Fmt::Kq(KqFmt::Q8_0).nr();
    format!(
        r#"
[[max_total_threads_per_threadgroup({threads})]] kernel void ds_gemvt_q8_{t}(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]], constant ulong* info [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {{
    threadgroup float sh[{nr} * {NSG_KS} * {t}];
    const int K = (int)info[0]; const int rows = (int)info[1]; const ulong rb = info[2];
    const int r0 = (int)tg.x * {nr};
    if (r0 >= rows) {{ return; }}
    const int gr = (int)info[5];
    device const float* y = x + (gr > 0 ? (ulong)(r0 / gr) * info[6] : 0ul);
    float res[{t} * {nr}];
    mv_q8_ksl_mt<{nr}, {NSG_KS}, KQ_Q8_LPB, {t}>(w, rb, rows, r0, y, info[3], K, tiisg, sgitg, sh, res);
    if (tiisg == 0 && sgitg == 0) {{
        for (int tt = 0; tt < {t}; tt++) {{
            device float* o = out + tt * info[4];
            for (int r = 0; r < {nr}; r++) {{ if (r0 + r < rows) {{ o[r0 + r] = res[tt * {nr} + r]; }} }}
        }}
    }}
}}

[[max_total_threads_per_threadgroup({threads})]] kernel void ds_gemv2t_q8_{t}(device const uchar* w0 [[buffer(0)]], device const uchar* w1 [[buffer(1)]],
    device const float* x [[buffer(2)]], device float* out0 [[buffer(3)]], device float* out1 [[buffer(4)]], constant ulong* info [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {{
    threadgroup float sh[{nr} * {NSG_KS} * {t}];
    {SECOND_TILE}
    const int r0 = ty * {nr};
    if (r0 >= rows) {{ return; }}
    float res[{t} * {nr}];
    mv_q8_ksl_mt<{nr}, {NSG_KS}, KQ_Q8_LPB, {t}>(w, rb, rows, r0, x, info[6], K, tiisg, sgitg, sh, res);
    if (tiisg == 0 && sgitg == 0) {{
        for (int tt = 0; tt < {t}; tt++) {{
            device float* o = out + tt * (ulong)rows;
            for (int r = 0; r < {nr}; r++) {{ if (r0 + r < rows) {{ o[r0 + r] = res[tt * {nr} + r]; }} }}
        }}
    }}
}}
"#,
        threads = 32 * NSG_KS
    )
}

fn gemv_src(f: &LibFmts) -> String {
    f.gemv.iter().map(|g| gemv_kernel(*g)).collect()
}

fn gemv2_src(f: &LibFmts) -> String {
    f.gemv
        .iter()
        .map(|g| gemv_pair_text("ds_gemv2", *g))
        .collect()
}

fn q8_mt_src(_f: &LibFmts) -> String {
    format!("{Q8_MT_BODY}{Q8_MT_NS_BODY}")
}

fn gemvt_src(_f: &LibFmts) -> String {
    (2..=8).map(gemvt_q8_kernel).collect()
}

struct Part {
    id: &'static str,
    ord: u32,
    src: fn(&LibFmts) -> String,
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

    fn src(&self, f: &LibFmts) -> String {
        (self.src)(f)
    }
}

static P2055: Part = Part {
    id: "ds_gemv:2055",
    ord: 2055,
    src: gemv_src,
};
konyok_core::register!(MslRegistry, P2055);

static P2174: Part = Part {
    id: "ds_gemv:2174",
    ord: 2174,
    src: gemv2_src,
};
konyok_core::register!(MslRegistry, P2174);

static P2269: Part = Part {
    id: "ds_gemv:2269",
    ord: 2269,
    src: q8_mt_src,
};
konyok_core::register!(MslRegistry, P2269);

static P2408: Part = Part {
    id: "ds_gemv:2408",
    ord: 2408,
    src: gemvt_src,
};
konyok_core::register!(MslRegistry, P2408);
