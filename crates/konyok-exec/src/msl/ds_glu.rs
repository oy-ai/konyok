// SPDX-License-Identifier: Apache-2.0

//! L-ds-15 (W3, T-L): the deepseek41 SwiGLU / down generators, moved verbatim from
//! `ds:metal/msl.rs` at `4c1df10` ( §3.3): `2095–2173` (`glu_kernel`,
//! `down_kernel`), `2219–2268` (`glu2_kernel`), `2358–2407` (`shared_t_kernels`). One [`MslPart`]
//! per range, id `ds_glu:<ord>`: `2095` emits the glu runs of `f.glu`, then the down runs of
//! `f.down`; `2219` the glu2 runs; `2358` the shared-expert runs for `t` in `2..=8` (format-free).

use super::ds_gemv::{clamped_swiglu_store, down_routed_text};
use crate::metal::fmt::{Fmt, NSG};
use crate::plan::{LibFmts, MslPart, MslRegistry};

/// SwiGLU GEMV over an expert bank (or one plain pair with `use_ids` 0): `out[z] =
/// silu(min(G·x, lim)) · clamp(U·x, ±lim)` (no clamp when lim <= 1e-6). buffers wg, wu, x, ids, out, info
/// (K, rows, rbg, rbu, strideg, strideu, xdiv, lim bits, use_ids). grid (rows / (nr·NSG), 1, Z).
fn glu_kernel(fg: Fmt, fu: Fmt) -> String {
    let nr = fg.nr().min(fu.nr());
    let (tg_, tu) = (fg.tag(), fu.tag());
    format!(
        r#"
[[max_total_threads_per_threadgroup({threads})]] kernel void ds_glu_{tg_}_{tu}(device const uchar* wg [[buffer(0)]], device const uchar* wu [[buffer(1)]],
    device const float* x [[buffer(2)]], device const int* ids [[buffer(3)]], device float* out [[buffer(4)]], constant ulong* info [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {{
    const int K = (int)info[0]; const int rows = (int)info[1];
    const ulong z = tg.z;
    const int e = info[8] != 0 ? ids[z] : 0;
    device const float* y = x + (z / info[6]) * (ulong)K;
    const int r0 = ((int)tg.x * {NSG} + (int)sgitg) * {nr};
    if (r0 >= rows) {{ return; }}
    float rg[{nr}], ru[{nr}];
    mv_{tg_}<{nr}>(wg + (ulong)e * info[4], info[2], rows, r0, y, K, tiisg, rg);
    mv_{tu}<{nr}>(wu + (ulong)e * info[5], info[3], rows, r0, y, K, tiisg, ru);
    const float lim = as_type<float>((uint)info[7]);
    if (tiisg == 0) {{
        device float* o = out + z * (ulong)rows;
        {store}
    }}
}}
"#,
        threads = 32 * NSG,
        store = clamped_swiglu_store(nr)
    )
}

/// Routed experts' down GEMVs weighted and summed per token plus the shared expert's down GEMV:
/// `out[t] = sum_s w[t,s] D[ids[t,s]] mid[t k + s] + Ds smid[t]`. buffers w, mid, ids, wts, ws, smid, out, info
/// (K, rows, rb, stride, k, Ks, rbs). grid (rows / (nr·NSG), 1, T).
fn down_kernel(fd: Fmt, fs: Fmt) -> String {
    let nr = fd.nr().min(fs.nr());
    let (td, ts) = (fd.tag(), fs.tag());
    format!(
        r#"
[[max_total_threads_per_threadgroup({threads})]] kernel void ds_down_{td}_{ts}(device const uchar* w [[buffer(0)]], device const float* mid [[buffer(1)]],
    device const int* ids [[buffer(2)]], device const float* wts [[buffer(3)]], device const uchar* ws [[buffer(4)]],
    device const float* smid [[buffer(5)]], device float* out [[buffer(6)]], constant ulong* info [[buffer(7)]],
    {routed}
    if (info[7] != 0) {{
        if (tiisg == 0) {{
            device float* o = out + t * (ulong)rows;
            for (int r = 0; r < {nr}; r++) {{ if (r0 + r < rows) {{ o[r0 + r] = acc[r]; }} }}
        }}
        return;
    }}
    mv_{ts}<{nr}>(ws, info[6], rows, r0, smid + t * (ulong)Ks, Ks, tiisg, res);
    if (tiisg == 0) {{
        device float* o = out + t * (ulong)rows;
        for (int r = 0; r < {nr}; r++) {{ if (r0 + r < rows) {{ o[r0 + r] = acc[r] + res[r]; }} }}
    }}
}}
"#,
        threads = 32 * NSG,
        routed = down_routed_text(td, nr)
    )
}
/// The routed experts' SwiGLU GEMV-id (z < Z) and the shared expert's (z >= Z) in one launch:
/// buffers wg, wu, x, ids, out, sg, su, sout, info (K, rows, rbg, rbu, strideg, strideu, k, lim, rbsg, rbsu, lims, Z).
/// grid (rows / (nr·NSG), 1, Z + T).
fn glu2_kernel(fg: Fmt, fs: Fmt) -> String {
    let nr = fg.nr().min(fs.nr());
    let (tg_, ts) = (fg.tag(), fs.tag());
    format!(
        r#"
[[max_total_threads_per_threadgroup({threads})]] kernel void ds_glu2_{tg_}_{ts}(device const uchar* wg [[buffer(0)]], device const uchar* wu [[buffer(1)]],
    device const float* x [[buffer(2)]], device const int* ids [[buffer(3)]], device float* out [[buffer(4)]],
    device const uchar* sg [[buffer(5)]], device const uchar* su [[buffer(6)]], device float* sout [[buffer(7)]], constant ulong* info [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {{
    const int K = (int)info[0]; const int rows = (int)info[1];
    const ulong z = tg.z; const ulong Z = info[11];
    const int r0 = ((int)tg.x * {NSG} + (int)sgitg) * {nr};
    if (r0 >= rows) {{ return; }}
    float rg[{nr}], ru[{nr}];
    float lim;
    device float* o;
    if (z < Z) {{
        const int e = ids[z];
        device const float* y = x + (z / info[6]) * (ulong)K;
        mv_{tg_}<{nr}>(wg + (ulong)e * info[4], info[2], rows, r0, y, K, tiisg, rg);
        mv_{tg_}<{nr}>(wu + (ulong)e * info[5], info[3], rows, r0, y, K, tiisg, ru);
        lim = as_type<float>((uint)info[7]);
        o = out + z * (ulong)rows;
    }} else {{
        const ulong t = z - Z;
        device const float* y = x + t * (ulong)K;
        mv_{ts}<{nr}>(sg, info[8], rows, r0, y, K, tiisg, rg);
        mv_{ts}<{nr}>(su, info[9], rows, r0, y, K, tiisg, ru);
        lim = as_type<float>((uint)info[10]);
        o = sout + t * (ulong)rows;
    }}
    if (tiisg == 0) {{
        {store}
    }}
}}
"#,
        threads = 32 * NSG,
        store = clamped_swiglu_store(nr)
    )
}
/// The shared expert of `T` tokens in two multi-token launches (one weight read each):
/// `ds_glush_t_q8_T` (SwiGLU of gate/up, buffers sg, su, x, sout, info (K, rows, rbg, rbu, lim))
/// and `ds_downsh_t_q8_T` (out[t] = routed[t] + Ds smid[t] in place, buffers ws, smid, out,
/// info (Ks, rows, rbs)). grid (rows / (2·NSG), 1, 1). Bit-identical to the shared slices of
/// `ds_glu2_*` / the shared part of `ds_down_*`.
fn shared_t_kernels(t: usize) -> String {
    format!(
        r#"
[[max_total_threads_per_threadgroup({threads})]] kernel void ds_glush_t_q8_{t}(device const uchar* sg [[buffer(0)]], device const uchar* su [[buffer(1)]],
    device const float* x [[buffer(2)]], device float* sout [[buffer(3)]], constant ulong* info [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {{
    const int K = (int)info[0]; const int rows = (int)info[1];
    const int r0 = ((int)tg.x * {NSG} + (int)sgitg) * 2;
    if (r0 >= rows) {{ return; }}
    float rg[{t} * 2], ru[{t} * 2];
    mv_q8_mt<2, {t}>(sg, info[2], rows, r0, x, (ulong)K, K, tiisg, rg);
    mv_q8_mt<2, {t}>(su, info[3], rows, r0, x, (ulong)K, K, tiisg, ru);
    const float lim = as_type<float>((uint)info[4]);
    if (tiisg == 0) {{
        for (int tt = 0; tt < {t}; tt++) {{
            device float* o = sout + tt * (ulong)rows;
            for (int r = 0; r < 2; r++) {{
                if (r0 + r < rows) {{
                    float g = rg[tt * 2 + r], u = ru[tt * 2 + r];
                    if (lim > 1e-6f) {{ g = min(g, lim); u = clamp(u, -lim, lim); }}
                    o[r0 + r] = g / (1.0f + exp(-g)) * u;
                }}
            }}
        }}
    }}
}}
[[max_total_threads_per_threadgroup({threads})]] kernel void ds_downsh_t_q8_{t}(device const uchar* ws [[buffer(0)]], device const float* smid [[buffer(1)]],
    device float* out [[buffer(2)]], constant ulong* info [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {{
    const int Ks = (int)info[0]; const int rows = (int)info[1];
    const int r0 = ((int)tg.x * {NSG} + (int)sgitg) * 2;
    if (r0 >= rows) {{ return; }}
    float res[{t} * 2];
    mv_q8_mt<2, {t}>(ws, info[2], rows, r0, smid, (ulong)Ks, Ks, tiisg, res);
    if (tiisg == 0) {{
        for (int tt = 0; tt < {t}; tt++) {{
            device float* o = out + tt * (ulong)rows;
            for (int r = 0; r < 2; r++) {{ if (r0 + r < rows) {{ o[r0 + r] = o[r0 + r] + res[tt * 2 + r]; }} }}
        }}
    }}
}}
"#,
        threads = 32 * NSG
    )
}
fn glu_down_src(f: &LibFmts) -> String {
    let glu = f.glu.iter().map(|(g, u)| glu_kernel(*g, *u));
    let down = f.down.iter().map(|(d, s)| down_kernel(*d, *s));
    glu.chain(down).collect()
}
fn glu2_src(f: &LibFmts) -> String {
    f.glu2.iter().map(|(g, s)| glu2_kernel(*g, *s)).collect()
}
fn shared_t_src(_f: &LibFmts) -> String {
    (2..=8).map(shared_t_kernels).collect()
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
static P2095: Part = Part {
    id: "ds_glu:2095",
    ord: 2095,
    src: glu_down_src,
};
konyok_core::register!(MslRegistry, P2095);
static P2219: Part = Part {
    id: "ds_glu:2219",
    ord: 2219,
    src: glu2_src,
};
konyok_core::register!(MslRegistry, P2219);
static P2358: Part = Part {
    id: "ds_glu:2358",
    ord: 2358,
    src: shared_t_src,
};
konyok_core::register!(MslRegistry, P2358);