// SPDX-License-Identifier: Apache-2.0

//! Task L-q-11 (H, T-L), konyok-m3 §3.3: ← `q:metal/msl.rs:1797–2025` at `4c1df10`, verbatim: the GEMV,
//! two-GEMV, routed SwiGLU and down generators, as one MSL part of flavor `q`, id `q_gemv:1797`. A format
//! that has a `#[cube]` kernel gets no text. Accept: `cargo test -p konyok-exec --test msl_q_gemv`.

use super::ds_gemv::{down_routed_text, gemv_head, gemv_pair_text, tile_call};
use crate::metal::cube::CubeEntryRegistry;
use crate::metal::fmt::{Fmt, NSG};
use crate::plan::{LibFmts, MslPart, MslRegistry};
use konyok_core::{Plugin, register};

fn gemv_kernel(f: Fmt) -> String {
    let (tag, nr) = (f.tag(), f.nr());
    let (row, call, lead, threads) = tile_call(f, "(int)tg.x");
    format!(
        r#"{head}
    device const float* y = x + t * info[3];
    float res[{nr}];
    {call}
    if ({lead}) {{
        device float* o = out + t * info[4];
        const bool act = info[5] != 0; const float sc = as_type<float>((uint)info[6]);
        for (int r = 0; r < {nr}; r++) {{ if (r0 + r < rows) {{ const float v = res[r]; o[r0 + r] = act ? q_silu(v * sc) : v; }} }}
    }}
}}
"#,
        head = gemv_head(&format!("q_gemv_{tag}"), &row, threads)
    )
}

/// The routed experts' SwiGLU GEMV-id (z < Z) and the shared expert's (z >= Z) in one launch:
/// buffers wg, wu, x, ids, out, sg, su, sout, info (K, rows, rbg, rbu, strideg, strideu, k, rbsg, rbsu, Z).
/// grid (rows / (nr·NSG), 1, Z + T).
pub(crate) fn glu2_kernel(fg: Fmt, fs: Fmt) -> String {
    let nr = fg.nr().min(fs.nr());
    let (tg_, ts) = (fg.tag(), fs.tag());
    format!(
        r#"
[[max_total_threads_per_threadgroup({threads})]] kernel void q_glu2_{tg_}_{ts}(device const uchar* wg [[buffer(0)]], device const uchar* wu [[buffer(1)]],
    device const float* x [[buffer(2)]], device const int* ids [[buffer(3)]], device float* out [[buffer(4)]],
    device const uchar* sg [[buffer(5)]], device const uchar* su [[buffer(6)]], device float* sout [[buffer(7)]], constant ulong* info [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {{
    const int K = (int)info[0]; const int rows = (int)info[1];
    const ulong z = tg.z; const ulong Z = info[9];
    const int r0 = ((int)tg.x * {NSG} + (int)sgitg) * {nr};
    if (r0 >= rows) {{ return; }}
    float rg[{nr}], ru[{nr}];
    device float* o;
    if (z < Z) {{
        const int e = ids[z];
        device const float* y = x + (z / info[6]) * (ulong)K;
        mv_{tg_}<{nr}>(wg + (ulong)e * info[4], info[2], rows, r0, y, K, tiisg, rg);
        mv_{tg_}<{nr}>(wu + (ulong)e * info[5], info[3], rows, r0, y, K, tiisg, ru);
        o = out + z * (ulong)rows;
    }} else {{
        const ulong t = z - Z;
        device const float* y = x + t * (ulong)K;
        mv_{ts}<{nr}>(sg, info[7], rows, r0, y, K, tiisg, rg);
        mv_{ts}<{nr}>(su, info[8], rows, r0, y, K, tiisg, ru);
        o = sout + t * (ulong)rows;
    }}
    if (tiisg == 0) {{
        for (int r = 0; r < {nr}; r++) {{
            if (r0 + r < rows) {{ const float g = rg[r]; o[r0 + r] = g / (1.0f + exp(-g)) * ru[r]; }}
        }}
    }}
}}
"#,
        threads = 32 * NSG
    )
}

/// Routed experts' down GEMVs weighted and summed per token plus the shared expert's down GEMV
/// times its sigmoid gate: `out[t] = sum_s w[t,s] D[ids[t,s]] mid[t k + s] + sgate[t] Ds smid[t]`.
/// buffers w, mid, ids, wts, ws, smid, sgate, out, info (K, rows, rb, stride, k, Ks, rbs). grid (tiles, 1, T).
pub(crate) fn down_kernel(fd: Fmt, fs: Fmt) -> String {
    let nr = fd.nr().min(fs.nr());
    let (td, ts) = (fd.tag(), fs.tag());
    format!(
        r#"
[[max_total_threads_per_threadgroup({threads})]] kernel void q_down_{td}_{ts}(device const uchar* w [[buffer(0)]], device const float* mid [[buffer(1)]],
    device const int* ids [[buffer(2)]], device const float* wts [[buffer(3)]], device const uchar* ws [[buffer(4)]],
    device const float* smid [[buffer(5)]], device const float* sgate [[buffer(6)]], device float* out [[buffer(7)]], constant ulong* info [[buffer(8)]],
    {routed}
    mv_{ts}<{nr}>(ws, info[6], rows, r0, smid + t * (ulong)Ks, Ks, tiisg, res);
    const float sgv = sgate[t];
    if (tiisg == 0) {{
        device float* o = out + t * (ulong)rows;
        for (int r = 0; r < {nr}; r++) {{ if (r0 + r < rows) {{ o[r0 + r] = acc[r] + res[r] * sgv; }} }}
    }}
}}
"#,
        threads = 32 * NSG,
        routed = down_routed_text(td, nr)
    )
}

/// Whether no `#[cube]` kernel is registered as `entry`, so that its text is needed.
fn lacks(entry: &str) -> bool {
    CubeEntryRegistry::get(entry).is_none()
}

struct Gemv;

impl Plugin for Gemv {
    fn id(&self) -> &'static str {
        "q_gemv:1797"
    }
    fn description(&self) -> &'static str {
        "Qwen4 MSL part of q_gemv.rs (GEMV, GEMV2, GLU2 and down generators)"
    }
}

impl MslPart for Gemv {
    fn flavor(&self) -> &'static str {
        "q"
    }
    fn ord(&self) -> u32 {
        1797
    }
    /// The runs of `library` for the formats of `f` no `#[cube]` kernel has, in its order.
    fn src(&self, f: &LibFmts) -> String {
        let mut s = String::new();
        for g in f
            .gemv
            .iter()
            .filter(|g| lacks(&format!("q_gemv_{}", g.tag())))
        {
            s += &gemv_kernel(*g);
            s += &gemv_pair_text("q_gemv2", *g);
        }
        for (g, sh) in f
            .glu2
            .iter()
            .filter(|(g, sh)| lacks(&format!("q_glu2_{}_{}", g.tag(), sh.tag())))
        {
            s += &glu2_kernel(*g, *sh);
        }
        for (d, sh) in f
            .down
            .iter()
            .filter(|(d, sh)| lacks(&format!("q_down_{}_{}", d.tag(), sh.tag())))
        {
            s += &down_kernel(*d, *sh);
        }
        s
    }
}

static GEMV: Gemv = Gemv;

register!(MslRegistry, GEMV);
