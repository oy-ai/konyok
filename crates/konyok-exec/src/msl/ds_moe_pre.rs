// SPDX-License-Identifier: Apache-2.0

//! L-ds-12 (W3, T-L): MSL moved verbatim from the old engine ( §3.3). One
//! [`MslPart`] per cited range, id `ds_moe_pre:<ord>`, `ord` = the range's first line at `4c1df10`.
//! A range runs to the line before the next part's first line (the next kernel's lead comment
//! included), so the graph parts of a flavor, by `ord`, rebuild its `GRAPH` string exactly.

use crate::plan::{LibFmts, MslPart, MslRegistry};

/// `ds:metal/msl.rs` `GRAPH` from line 1113 at `4c1df10` (lines 1117–1163 of the current plugin file).
const S1113: &str = r#"kernel void ds_to_half(device const float* x [[buffer(0)]], device half* xa [[buffer(1)]], constant ulong* info [[buffer(2)]],
                       uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const ulong K = info[0], N = info[1], mode = info[2], xs = info[3], gk = info[4], gsel = info[5];
    const ulong t = tg.y; const ulong k = tg.x * 256 + tid;
    if (k >= K) { return; }
    float v;
    if (mode == 0) { v = x[t * xs + k]; }
    else if (mode == 1) { v = x[t * xs + gsel * gk + k]; }
    else { v = x[(k / gk) * N * gk + t * gk + k % gk]; }
    xa[t * K + k] = (half)v;
}

kernel void ds_gather_half(device const float* x [[buffer(0)]], device const int* xrows [[buffer(1)]], device half* xa [[buffer(2)]],
                           constant ulong* info [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const ulong K = info[0]; const ulong i = tg.y; const ulong k = tg.x * 256 + tid;
    if (k >= K) { return; }
    xa[i * K + k] = (half)x[(ulong)xrows[i] * K + k];
}
kernel void ds_swiglu(device const float* g [[buffer(0)]], device const float* u [[buffer(1)]], device half* oh [[buffer(2)]],
                      device float* of [[buffer(3)]], constant ulong* info [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if ((ulong)i >= info[0]) { return; }
    const float lim = as_type<float>((uint)info[1]);
    float gv = g[i], uv = u[i];
    if (lim > 1e-6f) { gv = min(gv, lim); uv = clamp(uv, -lim, lim); }
    const float r = gv / (1.0f + exp(-gv)) * uv;
    if (info[2] == 0) { oh[i] = (half)r; } else { of[i] = r; }
}
kernel void ds_combine(device const float* yg [[buffer(0)]], device const int* inv [[buffer(1)]], device const float* w [[buffer(2)]],
                       device const float* sh [[buffer(3)]], device float* out [[buffer(4)]], constant ulong* info [[buffer(5)]],
                       uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const ulong n = info[0]; const int k = (int)info[1];
    const ulong t = tg.y; const ulong i = tg.x * 256 + tid;
    if (i >= n) { return; }
    float acc = 0.f;
    for (int s = 0; s < k; s++) { const ulong z = t * k + s; acc += yg[(ulong)inv[z] * n + i] * w[z]; }
    out[t * n + i] = acc + sh[t * n + i];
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
static P1113: Part = Part {
    id: "ds_moe_pre:1113",
    ord: 1113,
    text: S1113,
};
konyok_core::register!(MslRegistry, P1113);
