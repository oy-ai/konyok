// SPDX-License-Identifier: Apache-2.0

//! L-ds-09 (W3, T-L): MSL moved verbatim from the old engine ( §3.3). One
//! [`MslPart`] per cited range, id `ds_engram:<ord>`, `ord` = the range's first line at `4c1df10`.
//! A range runs to the line before the next part's first line (the next kernel's lead comment
//! included), so the graph parts of a flavor, by `ord`, rebuild its `GRAPH` string exactly.

use crate::plan::{LibFmts, MslPart, MslRegistry};

/// `ds:metal/msl.rs` `GRAPH` from line 685 at `4c1df10` (lines 689–714 of the current plugin file).
const S685: &str = r#"kernel void ds_engram(device float* x [[buffer(0)]], device const float* kv [[buffer(1)]], device const float* gw [[buffer(2)]],
                      constant ulong* info [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int n = (int)info[0]; const float eps = as_type<float>((uint)info[1]); const int hc = (int)info[2];
    const ulong h = tg.x, t = tg.y;
    device float* xs = x + (t * hc + h) * n;
    device const float* kt = kv + t * (ulong)(hc + 1) * n;
    device const float* key = kt + h * n;
    device const float* val = kt + (ulong)hc * n;
    threadgroup float sh[8];
    float sx = 0.f, sk = 0.f;
    for (int i = tid; i < n; i += 256) { sx += xs[i] * xs[i]; sk += key[i] * key[i]; }
    sx = ds_tg_sum256(sx, sh, tid);
    sk = ds_tg_sum256(sk, sh, tid);
    const float ax = 1.0f / sqrt(sx / (float)n + eps), ak = 1.0f / sqrt(sk / (float)n + eps);
    float d = 0.f;
    for (int i = tid; i < n; i += 256) { d += (xs[i] * ax) * (key[i] * ak) * gw[h * n + i]; }
    d = ds_tg_sum256(d, sh, tid) / sqrt((float)n);
    const float mag = sqrt(max(fabs(d), 1e-6f));
    const float gate = ds_sigmoid(d < 0.f ? -mag : mag);
    for (int i = tid; i < n; i += 256) { xs[i] += val[i] * gate; }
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
static P685: Part = Part {
    id: "ds_engram:685",
    ord: 685,
    text: S685,
};
konyok_core::register!(MslRegistry, P685);