// SPDX-License-Identifier: Apache-2.0

//! L-ds-02 (W3, T-L): `ds:metal/msl.rs:121–138` at `4c1df10` (`125–142` on an earlier branch), the token
//! embedding kernel of the deepseek41 `GRAPH` string ( §3.3). Part `ds_embed:121`.

use crate::plan::{LibFmts, MslPart, MslRegistry};

/// The cited MSL lines, verbatim (the `GRAPH` string's body from its first kernel comment to the
/// `hc mixes` comment that opens the next part).
const SRC: &str = r#"
kernel void ds_embed(device const uchar* tab [[buffer(0)]], device const int* toks [[buffer(1)]], device float* x [[buffer(2)]],
                     constant ulong* info [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int n = (int)info[0]; const ulong rb = info[1]; const int hc = (int)info[2];
    const int t = (int)tg.y; const int i = (int)tg.x * 256 + tid;
    if (i >= n) { return; }
    uint id = (uint)toks[t];
    if (id >= (uint)info[3]) { id = 0; }
    device const uchar* blk = tab + (ulong)id * rb + (ulong)(i / 32) * 34;
    const float v = (float)((device const char*)(blk + 2))[i % 32] * kq_h(blk);
    for (int h = 0; h < hc; h++) { x[((ulong)t * hc + h) * n + i] = v; }
}
"#;
struct Part;

impl konyok_core::Plugin for Part {
    fn id(&self) -> &'static str {
        "ds_embed:121"
    }
}
impl MslPart for Part {
    fn flavor(&self) -> &'static str {
        "ds"
    }

    fn ord(&self) -> u32 {
        121
    }
    fn src(&self, _f: &LibFmts) -> String {
        SRC.to_string()
    }
}

static PART: Part = Part;
konyok_core::register!(MslRegistry, PART);