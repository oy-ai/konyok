// SPDX-License-Identifier: Apache-2.0

//! L-ds-05 (W3, T-L): MSL moved verbatim from the old engine ( §3.3). One
//! [`MslPart`] per cited range, id `ds_qkv:<ord>`, `ord` = the range's first line at `4c1df10`.
//! A range runs to the line before the next part's first line (the next kernel's lead comment
//! included), so the graph parts of a flavor, by `ord`, rebuild its `GRAPH` string exactly.

use crate::plan::{LibFmts, MslPart, MslRegistry};

/// `ds:metal/msl.rs` `GRAPH` from line 216 at `4c1df10` (lines 220–275 of the current plugin file).
const S216: &str = r#"kernel void ds_rms_norm(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device float* out [[buffer(2)]],
                        constant ulong* info [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int n = (int)info[0]; const float eps = as_type<float>((uint)info[1]);
    device const float* xr = x + tg.x * info[2];
    device float* o = out + tg.x * info[3];
    float ss = 0.f;
    for (int i = tid; i < n; i += 256) { ss += xr[i] * xr[i]; }
    threadgroup float sh[8];
    ss = ds_tg_sum256(ss, sh, tid);
    const float sc = 1.0f / sqrt(ss / (float)n + eps);
    for (int i = tid; i < n; i += 256) { o[i] = xr[i] * sc * w[i]; }
}

kernel void ds_qkv_post(device float* q [[buffer(0)]], device const float* kv [[buffer(1)]], device const float* kvn [[buffer(2)]],
                        device half* kc [[buffer(3)]], constant ulong* info [[buffer(4)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int nh = (int)info[0]; const int hd = (int)info[1]; const int nrot = (int)info[2];
    const float eps = as_type<float>((uint)info[3]); const int p0 = (int)info[4];
    const DsRope rp = ds_rope_of(info + 5);
    const int t = (int)tg.y; const int h = (int)tg.x; const float pos = (float)(p0 + t);
    const int nope = hd - nrot;
    if (h < nh) {
        if (tid < nrot / 2) {
            device float* qh = q + ((ulong)t * nh + h) * hd + nope;
            const float2 cs = ds_rope_cs(rp, pos, tid, 1.0f);
            const float x0 = qh[2 * tid], x1 = qh[2 * tid + 1];
            qh[2 * tid] = x0 * cs.x - x1 * cs.y;
            qh[2 * tid + 1] = x0 * cs.y + x1 * cs.x;
        }
        return;
    }
    threadgroup float v[512];
    threadgroup float sh[8];
    device const float* k = kv + (ulong)t * hd;
    float ss = 0.f;
    for (int i = tid; i < hd; i += 256) { ss += k[i] * k[i]; }
    ss = ds_tg_sum256(ss, sh, tid);
    const float sc = 1.0f / sqrt(ss / (float)hd + eps);
    for (int i = tid; i < hd; i += 256) { v[i] = k[i] * sc * kvn[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < nrot / 2) {
        const float2 cs = ds_rope_cs(rp, pos, tid, 1.0f);
        const float x0 = v[nope + 2 * tid], x1 = v[nope + 2 * tid + 1];
        v[nope + 2 * tid] = x0 * cs.x - x1 * cs.y;
        v[nope + 2 * tid + 1] = x0 * cs.y + x1 * cs.x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half* o = kc + (ulong)(p0 + t) * hd;
    for (int i = tid; i < hd; i += 256) { o[i] = (half)v[i]; }
}
"#;

/// `ds:metal/msl.rs` `GRAPH` from line 1332 at `4c1df10` (lines 1336–1378 of the current plugin file).
const S1332: &str = r#"kernel void ds_qa_kv(device const float* qa [[buffer(0)]], device const float* qn [[buffer(1)]], device float* qr [[buffer(2)]],
                     device const float* kv [[buffer(3)]], device const float* kvn [[buffer(4)]], device half* kc [[buffer(5)]],
                     constant ulong* info [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int ql = (int)info[0]; const float eps = as_type<float>((uint)info[1]); const int hd = (int)info[2];
    const int nrot = (int)info[3]; const int p0 = (int)info[4];
    const DsRope rp = ds_rope_of(info + 5);
    const int t = (int)tg.y;
    threadgroup float sh[8];
    if (tg.x == 0) {
        device const float* xr = qa + (ulong)t * ql;
        device float* o = qr + (ulong)t * ql;
        float ss = 0.f;
        for (int i = tid; i < ql; i += 256) { ss += xr[i] * xr[i]; }
        ss = ds_tg_sum256(ss, sh, tid);
        const float sc = 1.0f / sqrt(ss / (float)ql + eps);
        for (int i = tid; i < ql; i += 256) { o[i] = xr[i] * sc * qn[i]; }
        return;
    }
    threadgroup float v[512];
    const int nope = hd - nrot;
    device const float* k = kv + (ulong)t * hd;
    float ss = 0.f;
    for (int i = tid; i < hd; i += 256) { ss += k[i] * k[i]; }
    ss = ds_tg_sum256(ss, sh, tid);
    const float sc = 1.0f / sqrt(ss / (float)hd + eps);
    for (int i = tid; i < hd; i += 256) { v[i] = k[i] * sc * kvn[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < nrot / 2) {
        const float2 cs = ds_rope_cs(rp, (float)(p0 + t), tid, 1.0f);
        const float x0 = v[nope + 2 * tid], x1 = v[nope + 2 * tid + 1];
        v[nope + 2 * tid] = x0 * cs.x - x1 * cs.y;
        v[nope + 2 * tid + 1] = x0 * cs.y + x1 * cs.x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half* o = kc + (ulong)(p0 + t) * hd;
    for (int i = tid; i < hd; i += 256) { o[i] = (half)v[i]; }
}
#define DS_P 20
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
static P216: Part = Part {
    id: "ds_qkv:216",
    ord: 216,
    text: S216,
};
konyok_core::register!(MslRegistry, P216);
static P1332: Part = Part {
    id: "ds_qkv:1332",
    ord: 1332,
    text: S1332,
};
konyok_core::register!(MslRegistry, P1332);