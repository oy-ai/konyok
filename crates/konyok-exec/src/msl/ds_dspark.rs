// SPDX-License-Identifier: Apache-2.0

//! L-ds-16 (T-L): `ds:metal/dspark.rs:75–155`, the DSpark drafter's own MSL, unchanged. One part,
//! `ds_dspark:75`, of flavor `dsp`.

use crate::plan::{LibFmts, MslPart};
use konyok_core::Plugin;

const DSPARK_MSL: &str = r#"
kernel void ds_hc_mean(device const float* x [[buffer(0)]], device float* feat [[buffer(1)]], constant ulong* info [[buffer(2)]],
                       uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int n = (int)info[0]; const ulong t = tg.y; const int i = (int)tg.x * 256 + tid;
    if (i >= n) { return; }
    device const float* xt = x + t * 4 * (ulong)n;
    float a = xt[i];
    a = a + xt[n + i];
    a = a + xt[2 * n + i];
    a = a + xt[3 * n + i];
    feat[t * info[2] + info[1] + i] = a * 0.25f;
}
kernel void ds_hc_collapse(device const float* x [[buffer(0)]], device const float* part [[buffer(1)]], device const float* scale [[buffer(2)]],
                           device const float* base [[buffer(3)]], device float* out [[buffer(4)]], constant ulong* info [[buffer(5)]],
                           uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int n = (int)info[0]; const float eps = as_type<float>((uint)info[1]); const float heps = as_type<float>((uint)info[2]);
    const ulong t = tg.x;
    threadgroup float pre[4];
    threadgroup float sm[25];
    ds_mix_cols(part, t, tid, sm);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4) {
        const float scl = 1.0f / sqrt(sm[24] / (float)(4 * n) + eps);
        pre[tid] = ds_sigmoid(sm[tid] * scl * scale[0] + base[tid]) + heps;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float* xt = x + t * 4 * (ulong)n;
    for (int i = tid; i < n; i += 1024) {
        float a = xt[i] * pre[0];
        a += xt[n + i] * pre[1];
        a += xt[2 * n + i] * pre[2];
        a += xt[3 * n + i] * pre[3];
        out[t * (ulong)n + i] = a;
    }
}
kernel void ds_dsp_w1(device const ushort* w1 [[buffer(0)]], device const int* ids [[buffer(1)]], device float* out [[buffer(2)]],
                      constant ulong* info [[buffer(3)]], ushort tid [[thread_index_in_threadgroup]]) {
    const int R = (int)info[0];
    const ulong tok = (ulong)ids[info[1]];
    for (int i = tid; i < R; i += 256) { out[i] = as_type<float>((uint)w1[tok * R + i] << 16); }
}
kernel void ds_dsp_add_argmax(device float* lg [[buffer(0)]], device const float* bias [[buffer(1)]], device int* ids [[buffer(2)]],
                              constant ulong* info [[buffer(3)]], ushort tid [[thread_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int n = (int)info[0];
    float bv = -INFINITY; int bi = 0x7fffffff;
    for (int i = tid; i < n; i += 1024) { const float v = lg[i] + bias[i]; lg[i] = v; if (v > bv) { bv = v; bi = i; } }
    float gv = simd_max(bv);
    int gi = simd_min(bv == gv ? bi : 0x7fffffff);
    threadgroup float sv[32]; threadgroup int si[32];
    if (lane == 0) { sv[sg] = gv; si[sg] = gi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        bv = sv[lane]; bi = si[lane];
        gv = simd_max(bv);
        gi = simd_min(bv == gv ? bi : 0x7fffffff);
        if (lane == 0) { ids[info[1]] = gi < n ? gi : 0; }
    }
}
kernel void ds_dsp_conf(device const float* cw [[buffer(0)]], device const float* h [[buffer(1)]], device const float* w1f [[buffer(2)]],
                        device float* conf [[buffer(3)]], constant ulong* info [[buffer(4)]], ushort tid [[thread_index_in_threadgroup]]) {
    const int n = (int)info[0]; const int R = (int)info[1];
    float d = 0.f;
    for (int i = tid; i < n; i += 256) { d += cw[i] * h[i]; }
    for (int i = tid; i < R; i += 256) { d += cw[n + i] * w1f[i]; }
    threadgroup float sh[8];
    d = ds_tg_sum256(d, sh, tid);
    if (tid == 0) { conf[info[2]] = ds_sigmoid(d); }
}
"#;
struct DsparkMsl;
impl Plugin for DsparkMsl {
    fn id(&self) -> &'static str {
        "ds_dspark:75"
    }
}
impl MslPart for DsparkMsl {
    fn flavor(&self) -> &'static str {
        "dsp"
    }
    fn ord(&self) -> u32 {
        75
    }
    fn src(&self, _: &LibFmts) -> String {
        DSPARK_MSL.to_string()
    }
}
static DSPARK: DsparkMsl = DsparkMsl;
konyok_core::register!(crate::plan::MslRegistry, DSPARK);