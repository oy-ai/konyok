// SPDX-License-Identifier: Apache-2.0

//! L-ds-10 (T-L): `ds:metal/msl.rs:711–773` at 4c1df10, the compressor finish kernel `ds_comp_finish`
//! (its last two lines open the indexer section; `ds_idx` starts at 774). Part `ds_comp:711`.

use crate::plan::{LibFmts, MslPart, MslRegistry};
use konyok_core::Plugin;

/// The cited MSL lines, verbatim.
const SRC: &str = r#"kernel void ds_comp_finish(device const float* skv [[buffer(0)]], device const float* ssc [[buffer(1)]], device const float* cnorm [[buffer(2)]],
                           device const uchar* wk [[buffer(3)]], device const float* knorm [[buffer(4)]], device half* rows [[buffer(5)]],
                           device const int* blist [[buffer(6)]], constant ulong* info [[buffer(7)]],
                           uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int ratio = (int)info[0]; const float eps = as_type<float>((uint)info[1]); const int hd = (int)info[2];
    const int idim = (int)info[3]; const int nrot = (int)info[4]; const int roww = (int)info[5];
    const DsRope rp = ds_rope_of(info + 6);
    const int b = blist[tg.x];
    const int s0 = b * ratio;
    threadgroup float lat[512];
    threadgroup float ik[128];
    threadgroup float sh[8];
    float ss = 0.f;
    for (int d = tid; d < hd; d += 256) {
        float mx = -INFINITY;
        for (int j = 0; j < ratio; j++) { mx = max(mx, ssc[(ulong)(s0 + j) * hd + d]); }
        float e[4]; float sum = 0.f;
        for (int j = 0; j < ratio; j++) { e[j] = exp(ssc[(ulong)(s0 + j) * hd + d] - mx); sum += e[j]; }
        float acc = 0.f;
        for (int j = 0; j < ratio; j++) { acc += skv[(ulong)(s0 + j) * hd + d] * (e[j] / sum); }
        lat[d] = acc;
        ss += acc * acc;
    }
    ss = ds_tg_sum256(ss, sh, tid);
    const float sc = 1.0f / sqrt(ss / (float)hd + eps);
    for (int d = tid; d < hd; d += 256) { lat[d] = lat[d] * sc * cnorm[d]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int o = sg; o < idim; o += 8) {
        device const ushort* wr = (device const ushort*)(wk + (ulong)o * hd * 2);
        float a = 0.f;
        for (int i = lane; i < hd; i += 32) {
            const float xv = as_type<float>((as_type<uint>(lat[i]) + (0x7fffu + ((as_type<uint>(lat[i]) >> 16) & 1u))) & 0xffff0000u);
            a += as_type<float>((uint)wr[i] << 16) * xv;
        }
        a = simd_sum(a);
        if (lane == 0) { ik[o] = a; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s2 = 0.f;
    for (int i = tid; i < idim; i += 256) { s2 += ik[i] * ik[i]; }
    s2 = ds_tg_sum256(s2, sh, tid);
    const float sk = 1.0f / sqrt(s2 / (float)idim + eps);
    for (int i = tid; i < idim; i += 256) { ik[i] = ik[i] * sk * knorm[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < nrot / 2) {
        const float2 cs = ds_rope_cs(rp, (float)s0, tid, 1.0f);
        const int a = idim - nrot + 2 * tid;
        const float x0 = ik[a], x1 = ik[a + 1];
        ik[a] = x0 * cs.x - x1 * cs.y; ik[a + 1] = x0 * cs.y + x1 * cs.x;
        const int c = hd - nrot + 2 * tid;
        const float y0 = lat[c], y1 = lat[c + 1];
        lat[c] = y0 * cs.x - y1 * cs.y; lat[c + 1] = y0 * cs.y + y1 * cs.x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half* o = rows + (ulong)b * roww;
    for (int d = tid; d < hd; d += 256) { o[d] = (half)lat[d]; }
    for (int d = tid; d < idim; d += 256) { o[hd + d] = (half)ik[d]; }
}
"#;
struct Part;
impl Plugin for Part {
    fn id(&self) -> &'static str {
        "ds_comp:711"
    }
}
impl MslPart for Part {
    fn flavor(&self) -> &'static str {
        "ds"
    }
    fn ord(&self) -> u32 {
        711
    }
    fn src(&self, _: &LibFmts) -> String {
        SRC.to_string()
    }
}
static PART: Part = Part;
konyok_core::register!(MslRegistry, PART);
