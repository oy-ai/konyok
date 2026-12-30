// SPDX-License-Identifier: Apache-2.0

//! Decode flash attention on Metal (hand-written MSL through CubeCL's precompiled-kernel path, as
//! [`crate::msl_fa_tile`]); the `flash_partials` contract (`[rows, splits, d + 2]`: per key split
//! the unnormalised accumulator, the running max and the sum, merged by `flash_combine_kernel`).
//!
//! **Threadgroup:** one KV head (with all or a part of its query heads, [`parts`]) × one key split, 4 simdgroups (`KONYOK_FA_DEC_NSG`). It holds all
//! `R = group × seq_q` query rows of that KV head (the GQA heads and the few queries of a decode /
//! verify step), so every K / V row is read once per threadgroup, not once per query head. Blocks
//! of 32 keys are dealt round-robin to the simdgroups; the simdgroups' partial `(O, m, l)` are
//! merged in threadgroup memory, the key splits (about `KONYOK_FA_DEC_TGS` = 128 threadgroups per
//! call, at least 256 keys each) by `flash_combine_kernel`. Everything in f32.
//!
//! **Half pools** ([`source_half`], the default where it applies): every K / V read is a 16-byte
//! load (8 halves).
//! - **Scores:** `LK` = 8 lanes per key (`KONYOK_FA_DEC_LK`): the 8 lanes read one key row's
//!   consecutive 16 bytes, 4 keys per pass, 8 passes per block; the partial dots are added by xor
//!   shuffles. `KONYOK_FA_DEC_KB` loads per lane issued before their arithmetic.
//! - **Softmax:** online, per row, one `simd_max` and one `simd_sum` per block.
//! - **`O += P·V`:** `d / 8` lanes per V row (two keys per load at d 128), `KONYOK_FA_DEC_VB` = 4 steps'
//!   loads issued together; a block inside one page (`page_tokens % 32 == 0`) takes no per-key
//!   page lookup.
//!
//! One lane per key with 8-byte loads (r19's kernel, kept for **f32 pools**) reached ~120 GB/s;
//! the coalesced 16-byte score loads ~140 (this M6's DRAM reads top out at ~150).
//!
//! **Selection** ([`applies`]): Metal, fewer than 16 queries, `d` 128 or 256, `R ≤ 8` in each of 1, 2 or 4 [`parts`] (f32 pools:
//! also `R · d ≤ 1024`), within 32 KB of threadgroup memory. On by default for half pools,
//! `KONYOK_FA_DEC=0` off, `KONYOK_FA_DEC=1` on for f32 pools too; [`with_dec`] forces it per thread.

use burn_cubecl::tensor::CubeTensor;
use cubecl::ir::{UIntKind, metadata::Info, settings::Dim3};
use cubecl::prelude::*;
use cubecl::server::{KernelArguments, MetadataBindingInfo};
use konyok_backend::{burn_cubecl, cubecl};

/// Simdgroups per threadgroup (`KONYOK_FA_DEC_NSG`, default 4).
fn nsg() -> usize {
    crate::knobs::fa::get()
        .dec_nsg
        .filter(|v| matches!(*v, 1 | 2 | 4 | 8))
        .unwrap_or(4)
}

/// The largest `KONYOK_FA_DEC_NSG` value (down to 1) whose threadgroup memory — the Q cache and the
/// simdgroups' partials, `4 · R · (D + NSG · (D + 2))` bytes as [`applies`] checks — stays within
/// the 32 KB limit; a shape [`applies`] rejects would otherwise fail to create the pipeline.
fn dec_nsg(d: usize, r: usize) -> usize {
    let mut n = nsg();
    while n > 1 && 4 * r * (d + n * (d + 2)) > 32768 {
        n /= 2;
    }
    n
}

struct MslKernel {
    entry: String,
    source: String,
    /// The generated kernel's simdgroups ([`dec_nsg`]); the threadgroup is `32 * nsg` threads.
    nsg: usize,
}

impl KernelMetadata for MslKernel {
    fn name(&self) -> &'static str {
        "konyok_fa_dec"
    }
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .info(self.source.clone())
            .cube_dim(CubeDim::new_1d(32 * self.nsg as u32).into())
    }
    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}

impl CubeKernel for MslKernel {
    fn define(&self) -> KernelDefinition {
        let mut settings = KernelSettings::new(
            Dim3::from(CubeDim::new_1d(32 * self.nsg as u32)),
            ExecutionMode::Unchecked,
            AddressType::U32,
        );
        settings.kernel_name = self.entry.clone();
        KernelDefinition {
            body: Scope::root(settings.clone()),
            settings,
            info: Info::default(),
        }
    }
    fn source(&self) -> Option<PrecompiledSource> {
        Some(PrecompiledSource {
            source: self.source.clone(),
            entrypoint_name: self.entry.clone(),
            lang: "msl",
        })
    }
}

thread_local! {
    static DEC: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Run `f` with this kernel forced on or off on this thread (benches, A/B tests).
pub fn with_dec<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = DEC.with(|c| c.replace(Some(on)));
    let r = f();
    DEC.with(|c| c.set(prev));
    r
}

/// On by default for half pools (`KONYOK_FA_DEC=0` turns it off), opt-in (`KONYOK_FA_DEC=1`) for f32 ones.
fn enabled(half: bool) -> bool {
    let env = crate::knobs::fa::get().dec;
    DEC.with(std::cell::Cell::get).or(env).unwrap_or(half)
}

/// Threadgroups that share the query heads of one KV head. One takes up to [`MOST_ROWS`] query rows; for
/// more it is 2 or 4, the fewest whose rows fit, and each reads the K / V rows once. 16 heads of 256
/// values on one KV head (Qwen3.6-35B-A3B) take 4. `None`: they do not fit.
pub(crate) fn parts(group: usize, queries: usize, head_dim: usize) -> Option<usize> {
    let all = group * queries;
    let ways: &[usize] = if all <= MOST_ROWS { &[1] } else { &[2, 4] };
    ways.iter().copied().find(|parts| {
        let rows = all / parts;
        group.is_multiple_of(*parts)
            && (1..=MOST_ROWS).contains(&rows)
            && 4 * rows * (head_dim + nsg() * (head_dim + 2)) <= MOST_SHARED_BYTES
    })
}

/// Threadgroup memory: Q, and the simdgroups' partials.
const MOST_SHARED_BYTES: usize = 32768;

/// Query rows of a threadgroup at most.
const MOST_ROWS: usize = 8;

/// Whether [`partials`] takes this shape (`half`: the K / V pools are half).
pub(crate) fn applies(
    client: &cubecl::client::Client,
    seq_q: usize,
    head_dim: usize,
    group: usize,
    half: bool,
) -> bool {
    enabled(half) && client.name() == "wgpu<msl>" && seq_q < 16 && matches!(head_dim, 128 | 256)
        && parts(group, seq_q, head_dim)
            .is_some_and(|parts| half || group * seq_q / parts * head_dim <= 1024)
}

fn source(d: usize, r: usize, kt: &str, nsg: usize) -> (String, String) {
    let entry = format!("konyok_fa_dec_d{d}_r{r}_{kt}_s{nsg}");
    let src = format!(
        r#"
#include <metal_stdlib>
using namespace metal;
[[max_total_threads_per_threadgroup({nt})]] [[kernel]] void {entry}(
    device const float* q [[buffer(0)]],
    device const {kt}* kp [[buffer(1)]],
    device const {kt}* vp [[buffer(2)]],
    device const int* table [[buffer(3)]],
    device const int* ranges [[buffer(4)]],
    device float* out [[buffer(5)]],
    device const ulong* info [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sgi [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {{
    constexpr int D = {d};
    constexpr int D4 = D / 4;
    constexpr int NC = D / 128;
    constexpr int R = {r};
    constexpr int NSG = {nsg};
    constexpr int NT = NSG * 32;
    const int nh = (int)info[0];
    const int grp = (int)info[1];
    const int sq = (int)info[2];
    const int nkv = (int)info[3];
    const int pt = (int)info[4];
    const int maxp = (int)info[5];
    const float scale = as_type<float>((uint)info[6]);
    const int ns = (int)info[7];
    const int slen = (int)info[8];
    const int hk = (int)tg.x / (nh / (nkv * grp));
    const int sp = (int)tg.y;
    const int b = (int)tg.z;
    const int s0 = sp * slen;
    const int s1 = s0 + slen;
    threadgroup float4 sq4[R * D4];
    threadgroup float so[NSG * R * (D + 2)];
    for (int e = tid; e < R * D4; e += NT) {{
        const int rr = e / D4;
        const int i = rr / grp;
        const int h = (int)tg.x * grp + rr % grp;
        float4 v = float4(0.0f);
        if (i < sq) {{
            v = ((device const float4*)q)[((ulong)(b * nh + h) * (ulong)sq + (ulong)i) * D4 + e % D4] * scale;
        }}
        sq4[e] = v;
    }}
    int lo[R];
    int hi[R];
    int jlo = 0x7fffffff;
    int jhi = 0;
    #pragma unroll
    for (int rr = 0; rr < R; rr++) {{
        const int i = rr / grp;
        int a = 0;
        int z = 0;
        if (i < sq) {{
            a = max(ranges[(b * sq + i) * 2], s0);
            z = min(ranges[(b * sq + i) * 2 + 1], s1);
            z = max(z, a);
        }}
        lo[rr] = a;
        hi[rr] = z;
        if (a < z) {{ jlo = min(jlo, a); jhi = max(jhi, z); }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M[R];
    float L[R];
    float4 O[R][NC];
    #pragma unroll
    for (int rr = 0; rr < R; rr++) {{
        M[rr] = -1.0e30f;
        L[rr] = 0.0f;
        #pragma unroll
        for (int c = 0; c < NC; c++) {{ O[rr][c] = float4(0.0f); }}
    }}
    for (int j0 = (jlo / 32) * 32 + (int)sgi * 32; j0 < jhi; j0 += NSG * 32) {{
        const int j = j0 + (int)lane;
        const int jc = min(j, jhi - 1);
        const int page = table[b * maxp + jc / pt];
        device const {kt}4* krow = (device const {kt}4*)(kp + ((ulong)(page * nkv + hk) * (ulong)pt + (ulong)(jc % pt)) * D);
        float s[R];
        #pragma unroll
        for (int rr = 0; rr < R; rr++) {{ s[rr] = 0.0f; }}
        #pragma unroll(8)
        for (int c = 0; c < D4; c++) {{
            const float4 k = float4(krow[c]);
            #pragma unroll
            for (int rr = 0; rr < R; rr++) {{ s[rr] += dot(sq4[rr * D4 + c], k); }}
        }}
        float p[R];
        #pragma unroll
        for (int rr = 0; rr < R; rr++) {{
            const bool ok = j >= lo[rr] && j < hi[rr];
            const float sv = ok ? s[rr] : -INFINITY;
            const float mb = simd_max(sv);
            p[rr] = 0.0f;
            if (mb > -INFINITY) {{
                const float mn = max(M[rr], mb);
                const float corr = exp(M[rr] - mn);
                p[rr] = ok ? exp(sv - mn) : 0.0f;
                L[rr] = L[rr] * corr + simd_sum(p[rr]);
                M[rr] = mn;
                #pragma unroll
                for (int c = 0; c < NC; c++) {{ O[rr][c] *= corr; }}
            }}
        }}
        const int nk = min(32, jhi - j0);
        for (int jj = 0; jj < nk; jj++) {{
            const int pv = simd_shuffle(page, (ushort)jj);
            device const {kt}4* vrow = (device const {kt}4*)(vp + ((ulong)(pv * nkv + hk) * (ulong)pt + (ulong)((j0 + jj) % pt)) * D);
            float w[R];
            #pragma unroll
            for (int rr = 0; rr < R; rr++) {{ w[rr] = simd_shuffle(p[rr], (ushort)jj); }}
            #pragma unroll
            for (int c = 0; c < NC; c++) {{
                const float4 v = float4(vrow[c * 32 + lane]);
                #pragma unroll
                for (int rr = 0; rr < R; rr++) {{ O[rr][c] += w[rr] * v; }}
            }}
        }}
    }}
    #pragma unroll
    for (int rr = 0; rr < R; rr++) {{
        threadgroup float* dst = so + ((int)sgi * R + rr) * (D + 2);
        #pragma unroll
        for (int c = 0; c < NC; c++) {{
            *(threadgroup float4*)(dst + (c * 32 + (int)lane) * 4) = O[rr][c];
        }}
        if (lane == 0) {{ dst[D] = M[rr]; dst[D + 1] = L[rr]; }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = tid; e < R * D; e += NT) {{
        const int rr = e / D;
        const int dd = e % D;
        const int i = rr / grp;
        if (i >= sq) {{ continue; }}
        float mx = -1.0e30f;
        #pragma unroll
        for (int g = 0; g < NSG; g++) {{ mx = max(mx, so[(g * R + rr) * (D + 2) + D]); }}
        float acc = 0.0f;
        float l = 0.0f;
        #pragma unroll
        for (int g = 0; g < NSG; g++) {{
            const threadgroup float* src = so + (g * R + rr) * (D + 2);
            const float w = exp(src[D] - mx);
            acc += w * src[dd];
            l += w * src[D + 1];
        }}
        const int h = (int)tg.x * grp + rr % grp;
        device float* o = out + (((ulong)(b * nh + h) * (ulong)sq + (ulong)i) * (ulong)ns + (ulong)sp) * (D + 2);
        o[dd] = acc;
        if (dd == 0) {{ o[D] = mx; o[D + 1] = l; }}
    }}
}}
"#,
        nt = 32 * nsg,
        nsg = nsg,
    );
    (entry, src)
}
/// [`source`] for a half pool: 16-byte loads (8 halves). Scores: lane per key, the row in `D / 8`
/// loads. `O += P·V`: `D / 8` lanes per V row, so at d 128 a simdgroup takes two keys per load
/// (half the shuffle steps; the two halves are added at the end).
fn source_half(d: usize, r: usize, nsg: usize) -> (String, String) {
    let (kb, vb) = dec_batches();
    let lk = dec_lk();
    let entry = format!("konyok_fa_dec2_d{d}_r{r}_s{nsg}_k{kb}_v{vb}_l{lk}");
    let src = format!(
        r#"
#include <metal_stdlib>
using namespace metal;
[[max_total_threads_per_threadgroup({nt})]] [[kernel]] void {entry}(
    device const float* q [[buffer(0)]],
    device const half* kp [[buffer(1)]],
    device const half* vp [[buffer(2)]],
    device const int* table [[buffer(3)]],
    device const int* ranges [[buffer(4)]],
    device float* out [[buffer(5)]],
    device const ulong* info [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sgi [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {{
    constexpr int D = {d};
    constexpr int D4 = D / 4;
    constexpr int D8 = D / 8;
    constexpr int LPR = D8 < 32 ? D8 : 32;
    constexpr int KPI = 32 / LPR;
    constexpr int VC = D8 / LPR;
    constexpr int KB = {kb};
    constexpr int LK = {lk};
    constexpr int VB = {vb};
    constexpr int R = {r};
    constexpr int NSG = {nsg};
    constexpr int NT = NSG * 32;
    const int nh = (int)info[0];
    const int grp = (int)info[1];
    const int sq = (int)info[2];
    const int nkv = (int)info[3];
    const int pt = (int)info[4];
    const int maxp = (int)info[5];
    const float scale = as_type<float>((uint)info[6]);
    const int ns = (int)info[7];
    const int slen = (int)info[8];
    const int hk = (int)tg.x / (nh / (nkv * grp));
    const int sp = (int)tg.y;
    const int b = (int)tg.z;
    const int s0 = sp * slen;
    const int s1 = s0 + slen;
    threadgroup float4 sq4[R * D4];
    threadgroup float so[NSG * R * (D + 2)];
    for (int e = tid; e < R * D4; e += NT) {{
        const int rr = e / D4;
        const int i = rr / grp;
        const int h = (int)tg.x * grp + rr % grp;
        float4 v = float4(0.0f);
        if (i < sq) {{
            v = ((device const float4*)q)[((ulong)(b * nh + h) * (ulong)sq + (ulong)i) * D4 + e % D4] * scale;
        }}
        sq4[e] = v;
    }}
    int lo[R];
    int hi[R];
    int jlo = 0x7fffffff;
    int jhi = 0;
    #pragma unroll
    for (int rr = 0; rr < R; rr++) {{
        const int i = rr / grp;
        int a = 0;
        int z = 0;
        if (i < sq) {{
            a = max(ranges[(b * sq + i) * 2], s0);
            z = min(ranges[(b * sq + i) * 2 + 1], s1);
            z = max(z, a);
        }}
        lo[rr] = a;
        hi[rr] = z;
        if (a < z) {{ jlo = min(jlo, a); jhi = max(jhi, z); }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int sub = (int)lane / LPR;
    const int col = (int)lane % LPR;
    float M[R];
    float L[R];
    float4 O[R][2 * VC];
    #pragma unroll
    for (int rr = 0; rr < R; rr++) {{
        M[rr] = -1.0e30f;
        L[rr] = 0.0f;
        #pragma unroll
        for (int c = 0; c < 2 * VC; c++) {{ O[rr][c] = float4(0.0f); }}
    }}
    for (int j0 = (jlo / 32) * 32 + (int)sgi * 32; j0 < jhi; j0 += NSG * 32) {{
        const int j = j0 + (int)lane;
        const int jc = min(j, jhi - 1);
        const int page = table[b * maxp + jc / pt];
        const int page0 = table[b * maxp + min(j0, jhi - 1) / pt];
        float s[R];
        #pragma unroll
        for (int rr = 0; rr < R; rr++) {{ s[rr] = 0.0f; }}
        constexpr int KPP = 32 / LK;
        constexpr int KL = D8 / LK;
        constexpr int KBB = KB < KL ? KB : KL;
        const bool upage = pt % 32 == 0;
        const int part = (int)lane % LK;
        #pragma unroll
        for (int ps = 0; ps < LK; ps++) {{
            const int kk = ps * KPP + (int)lane / LK;
            const int jk = min(j0 + kk, jhi - 1);
            const int pk = upage ? page0 : simd_shuffle(page, (ushort)kk);
            device const float4* krow = (device const float4*)(kp + ((ulong)(pk * nkv + hk) * (ulong)pt + (ulong)(jk % pt)) * D);
            float t[R];
            #pragma unroll
            for (int rr = 0; rr < R; rr++) {{ t[rr] = 0.0f; }}
            for (int c0 = 0; c0 < KL; c0 += KBB) {{
                float4 raw[KBB];
                #pragma unroll
                for (int u = 0; u < KBB; u++) {{ raw[u] = krow[(c0 + u) * LK + part]; }}
                #pragma unroll
                for (int u = 0; u < KBB; u++) {{
                    const int c = (c0 + u) * LK + part;
                    const float4 k0 = float4(as_type<half4>(raw[u].xy));
                    const float4 k1 = float4(as_type<half4>(raw[u].zw));
                    #pragma unroll
                    for (int rr = 0; rr < R; rr++) {{ t[rr] += dot(sq4[rr * D4 + 2 * c], k0) + dot(sq4[rr * D4 + 2 * c + 1], k1); }}
                }}
            }}
            #pragma unroll
            for (int rr = 0; rr < R; rr++) {{
                #pragma unroll
                for (int off = LK / 2; off > 0; off /= 2) {{ t[rr] += simd_shuffle_xor(t[rr], (ushort)off); }}
                const float v = simd_shuffle(t[rr], (ushort)(((int)lane % KPP) * LK));
                if ((int)lane / KPP == ps) {{ s[rr] = v; }}
            }}
        }}
        float p[R];
        #pragma unroll
        for (int rr = 0; rr < R; rr++) {{
            const bool ok = j >= lo[rr] && j < hi[rr];
            const float sv = ok ? s[rr] : -INFINITY;
            const float mb = simd_max(sv);
            p[rr] = 0.0f;
            if (mb > -INFINITY) {{
                const float mn = max(M[rr], mb);
                const float corr = exp(M[rr] - mn);
                p[rr] = ok ? exp(sv - mn) : 0.0f;
                L[rr] = L[rr] * corr + simd_sum(p[rr]);
                M[rr] = mn;
                #pragma unroll
                for (int c = 0; c < 2 * VC; c++) {{ O[rr][c] *= corr; }}
            }}
        }}
        const int nk = min(32, jhi - j0);
        for (int jj0 = 0; jj0 < nk; jj0 += KPI * VB) {{
            float4 raw[VB][VC];
            #pragma unroll
            for (int u = 0; u < VB; u++) {{
                const ushort key = (ushort)(jj0 + u * KPI + sub);
                const int jv = min(j0 + (int)key, jhi - 1);
                const int pv = upage ? page0 : simd_shuffle(page, key);
                device const float4* vrow = (device const float4*)(vp + ((ulong)(pv * nkv + hk) * (ulong)pt + (ulong)(jv % pt)) * D);
                #pragma unroll
                for (int c = 0; c < VC; c++) {{ raw[u][c] = vrow[c * LPR + col]; }}
            }}
            #pragma unroll
            for (int u = 0; u < VB; u++) {{
                const ushort key = (ushort)(jj0 + u * KPI + sub);
                float w[R];
                #pragma unroll
                for (int rr = 0; rr < R; rr++) {{ w[rr] = simd_shuffle(p[rr], key & 31); }}
                #pragma unroll
                for (int c = 0; c < VC; c++) {{
                    const float4 v0 = float4(as_type<half4>(raw[u][c].xy));
                    const float4 v1 = float4(as_type<half4>(raw[u][c].zw));
                    #pragma unroll
                    for (int rr = 0; rr < R; rr++) {{ O[rr][2 * c] += w[rr] * v0; O[rr][2 * c + 1] += w[rr] * v1; }}
                }}
            }}
        }}
    }}
    if (KPI == 2) {{
        #pragma unroll
        for (int rr = 0; rr < R; rr++) {{
            #pragma unroll
            for (int c = 0; c < 2 * VC; c++) {{ O[rr][c] += simd_shuffle_xor(O[rr][c], (ushort)16); }}
        }}
    }}
    #pragma unroll
    for (int rr = 0; rr < R; rr++) {{
        threadgroup float* dst = so + ((int)sgi * R + rr) * (D + 2);
        if (sub == 0) {{
            #pragma unroll
            for (int c = 0; c < VC; c++) {{
                *(threadgroup float4*)(dst + (c * LPR + col) * 8) = O[rr][2 * c];
                *(threadgroup float4*)(dst + (c * LPR + col) * 8 + 4) = O[rr][2 * c + 1];
            }}
        }}
        if (lane == 0) {{ dst[D] = M[rr]; dst[D + 1] = L[rr]; }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = tid; e < R * D; e += NT) {{
        const int rr = e / D;
        const int dd = e % D;
        const int i = rr / grp;
        if (i >= sq) {{ continue; }}
        float mx = -1.0e30f;
        #pragma unroll
        for (int g = 0; g < NSG; g++) {{ mx = max(mx, so[(g * R + rr) * (D + 2) + D]); }}
        float acc = 0.0f;
        float l = 0.0f;
        #pragma unroll
        for (int g = 0; g < NSG; g++) {{
            const threadgroup float* src = so + (g * R + rr) * (D + 2);
            const float w = exp(src[D] - mx);
            acc += w * src[dd];
            l += w * src[D + 1];
        }}
        const int h = (int)tg.x * grp + rr % grp;
        device float* o = out + (((ulong)(b * nh + h) * (ulong)sq + (ulong)i) * (ulong)ns + (ulong)sp) * (D + 2);
        o[dd] = acc;
        if (dd == 0) {{ o[D] = mx; o[D + 1] = l; }}
    }}
}}
"#,
        nt = 32 * nsg,
        nsg = nsg,
    );
    (entry, src)
}
/// K loads (16 bytes) and V steps issued together per lane in [`source_half`]: `KONYOK_FA_DEC_KB`
/// (default 8; at most the loads per lane), `KONYOK_FA_DEC_VB` (default 4).
fn dec_batches() -> (usize, usize) {
    let g =
        |v: Option<usize>, d: usize| v.filter(|v| matches!(*v, 1 | 2 | 4 | 8 | 16)).unwrap_or(d);
    (
        g(crate::knobs::fa::get().dec_kb, 8),
        g(crate::knobs::fa::get().dec_vb, 4),
    )
}
/// Lanes per key row in [`source_half`]'s scores (`KONYOK_FA_DEC_LK`, 1 / 2 / 4 / 8 / 16).
fn dec_lk() -> usize {
    crate::knobs::fa::get()
        .dec_lk
        .filter(|v| matches!(*v, 1 | 2 | 4 | 8 | 16))
        .unwrap_or(8)
}
/// The `(splits, split_len)` of [`partials`] (`dims` as [`crate::msl_fa::partials`]): about
/// `KONYOK_FA_DEC_TGS` threadgroups, none shorter than 256 keys (32-key blocks).
pub(crate) fn splits(dims: [u32; 9], batch: usize) -> (usize, usize) {
    let [_, _, _, n_head_kv, _, _, _, key_extent, _] = dims;
    let target = crate::knobs::fa::get().dec_tgs;
    let ext = (key_extent as usize).max(1);
    let base = n_head_kv as usize * batch;
    let split_len = ext
        .div_ceil(target.div_ceil(base).max(1))
        .max(256)
        .div_ceil(32)
        * 32;
    let splits = ext.div_ceil(split_len);
    (splits, split_len)
}
/// The `flash_partials` result `[b·hq·sq, splits, d + 2]` (see the module docs); `dims` as
/// [`crate::msl_fa::partials`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn partials(
    q: CubeTensor,
    k_pool: CubeTensor,
    v_pool: CubeTensor,
    table: CubeTensor,
    ranges: CubeTensor,
    scale: f32,
    dims: [u32; 9],
    batch: usize,
) -> CubeTensor {
    let [n_head, _, seq_q, _, _, _, _, _, head_dim] = dims;
    let d = head_dim as usize;
    let rows = batch * (n_head * seq_q) as usize;
    let (splits, _) = splits(dims, batch);
    let out = konyok_backend::kernel_output(
        q.client.clone(),
        q.device.clone(),
        burn::tensor::Shape::new([rows, splits, d + 2]),
        q.dtype,
    );
    partials_into(
        &q, &k_pool, &v_pool, &table, &ranges, scale, dims, batch, &out,
    );
    out
}
/// The launch of [`partials`] with the output passed in (launcher `attn.fa_dec`, `a` =
/// `[dims[0..9], scale.to_bits(), batch]`, 11 words): `out` has exactly the shape and dtype
/// [`partials`] allocates (`[b·hq·sq, splits, d + 2]`), written in place.
#[allow(clippy::too_many_arguments)]
pub(crate) fn partials_into(
    q: &CubeTensor,
    k_pool: &CubeTensor,
    v_pool: &CubeTensor,
    table: &CubeTensor,
    ranges: &CubeTensor,
    scale: f32,
    dims: [u32; 9],
    batch: usize,
    out: &CubeTensor,
) {
    let a: Vec<u32> = dims
        .into_iter()
        .chain([scale.to_bits(), batch as u32])
        .collect();
    let _t = konyok_backend::ltrace::scope("attn.fa_dec", &a);
    let [
        n_head,
        group,
        seq_q,
        n_head_kv,
        page_tokens,
        max_pages,
        _,
        _,
        head_dim,
    ] = dims;
    let d = head_dim as usize;
    let (splits, split_len) = splits(dims, batch);
    let parts = parts(group as usize, seq_q as usize, d).unwrap_or(1) as u32;
    let group = group / parts;
    let r = (group * seq_q) as usize;
    let nsg = dec_nsg(d, r);
    let (entry, source) = if k_pool.dtype == burn::tensor::DType::F16 {
        source_half(d, r, nsg)
    } else {
        source(d, r, crate::msl_fa_tile::kv_type(k_pool), nsg)
    };
    let client = q.client.clone();
    let info: Vec<u64> = vec![
        n_head as u64,
        group as u64,
        seq_q as u64,
        n_head_kv as u64,
        page_tokens as u64,
        max_pages as u64,
        scale.to_bits() as u64,
        splits as u64,
        split_len as u64,
    ];
    let args = KernelArguments::new()
        .with_buffer(q.handle.clone().binding())
        .with_buffer(k_pool.handle.clone().binding())
        .with_buffer(v_pool.handle.clone().binding())
        .with_buffer(table.handle.clone().binding())
        .with_buffer(ranges.handle.clone().binding())
        .with_buffer(out.handle.clone().binding());
    client.launch(
        Box::new(MslKernel { entry, source, nsg }),
        CubeCount::Static(n_head_kv * parts, splits as u32, batch as u32),
        args.with_info(MetadataBindingInfo::custom(info)),
    );
}