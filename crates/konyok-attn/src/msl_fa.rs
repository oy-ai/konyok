// SPDX-License-Identifier: Apache-2.0

//! Prefill flash attention on Metal's simdgroup matrices (hand-written MSL through CubeCL's
//! precompiled-kernel path, as `konyok_quant::cube::tensor_ops`): the `flash_partials` contract
//! (`[rows, splits, d + 2]`: per key split the unnormalised accumulator, the running max and the
//! sum, merged by `flash_combine_kernel`), for many queries (`KONYOK_FA_MSL_MIN` = 16 by default).
//!
//! A threadgroup is 4 simdgroups × 8 consecutive queries of one head; each simdgroup walks its
//! queries' visible keys in blocks of 32: `S = Q·Kᵀ` on `simdgroup_float8x8` (f32 operands, f32
//! accumulation; K rows read straight from the paged pool, transposed by the load), the scale, the
//! key-range mask and the online softmax per row in the lanes, then `O = diag(corr)·O + P·V`.
//! f32 throughout, in the matrix units' summation order (the vec kernel's is lane-chunked with a
//! plane sum; neither is the reference's sequential order).

use burn_cubecl::tensor::CubeTensor;
use cubecl::ir::{UIntKind, metadata::Info, settings::Dim3};
use cubecl::prelude::*;
use cubecl::server::{KernelArguments, MetadataBindingInfo};
use konyok_backend::{burn_cubecl, cubecl};

/// A hand-written MSL kernel (the source is the kernel; its id hashes the source).
struct MslKernel {
    entry: String,
    source: String,
    threads: u32,
}

impl KernelMetadata for MslKernel {
    fn name(&self) -> &'static str {
        "konyok_fa_prefill"
    }
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .info(self.source.clone())
            .cube_dim(CubeDim::new_1d(self.threads).into())
    }
    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}

impl CubeKernel for MslKernel {
    fn define(&self) -> KernelDefinition {
        let mut settings = KernelSettings::new(
            Dim3::from(CubeDim::new_1d(self.threads)),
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

/// Queries from which the MSL kernel replaces the vec kernel (`KONYOK_FA_MSL_MIN`; 0, the default, =
/// off: on Qwen3-4B pp512 it measured a tie with the vec kernel, 6549 / 6565 vs 6330 / 6628 t/s,
/// interleaved; 16 turns it on).
fn min_queries() -> usize {
    crate::knobs::fa::get().msl_min
}

/// Whether [`partials`] takes this shape.
pub(crate) fn applies(
    client: &cubecl::client::Client,
    seq_q: usize,
    head_dim: usize,
    group: usize,
    page_tokens: usize,
) -> bool {
    let min = min_queries();
    min > 0
        && seq_q >= min
        && client.name() == "wgpu<msl>"
        && head_dim.is_multiple_of(16)
        && (16..=128).contains(&head_dim)
        && group.is_multiple_of(4)
        && page_tokens.is_multiple_of(8)
        && page_tokens > 0
}

fn source(d: usize, kt: &str) -> (String, String) {
    let entry = format!("konyok_fa_prefill_g4_d{d}_{kt}");
    let src = format!(
        r#"
#include <metal_stdlib>
using namespace metal;
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void {entry}(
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
    constexpr int NC = D / 8;
    constexpr int BK = 16;
    const int nh = (int)info[0];
    const int grp = (int)info[1];
    const int sq = (int)info[2];
    const int nkv = (int)info[3];
    const int pt = (int)info[4];
    const int maxp = (int)info[5];
    const float scale = as_type<float>((uint)info[6]);
    const int ns = (int)info[7];
    const int s0 = ((int)tg.z % ns) * (int)info[8];
    const int s1 = s0 + (int)info[8];
    const int sp = (int)tg.z % ns;
    const int h = (int)tg.y * 4 + (int)sgi;
    const int b = (int)tg.z / ns;
    const int hk = h / grp;
    const int i0 = (int)tg.x * 8;
    threadgroup float tkv[2 * BK * D];
    threadgroup float* tk = tkv;
    threadgroup float* tv = tkv + BK * D;
    threadgroup float ts[4 * 8 * 2 * BK];
    threadgroup float td[4 * 64];
    threadgroup float* ss = ts + sgi * 8 * 2 * BK;
    threadgroup float* sd = td + sgi * 64;
    const ulong qrow0 = (ulong)(b * nh + h) * (ulong)sq;
    {{
        threadgroup float* sx = tkv + sgi * 8 * D;
        for (int e = lane; e < 8 * D; e += 32) {{
            const int i = i0 + e / D;
            sx[e] = i < sq ? q[(qrow0 + (ulong)i) * D + (e % D)] : 0.0f;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 Q[NC];
    simdgroup_float8x8 O[NC];
    #pragma unroll
    for (int c = 0; c < NC; c++) {{
        simdgroup_load(Q[c], tkv + sgi * 8 * D + c * 8, D);
        O[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }}
    const int my_r = lane / 4;
    const int cb = (lane % 4) * 4;
    const int my_i = i0 + my_r;
    int lo = 0;
    int hi = 0;
    if (my_i < sq) {{
        lo = max(ranges[(b * sq + my_i) * 2], s0);
        hi = min(ranges[(b * sq + my_i) * 2 + 1], s1);
        hi = max(hi, lo);
    }}
    const int jlo = simd_min(lo < hi ? lo : 0x7fffffff);
    const int jhi = simd_max(lo < hi ? hi : 0);
    float m = -3.0e38f;
    float l = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j0 = (jlo / BK) * BK; j0 < jhi; j0 += BK) {{
        for (int e = tid; e < BK * D / 4; e += 128) {{
            const int r = e / (D / 4);
            const int j = j0 + r;
            float4 kv = float4(0.0f);
            float4 vv = float4(0.0f);
            if (j < jhi) {{
                const int page = table[b * maxp + j / pt];
                const ulong at = ((ulong)(page * nkv + hk) * (ulong)pt + (ulong)(j % pt)) * D + (ulong)(e % (D / 4)) * 4;
                kv = float4(*(device const {kt}4*)(kp + at));
                vv = float4(*(device const {kt}4*)(vp + at));
            }}
            ((threadgroup float4*)tk)[e] = kv;
            ((threadgroup float4*)tv)[e] = vv;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {{
            simdgroup_float8x8 S0a = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 S0b = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 S1a = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 S1b = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (int c = 0; c < NC; c += 2) {{
                simdgroup_float8x8 K0, K1, K2, K3;
                simdgroup_load(K0, tk + c * 8, D, ulong2(0, 0), true);
                simdgroup_load(K1, tk + 8 * D + c * 8, D, ulong2(0, 0), true);
                simdgroup_load(K2, tk + (c + 1) * 8, D, ulong2(0, 0), true);
                simdgroup_load(K3, tk + 8 * D + (c + 1) * 8, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S0a, Q[c], K0, S0a);
                simdgroup_multiply_accumulate(S1a, Q[c], K1, S1a);
                simdgroup_multiply_accumulate(S0b, Q[c + 1], K2, S0b);
                simdgroup_multiply_accumulate(S1b, Q[c + 1], K3, S1b);
            }}
            simdgroup_store(S0a, ss, 2 * BK);
            simdgroup_store(S0b, ss + BK, 2 * BK);
            simdgroup_store(S1a, ss + 8, 2 * BK);
            simdgroup_store(S1b, ss + BK + 8, 2 * BK);
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float sv[4];
        bool ok[4];
        float mx = -3.0e38f;
        #pragma unroll
        for (int t = 0; t < 4; t++) {{
            const int j = j0 + cb + t;
            ok[t] = j >= lo && j < hi;
            sv[t] = (ss[my_r * 2 * BK + cb + t] + ss[my_r * 2 * BK + BK + cb + t]) * scale;
            if (ok[t]) {{ mx = max(mx, sv[t]); }}
        }}
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 2));
        const float mn = max(m, mx);
        const float corr = exp(m - mn);
        float ps = 0.0f;
        #pragma unroll
        for (int t = 0; t < 4; t++) {{
            const float p = ok[t] ? exp(sv[t] - mn) : 0.0f;
            ss[my_r * 2 * BK + cb + t] = p;
            ps += p;
        }}
        ps += simd_shuffle_xor(ps, 1);
        ps += simd_shuffle_xor(ps, 2);
        l = l * corr + ps;
        m = mn;
        #pragma unroll
        for (int e = lane; e < 64; e += 32) {{
            const float cr = simd_shuffle(corr, (ushort)((e / 8) * 4));
            sd[e] = (e / 8 == e % 8) ? cr : 0.0f;
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 Dg;
        simdgroup_load(Dg, sd, 8);
        #pragma unroll
        for (int c = 0; c < NC; c++) {{
            simdgroup_multiply(O[c], Dg, O[c]);
        }}
        #pragma unroll
        for (int kb = 0; kb < BK / 8; kb++) {{
            simdgroup_float8x8 P;
            simdgroup_load(P, ss + kb * 8, 2 * BK);
            #pragma unroll
            for (int c = 0; c < NC; c++) {{
                simdgroup_float8x8 V;
                simdgroup_load(V, tv + kb * 8 * D + c * 8, D);
                simdgroup_multiply_accumulate(O[c], P, V, O[c]);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    threadgroup float* sx = tkv + sgi * 8 * D;
    #pragma unroll
    for (int c = 0; c < NC; c++) {{
        simdgroup_store(O[c], sx + c * 8, D);
    }}
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = lane; e < 8 * D; e += 32) {{
        const int i = i0 + e / D;
        if (i < sq) {{ out[((qrow0 + (ulong)i) * (ulong)ns + (ulong)sp) * (D + 2) + (e % D)] = sx[e]; }}
    }}
    if (lane % 4 == 0 && my_i < sq) {{
        out[((qrow0 + (ulong)my_i) * (ulong)ns + (ulong)sp) * (D + 2) + D] = m;
        out[((qrow0 + (ulong)my_i) * (ulong)ns + (ulong)sp) * (D + 2) + D + 1] = l;
    }}
}}
"#
    );
    (entry, src)
}
/// The key-split choice of [`partials`] (shared with [`partials_into`], which must write to the
/// offsets the allocated `out` has): about `KONYOK_FA_MSL_TGS` (2048) threadgroups in flight, none
/// shorter than 64 keys; the causal blocks of a long prompt balance across them.
pub(crate) fn splits(dims: [u32; 9], batch: usize) -> (usize, usize) {
    let [n_head, _, seq_q, _, _, _, _, key_extent, _] = dims;
    let base = (seq_q as usize).div_ceil(8) * (n_head as usize / 4) * batch;
    let target = crate::knobs::fa::get().msl_tgs;
    let splits = target
        .div_ceil(base.max(1))
        .clamp(1, (key_extent as usize / 64).max(1));
    let split_len = (key_extent as usize).div_ceil(splits).max(1);
    (splits, split_len)
}
/// The `flash_partials` result `[b·hq·sq, splits, d + 2]` (see the module docs); the tensors as
/// `flash_partials` takes them (contiguous). `dims` = `[n_head, group, seq_q, n_head_kv,
/// page_tokens, max_pages, _, key_extent, head_dim]`.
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
/// The launch of [`partials`] into a caller-allocated `out` (launcher `attn.fa`, args `dims ++
/// [scale bits, batch]`): writes the `flash_partials` result `[b·hq·sq, splits, d + 2]` that
/// [`partials`] allocates; the split choice is [`splits`], shared with [`partials`].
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
    let mut a = dims.to_vec();
    a.extend([scale.to_bits(), batch as u32]);
    let _t = konyok_backend::ltrace::scope("attn.fa", &a);
    let (splits, split_len) = splits(dims, batch);
    let (entry, source) = source(d, crate::msl_fa_tile::kv_type(k_pool));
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
        Box::new(MslKernel {
            entry,
            source,
            threads: 128,
        }),
        CubeCount::Static(
            (seq_q as usize).div_ceil(8) as u32,
            n_head / 4,
            (batch * splits) as u32,
        ),
        args.with_info(MetadataBindingInfo::custom(info)),
    );
}
#[cfg(test)]
mod tests {
    use burn::tensor::{Tensor, TensorData};
    fn data(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (((i + seed) * 7919 % 1013) as f32) / 300.0 - 1.7)
            .collect()
    }
    /// Prefill through `FlashCubeAttention::forward_paged` (on Metal with `KONYOK_FA_MSL_MIN=16`: this
    /// kernel; else the vec kernel)
    /// against an f64 causal softmax on the host; qwen3's attention shape (32 q heads, 8 kv
    /// heads, d 128), paged with a shuffled block table, ragged lengths. Device
    /// `KONYOK_ATTN_PAIR_DEVICE` (default `metal:0`; returns where it does not open).
    #[test]
    fn prefill_matches_f64_softmax() {
        use crate::{AttentionKernel, AttnParams, MaskSpec, PagedKv};
        let spec = crate::knobs::bench::get()
            .pair_device
            .clone()
            .unwrap_or_else(|| "metal:0".into());
        let Ok((dev, caps)) = konyok_backend::open_with_caps(&spec.parse().unwrap()) else {
            return;
        };
        let ctx = konyok_ops::kernel::KernelCtx {
            caps,
            numerics: konyok_ops::numerics::NumericsProfile::F32,
        };
        let (nh, nkv, d, pt, pages) = (32usize, 8usize, 128usize, 16usize, 8usize);
        let grp = nh / nkv;
        let scale = 1.0 / (d as f32).sqrt();
        let params = AttnParams {
            n_head: nh,
            n_head_kv: nkv,
            head_dim: d,
            scale,
        };
        let table = [5usize, 0, 7, 2, 1, 6, 3, 4];
        for (len, sq) in [(40usize, 40usize), (77, 45), (128, 128), (100, 17)] {
            let kp = data(pages * nkv * pt * d, 11 + len);
            let vp = data(pages * nkv * pt * d, 13 + len);
            let qv = data(nh * sq * d, 17 + len);
            let t4 = |v: Vec<f32>, dims: [usize; 4]| {
                Tensor::<4>::from_data(TensorData::new(v, dims), &dev)
            };
            let kv = PagedKv {
                device_table: None,
                page_tokens: pt,
                len,
                block_table: table.iter().map(|&p| p as u32).collect(),
                k_pool: t4(kp.clone(), [pages, nkv, pt, d]),
                v_pool: t4(vp.clone(), [pages, nkv, pt, d]),
            };
            let q = t4(qv.clone(), [1, nh, sq, d]);
            let off = len - sq;
            let o = crate::msl_fa_mma::with_mma(false, || {
                crate::msl_fa_tile::with_tile(false, || {
                    super::super::cube::FlashCubeAttention.forward_paged(
                        &params,
                        &MaskSpec::causal(),
                        q,
                        &kv,
                        off,
                        &ctx,
                    )
                })
            })
            .unwrap();
            let got = konyok_ops::tensor::to_host(o.reshape([nh * sq * d])).unwrap();
            let at = |pool: &[f32], j: usize, hk: usize, c: usize| {
                pool[((table[j / pt] * nkv + hk) * pt + j % pt) * d + c] as f64
            };
            let mut worst = 0f64;
            for h in 0..nh {
                for i in 0..sq {
                    let p = off + i;
                    let qs = &qv[(h * sq + i) * d..(h * sq + i + 1) * d];
                    let s: Vec<f64> = (0..=p)
                        .map(|j| {
                            (0..d)
                                .map(|c| qs[c] as f64 * at(&kp, j, h / grp, c))
                                .sum::<f64>()
                                * scale as f64
                        })
                        .collect();
                    let mx = s.iter().cloned().fold(f64::MIN, f64::max);
                    let w: Vec<f64> = s.iter().map(|x| (x - mx).exp()).collect();
                    let den: f64 = w.iter().sum();
                    for c in 0..d {
                        let want =
                            (0..=p).map(|j| w[j] * at(&vp, j, h / grp, c)).sum::<f64>() / den;
                        let g = got[(h * sq + i) * d + c] as f64;
                        let err = (g - want).abs();
                        worst = worst.max(err);
                        assert!(
                            err < 2e-5,
                            "len {len} sq {sq} h {h} i {i} c {c}: {g} vs {want}"
                        );
                    }
                }
            }
            eprintln!("fa prefill len {len} sq {sq}: max |err| {worst:.3e}");
        }
    }
    /// Writes the kernel source to `KONYOK_FA_MSL_OUT` for an offline compile check.
    #[test]
    fn fa_source_generates() {
        let (entry, src) = super::source(128, "float");
        assert!(src.contains(&entry));
        if let Some(d) = &crate::knobs::bench::get().msl_out {
            std::fs::write(
                std::path::Path::new(&d).join(format!("{entry}.metal")),
                &src,
            )
            .unwrap();
        }
    }
}