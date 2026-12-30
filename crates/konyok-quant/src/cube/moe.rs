// SPDX-License-Identifier: Apache-2.0

//! Mixture-of-experts kernels. Elsewhere than Metal (Vulkan, CUDA, ROCm) and with `KONYOK_MOE_PORTABLE=1`
//! every entry point below runs the portable CubeCL kernels of [`super::moe_cube`] instead.
//!
//! On Metal: hand-written MSL, in the structure of llama.cpp's
//! `build_moe_ffn` on its Metal backend (MIT, ggml-org/llama.cpp 0.9.0: `kernel_soft_max`,
//! `kernel_argsort`, `kernel_mul_mv_id`, `kernel_mul_mm_id`):
//!
//! * [`route`]: router logits `[T, E]` → softmax → top-k (largest first, lowest expert id on
//!   ties) → the selected probabilities, optionally renormalised over the k (`norm_w`, the sum
//!   clamped at half's smallest normal) and scaled. One simdgroup per token.
//! * [`gemv_id`]: the decode GEMV over an expert bank (one `[n_expert · rows, cols]` buffer,
//!   expert-major: expert e's rows at byte `e · rows · rb`), one grid layer (z) per (token, slot)
//!   pair reading its expert from the ids; the k-quant bodies of [`super::kq`]. With a second
//!   bank (`gate`) it is the fused up + gate + SwiGLU of one expert.
//! * [`gemm_id`]: the prefill GEMM: rows grouped by expert (host-side bucketing of the ids), one
//!   grid layer per active expert, the matrix-unit tile of [`super::kq`]'s GEMM on the expert's
//!   contiguous rows of the gathered activations.
//! * [`combine`]: `out[t] = Σ_s w[t,s] · y[t·k + s] (+ sigmoid(g[t]) · sh[t])` in llama.cpp's
//!   order (the weighted experts summed slot by slot, then the gated shared expert added).
//!
//! Numerics: the `F32` / `TorchF32` profiles, like [`super::kq`].

use super::kq::{KqFmt, gemm_tile, gemv_nsg};
use super::moe_cube::{self as mc, BankRef};
use super::tensor_ops::{self, MslKernel, PreparedX, TopsMode, TopsTile};
use super::{grid, to_cube, to_cube_f, u32_of, upload_weight_words};
use crate::{QuantFormat, row_bytes};
use burn::tensor::{DType, Int, Tensor, TensorData};
use burn_cubecl::CubeBackend;
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::tensor::CubeTensor;
use cubecl::prelude::*;
use cubecl::server::{KernelArguments, MetadataBindingInfo};
use konyok_backend::{burn_cubecl, cubecl};
use konyok_core::{Error, Result, SharedBytes};

/// Most experts a token selects here.
pub const MAX_USED: usize = 32;
/// Most experts of a bank (the route kernel keeps `E / 32` candidates per lane).
pub const MAX_EXPERTS: usize = 1024;

/// One 3-D expert weight (`[n_expert, rows, cols]`, GGUF `ne = [cols, rows, n_expert]`) on the
/// device as one buffer of words.
#[derive(Clone)]
pub struct DeviceBank {
    pub fmt: KqFmt,
    pub n_expert: usize,
    pub rows: usize,
    pub cols: usize,
    /// Bytes of one row.
    pub rb: usize,
    pub words: Tensor<1, Int>,
}

impl std::fmt::Debug for DeviceBank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "DeviceBank({:?} {}x{}x{})",
            self.fmt, self.n_expert, self.rows, self.cols
        )
    }
}

impl DeviceBank {
    /// Uploads `host` (the whole bank) when the format has a kernel here; `None` otherwise.
    pub fn upload(
        format: &dyn QuantFormat,
        host: &SharedBytes,
        n_expert: usize,
        rows: usize,
        cols: usize,
        device: &burn::tensor::Device,
    ) -> Result<Option<DeviceBank>> {
        let Some(fmt) = KqFmt::of(format) else {
            return Ok(None);
        };
        if cols == 0 || !cols.is_multiple_of(fmt.qk()) {
            return Ok(None);
        }
        let probe = Tensor::<2>::zeros([1, 1], device);
        if let Ok(pc) = to_cube_f(probe, "moe probe")
            && portable(&pc.client)
            && !mc::fmt_ok(fmt.id(), cols)
        {
            return Ok(None);
        }
        let rb = row_bytes(format, cols)?;
        if host.len() != rb * rows * n_expert {
            return Err(Error::Format(format!(
                "expert bank: {} bytes, {n_expert} x {rows} x {cols} {} needs {}",
                host.len(),
                format.id(),
                rb * rows * n_expert
            )));
        }
        let words = upload_weight_words(host.as_slice(), device);
        Ok(Some(DeviceBank {
            fmt,
            n_expert,
            rows,
            cols,
            rb,
            words,
        }))
    }

    fn cube(&self) -> Result<CubeTensor> {
        Ok(into_contiguous(to_cube(self.words.clone(), "expert bank")?))
    }

    /// The bank as the portable kernels read it.
    fn bank_ref(&self) -> Result<BankRef> {
        Ok(BankRef {
            words: self.cube()?,
            fmt: self.fmt.id(),
            rb: self.rb,
            stride: self.rows * self.rb,
            rows: self.rows,
            cols: self.cols,
        })
    }

    fn stride(&self) -> u64 {
        (self.rows * self.rb) as u64
    }
}

/// Whether MoE kernels run for `x`'s device: Metal (hand-written MSL) or the portable
/// [`super::moe_cube`] kernels (Vulkan, CUDA, ROCm; Metal with [`with_portable`]).
pub fn runs_here(x: &Tensor<2>) -> bool {
    match to_cube_f(x.clone(), "moe") {
        Ok(t) => msl(&t.client) || portable(&t.client),
        Err(_) => false,
    }
}

thread_local! {
    /// Tests: this thread's choice in place of `KONYOK_MOE_PORTABLE`.
    static PORTABLE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Run `f` with the portable kernels forced on (`true`) or left to the default (`false`) on
/// this thread (tests).
pub fn with_portable<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = PORTABLE.with(|v| v.replace(Some(on)));
    let r = f();
    PORTABLE.with(|v| v.set(prev));
    r
}

/// `KONYOK_MOE_PORTABLE=1`: the portable kernels on Metal too (comparisons).
fn force_portable() -> bool {
    if let Some(v) = PORTABLE.with(|v| v.get()) {
        return v;
    }
    crate::knobs::moe::get().portable
}

/// The hand-written MSL kernels run on this client.
fn msl(client: &cubecl::client::Client) -> bool {
    tensor_ops::runs_msl(client) && !force_portable()
}

/// The portable kernels run on this client (where the MSL does not, or forced).
fn portable(client: &cubecl::client::Client) -> bool {
    (!tensor_ops::runs_msl(client) || force_portable()) && mc::runs_on(client)
}

/// FIX-moe-glu-msl-on-cuda: a hand-written MSL kernel launches only on a client that compiles
/// MSL (Metal); elsewhere (CUDA, Vulkan, ROCm) the launcher refuses with `Unsupported` instead of
/// a launch whose compile fails ("carries msl source, but this compiler expects llvm") and dooms
/// every buffer it touches.
fn msl_only(client: &cubecl::client::Client, kernel: &str) -> Result<()> {
    if tensor_ops::runs_msl(client) {
        Ok(())
    } else {
        Err(Error::Unsupported(format!(
            "moe {kernel}: hand-written MSL, this device is not Metal"
        )))
    }
}

fn ids_cube(ids: &Tensor<2, Int>) -> Result<CubeTensor> {
    Ok(into_contiguous(
        ids.clone()
            .try_into_primitive::<CubeBackend>()
            .map_err(|e| Error::InvalidInput(format!("moe ids: not a CubeCL tensor ({e:?})")))?,
    ))
}

fn unfused(part: &str) -> bool {
    konyok_config::section::<konyok_config::fixed::Fusion>()
        .disable
        .iter()
        .any(|p| p == part)
}

const ROUTE_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;
#define MAXPER 32
[[max_total_threads_per_threadgroup(32)]] [[kernel]] void konyok_moe_route(
    device const float* logits [[buffer(0)]],
    device int* ids [[buffer(1)]],
    device float* wts [[buffer(2)]],
    device const ulong* info [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const int E = (int)info[0];
    const int k = (int)info[1];
    const bool norm = info[2] != 0;
    const float scale = as_type<float>((uint)info[3]);
    const ulong t = tg.x;
    device const float* row = logits + t * (ulong)E;
    float m = -INFINITY;
    for (int i = lane; i < E; i += 32) { m = max(m, row[i]); }
    m = simd_max(m);
    float p[MAXPER];
    float s = 0.0f;
    int n = 0;
    for (int i = lane; i < E; i += 32, n++) { p[n] = exp(row[i] - m); s += p[n]; }
    s = simd_sum(s);
    const float inv = 1.0f / s;
    for (int j = 0; j < n; j++) { p[j] *= inv; }
    float sel = 0.0f;
    float wsum = 0.0f;
    for (int r = 0; r < k; r++) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int j = 0; j < n; j++) {
            if (p[j] > bv) { bv = p[j]; bi = lane + 32 * j; }
        }
        const float gv = simd_max(bv);
        const int gi = simd_min(bv == gv ? bi : 0x7fffffff);
        const bool ok = gi < E;
        const float gw = ok ? gv : 0.0f;
        if (ok && gi % 32 == (int)lane) { p[gi / 32] = -INFINITY; }
        if (lane == r) { sel = gw; }
        wsum += gw;
        if (lane == 0) { ids[t * (ulong)k + r] = ok ? gi : 0; }
    }
    if (lane < k) {
        float w = sel;
        if (norm) { w = w / max(wsum, 6.103515625e-5f); }
        if (scale != 0.0f && scale != 1.0f) { w *= scale; }
        wts[t * (ulong)k + lane] = w;
    }
}
"#;

/// The routing of one MoE layer: `ids [T, k]` (expert per slot, I32) and `weights [T, k]`.
#[derive(Debug, Clone)]
pub struct Route {
    pub ids: Tensor<2, Int>,
    pub weights: Tensor<2>,
    pub k: usize,
}

/// Softmax router (see the module docs) on Metal: `None` where it does not run. A row whose
/// probabilities are not finite (a NaN logit) routes every slot to expert 0 with weight 0, never
/// to an id past `E`.
pub fn route(logits: &Tensor<2>, k: usize, norm_w: bool, scale: f32) -> Result<Option<Route>> {
    let [tokens, e] = logits.dims();
    if tokens == 0
        || k == 0
        || k > MAX_USED.min(e)
        || e > MAX_EXPERTS
        || logits.dtype() != DType::F32
        || unfused("moe_route")
    {
        return Ok(None);
    }
    let lt = into_contiguous(to_cube_f(logits.clone(), "moe route")?);
    let client = lt.client.clone();
    if portable(&client) {
        let (ids, wts) = mc::route(&lt, tokens, e, k, norm_w, scale)?;
        return Ok(Some(Route {
            ids: Tensor::<2, Int>::from_primitive::<CubeBackend>(ids),
            weights: Tensor::<2>::from_primitive::<CubeBackend>(wts),
            k,
        }));
    }
    if !msl(&client) {
        return Ok(None);
    }
    let ids = konyok_backend::kernel_output(
        client.clone(),
        lt.device.clone(),
        [tokens, k].into(),
        DType::I32,
    );
    let wts = konyok_backend::kernel_output(
        client.clone(),
        lt.device.clone(),
        [tokens, k].into(),
        DType::F32,
    );
    route_into(&lt, [tokens, e, k], norm_w, scale, [&ids, &wts])?;
    Ok(Some(Route {
        ids: Tensor::<2, Int>::from_primitive::<CubeBackend>(ids),
        weights: Tensor::<2>::from_primitive::<CubeBackend>(wts),
        k,
    }))
}

/// GEMV-id source. Buffers: w (, wg), x, ids, out, info. info: K, rows, rb, stride, xdiv (, rbg,
/// strideg). Grid: (row tiles, 1, T·k).
fn gemv_id_source(f: KqFmt, fg: Option<KqFmt>, nr: usize, nsg: usize) -> (String, String) {
    let entry = match fg {
        Some(g) => format!("konyok_moe_swiglu_s{nsg}r{nr}_{}_{}", f.tag(), g.tag()),
        None => format!("konyok_moe_gemv_s{nsg}r{nr}_{}", f.tag()),
    };
    let (params, body) = match fg {
        Some(g) => (
            "    device const uchar* wu [[buffer(0)]],\n    device const uchar* wg [[buffer(1)]],\n    device const float* x [[buffer(2)]],\n    device const int* ids [[buffer(3)]],\n    device float* out [[buffer(4)]],\n    device const ulong* info [[buffer(5)]],\n".to_string(),
            format!(
                "    float ru[{nr}];\n    float rg[{nr}];\n    mv_{tu}<{nr}>(wu + (ulong)e * info[3], info[2], rows, r0, y, K, tiisg, ru);\n    mv_{tgf}<{nr}>(wg + (ulong)e * info[6], info[5], rows, r0, y, K, tiisg, rg);\n    if (tiisg == 0) {{ for (int r = 0; r < {nr}; r++) {{ if (r0 + r < rows) {{ const float gv = rg[r]; o[r0 + r] = gv / (1.0f + exp(-gv)) * ru[r]; }} }} }}\n",
                tu = f.tag(),
                tgf = g.tag()
            ),
        ),
        None => (
            "    device const uchar* w [[buffer(0)]],\n    device const float* x [[buffer(1)]],\n    device const int* ids [[buffer(2)]],\n    device float* out [[buffer(3)]],\n    device const ulong* info [[buffer(4)]],\n".to_string(),
            format!(
                "    float res[{nr}];\n    mv_{t}<{nr}>(w + (ulong)e * info[3], info[2], rows, r0, y, K, tiisg, res);\n    if (tiisg == 0) {{ for (int r = 0; r < {nr}; r++) {{ if (r0 + r < rows) {{ o[r0 + r] = res[r]; }} }} }}\n",
                t = f.tag()
            ),
        ),
    };
    let common = super::kq::gen_src();
    let src = format!(
        r#"{common}
[[max_total_threads_per_threadgroup({threads})]] [[kernel]] void {entry}(
{params}    uint3 tg [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]) {{
    const int K = (int)info[0];
    const int rows = (int)info[1];
    const ulong z = tg.z;
    const int e = ids[z];
    device const float* y = x + (z / info[4]) * (ulong)K;
    device float* o = out + z * (ulong)rows;
    const int r0 = ((int)tg.x * {nsg} + (int)sgitg) * {nr};
{body}}}
"#,
        threads = 32 * nsg,
    );
    (entry, src)
}

/// Decode GEMV over an expert bank: `out[z] = W[ids[z]] · x[z / xdiv]` for every `z` of `ids`
/// (`[T·k, rows]`); with `gate`, `out[z] = silu(G[ids[z]]·x) · (W[ids[z]]·x)`. `x` is `[T·k / xdiv, cols]`.
pub fn gemv_id(
    w: &DeviceBank,
    gate: Option<&DeviceBank>,
    x: &Tensor<2>,
    ids: &Tensor<2, Int>,
    xdiv: usize,
) -> Result<Tensor<2>> {
    let [xr, cols] = x.dims();
    let [t, k] = ids.dims();
    let z = t * k;
    if cols != w.cols
        || xdiv == 0
        || xr * xdiv != z
        || gate.is_some_and(|g| g.cols != cols || g.rows != w.rows || g.n_expert != w.n_expert)
    {
        return Err(Error::InvalidInput(format!(
            "moe gemv_id: x {xr}x{cols}, ids {t}x{k}, xdiv {xdiv}, bank {:?}",
            w
        )));
    }
    let x = if x.dtype() == DType::F32 {
        x.clone()
    } else {
        x.clone().cast(DType::F32)
    };
    let xt = into_contiguous(to_cube_f(x, "moe gemv_id")?);
    let client = xt.client.clone();
    let idt = ids_cube(ids)?;
    if portable(&client) {
        let g = gate.map(DeviceBank::bank_ref).transpose()?;
        let out = mc::gemv(&w.bank_ref()?, g.as_ref(), &xt, &idt, z, xdiv, None, None)?;
        return Ok(Tensor::<2>::from_primitive::<CubeBackend>(out));
    }
    let out = konyok_backend::kernel_output(
        client.clone(),
        xt.device.clone(),
        [z, w.rows].into(),
        DType::F32,
    );
    gemv_into(w, gate, &xt, &idt, [z, xdiv], &out)?;
    Ok(Tensor::<2>::from_primitive::<CubeBackend>(out))
}

/// The rows of a routing grouped by expert (host side): `perm` lists the slot rows `z` expert by
/// expert (each expert's in `z` order), `table` the active experts as `(expert, start, count)`.
#[derive(Debug, Clone)]
pub struct Buckets {
    pub perm: Vec<i32>,
    pub table: Vec<(u32, u32, u32)>,
    pub max_count: usize,
}

impl Buckets {
    pub fn of(ids: &[i32], n_expert: usize) -> Result<Buckets> {
        let mut counts = vec![0u32; n_expert];
        for &e in ids {
            let e = usize::try_from(e)
                .ok()
                .filter(|&e| e < n_expert)
                .ok_or_else(|| Error::Internal(format!("moe: expert id {e} of {n_expert}")))?;
            counts[e] += 1;
        }
        let mut starts = vec![0u32; n_expert];
        let mut acc = 0u32;
        let mut table = Vec::new();
        let mut max_count = 0usize;
        for (e, &c) in counts.iter().enumerate() {
            starts[e] = acc;
            if c > 0 {
                table.push((e as u32, acc, c));
                max_count = max_count.max(c as usize);
            }
            acc += c;
        }
        let mut perm = vec![0i32; ids.len()];
        let mut fill = starts.clone();
        for (z, &e) in ids.iter().enumerate() {
            let e = e as usize;
            perm[fill[e] as usize] = z as i32;
            fill[e] += 1;
        }
        Ok(Buckets {
            perm,
            table,
            max_count,
        })
    }
}

/// GEMM-id source: [`super::kq`]'s matrix-unit GEMM where the threadgroup's z picks an active
/// expert `(e, start, count)` from `tab`: weight rows of expert e, the activation rows
/// `start .. start + count` of the gathered input, the same output rows. Buffers: w, xa, inv, out,
/// tab, info (K, N total, rows, rb, expert stride).
pub fn gemm_id_source(tile: TopsTile, mode: TopsMode, fmt: KqFmt, pair: bool) -> (String, String) {
    let TopsTile { ra, rt, sg, ks, db } = tile;
    let threads = 32 * sg;
    let hilo = mode == TopsMode::HiLo;
    let nb = if db { 2 } else { 1 };
    let entry = format!(
        "konyok_moe_gemm_{ra}x{rt}s{sg}k{ks}{}_{}{}{}",
        if db { "d" } else { "" },
        fmt.tag(),
        if hilo { "_hilo" } else { "_half" },
        if pair { "_pair" } else { "" }
    );
    let pick = if pair {
        "    const uint na = (uint)info[5];
    const bool second = tg.z >= na;
    const uint zz = second ? tg.z - na : tg.z;
    device const uchar* wsel = second ? wbase2 : wbase;
    device float* osel = second ? outbase2 : outbase;
"
    } else {
        "    const uint zz = tg.z;
    device const uchar* wsel = wbase;
    device float* osel = outbase;
"
    };
    let lo_run = if hilo {
        format!(
            "        auto tBl = tensor((device half*)xa + plane + (ulong)start * K + lk + t0 * K, dextents<int32_t, 2>({ks}, cnt - t0), array<int, 2>({{1, K}}));\n        mm.run(tBl, tAv, cT);\n"
        )
    } else {
        String::new()
    };
    let scale = if hilo {
        "            const int t = t0 + id[1];\n            if (t < cnt) { cT[i] *= inv[start + t]; }\n"
    } else {
        ""
    };
    let buf = if db {
        format!("sa + (step & 1) * {ra} * {ks}")
    } else {
        "sa".to_string()
    };
    let tail_barrier = if db {
        ""
    } else {
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    };
    let common = super::kq::gen_src();
    let src = format!(
        r#"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
{common}
using namespace mpp::tensor_ops;
[[max_total_threads_per_threadgroup({threads})]] [[kernel]] void {entry}(
    device const uchar* wbase [[buffer(0)]],
    device const half* xa [[buffer(1)]],
    device const float* inv [[buffer(2)]],
    device float* outbase [[buffer(3)]],
    device const uint* tab [[buffer(4)]],
    device const uchar* wbase2 [[buffer(5)]],
    device float* outbase2 [[buffer(6)]],
    device const ulong* info [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {{
    const int K = (int)info[0];
    const int N = (int)info[1];
    const int rows = (int)info[2];
    const ulong rb = info[3];
{pick}    const int ex = (int)tab[3 * zz];
    const int start = (int)tab[3 * zz + 1];
    const int cnt = (int)tab[3 * zz + 2];
    if ((int)tg.x * {rt} >= cnt) {{ return; }}
    device const uchar* w = wsel + (ulong)ex * info[4];
    device float* out = osel + (ulong)start * (ulong)rows;
    const ulong plane = (ulong)N * (ulong)K;
    (void)plane;
    alignas(16) threadgroup half sa[{nb} * {ra} * {ks}];
    const int r0 = (int)tg.y * {ra};
    device const half* xs = xa + (ulong)start * K;
    for (int t0 = (int)tg.x * {rt}; t0 < cnt; t0 += (int)tgs.x * {rt}) {{
        auto tB = tensor((device half*)xs, dextents<int32_t, 2>(K, cnt), array<int, 2>({{1, K}}));
        auto tA = tensor((threadgroup half*)sa, dextents<int32_t, 2>({ks}, {ra}), array<int, 2>({{1, {ks}}}));
        matmul2d<matmul2d_descriptor({rt}, {ra}, static_cast<int>(dynamic_extent), false, true, false,
                 matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<{sg}>> mm;
        auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
            if (cT.is_valid_element(i)) {{ cT[i] = 0.0f; }}
        }}
        int step = 0;
        for (int lk = 0; lk < K; lk += {ks}, step++) {{
            threadgroup half* buf = {buf};
            for (int it = tid; it < {ra} * ({ks} / 16); it += {threads}) {{
                const int row = it / ({ks} / 16);
                const int c16 = it % ({ks} / 16);
                const int k0 = lk + 16 * c16;
                const int r = r0 + row;
                threadgroup half* dst = buf + row * {ks} + 16 * c16;
                float v[16];
                if (r < rows) {{
                    device const uchar* wr = w + (ulong)r * rb;
                    dq16_{tag}(wr, k0, v);
                }} else {{
                    for (int i = 0; i < 16; i++) {{ v[i] = 0.0f; }}
                }}
                #pragma unroll
                for (int i = 0; i < 4; i++) {{
                    *(threadgroup half4*)(dst + 4 * i) = half4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tAv = tensor((threadgroup half*)buf, dextents<int32_t, 2>({ks}, {ra}), array<int, 2>({{1, {ks}}}));
            auto tBv = tensor((device half*)xs + lk + t0 * K, dextents<int32_t, 2>({ks}, cnt - t0), array<int, 2>({{1, K}}));
            mm.run(tBv, tAv, cT);
    {lo_run}{tail_barrier}    }}
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
            if (cT.is_valid_element(i)) {{
                auto id = cT.get_multidimensional_index(i);
    {scale}        }}
        }}
        auto tD = tensor(out, dextents<int32_t, 2>(rows, cnt), array<int, 2>({{1, rows}}));
        cT.store(tD.slice(r0, t0));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
}}
"#,
        tag = fmt.tag(),
    );
    (entry, src)
}
/// [`gemm_id_source`] on `simdgroup_matrix` 8×8 (the Metal 3 path: M1–M4, or
/// `CUBECL_METAL_TENSOR_OPS=0`): the structure of the k-quant Metal 3 GEMM
/// ([`super::kq::gemm_source_with`]) over the expert-sorted buckets of `tab`. Per grid layer one
/// expert's rows `[start, start + cnt)`; per threadgroup `ra` weight rows (staged as half,
/// `[ra][ks]`, by the format's `dq16`) × `rt`-token tiles looped over the bucket, the activations
/// staged transposed (`[ks][rt + pad]`), `ft × fr` 8×8 accumulators per simdgroup
/// ([`super::kq::sg8_layout`]), the result stored transposed (full tiles straight to `out`, partial
/// tiles and hi/lo through an 8×8 scratch per simdgroup, bounds-checked and scaled). `None` when
/// the tile has no simdgroup layout.
pub fn gemm_id_source_sg8(
    tile: TopsTile,
    mode: TopsMode,
    fmt: KqFmt,
    pair: bool,
) -> Option<(String, String)> {
    let (sgr, _, fr, ft) = super::kq::sg8_layout(tile)?;
    let TopsTile { ra, rt, sg, ks, .. } = tile;
    let threads = 32 * sg;
    let hilo = mode == TopsMode::HiLo;
    let np = if hilo { 2 } else { 1 };
    if id_smem_sg8(tile, np) > 32 * 1024 {
        return None;
    }
    let xs = rt + super::kq::sg8_xpad();
    let xsz = ks * xs;
    let entry = format!(
        "konyok_moe_gemm_{ra}x{rt}s{sg}k{ks}_{}{}{}_sg8x{}",
        fmt.tag(),
        if hilo { "_hilo" } else { "_half" },
        if pair { "_pair" } else { "" },
        xs - rt
    );
    let pick = if pair {
        "    const uint na = (uint)info[5];
    const bool second = tg.z >= na;
    const uint zz = second ? tg.z - na : tg.z;
    device const uchar* wsel = second ? wbase2 : wbase;
    device float* osel = second ? outbase2 : outbase;
"
    } else {
        "    const uint zz = tg.z;
    device const uchar* wsel = wbase;
    device float* osel = outbase;
"
    };
    let mut xstage = format!(
        "            for (int it = tid; it < {rt} * ({ks} / 4); it += {threads}) {{\n                const int t = it % {rt};\n                const int c = it / {rt};\n"
    );
    for (p, off) in [(0, "0"), (1, "plane")].into_iter().take(np) {
        xstage += &format!(
            "                {{ const half4 v = t0 + t < cnt ? *(device const half4*)(xs0 + {off} + (ulong)(t0 + t) * K + lk + 4 * c) : half4(0.0h);\n                  threadgroup half* d = sb + {p} * {xsz} + 4 * c * {xs} + t;\n                  d[0] = v.x; d[{xs}] = v.y; d[2 * {xs}] = v.z; d[3 * {xs}] = v.w; }}\n"
        );
    }
    xstage += "            }\n";
    let mut mma = format!(
        "                #pragma unroll\n                for (int j = 0; j < {fr}; j++) {{ simdgroup_load(wf[j], sa + (sr * {fr} * 8 + 8 * j) * {ks} + kk, {ks}); }}\n"
    );
    for p in 0..np {
        mma += &format!(
            "                #pragma unroll\n                for (int i = 0; i < {ft}; i++) {{ simdgroup_load(xf[i], sb + {p} * {xsz} + kk * {xs} + st * {ft} * 8 + 8 * i, {xs}); }}\n                #pragma unroll\n                for (int i = 0; i < {ft}; i++) {{\n                    #pragma unroll\n                    for (int j = 0; j < {fr}; j++) {{ simdgroup_multiply_accumulate(acc[i * {fr} + j], wf[j], xf[i], acc[i * {fr} + j]); }}\n                }}\n"
        );
    }
    let scale = if hilo { "v *= inv[start + t]; " } else { "" };
    let direct = if hilo { "false" } else { "true" };
    let common = super::kq::gen_src();
    let src = format!(
        r#"
{common}
[[max_total_threads_per_threadgroup({threads})]] [[kernel]] void {entry}(
    device const uchar* wbase [[buffer(0)]],
    device const half* xa [[buffer(1)]],
    device const float* inv [[buffer(2)]],
    device float* outbase [[buffer(3)]],
    device const uint* tab [[buffer(4)]],
    device const uchar* wbase2 [[buffer(5)]],
    device float* outbase2 [[buffer(6)]],
    device const ulong* info [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sgi [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {{
    const int K = (int)info[0];
    const int N = (int)info[1];
    const int rows = (int)info[2];
    const ulong rb = info[3];
{pick}    const int ex = (int)tab[3 * zz];
    const int start = (int)tab[3 * zz + 1];
    const int cnt = (int)tab[3 * zz + 2];
    if ((int)tg.x * {rt} >= cnt) {{ return; }}
    device const uchar* w = wsel + (ulong)ex * info[4];
    device float* out = osel + (ulong)start * (ulong)rows;
    const ulong plane = (ulong)N * (ulong)K;
    (void)plane;
    alignas(16) threadgroup half sa[{ra} * {ks}];
    alignas(16) threadgroup half sb[{np} * {xsz}];
    alignas(16) threadgroup float sc[{sg} * 64];
    const int r0 = (int)tg.y * {ra};
    const int sr = (int)sgi % {sgr};
    const int st = (int)sgi / {sgr};
    device const half* xs0 = xa + (ulong)start * K;
    for (int t0 = (int)tg.x * {rt}; t0 < cnt; t0 += (int)tgs.x * {rt}) {{
        simdgroup_float8x8 acc[{ft} * {fr}];
        #pragma unroll
        for (int i = 0; i < {ft} * {fr}; i++) {{ acc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f); }}
        for (int lk = 0; lk < K; lk += {ks}) {{
            for (int it = tid; it < {ra} * ({ks} / 16); it += {threads}) {{
                const int row = it / ({ks} / 16);
                const int c16 = it % ({ks} / 16);
                const int k0 = lk + 16 * c16;
                const int r = r0 + row;
                threadgroup half* dst = sa + row * {ks} + 16 * c16;
                float v[16];
                if (r < rows) {{
                    dq16_{tag}(w + (ulong)r * rb, k0, v);
                }} else {{
                    for (int i = 0; i < 16; i++) {{ v[i] = 0.0f; }}
                }}
                #pragma unroll
                for (int i = 0; i < 4; i++) {{
                    *(threadgroup half4*)(dst + 4 * i) = half4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
                }}
            }}
{xstage}            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int kk = 0; kk < {ks}; kk += 8) {{
                simdgroup_half8x8 xf[{ft}];
                simdgroup_half8x8 wf[{fr}];
{mma}            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        const int tb = t0 + st * {ft} * 8;
        const int rb0 = r0 + sr * {fr} * 8;
        if ({direct} && tb + {ft} * 8 <= cnt && rb0 + {fr} * 8 <= rows) {{
            #pragma unroll
            for (int i = 0; i < {ft}; i++) {{
                #pragma unroll
                for (int j = 0; j < {fr}; j++) {{ simdgroup_store(acc[i * {fr} + j], out + (ulong)(tb + 8 * i) * rows + rb0 + 8 * j, rows, ulong2(0, 0), true); }}
            }}
        }} else {{
            threadgroup float* scs = sc + (int)sgi * 64;
            for (int i = 0; i < {ft}; i++) {{
                for (int j = 0; j < {fr}; j++) {{
                    simdgroup_store(acc[i * {fr} + j], scs, 8, ulong2(0, 0), true);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (int e = lane; e < 64; e += 32) {{
                        const int t = tb + 8 * i + e / 8;
                        const int r = rb0 + 8 * j + e % 8;
                        float v = scs[e];
                        if (t < cnt && r < rows) {{ {scale}out[(ulong)t * rows + r] = v; }}
                    }}
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }}
            }}
        }}
    }}
}}
"#,
        tag = fmt.tag(),
    );
    Some((entry, src))
}
/// Threadgroup memory of [`gemm_id_source_sg8`] in bytes (`np` activation planes): half weights
/// `[ra][ks]`, half activations `[np][ks][rt + pad]`, an 8×8 f32 scratch per simdgroup.
fn id_smem_sg8(tile: TopsTile, np: usize) -> usize {
    2 * (tile.ra * tile.ks + np * tile.ks * (tile.rt + super::kq::sg8_xpad())) + 4 * 64 * tile.sg
}
/// The Metal 3 MoE id GEMM's tile: `KONYOK_MOE_SG_TILE=ra,rt,sg[,ks]` (read once; benches) or 64
/// rows × a token tile for the expected count (16 / 32 / 64 tokens), 4 simdgroups, k32.
fn id_tile_sg8(max_count: usize) -> TopsTile {
    static ENV: std::sync::OnceLock<Option<TopsTile>> = std::sync::OnceLock::new();
    if let Some(t) = ENV.get_or_init(|| {
        TopsTile::parse(crate::knobs::moe::get().sg_tile.as_deref()?)
            .filter(|t| super::kq::sg8_layout(*t).is_some() && id_smem_sg8(*t, 2) <= 32 * 1024)
    }) {
        return *t;
    }
    let rt = if max_count <= 16 {
        16
    } else if max_count <= 32 {
        32
    } else {
        64
    };
    TopsTile::new(64, rt, 4, 32, false)
}
/// Activations prepared for [`gemm_id`] (the gathered rows in the GEMM's operand form).
pub struct GemmIdInput {
    x: GemmX,
    tab: CubeTensor,
    n_active: usize,
    max_count: usize,
    /// The count the token tile is sized for.
    typical: usize,
    client: cubecl::client::Client,
    device: burn_cubecl::CubeDevice,
}
/// The GEMM-id activations: the MSL GEMM's prepared operand, or the portable GEMM's f32 rows
/// (read through `xrows` when given).
#[allow(clippy::large_enum_variant)]
enum GemmX {
    Msl(PreparedX),
    Cube {
        x: CubeTensor,
        xrows: Option<CubeTensor>,
        n: usize,
        k: usize,
    },
    /// The portable int8-dot GEMM's Q8_1 activations (rows read through `xrows` when given).
    CubeQ8 {
        x: mc::Q8Act,
        xrows: Option<CubeTensor>,
        n: usize,
        k: usize,
    },
}
impl GemmX {
    fn nk(&self) -> (usize, usize) {
        match self {
            GemmX::Msl(p) => (p.tokens, p.k),
            GemmX::Cube { n, k, .. } | GemmX::CubeQ8 { n, k, .. } => (*n, *k),
        }
    }
}
impl std::fmt::Debug for GemmIdInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "GemmIdInput({} active, max {})",
            self.n_active, self.max_count
        )
    }
}
/// Gathers nothing: `xg` must already hold the rows in bucket order (`[N, cols]`).
pub fn gemm_id_prepare(xg: &Tensor<2>, b: &Buckets, rows_hint: usize) -> Result<GemmIdInput> {
    let [n, k] = xg.dims();
    let x = if xg.dtype() == DType::F32 {
        xg.clone()
    } else {
        xg.clone().cast(DType::F32)
    };
    let xt = into_contiguous(to_cube_f(x, "moe gemm_id")?);
    let client = xt.client.clone();
    let xp = if portable(&client) {
        GemmX::Cube {
            x: xt.clone(),
            xrows: None,
            n,
            k,
        }
    } else {
        let mode = tensor_ops::mode_for_kq(rows_hint, k).unwrap_or(TopsMode::Half);
        GemmX::Msl(tensor_ops::prepare_x(&client, mode, &xt.handle, n, k)?)
    };
    let tab_host: Vec<i32> = b
        .table
        .iter()
        .flat_map(|&(e, s, c)| [e as i32, s as i32, c as i32])
        .collect();
    let tab_t =
        Tensor::<1, Int>::from_data(TensorData::new(tab_host, [3 * b.table.len()]), &xg.device());
    let tab = into_contiguous(to_cube(tab_t, "moe table")?);
    Ok(GemmIdInput {
        x: xp,
        tab,
        n_active: b.table.len(),
        max_count: b.max_count,
        typical: b.max_count,
        client,
        device: xt.device.clone(),
    })
}
/// Token-tile grid width: every tile of the largest possible count (`KONYOK_MOE_GRIDX=n` caps it; the
/// threadgroups loop over the tiles past the grid). A grid sized for the typical count serialises
/// the hot experts: pp512 3800 → 3100 t/s on Qwen3.6-35B-A3B (12-02).
fn token_grid(inp: &GemmIdInput, rt: usize) -> usize {
    let all = inp.max_count.div_ceil(rt).max(1);
    match crate::knobs::moe::get().gridx {
        Some(n) if n > 0 => all.min(n),
        _ => all,
    }
}
/// Token tile of the GEMM-id for an expected rows-per-expert count.
fn id_tile(rows: usize, k: usize, max_count: usize) -> TopsTile {
    static ENV: std::sync::OnceLock<Option<TopsTile>> = std::sync::OnceLock::new();
    if let Some(t) = ENV.get_or_init(|| TopsTile::parse(crate::knobs::moe::get().tile.as_deref()?))
    {
        return *t;
    }
    let mut t = gemm_tile(KqFmt::Q4K, rows, k);
    if k.is_multiple_of(64) {
        t.ks = 64;
        t.db = false;
    }
    if let Some(rt) = crate::knobs::moe::get().rt {
        t.rt = rt;
    } else if max_count <= 16 {
        t.rt = 16;
    } else if max_count <= 32 {
        t.rt = 32;
    }
    t
}
/// Prefill GEMM over an expert bank on bucketed rows: `out[i] = W[e(i)] · xg[i]` (`[N, rows]`).
pub fn gemm_id(w: &DeviceBank, inp: &GemmIdInput) -> Result<Tensor<2>> {
    let mut v = gemm_id_launch(w, None, inp)?;
    v.pop()
        .ok_or_else(|| Error::Internal("moe gemm_id: no output".into()))
}
/// [`gemm_id`] of two banks of the same shape and format on the same input in one launch
/// (`up` and `gate`); separate launches when the formats differ.
pub fn gemm_id_pair(
    a: &DeviceBank,
    b: &DeviceBank,
    inp: &GemmIdInput,
) -> Result<(Tensor<2>, Tensor<2>)> {
    if a.fmt != b.fmt
        || a.rows != b.rows
        || a.cols != b.cols
        || a.n_expert != b.n_expert
        || unfused("moe_pair")
    {
        return Ok((gemm_id(a, inp)?, gemm_id(b, inp)?));
    }
    let mut v = gemm_id_launch(a, Some(b), inp)?;
    let ob = v
        .pop()
        .ok_or_else(|| Error::Internal("moe gemm_id: outputs".into()))?;
    let oa = v
        .pop()
        .ok_or_else(|| Error::Internal("moe gemm_id: outputs".into()))?;
    Ok((oa, ob))
}
/// The portable int8-dot path's `gate` / `up` pair and SwiGLU in one launch
/// ([`mc::gemm_id_q8_swiglu`]), returned as the down GEMM-id's input (Q8_1 of `silu(g)·u`, the
/// bucketed row order of `inp`); `None` where it does not apply (then [`gemm_id_pair`] +
/// [`gemm_id_swiglu_dev`]).
pub fn gemm_id_swiglu_pair(
    up: &DeviceBank,
    gate: &DeviceBank,
    inp: &GemmIdInput,
    b: &DeviceBuckets,
) -> Result<Option<GemmIdInput>> {
    let (n, k) = inp.x.nk();
    if !portable(&inp.client)
        || !mc::int8_on(&inp.client)
        || k % 32 != 0
        || k != up.cols
        || unfused("moe_gather")
    {
        return Ok(None);
    }
    let (q, xrows) = match &inp.x {
        GemmX::Cube { x, xrows, .. } => {
            (mc::quant_q8(x, None, x.meta.shape()[0], k)?, xrows.clone())
        }
        GemmX::CubeQ8 { x, xrows, .. } => (x.clone(), xrows.clone()),
        GemmX::Msl(_) => return Ok(None),
    };
    let f = up.rows;
    let Some(mid) = mc::gemm_id_q8_swiglu(
        &gate.bank_ref()?,
        &up.bank_ref()?,
        &q,
        xrows.as_ref(),
        &inp.tab,
        n,
        inp.n_active,
        inp.typical,
    )?
    else {
        return Ok(None);
    };
    let typical = (2 * n).div_ceil(b.n_expert);
    let x = GemmX::CubeQ8 {
        x: mc::quant_q8(&mid, None, n, f)?,
        xrows: None,
        n,
        k: f,
    };
    Ok(Some(GemmIdInput {
        x,
        tab: b.tab.clone(),
        n_active: b.n_expert,
        max_count: b.max_count,
        typical,
        client: inp.client.clone(),
        device: inp.device.clone(),
    }))
}
fn gemm_id_launch(
    w: &DeviceBank,
    w2: Option<&DeviceBank>,
    inp: &GemmIdInput,
) -> Result<Vec<Tensor<2>>> {
    let (n, k) = inp.x.nk();
    if k != w.cols || w2.is_some_and(|b| b.cols != k || b.rows != w.rows) {
        return Err(Error::InvalidInput(format!(
            "moe gemm_id: input {n}x{k}, bank {w:?}"
        )));
    }
    match &inp.x {
        GemmX::Msl(_) => {}
        GemmX::Cube { x, xrows, .. } if mc::int8_on(&inp.client) && k % 32 == 0 => {
            let nx = x.meta.shape()[0];
            let q = mc::quant_q8(x, None, nx, k)?;
            let mut outs = Vec::new();
            for b in std::iter::once(w).chain(w2) {
                let o = mc::gemm_id_q8(
                    &b.bank_ref()?,
                    &q,
                    xrows.as_ref(),
                    &inp.tab,
                    n,
                    inp.n_active,
                    inp.typical,
                )?;
                outs.push(Tensor::<2>::from_primitive::<CubeBackend>(o));
            }
            return Ok(outs);
        }
        GemmX::CubeQ8 { x, xrows, .. } => {
            let mut outs = Vec::new();
            for b in std::iter::once(w).chain(w2) {
                let o = mc::gemm_id_q8(
                    &b.bank_ref()?,
                    x,
                    xrows.as_ref(),
                    &inp.tab,
                    n,
                    inp.n_active,
                    inp.typical,
                )?;
                outs.push(Tensor::<2>::from_primitive::<CubeBackend>(o));
            }
            return Ok(outs);
        }
        GemmX::Cube { x, xrows, .. } => {
            let mut outs = Vec::new();
            for b in std::iter::once(w).chain(w2) {
                let o = mc::gemm_id(
                    &b.bank_ref()?,
                    x,
                    xrows.as_ref(),
                    &inp.tab,
                    n,
                    inp.n_active,
                    inp.max_count,
                    inp.typical,
                )?;
                outs.push(Tensor::<2>::from_primitive::<CubeBackend>(o));
            }
            return Ok(outs);
        }
    }
    let nout = if w2.is_some() { 2 } else { 1 };
    let shapes: Vec<burn::tensor::Shape> = (0..nout).map(|_| [n, w.rows].into()).collect();
    let outs =
        konyok_backend::kernel_outputs(inp.client.clone(), inp.device.clone(), &shapes, DType::F32);
    let os: Vec<&CubeTensor> = outs.iter().collect();
    gemm_into(w, w2, inp, &os)?;
    Ok(outs
        .into_iter()
        .map(Tensor::<2>::from_primitive::<CubeBackend>)
        .collect())
}
const COMBINE_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void konyok_moe_combine(
    device const float* y [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* sh [[buffer(2)]],
    device const float* g [[buffer(3)]],
    device float* out [[buffer(4)]],
    device const ulong* info [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    const int E = (int)info[0];
    const int k = (int)info[1];
    const bool has_sh = info[2] != 0;
    const ulong t = tg.y;
    const int i = (int)tg.x * 256 + tid;
    if (i >= E) { return; }
    device const float* yt = y + t * (ulong)k * (ulong)E;
    device const float* wt = w + t * (ulong)k;
    float acc = yt[i] * wt[0];
    for (int s = 1; s < k; s++) { acc += yt[(ulong)s * E + i] * wt[s]; }
    if (has_sh) {
        const float gs = 1.0f / (1.0f + exp(-g[t]));
        acc += sh[t * (ulong)E + i] * gs;
    }
    out[t * (ulong)E + i] = acc;
}
"#;
/// `out[t] = Σ_s w[t,s]·y[t·k+s] (+ sigmoid(g[t])·sh[t])`; `y [T·k, E]`, `w [T, k]`, `sh [T, E]`,
/// `g [T, 1]`.
/// The shared body of [`combine`] and [`combine_gathered`]: the dims check, the contiguous f32
/// conversions and the portable `mc::combine` or MSL launch — `inverse` Some selects the gathered
/// kernel, None the plain one.
fn combine_run(
    y: &Tensor<2>,
    inverse: Option<&Tensor<1, Int>>,
    w: &Tensor<2>,
    shared: Option<(&Tensor<2>, &Tensor<2>)>,
) -> Result<Tensor<2>> {
    let [t, k] = w.dims();
    let [z, e] = y.dims();
    if z != t * k
        || inverse.is_some_and(|inverse| inverse.dims() != [z])
        || shared.is_some_and(|(s, g)| s.dims() != [t, e] || g.dims() != [t, 1])
    {
        return Err(Error::InvalidInput(format!(
            "moe combine: y {z}x{e}, w {t}x{k}"
        )));
    }
    let c = |x: &Tensor<2>| -> Result<CubeTensor> {
        Ok(into_contiguous(to_cube_f(x.clone(), "moe combine")?))
    };
    let yt = c(y)?;
    let wt = c(w)?;
    let it: Option<CubeTensor> = match inverse {
        Some(inverse) => Some(into_contiguous(to_cube(inverse.clone(), "moe inv")?)),
        None => None,
    };
    let (st, gt) = match shared {
        Some((s, g)) => (Some(c(s)?), Some(c(g)?)),
        None => (None, None),
    };
    let client = yt.client.clone();
    if portable(&client) {
        let out = mc::combine(&yt, it.as_ref(), &wt, st.as_ref().zip(gt.as_ref()), t, k, e)?;
        return Ok(Tensor::<2>::from_primitive::<CubeBackend>(out));
    }
    let out =
        konyok_backend::kernel_output(client.clone(), yt.device.clone(), [t, e].into(), DType::F32);
    let sh = shared.map(|_| [st.as_ref().unwrap_or(&yt), gt.as_ref().unwrap_or(&wt)]);
    match it.as_ref() {
        Some(inverse) => combine_gathered_into([&yt, inverse, &wt], sh, [t, k, e], &out)?,
        None => combine_into([&yt, &wt], sh, [t, k, e], &out)?,
    }
    Ok(Tensor::<2>::from_primitive::<CubeBackend>(out))
}
pub fn combine(
    y: &Tensor<2>,
    w: &Tensor<2>,
    shared: Option<(&Tensor<2>, &Tensor<2>)>,
) -> Result<Tensor<2>> {
    combine_run(y, None, w, shared)
}
/// The shared expert's down projection for [`down_combine`]: its device words, format and the
/// SwiGLU output it reads (`[T, cols]`) and the gate logit (`[T, 1]`).
#[derive(Debug, Clone)]
pub struct SharedDown<'a> {
    pub weight: &'a crate::QWeight,
    pub mid: &'a Tensor<2>,
    pub gate: &'a Tensor<2>,
}
fn down_source(f: KqFmt, fs: Option<KqFmt>, nr: usize, nsg: usize) -> (String, String) {
    let entry = format!(
        "konyok_moe_down_s{nsg}r{nr}_{}{}",
        f.tag(),
        fs.map(|s| format!("_sh_{}", s.tag())).unwrap_or_default()
    );
    let shared = match fs {
        Some(s) => format!(
            "    {{\n        mv_{t}<{nr}>(ws, info[6], rows, r0, smid + t * info[5], (int)info[5], tiisg, res);\n        const float gs = 1.0f / (1.0f + exp(-g[t]));\n        for (int r = 0; r < {nr}; r++) {{ acc[r] += res[r] * gs; }}\n    }}\n",
            t = s.tag()
        ),
        None => String::new(),
    };
    let common = super::kq::gen_src();
    let src = format!(
        r#"{common}
[[max_total_threads_per_threadgroup({threads})]] [[kernel]] void {entry}(
    device const uchar* w [[buffer(0)]],
    device const float* mid [[buffer(1)]],
    device const int* ids [[buffer(2)]],
    device const float* wts [[buffer(3)]],
    device const uchar* ws [[buffer(4)]],
    device const float* smid [[buffer(5)]],
    device const float* g [[buffer(6)]],
    device float* out [[buffer(7)]],
    device const ulong* info [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]) {{
    const int K = (int)info[0];
    const int rows = (int)info[1];
    const int k = (int)info[4];
    const ulong t = tg.z;
    const int r0 = ((int)tg.x * {nsg} + (int)sgitg) * {nr};
    float acc[{nr}];
    float res[{nr}];
    for (int s = 0; s < k; s++) {{
        const ulong z = t * (ulong)k + s;
        const int e = ids[z];
        mv_{tag}<{nr}>(w + (ulong)e * info[3], info[2], rows, r0, mid + z * (ulong)K, K, tiisg, res);
        const float ww = wts[z];
        for (int r = 0; r < {nr}; r++) {{ acc[r] = s == 0 ? res[r] * ww : acc[r] + res[r] * ww; }}
    }}
{shared}    if (tiisg == 0) {{
        device float* o = out + t * (ulong)rows;
        for (int r = 0; r < {nr}; r++) {{ if (r0 + r < rows) {{ o[r0 + r] = acc[r]; }} }}
    }}
}}
"#,
        threads = 32 * nsg,
        tag = f.tag(),
    );
    (entry, src)
}
/// The shared expert's resolved format and uploaded words for [`down_combine`], or `None` when
/// there is no shared expert or its weight has no kernel here (the callers' `Ok(None)`): the
/// format must resolve, the device words must be uploaded, and the shape must match the bank.
/// The format-specific check (`mc::fmt_ok` or the block multiple) stays at each call site.
fn shared_down_words<'a>(
    shared: &'a Option<SharedDown<'a>>,
    down: &DeviceBank,
    t: usize,
) -> Result<Option<(KqFmt, Tensor<1, Int>, &'a SharedDown<'a>)>> {
    let Some(s) = shared.as_ref() else {
        return Ok(None);
    };
    let Some(fmt) = KqFmt::of(s.weight.format) else {
        return Ok(None);
    };
    let Some(words) = s.weight.device.clone() else {
        return Ok(None);
    };
    if s.weight.rows != down.rows || s.mid.dims() != [t, s.weight.cols] || s.gate.dims() != [t, 1] {
        return Ok(None);
    }
    Ok(Some((fmt, words, s)))
}
/// Decode: the routed experts' down GEMVs, weighted and summed per token, plus the gated shared
/// expert's down GEMV, in one launch: `out[t] = Σ_s w[t,s]·D[ids[t,s]]·mid[t·k+s] (+
/// sigmoid(g[t])·Ds·smid[t])` (`[T, rows]`). `None` when the shared weight has no kernel here.
pub fn down_combine(
    down: &DeviceBank,
    mid: &Tensor<2>,
    route: &Route,
    shared: Option<SharedDown<'_>>,
) -> Result<Option<Tensor<2>>> {
    let [t, k] = route.ids.dims();
    let [z, cols] = mid.dims();
    if z != t * k || cols != down.cols || unfused("moe_down") {
        return Ok(None);
    }
    let c = |x: &Tensor<2>, what: &str| -> Result<CubeTensor> {
        Ok(into_contiguous(to_cube_f(x.clone(), what)?))
    };
    let mt = c(mid, "moe down")?;
    let wt = c(&route.weights, "moe down")?;
    let client = mt.client.clone();
    let idt = ids_cube(&route.ids)?;
    if portable(&client) {
        let sh = match shared_down_words(&shared, down, t)? {
            Some((fmt, words, s)) => {
                if !mc::fmt_ok(fmt.id(), s.weight.cols) {
                    return Ok(None);
                }
                let rb = row_bytes(s.weight.format, s.weight.cols)?;
                let b = BankRef {
                    words: into_contiguous(to_cube(words, &s.weight.name)?),
                    fmt: fmt.id(),
                    rb,
                    stride: s.weight.rows * rb,
                    rows: s.weight.rows,
                    cols: s.weight.cols,
                };
                Some((b, c(s.mid, "moe down")?, c(s.gate, "moe down")?))
            }
            None => None,
        };
        let out = mc::gemv(
            &down.bank_ref()?,
            None,
            &mt,
            &idt,
            z,
            1,
            Some((&wt, k)),
            sh.as_ref().map(|(b, m, g)| (b, m, g)),
        )?;
        return Ok(Some(Tensor::<2>::from_primitive::<CubeBackend>(out)));
    }
    let out = konyok_backend::kernel_output(
        client.clone(),
        mt.device.clone(),
        [t, down.rows].into(),
        DType::F32,
    );
    let shared_owned = match shared_down_words(&shared, down, t)? {
        Some((fmt, words, s)) => {
            if !s.weight.cols.is_multiple_of(fmt.qk()) {
                return Ok(None);
            }
            let shared_rb = row_bytes(s.weight.format, s.weight.cols)?;
            Some((
                into_contiguous(to_cube(words, &s.weight.name)?),
                fmt,
                [s.weight.cols, shared_rb],
                [c(s.mid, "moe down")?, c(s.gate, "moe down")?],
            ))
        }
        None => None,
    };
    let shared_cube = shared_owned
        .as_ref()
        .map(|(words, fmt, dims, shared_mid_gate)| {
            (
                words,
                *fmt,
                *dims,
                [&shared_mid_gate[0], &shared_mid_gate[1]],
            )
        });
    down_into(down, [&mt, &idt, &wt], shared_cube, [t, k], &out)?;
    Ok(Some(Tensor::<2>::from_primitive::<CubeBackend>(out)))
}
pub const MAP_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void konyok_moe_map(
    device const int* ids [[buffer(0)]],
    device int* xrows [[buffer(1)]],
    device int* inv [[buffer(2)]],
    device uint* tab [[buffer(3)]],
    device const ulong* info [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sgi [[simdgroup_index_in_threadgroup]]) {
    const int Z = (int)info[0];
    const int k = (int)info[2];
    const int e = (int)tg.x;
    const int per = (Z + 255) / 256;
    const int z0 = min((int)tid * per, Z);
    const int z1 = min(z0 + per, Z);
    uint less = 0, eq = 0;
    for (int z = z0; z < z1; z++) { const int v = ids[z]; less += v < e ? 1u : 0u; eq += v == e ? 1u : 0u; }
    threadgroup uint sless[8];
    threadgroup uint seq[8];
    const uint eq_ex = simd_prefix_exclusive_sum(eq);
    const uint less_sg = simd_sum(less);
    const uint eq_sg = simd_sum(eq);
    if (lane == 0) { sless[sgi] = less_sg; seq[sgi] = eq_sg; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint start = 0, cnt = 0, before = 0;
    for (ushort j = 0; j < 8; j++) { start += sless[j]; cnt += seq[j]; before += j < sgi ? seq[j] : 0u; }
    if (tid == 0) { tab[3 * e] = (uint)e; tab[3 * e + 1] = start; tab[3 * e + 2] = cnt; }
    if (eq == 0) { return; }
    uint p = start + before + eq_ex;
    for (int z = z0; z < z1; z++) {
        if (ids[z] == e) { xrows[p] = z / k; inv[z] = (int)p; p++; }
    }
}
"#;
/// The expert grouping of a routing computed on the device (no read-back): for every expert e
/// (all of them; empty ones have count 0) `(e, start, count)`, the input row of each grouped
/// position and the grouped position of each slot row.
#[derive(Debug, Clone)]
pub struct DeviceBuckets {
    /// `[Z]`: the input row (`z / k`) of grouped position i.
    pub xrows: Tensor<1, Int>,
    /// `[Z]`: the grouped position of slot row z.
    pub inv: Tensor<1, Int>,
    tab: CubeTensor,
    n_expert: usize,
    /// Upper bound of any expert's count (tokens: an expert is picked once per token).
    max_count: usize,
}
/// [`DeviceBuckets`] of `route` over `n_expert` experts.
pub fn device_buckets(route: &Route, n_expert: usize) -> Result<DeviceBuckets> {
    let [t, k] = route.ids.dims();
    let z = t * k;
    if n_expert == 0 || n_expert > 1024 || z == 0 {
        return Err(Error::InvalidInput(format!(
            "moe map: {n_expert} experts, {z} rows"
        )));
    }
    let idt = ids_cube(&route.ids)?;
    let client = idt.client.clone();
    let wrap = Tensor::<1, Int>::from_primitive::<CubeBackend>;
    if portable(&client) {
        let (xrows, inv, tab) = mc::map(&idt, z, n_expert, k)?;
        return Ok(DeviceBuckets {
            xrows: wrap(xrows),
            inv: wrap(inv),
            tab,
            n_expert,
            max_count: t,
        });
    }
    let mut outs = konyok_backend::kernel_outputs(
        client.clone(),
        idt.device.clone(),
        &[[z].into(), [z].into(), [3 * n_expert].into()],
        DType::I32,
    );
    let tab = outs
        .pop()
        .ok_or_else(|| Error::Internal("moe map outputs".into()))?;
    let inv = outs
        .pop()
        .ok_or_else(|| Error::Internal("moe map outputs".into()))?;
    let xrows = outs
        .pop()
        .ok_or_else(|| Error::Internal("moe map outputs".into()))?;
    msl_only(&client, "konyok_moe_map")?;
    let kernel = MslKernel {
        name: "konyok_moe_map",
        entry: "konyok_moe_map".into(),
        source: MAP_SRC.into(),
        threads: 256,
    };
    client.launch(
        Box::new(kernel),
        CubeCount::Static(u32_of(n_expert, "experts")?, 1, 1),
        KernelArguments::new()
            .with_buffer(idt.handle.clone().binding())
            .with_buffer(xrows.handle.clone().binding())
            .with_buffer(inv.handle.clone().binding())
            .with_buffer(tab.handle.clone().binding())
            .with_info(MetadataBindingInfo::custom(vec![
                z as u64,
                n_expert as u64,
                k as u64,
            ])),
    );
    Ok(DeviceBuckets {
        xrows: wrap(xrows),
        inv: wrap(inv),
        tab,
        n_expert,
        max_count: t,
    })
}
/// [`gemm_id_prepare`] for [`DeviceBuckets`] (every expert a grid layer; empty ones exit).
pub fn gemm_id_prepare_dev(
    xg: &Tensor<2>,
    b: &DeviceBuckets,
    rows_hint: usize,
) -> Result<GemmIdInput> {
    let [n, k] = xg.dims();
    let x = if xg.dtype() == DType::F32 {
        xg.clone()
    } else {
        xg.clone().cast(DType::F32)
    };
    let xt = into_contiguous(to_cube_f(x, "moe gemm_id")?);
    let client = xt.client.clone();
    let xp = if portable(&client) {
        GemmX::Cube {
            x: xt.clone(),
            xrows: None,
            n,
            k,
        }
    } else {
        let mode = tensor_ops::mode_for_kq(rows_hint, k).unwrap_or(TopsMode::Half);
        GemmX::Msl(tensor_ops::prepare_x(&client, mode, &xt.handle, n, k)?)
    };
    let typical = (2 * n).div_ceil(b.n_expert);
    Ok(GemmIdInput {
        x: xp,
        tab: b.tab.clone(),
        n_active: b.n_expert,
        max_count: b.max_count,
        typical,
        client,
        device: xt.device.clone(),
    })
}
const GATHER_HALF_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void konyok_moe_gather_half(
    device const float4* x [[buffer(0)]],
    device const int* rows [[buffer(1)]],
    device half4* xa [[buffer(2)]],
    device const ulong* info [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    const uint k4 = (uint)info[0] / 4;
    const uint i = tg.y;
    const uint c = tg.x * 256 + tid;
    if (c >= k4) { return; }
    xa[(ulong)i * k4 + c] = half4(x[(ulong)rows[i] * k4 + c]);
}
"#;
const SWIGLU_HALF_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void konyok_moe_swiglu_half(
    device const float4* g [[buffer(0)]],
    device const float4* u [[buffer(1)]],
    device half4* xa [[buffer(2)]],
    device const ulong* info [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]], uint3 ng [[threadgroups_per_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    const ulong n4 = info[0] / 4;
    const ulong i = ((ulong)tg.y * ng.x + tg.x) * 256 + tid;
    if (i >= n4) { return; }
    const float4 gv = g[i];
    xa[i] = half4(gv / (1.0f + exp(-gv)) * u[i]);
}
"#;
/// Half mode only (`None` otherwise): the GEMM-id input of the rows `rows` of `x` (`[T, k]`)
/// gathered and converted to half in one pass (no f32 gathered copy).
pub fn gemm_id_gather_dev(
    x: &Tensor<2>,
    b: &DeviceBuckets,
    rows_hint: usize,
) -> Result<Option<GemmIdInput>> {
    let [_, k] = x.dims();
    let [z] = b.xrows.dims();
    if x.dtype() == DType::F32 && !unfused("moe_gather") {
        let xt = into_contiguous(to_cube_f(x.clone(), "moe gather")?);
        if portable(&xt.client) {
            let rows: CubeTensor = into_contiguous(to_cube(b.xrows.clone(), "moe rows")?);
            let typical = (2 * z).div_ceil(b.n_expert);
            let client = xt.client.clone();
            let device = xt.device.clone();
            let x = GemmX::Cube {
                x: xt,
                xrows: Some(rows),
                n: z,
                k,
            };
            return Ok(Some(GemmIdInput {
                x,
                tab: b.tab.clone(),
                n_active: b.n_expert,
                max_count: b.max_count,
                typical,
                client,
                device,
            }));
        }
    }
    if tensor_ops::mode_for_kq(rows_hint, k) != Some(TopsMode::Half)
        || !k.is_multiple_of(32)
        || unfused("moe_gather")
        || x.dtype() != DType::F32
    {
        return Ok(None);
    }
    let xt = into_contiguous(to_cube_f(x.clone(), "moe gather")?);
    let client = xt.client.clone();
    let rows: CubeTensor = into_contiguous(to_cube(b.xrows.clone(), "moe rows")?);
    let xa = client.empty(2 * z * k);
    gather_half_into(&xt, &rows, [z, k], &xa)?;
    let xp = GemmX::Msl(tensor_ops::prepared_half(&client, &xa, z, k)?);
    let typical = (2 * z).div_ceil(b.n_expert);
    Ok(Some(GemmIdInput {
        x: xp,
        tab: b.tab.clone(),
        n_active: b.n_expert,
        max_count: b.max_count,
        typical,
        client,
        device: xt.device.clone(),
    }))
}
/// Half mode only (`None` otherwise): `silu(gate) · up` converted to half as the next GEMM-id's
/// input (same bucketed row order).
pub fn gemm_id_swiglu_dev(
    gate: &Tensor<2>,
    up: &Tensor<2>,
    b: &DeviceBuckets,
    rows_hint: usize,
) -> Result<Option<GemmIdInput>> {
    let [z, f] = gate.dims();
    if up.dims() != [z, f] || unfused("moe_gather") {
        return Ok(None);
    }
    let gt = into_contiguous(to_cube_f(gate.clone(), "moe swiglu")?);
    let ut = into_contiguous(to_cube_f(up.clone(), "moe swiglu")?);
    let client = gt.client.clone();
    if portable(&client) {
        let typical = (2 * z).div_ceil(b.n_expert);
        let device = gt.device.clone();
        let x = if mc::int8_on(&client) && f % 32 == 0 {
            GemmX::CubeQ8 {
                x: mc::quant_q8(&ut, Some(&gt), z, f)?,
                xrows: None,
                n: z,
                k: f,
            }
        } else {
            GemmX::Cube {
                x: mc::swiglu(&gt, &ut, z, f)?,
                xrows: None,
                n: z,
                k: f,
            }
        };
        return Ok(Some(GemmIdInput {
            x,
            tab: b.tab.clone(),
            n_active: b.n_expert,
            max_count: b.max_count,
            typical,
            client,
            device,
        }));
    }
    if tensor_ops::mode_for_kq(rows_hint, f) != Some(TopsMode::Half) || !f.is_multiple_of(32) {
        return Ok(None);
    }
    let n = z * f;
    let xa = client.empty(2 * n);
    swiglu_half_into([&gt, &ut], n, &xa)?;
    let xp = GemmX::Msl(tensor_ops::prepared_half(&client, &xa, z, f)?);
    let typical = (2 * z).div_ceil(b.n_expert);
    Ok(Some(GemmIdInput {
        x: xp,
        tab: b.tab.clone(),
        n_active: b.n_expert,
        max_count: b.max_count,
        typical,
        client,
        device: gt.device.clone(),
    }))
}
const COMBINE_G_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void konyok_moe_combine_g(
    device const float* y [[buffer(0)]],
    device const int* inv [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device const float* sh [[buffer(3)]],
    device const float* g [[buffer(4)]],
    device float* out [[buffer(5)]],
    device const ulong* info [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    const int E = (int)info[0];
    const int k = (int)info[1];
    const bool has_sh = info[2] != 0;
    const ulong t = tg.y;
    const int i = (int)tg.x * 256 + tid;
    if (i >= E) { return; }
    device const float* wt = w + t * (ulong)k;
    float acc = y[(ulong)inv[t * k] * E + i] * wt[0];
    for (int s = 1; s < k; s++) { acc += y[(ulong)inv[t * k + s] * E + i] * wt[s]; }
    if (has_sh) {
        const float gs = 1.0f / (1.0f + exp(-g[t]));
        acc += sh[t * (ulong)E + i] * gs;
    }
    out[t * (ulong)E + i] = acc;
}
"#;
/// [`combine`] reading the expert outputs in bucketed order (`yg [Z, E]`, slot row z at `inv[z]`).
pub fn combine_gathered(
    yg: &Tensor<2>,
    inv: &Tensor<1, Int>,
    w: &Tensor<2>,
    shared: Option<(&Tensor<2>, &Tensor<2>)>,
) -> Result<Tensor<2>> {
    combine_run(yg, Some(inv), w, shared)
}
/// Gated activation of the merged gate/up experts ([`gemv_id_glu_merged`], [`glu_merged_half_dev`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GluAct {
    /// `silu(g)·u`.
    Silu,
    /// `gelu_tanh(g)·u` (ggml `geglu`, `ggml_gelu_f32`'s formula).
    GeluTanh,
}
impl GluAct {
    fn msl(self, g: &str) -> String {
        match self {
            GluAct::Silu => format!("({g} / (1.0f + exp(-{g})))"),
            GluAct::GeluTanh => format!(
                "(0.5f * {g} * (1.0f + precise::tanh(0.7978845608f * {g} * (1.0f + 0.044715f * {g} * {g}))))"
            ),
        }
    }
    fn tag(self) -> &'static str {
        match self {
            GluAct::Silu => "silu",
            GluAct::GeluTanh => "gelu",
        }
    }
}
/// Decode GEMV over a merged gate/up bank (`[n_expert, 2·half, cols]`, each expert's gate rows
/// first): `out[z][r] = act(W[ids[z]][r]·x) · W[ids[z]][half + r]·x` for `r < half`, `x[z / xdiv]`
/// (`[T·k, half]`). One launch (llama.cpp's `ffn_gate_up_exps` + `geglu`).
pub fn gemv_id_glu_merged(
    w: &DeviceBank,
    x: &Tensor<2>,
    ids: &Tensor<2, Int>,
    xdiv: usize,
    act: GluAct,
) -> Result<Tensor<2>> {
    let [xr, cols] = x.dims();
    let [t, k] = ids.dims();
    let z = t * k;
    let half = w.rows / 2;
    if cols != w.cols || xdiv == 0 || xr * xdiv != z || !w.rows.is_multiple_of(2) || half == 0 {
        return Err(Error::InvalidInput(format!(
            "moe gemv_id_glu_merged: x {xr}x{cols}, ids {t}x{k}, xdiv {xdiv}, bank {w:?}"
        )));
    }
    let x = if x.dtype() == DType::F32 {
        x.clone()
    } else {
        x.clone().cast(DType::F32)
    };
    let xt = into_contiguous(to_cube_f(x, "moe gemv_id")?);
    let client = xt.client.clone();
    let idt: CubeTensor = into_contiguous(
        ids.clone()
            .try_into_primitive::<CubeBackend>()
            .map_err(|e| Error::InvalidInput(format!("moe ids: not a CubeCL tensor ({e:?})")))?,
    );
    if portable(&client) {
        let gu = mc::gemv(&w.bank_ref()?, None, &xt, &idt, z, xdiv, None, None)?;
        let gu = Tensor::<2>::from_primitive::<CubeBackend>(gu);
        let g = gu.clone().slice([0..z, 0..half]);
        let u = gu.slice([0..z, half..2 * half]);
        let g = match act {
            GluAct::Silu => burn::tensor::activation::silu(g),
            GluAct::GeluTanh => konyok_ops::tensor::gelu_tanh(g),
        };
        return Ok(g * u);
    }
    let out = konyok_backend::kernel_output(
        client.clone(),
        xt.device.clone(),
        [z, half].into(),
        DType::F32,
    );
    glu_merged_into(w, &xt, &idt, act, [z, xdiv], &out)?;
    Ok(Tensor::<2>::from_primitive::<CubeBackend>(out))
}
/// Half mode only (`None` otherwise): `act(gu[:, :half]) · gu[:, half:]` of a merged gate/up
/// GEMM-id output (`[Z, 2·half]`, bucketed order) converted to half as the next GEMM-id's input.
pub fn glu_merged_half_dev(
    gu: &Tensor<2>,
    b: &DeviceBuckets,
    rows_hint: usize,
    act: GluAct,
) -> Result<Option<GemmIdInput>> {
    let [z, f2] = gu.dims();
    let f = f2 / 2;
    if f2 % 2 != 0
        || tensor_ops::mode_for_kq(rows_hint, f) != Some(TopsMode::Half)
        || !f.is_multiple_of(32)
        || unfused("moe_gather")
    {
        return Ok(None);
    }
    let gt = into_contiguous(to_cube_f(gu.clone(), "moe glu")?);
    let client = gt.client.clone();
    if portable(&client) {
        return Ok(None);
    }
    let n = z * f;
    let xa = client.empty(2 * n);
    glu_half_into(&gt, act, [f, n], &xa)?;
    let xp = GemmX::Msl(tensor_ops::prepared_half(&client, &xa, z, f)?);
    let typical = (2 * z).div_ceil(b.n_expert);
    Ok(Some(GemmIdInput {
        x: xp,
        tab: b.tab.clone(),
        n_active: b.n_expert,
        max_count: b.max_count,
        typical,
        client,
        device: gt.device.clone(),
    }))
}
/// Tests: every value of the bank through the portable decoders (`[n_expert·rows·cols]`, row-major).
pub fn decode_probe(b: &DeviceBank) -> Result<Vec<f32>> {
    let w = b.cube()?;
    let out = mc::decode_units(&w, b.n_expert * b.rows * b.cols / 16, b.fmt.id())?;
    Tensor::<1>::from_primitive::<CubeBackend>(out)
        .into_data()
        .try_into_vec::<f32>()
        .map_err(|e| Error::Internal(format!("decode probe: {e:?}")))
}

/// M4-S7a, `q.moe_route`, a = `[tokens, e, k, norm_w, scale.to_bits()]` (grid x, then the info
/// words); moved from [`route`] `:226–266` (the `MslKernel` `:246` and `client.launch` `:247–259`).
/// `logits` contiguous f32 `[tokens, e]`; `outs = [ids, weights]` (`[tokens, k]`, I32 / F32, as
/// `:244–245` allocate them). The wrapper keeps its checks, the portable branch and the two
/// `kernel_output`s.
pub(crate) fn route_into(
    logits: &CubeTensor,
    [tokens, e, k]: [usize; 3],
    norm_w: bool,
    scale: f32,
    outs: [&CubeTensor; 2],
) -> Result<()> {
    let a: Vec<u32> = vec![
        tokens as u32,
        e as u32,
        k as u32,
        u32::from(norm_w),
        scale.to_bits(),
    ];
    let _t = konyok_backend::ltrace::scope("q.moe_route", &a);
    let client = logits.client.clone();
    let [ids, wts] = outs;
    msl_only(&client, "konyok_moe_route")?;
    let kernel = MslKernel {
        name: "konyok_moe_route",
        entry: "konyok_moe_route".into(),
        source: ROUTE_SRC.into(),
        threads: 32,
    };
    client.launch(
        Box::new(kernel),
        CubeCount::Static(u32_of(tokens, "tokens")?, 1, 1),
        KernelArguments::new()
            .with_buffer(logits.handle.clone().binding())
            .with_buffer(ids.handle.clone().binding())
            .with_buffer(wts.handle.clone().binding())
            .with_info(MetadataBindingInfo::custom(vec![
                e as u64,
                k as u64,
                u64::from(norm_w),
                u64::from(scale.to_bits()),
            ])),
    );
    Ok(())
}
/// M4-S7b, `q.moe_gemv`, a = `[w.fmt.id(), has_gate, gate fmt id (0 without), nr, nsg, z,
/// cols, rows, rb, stride, xdiv, gate rb (0), gate stride (0)]` (the source's `f, fg, nr, nsg`,
/// grid z, then `info`); moved from [`gemv_id`] `:315–358` (`nsg` / `nr` `:334–338`, source
/// `:339`, `info` + args `:341–350`, `MslKernel` + launch `:351–356`). `x` contiguous f32
/// `[z / xdiv, cols]`, `ids` contiguous I32 `[T, k]` (`z = T·k`), `out` `[z, w.rows]` F32. The
/// wrapper keeps the checks `:316–323`, the cast, the portable branch `:330–333` and the
/// `kernel_output` `:340`.
pub(crate) fn gemv_into(
    w: &DeviceBank,
    gate: Option<&DeviceBank>,
    x: &CubeTensor,
    ids: &CubeTensor,
    [z, xdiv]: [usize; 2],
    out: &CubeTensor,
) -> Result<()> {
    let nsg = gemv_nsg();
    let nr = match gate {
        Some(g) => w.fmt.nr().min(g.fmt.nr()),
        None => w.fmt.nr(),
    };
    let a = vec![
        w.fmt.id(),
        u32::from(gate.is_some()),
        gate.map_or(0, |g| g.fmt.id()),
        nr as u32,
        nsg as u32,
        z as u32,
        w.cols as u32,
        w.rows as u32,
        w.rb as u32,
        w.stride() as u32,
        xdiv as u32,
        gate.map_or(0, |g| g.rb as u32),
        gate.map_or(0, |g| g.stride() as u32),
    ];
    let _t = konyok_backend::ltrace::scope("q.moe_gemv", &a);
    let client = x.client.clone();
    let (entry, source) = gemv_id_source(w.fmt, gate.map(|g| g.fmt), nr, nsg);
    let mut info = vec![
        w.cols as u64,
        w.rows as u64,
        w.rb as u64,
        w.stride(),
        xdiv as u64,
    ];
    let mut args = KernelArguments::new().with_buffer(w.cube()?.handle.clone().binding());
    if let Some(g) = gate {
        info.extend([g.rb as u64, g.stride()]);
        args = args.with_buffer(g.cube()?.handle.clone().binding());
    }
    args = args
        .with_buffer(x.handle.clone().binding())
        .with_buffer(ids.handle.clone().binding())
        .with_buffer(out.handle.clone().binding());
    msl_only(&client, "konyok_moe_gemv")?;
    let kernel = MslKernel {
        name: "konyok_moe_gemv",
        entry,
        source,
        threads: u32_of(32 * nsg, "threads")?,
    };
    client.launch(
        Box::new(kernel),
        CubeCount::Static(
            u32_of(w.rows.div_ceil(nr * nsg), "row tiles")?,
            1,
            u32_of(z, "token slots")?,
        ),
        args.with_info(MetadataBindingInfo::custom(info)),
    );
    Ok(())
}
/// M4-S7c, `q.moe_gemm`, a = `[sg8, tile.ra, tile.rt, tile.sg, tile.ks, tile.db, xp.mode, w.fmt.id(),
/// pair, token_grid, k, n, rows, rb, stride, n_active]` (`sg8` picks [`gemm_id_source_sg8`]; grid
/// y / z follow from `rows / ra` and `pair · n_active`); moved from `gemm_id_launch` `:831–909`,
/// the MSL tail `:866–908` (sg8 / tile choice and `ks` halving `:867–874`, source `:875–880`,
/// args + info `:884–897`, `MslKernel` + launch `:898–907`). `inp.x` must be `GemmX::Msl` (else
/// `Err(Error::Internal)`); `outs` = 1 output (`w2: None`) or 2 (`[n, rows]` F32 each, `outs[0]`
/// for `w`). The wrapper keeps the check `:832–835`, the three portable arms `:836–865` and
/// `kernel_outputs` `:881–883`.
pub(crate) fn gemm_into(
    w: &DeviceBank,
    w2: Option<&DeviceBank>,
    inp: &GemmIdInput,
    outs: &[&CubeTensor],
) -> Result<()> {
    let (n, k) = inp.x.nk();
    let GemmX::Msl(xp) = &inp.x else {
        return Err(Error::Internal(
            "moe gemm: activations are not the prepared Msl form".into(),
        ));
    };
    let sg8 = super::kq::sg8_on(&inp.client);
    let mut tile = if sg8 {
        id_tile_sg8(inp.typical)
    } else {
        id_tile(w.rows, k, inp.typical)
    };
    while !k.is_multiple_of(tile.ks) {
        tile.ks /= 2;
    }
    if !tile.valid() || tile.ks < 16 {
        return Err(Error::InvalidInput(format!(
            "moe GEMM tile {tile:?} for k {k}"
        )));
    }
    let _t = konyok_backend::ltrace::scope(
        "q.moe_gemm",
        &[
            u32::from(sg8),
            tile.ra as u32,
            tile.rt as u32,
            tile.sg as u32,
            tile.ks as u32,
            u32::from(tile.db),
            xp.mode as u32,
            w.fmt.id(),
            u32::from(w2.is_some()),
            token_grid(inp, tile.rt) as u32,
            k as u32,
            n as u32,
            w.rows as u32,
            w.rb as u32,
            w.stride() as u32,
            inp.n_active as u32,
        ],
    );
    let (entry, source) = if sg8 {
        gemm_id_source_sg8(tile, xp.mode, w.fmt, w2.is_some()).ok_or_else(|| {
            Error::InvalidInput(format!("moe GEMM tile {tile:?}: no simdgroup 8x8 layout"))
        })?
    } else {
        gemm_id_source(tile, xp.mode, w.fmt, w2.is_some())
    };
    let nout = outs.len();
    let wc = w.cube()?;
    let wc2 = match w2 {
        Some(b) => b.cube()?,
        None => wc.clone(),
    };
    let args = KernelArguments::new()
        .with_buffer(wc.handle.clone().binding())
        .with_buffer(xp.xa.clone().binding())
        .with_buffer(xp.inv.clone().binding())
        .with_buffer(outs[0].handle.clone().binding())
        .with_buffer(inp.tab.handle.clone().binding())
        .with_buffer(wc2.handle.clone().binding())
        .with_buffer(outs[nout - 1].handle.clone().binding());
    let info = vec![
        k as u64,
        n as u64,
        w.rows as u64,
        w.rb as u64,
        w.stride(),
        inp.n_active as u64,
    ];
    msl_only(&inp.client, "konyok_moe_gemm")?;
    let kernel = MslKernel {
        name: "konyok_moe_gemm",
        entry,
        source,
        threads: u32_of(32 * tile.sg, "threads")?,
    };
    inp.client.launch(
        Box::new(kernel),
        CubeCount::Static(
            u32_of(token_grid(inp, tile.rt), "token tiles")?,
            u32_of(w.rows.div_ceil(tile.ra), "row tiles")?,
            u32_of(nout * inp.n_active, "experts")?,
        ),
        args.with_info(MetadataBindingInfo::custom(info)),
    );
    Ok(())
}
/// The MSL launch shared by [`combine_into`] and [`combine_gathered_into`]: the trace scope,
/// `msl_only`, the kernel, the grid `e / 256` × `t` and the info `e, k, has_shared`; `buffers`
/// are bound in order (each caller resolves the shared pair's fallback first).
fn launch_combine(
    trace: &'static str,
    name: &'static str,
    source: &str,
    buffers: &[&CubeTensor],
    [tokens, slots, experts]: [usize; 3],
    has_shared: bool,
) -> Result<()> {
    let _scope = konyok_backend::ltrace::scope(
        trace,
        &[
            experts as u32,
            tokens as u32,
            slots as u32,
            u32::from(has_shared),
        ],
    );
    let client = buffers[0].client.clone();
    msl_only(&client, name)?;
    let kernel = MslKernel {
        name,
        entry: name.into(),
        source: source.into(),
        threads: 256,
    };
    let mut args = KernelArguments::new();
    for buffer in buffers {
        args = args.with_buffer(buffer.handle.clone().binding());
    }
    client.launch(
        Box::new(kernel),
        CubeCount::Static(
            u32_of(experts.div_ceil(256), "width")?,
            u32_of(tokens, "tokens")?,
            1,
        ),
        args.with_info(MetadataBindingInfo::custom(vec![
            experts as u64,
            slots as u64,
            u64::from(has_shared),
        ])),
    );
    Ok(())
}
/// M4-S7d (two stubs), `q.moe_combine`, a = `[e, t, k, has_shared]` (grid `e / 256`, `t`; info
/// `e, k, has_sh`); moved from [`combine`] `:943–975` (`MslKernel` `:962`, launch `:963–973`).
/// `ins = [y, w]` contiguous f32 (`[t·k, e]`, `[t, k]`), `shared = (sh [t, e], g [t, 1])`, `out`
/// `[t, e]` F32; without `shared` bind `y` / `w` in its slots as `:968–969` do. The wrapper keeps
/// the checks, the portable branch and the `kernel_output` `:961`.
pub(crate) fn combine_into(
    ins: [&CubeTensor; 2],
    shared: Option<[&CubeTensor; 2]>,
    [t, k, e]: [usize; 3],
    out: &CubeTensor,
) -> Result<()> {
    let [yt, wt] = ins;
    let has_shared = shared.is_some();
    let [st, gt] = shared.unwrap_or([yt, wt]);
    launch_combine(
        "q.moe_combine",
        "konyok_moe_combine",
        COMBINE_SRC,
        &[yt, wt, st, gt, out],
        [t, k, e],
        has_shared,
    )
}
/// M4-S7d, `q.moe_combine_g`, a = `[e, t, k, has_shared]` (as [`combine_into`]); moved from
/// [`combine_gathered`] `:1376–1410` (`MslKernel` `:1396`, launch `:1397–1408`). `ins = [yg, inv,
/// w]` (`[z, e]` f32, `[z]` I32, `[t, k]` f32), `shared` and `out` as in [`combine_into`].
pub(crate) fn combine_gathered_into(
    ins: [&CubeTensor; 3],
    shared: Option<[&CubeTensor; 2]>,
    [t, k, e]: [usize; 3],
    out: &CubeTensor,
) -> Result<()> {
    let [yt, it, wt] = ins;
    let has_shared = shared.is_some();
    let [st, gt] = shared.unwrap_or([yt, wt]);
    launch_combine(
        "q.moe_combine_g",
        "konyok_moe_combine_g",
        COMBINE_G_SRC,
        &[yt, it, wt, st, gt, out],
        [t, k, e],
        has_shared,
    )
}
/// The shared expert of [`down_into`]: its device words (contiguous), format, `[cols, rb]`, and
/// `[smid [t, cols], gate [t, 1]]` (contiguous f32).
pub(crate) type SharedDownCube<'a> = (&'a CubeTensor, KqFmt, [usize; 2], [&'a CubeTensor; 2]);

/// M4-S7e, `q.moe_down`, a = `[down.fmt.id(), has_shared, shared fmt id (0 without), nr, nsg, t,
/// cols, rows, rb, stride, k, shared cols (0), shared rb (0)]` (the source's `f, fs, nr, nsg`,
/// grid z, then `info[0..7]`); moved from [`down_combine`] `:1044–1122`, the MSL tail `:1084–1121`
/// (`nsg` / `info` `:1084–1085`, the shared words / info[5..7] `:1093–1096`, `nr` + source
/// `:1099–1103`, args `:1105–1114`, `MslKernel` + launch `:1115–1120`). `ins = [mid [t·k, cols],
/// ids [t, k] I32, weights [t, k]]` contiguous; `out` `[t, down.rows]` F32. The wrapper keeps the
/// checks, the portable branch `:1059–1083`, the shared checks (its `return Ok(None)`s) and the
/// `kernel_output` `:1104`, and passes the shared tuple.
pub(crate) fn down_into(
    down: &DeviceBank,
    ins: [&CubeTensor; 3],
    shared: Option<SharedDownCube<'_>>,
    [t, k]: [usize; 2],
    out: &CubeTensor,
) -> Result<()> {
    let nsg = gemv_nsg();
    let mut info = vec![
        down.cols as u64,
        down.rows as u64,
        down.rb as u64,
        down.stride(),
        k as u64,
        0,
        0,
    ];
    let (fs, sw, sm, sg) = match shared {
        Some((words, fs, [scols, srb], [smid, sgate])) => {
            info[5] = scols as u64;
            info[6] = srb as u64;
            (Some(fs), Some(words), Some(smid), Some(sgate))
        }
        None => (None, None, None, None),
    };
    let nr = match fs {
        Some(s) => down.fmt.nr().min(s.nr()),
        None => down.fmt.nr(),
    };
    let (entry, source) = down_source(down.fmt, fs, nr, nsg);
    let client = out.client.clone();
    let dw = down.cube()?;
    let args = KernelArguments::new()
        .with_buffer(dw.handle.clone().binding())
        .with_buffer(ins[0].handle.clone().binding())
        .with_buffer(ins[1].handle.clone().binding())
        .with_buffer(ins[2].handle.clone().binding())
        .with_buffer(sw.unwrap_or(&dw).handle.clone().binding())
        .with_buffer(sm.unwrap_or(ins[0]).handle.clone().binding())
        .with_buffer(sg.unwrap_or(ins[2]).handle.clone().binding())
        .with_buffer(out.handle.clone().binding());
    msl_only(&client, "konyok_moe_down")?;
    let kernel = MslKernel {
        name: "konyok_moe_down",
        entry,
        source,
        threads: u32_of(32 * nsg, "threads")?,
    };
    client.launch(
        Box::new(kernel),
        CubeCount::Static(
            u32_of(down.rows.div_ceil(nr * nsg), "row tiles")?,
            1,
            u32_of(t, "tokens")?,
        ),
        args.with_info(MetadataBindingInfo::custom(info)),
    );
    Ok(())
}
/// M4-S7f, `q.moe_map`, a = `[z, n_expert, k]` (grid x = `n_expert`; info `z, n_expert, k`);
/// moved from [`device_buckets`] `:1181–1210` (`MslKernel` `:1198`, launch `:1199–1208`). `ids`
/// contiguous I32 `[t, k]` (`z = t·k`); `outs = [xrows [z], inv [z], tab [3·n_expert]]` I32 (the
/// `kernel_outputs` `:1194`). The wrapper keeps the checks, the portable branch and the
/// allocation.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn map_into(
    ids: &CubeTensor,
    [z, n_expert, k]: [usize; 3],
    outs: [&CubeTensor; 3],
) -> Result<()> {
    let client = ids.client.clone();
    let [xrows, inv, tab] = outs;
    msl_only(&client, "konyok_moe_map")?;
    let kernel = MslKernel {
        name: "konyok_moe_map",
        entry: "konyok_moe_map".into(),
        source: MAP_SRC.into(),
        threads: 256,
    };
    client.launch(
        Box::new(kernel),
        CubeCount::Static(u32_of(n_expert, "experts")?, 1, 1),
        KernelArguments::new()
            .with_buffer(ids.handle.clone().binding())
            .with_buffer(xrows.handle.clone().binding())
            .with_buffer(inv.handle.clone().binding())
            .with_buffer(tab.handle.clone().binding())
            .with_info(MetadataBindingInfo::custom(vec![
                z as u64,
                n_expert as u64,
                k as u64,
            ])),
    );
    Ok(())
}
/// M4-S7g (three stubs), `q.moe_gather_half`, a = `[k, z]` (grid `k / 4 / 256`, `z`; info `k`);
/// moved from [`gemm_id_gather_dev`] `:1267–1302` (`MslKernel` `:1289`, launch `:1290–1298`). `x`
/// contiguous f32 `[T, k]`, `rows` contiguous I32 `[z]`, `xa` the half buffer of `2·z·k` bytes
/// (`client.empty` `:1288`, kept in the wrapper with `prepared_half`).
pub(crate) fn gather_half_into(
    x: &CubeTensor,
    rows: &CubeTensor,
    [z, k]: [usize; 2],
    xa: &cubecl::server::Handle,
) -> Result<()> {
    let _t = konyok_backend::ltrace::scope("q.moe_gather_half", &[k as u32, z as u32]);
    let client = x.client.clone();
    msl_only(&client, "konyok_moe_gather_half")?;
    let kernel = MslKernel {
        name: "konyok_moe_gather_half",
        entry: "konyok_moe_gather_half".into(),
        source: GATHER_HALF_SRC.into(),
        threads: 256,
    };
    client.launch(
        Box::new(kernel),
        CubeCount::Static(
            u32_of((k / 4).div_ceil(256), "width")?,
            u32_of(z, "rows")?,
            1,
        ),
        KernelArguments::new()
            .with_buffer(x.handle.clone().binding())
            .with_buffer(rows.handle.clone().binding())
            .with_buffer(xa.clone().binding())
            .with_info(MetadataBindingInfo::custom(vec![k as u64])),
    );
    Ok(())
}
/// M4-S7g, `q.moe_swiglu_half`, a = `[n]` (`n = z·f`; grid `n / 4 / 256`; info `n`); moved from
/// [`gemm_id_swiglu_dev`] `:1306–1343` (`MslKernel` `:1330`, launch `:1331–1339`; [`grid`] splits what one dimension cannot hold). `ins = [gate,
/// up]` contiguous f32 `[z, f]`, `xa` `2·n` bytes (`client.empty` `:1329` stays in the wrapper).
pub(crate) fn swiglu_half_into(
    ins: [&CubeTensor; 2],
    n: usize,
    xa: &cubecl::server::Handle,
) -> Result<()> {
    let _t = konyok_backend::ltrace::scope("q.moe_swiglu_half", &[n as u32]);
    let [gt, ut] = ins;
    let client = gt.client.clone();
    msl_only(&client, "konyok_moe_swiglu_half")?;
    let kernel = MslKernel {
        name: "konyok_moe_swiglu_half",
        entry: "konyok_moe_swiglu_half".into(),
        source: SWIGLU_HALF_SRC.into(),
        threads: 256,
    };
    client.launch(
        Box::new(kernel),
        grid((n / 4).div_ceil(256))?,
        KernelArguments::new()
            .with_buffer(gt.handle.clone().binding())
            .with_buffer(ut.handle.clone().binding())
            .with_buffer(xa.clone().binding())
            .with_info(MetadataBindingInfo::custom(vec![n as u64])),
    );
    Ok(())
}
/// M4-S7g, `q.moe_glu_half` (new launcher id, no L row yet: M4-J0 confirms), a = `[act, f, n]`
/// (`act` as its discriminant, Silu 0 / GeluTanh 1; grid `n / 256`; info `f, n`); moved from
/// [`glu_merged_half_dev`] `:1508–1556` (entry + source `:1521–1543`, `MslKernel` `:1544`, launch
/// `:1545–1551`). `gu` contiguous f32 `[z, 2·f]`, `n = z·f`, `xa` `2·n` bytes (`client.empty`
/// `:1520` stays in the wrapper).
pub(crate) fn glu_half_into(
    gu: &CubeTensor,
    act: GluAct,
    [f, n]: [usize; 2],
    xa: &cubecl::server::Handle,
) -> Result<()> {
    let _t = konyok_backend::ltrace::scope("q.moe_glu_half", &[act as u32, f as u32, n as u32]);
    let client = gu.client.clone();
    let entry = format!("konyok_moe_glu_half_{}", act.tag());
    let a = act.msl("gv");
    let source = format!(
        r#"
#include <metal_stdlib>
using namespace metal;
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void {entry}(
    device const float* gu [[buffer(0)]],
    device half* xa [[buffer(1)]],
    device const ulong* info [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]], uint3 ng [[threadgroups_per_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {{
    const ulong f = info[0];
    const ulong n = info[1];
    const ulong i = ((ulong)tg.y * ng.x + tg.x) * 256 + tid;
    if (i >= n) {{ return; }}
    const ulong row = i / f;
    const ulong c = i - row * f;
    const float gv = gu[row * 2 * f + c];
    xa[i] = half({a} * gu[row * 2 * f + f + c]);
}}
"#
    );
    msl_only(&client, "konyok_moe_glu_half")?;
    let kernel = MslKernel {
        name: "konyok_moe_glu_half",
        entry,
        source,
        threads: 256,
    };
    client.launch(
        Box::new(kernel),
        grid(n.div_ceil(256))?,
        KernelArguments::new()
            .with_buffer(gu.handle.clone().binding())
            .with_buffer(xa.clone().binding())
            .with_info(MetadataBindingInfo::custom(vec![f as u64, n as u64])),
    );
    Ok(())
}
/// M4-S7h, `q.moe_glu`, a = `[act, w.fmt.id(), nr, nsg, z, cols, half, rb, stride, xdiv]` (`act`
/// as its discriminant; the source's `act, fmt, nr, nsg`, grid z, then `info`); moved from
/// [`gemv_id_glu_merged`] `:1439–1504` (`nsg` / `nr` / entry / source `:1455–1489`, `info` + args
/// `:1491–1496`, `MslKernel` + launch `:1497–1502`). `x` contiguous f32 `[z / xdiv, cols]`, `ids`
/// contiguous I32 `[T, k]`, `out` `[z, w.rows / 2]` F32. The wrapper keeps the checks
/// `:1440–1448`, the cast, `into_contiguous` and the `kernel_output` `:1490`.
pub(crate) fn glu_merged_into(
    w: &DeviceBank,
    x: &CubeTensor,
    ids: &CubeTensor,
    act: GluAct,
    [z, xdiv]: [usize; 2],
    out: &CubeTensor,
) -> Result<()> {
    let cols = x.meta.shape()[1];
    let half = w.rows / 2;
    let nr = w.fmt.nr();
    let nsg = gemv_nsg();
    let _t = konyok_backend::ltrace::scope(
        "q.moe_glu",
        &[
            act as u32,
            w.fmt.id(),
            nr as u32,
            nsg as u32,
            z as u32,
            cols as u32,
            half as u32,
            w.rb as u32,
            w.stride() as u32,
            xdiv as u32,
        ],
    );
    let client = x.client.clone();
    let tag = w.fmt.tag();
    let entry = format!("konyok_moe_glu_{}_s{nsg}r{nr}_{tag}", act.tag());
    let a = act.msl("gv");
    let common = super::kq::gen_src();
    let source = format!(
        r#"{common}
[[max_total_threads_per_threadgroup({threads})]] [[kernel]] void {entry}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const int* ids [[buffer(2)]],
    device float* out [[buffer(3)]],
    device const ulong* info [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]) {{
    const int K = (int)info[0];
    const int rows = (int)info[1];
    const ulong z = tg.z;
    const int e = ids[z];
    device const float* y = x + (z / info[4]) * (ulong)K;
    device float* o = out + z * (ulong)rows;
    const int r0 = ((int)tg.x * {nsg} + (int)sgitg) * {nr};
    device const uchar* wg = w + (ulong)e * info[3];
    device const uchar* wu = wg + (ulong)rows * info[2];
    float ru[{nr}];
    float rg[{nr}];
    mv_{tag}<{nr}>(wu, info[2], rows, r0, y, K, tiisg, ru);
    mv_{tag}<{nr}>(wg, info[2], rows, r0, y, K, tiisg, rg);
    if (tiisg == 0) {{ for (int r = 0; r < {nr}; r++) {{ if (r0 + r < rows) {{ const float gv = rg[r]; o[r0 + r] = {a} * ru[r]; }} }} }}
}}
"#,
        threads = 32 * nsg,
    );
    let info = vec![
        cols as u64,
        half as u64,
        w.rb as u64,
        w.stride(),
        xdiv as u64,
    ];
    let args = KernelArguments::new()
        .with_buffer(w.cube()?.handle.clone().binding())
        .with_buffer(x.handle.clone().binding())
        .with_buffer(ids.handle.clone().binding())
        .with_buffer(out.handle.clone().binding());
    msl_only(&client, "konyok_moe_glu")?;
    let kernel = MslKernel {
        name: "konyok_moe_glu",
        entry,
        source,
        threads: u32_of(32 * nsg, "threads")?,
    };
    client.launch(
        Box::new(kernel),
        CubeCount::Static(
            u32_of(half.div_ceil(nr * nsg), "row tiles")?,
            1,
            u32_of(z, "token slots")?,
        ),
        args.with_info(MetadataBindingInfo::custom(info)),
    );
    Ok(())
}
#[cfg(test)]
#[path = "moe_s7_tests.rs"]
mod s7_tests;

#[cfg(test)]
#[path = "moe_glu_portable_tests.rs"]
mod glu_portable_tests;
