// SPDX-License-Identifier: Apache-2.0

#![allow(missing_docs)]
#![allow(rustdoc::broken_intra_doc_links)]

//! `konyok-attn` — attention kernels, masks and rotary position embeddings.
//!
//! * [`AttentionKernel`] plugins ([`AttentionRegistry`]), chosen once at load time with
//!   [`konyok_ops::select`]:
//!   - `attn_reference` (`reference`): host, f64 accumulation, any mask; the oracle every other
//!     kernel is tested against (priority 0; does not claim `GgmlCpu`);
//!   - `attn_burn` ([`burn_sdpa`]): burn's `attention` op (any backend, differentiable — the Flex
//!     and training path; priority 10);
//!   - `attn_host` ([`host`]): exact-softmax GEMM attention over the visible keys of each query
//!     block, rayon-parallel over heads × blocks, on the plain Flex device (delegates to `attn_burn`
//!     on every other device and under autodiff; priority 20);
//!   - `attn_ggml_cpu` ([`ggml_cpu`]): llama.cpp-hh's CPU flash attention bit-for-bit where ggml's
//!     own order is deterministic (Q→F16 dot path for short batches, the tiled F32 path for ≥ 64
//!     queries, split-KV decode); the only kernel that reproduces `GgmlCpu`;
//!   - `attn_flash_cube` (`cube`, only with a CubeCL runtime): flash-style online-softmax prefill and
//!     split-K decode that reads paged KV in place (priority 50).
//! * [`mask`]: [`MaskSpec`] semantics (causal with a cached-prefix offset, HF ModernBERT
//!   bidirectional sliding window, key padding), shared by every kernel.
//! * [`rope`]: NeoX / normal / multi-section (mrope, imrope) RoPE with partial rotary dims, in
//!   ggml's or HF's frequency convention.
//!
//! Shapes: `q [batch, n_head, seq_q, head_dim]`, `k`/`v [batch, n_head_kv, seq_k, head_dim]`,
//! output `[batch, n_head, seq_q, head_dim]`. GQA: query head `h` reads KV head `h / (n_head /
//! n_head_kv)` (llama.cpp's `iq2 / rk2`, HF's `repeat_kv`). Query `i` sits at absolute position
//! `q_offset + i`, key `j` at position `j`. Every entry point validates shapes and returns `Err`
//! before any burn call (burn panics on mismatches).

pub mod burn_sdpa;
pub mod ggml_cpu;
pub mod host;
pub mod host_slices;
pub mod knobs;
pub mod mask;
pub mod reference;
pub mod rope;
pub mod split_plan;

konyok_core::plugin_anchor!();

konyok_backend::with_cube! {
    /// Device launchers (konyok M4 template T-L), one file each, found by `build.rs`.
    mod dev {
        include!(concat!(env!("OUT_DIR"), "/dev.rs"));
    }
    /// Keep-or-kill cases (konyok M4 template T-KK), one file each, found by `build.rs`.
    mod kk {
        include!(concat!(env!("OUT_DIR"), "/kk.rs"));
    }
}

konyok_backend::with_cube! {
    pub mod cube;
    mod msl_fa;
    mod msl_fa_tile;
    mod msl_fa_wide;
    mod msl_fa_mma;
    mod msl_fa_dec;
    /// Force the Metal 4 tensor-op prefill flash attention on or off on this thread.
    pub use msl_fa_mma::with_mma as with_fa_mma;
    /// Force the MSL decode kernel on or off on this thread (A/B, benches).
    pub use msl_fa_dec::with_dec as with_fa_dec;
    /// Force the tiled prefill flash attention on or off on this thread (A/B, benches).
    pub use msl_fa_tile::with_tile as with_fa_tile;
    /// llama.cpp's quantised-KV Walsh-Hadamard rotation (+ q8_0 rounding) in one launch; `None`
    /// off Metal (see `cube::kv_rotate_q8`).
    pub use cube::kv_rotate_q8;
}

konyok_backend::without_cube! {
    /// No CubeCL runtime in this build: always `None` (the caller composes from tensor ops).
    pub fn kv_rotate_q8<const D: usize>(_x: Tensor<D>, _n: usize, _quant: bool, _back: bool) -> Option<Tensor<D>> {
        None
    }
}

pub use mask::MaskSpec;

use burn::tensor::{Int, Tensor, TensorData};
use konyok_core::{Error, Result, declare_registry, register};
use konyok_ops::kernel::{KernelCtx, KernelPlugin};
use serde::{Deserialize, Serialize};

/// Static attention shape parameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AttnParams {
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    /// Softmax scale (usually `1/sqrt(head_dim)`).
    pub scale: f32,
}

impl AttnParams {
    /// Query heads per KV head.
    pub fn group(&self) -> usize {
        self.n_head / self.n_head_kv.max(1)
    }
}

/// Inputs in `[batch, heads, seq, head_dim]` layout (dense KV).
#[derive(Debug, Clone)]
pub struct AttnInputs {
    pub q: Tensor<4>,
    pub k: Tensor<4>,
    pub v: Tensor<4>,
    /// Number of KV positions preceding the first query (cached prefix), for causal masking.
    pub q_offset: usize,
}

/// One sequence's KV stored in pages (the layout of `konyok_graph::PagedView`, which converts into
/// this; L1 cannot name L3 types): page `p` of the pool holds tokens `[p_idx·page_tokens, …)` of
/// the sequence where `block_table[p_idx] = p`.
#[derive(Debug, Clone)]
pub struct PagedKv {
    pub page_tokens: usize,
    /// Tokens stored for this sequence (the last page may be partial).
    pub len: usize,
    pub block_table: Vec<u32>,
    /// `[n_pages_in_pool, n_head_kv, page_tokens, head_dim]`, f32 values (F16-rounded when the
    /// cache stores F16).
    pub k_pool: Tensor<4>,
    pub v_pool: Tensor<4>,
    /// `block_table` on the device (`konyok_graph::PagedView::device_table`): `[capacity]` i32 whose
    /// first `ceil(len / page_tokens)` entries are the table. Kernels that read the table on the
    /// device take this buffer as is (no upload; the same buffer every step) when it is `Some`.
    pub device_table: Option<Tensor<1, Int>>,
}

impl PagedKv {
    /// Validate the table against the pool and the head shape.
    pub fn validate(&self, n_head_kv: usize, head_dim: usize) -> Result<()> {
        let [n_pages, hkv, pt, d] = self.k_pool.dims();
        if self.v_pool.dims() != [n_pages, hkv, pt, d] {
            return Err(Error::InvalidInput(format!(
                "paged kv: k pool {:?} vs v pool {:?}",
                self.k_pool.dims(),
                self.v_pool.dims()
            )));
        }
        if hkv != n_head_kv || d != head_dim || pt != self.page_tokens || pt == 0 {
            return Err(Error::InvalidInput(format!(
                "paged kv: pool {:?} for {n_head_kv} kv heads × {head_dim}, {} tokens per page",
                self.k_pool.dims(),
                self.page_tokens
            )));
        }
        let need = self.len.div_ceil(pt);
        if self.block_table.len() < need || self.len == 0 {
            return Err(Error::InvalidInput(format!(
                "paged kv: {} tokens need {need} pages, block table has {}",
                self.len,
                self.block_table.len()
            )));
        }
        if let Some(&bad) = self.block_table[..need]
            .iter()
            .find(|&&p| p as usize >= n_pages)
        {
            return Err(Error::InvalidInput(format!(
                "paged kv: page {bad} outside the pool of {n_pages}"
            )));
        }
        Ok(())
    }

    /// Gather the sequence's K and V into dense `[1, n_head_kv, len, head_dim]` tensors (O(len);
    /// the default `forward_paged` path; flash kernels read the pages in place).
    pub fn gather(&self) -> Result<(Tensor<4>, Tensor<4>)> {
        let [_, hkv, pt, d] = self.k_pool.dims();
        let need = self.len.div_ceil(pt);
        let idx: Vec<i32> = self.block_table[..need].iter().map(|&p| p as i32).collect();
        let idx = Tensor::<1, Int>::from_data(TensorData::new(idx, [need]), &self.k_pool.device());
        let take = |pool: &Tensor<4>| {
            pool.clone()
                .select(0, idx.clone())
                .swap_dims(0, 1)
                .reshape([1, hkv, need * pt, d])
                .narrow(2, 0, self.len)
                .cast(burn::tensor::DType::F32)
        };
        Ok((take(&self.k_pool), take(&self.v_pool)))
    }
}

/// Checked shapes of one attention call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttnShape {
    pub batch: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub seq_q: usize,
    pub seq_k: usize,
    pub head_dim: usize,
    pub q_offset: usize,
}

/// Validate parameters, mask and tensor shapes (`q`, `k`, `v` dims) before any burn call.
pub fn validate(
    params: &AttnParams,
    mask: &MaskSpec,
    q: [usize; 4],
    k: [usize; 4],
    v: [usize; 4],
    q_offset: usize,
) -> Result<AttnShape> {
    let [b, hq, sq, d] = q;
    let bad = |msg: String| Err(Error::InvalidInput(format!("attention: {msg}")));
    if params.n_head == 0
        || params.n_head_kv == 0
        || !params.n_head.is_multiple_of(params.n_head_kv)
        || params.head_dim == 0
        || !params.scale.is_finite()
    {
        return bad(format!("bad params {params:?}"));
    }
    if hq != params.n_head || d != params.head_dim || b == 0 || sq == 0 {
        return bad(format!("q {q:?} does not match {params:?}"));
    }
    if k != v || k[0] != b || k[1] != params.n_head_kv || k[3] != d || k[2] == 0 {
        return bad(format!(
            "k {k:?} / v {v:?} do not match q {q:?} and {params:?}"
        ));
    }
    let sk = k[2];
    if mask.causal && q_offset + sq > sk {
        return bad(format!(
            "causal queries at positions {q_offset}..{} but only {sk} keys",
            q_offset + sq
        ));
    }
    if let Some(l) = &mask.key_lengths
        && (l.len() != b || l.iter().any(|&n| n > sk))
    {
        return bad(format!("key_lengths {l:?} for batch {b} and {sk} keys"));
    }
    if mask.sliding_window == Some(0) {
        return bad("sliding window 0".into());
    }
    Ok(AttnShape {
        batch: b,
        n_head: hq,
        n_head_kv: k[1],
        seq_q: sq,
        seq_k: sk,
        head_dim: d,
        q_offset,
    })
}

/// Length check of host slices against a validated shape (host kernels index them directly).
pub fn check_host_lens(shape: &AttnShape, q: &[f32], k: &[f32], v: &[f32]) -> Result<()> {
    let nq = shape.batch * shape.n_head * shape.seq_q * shape.head_dim;
    let nk = shape.batch * shape.n_head_kv * shape.seq_k * shape.head_dim;
    if q.len() != nq || k.len() != nk || v.len() != nk {
        return Err(Error::InvalidInput(format!(
            "attention: host buffers q {} / k {} / v {} for {shape:?} (want {nq} / {nk})",
            q.len(),
            k.len(),
            v.len()
        )));
    }
    if shape.n_head_kv == 0 || !shape.n_head.is_multiple_of(shape.n_head_kv) || shape.head_dim == 0
    {
        return Err(Error::InvalidInput(format!(
            "attention: bad shape {shape:?}"
        )));
    }
    Ok(())
}

/// [`validate`] for dense inputs.
pub fn validate_inputs(
    params: &AttnParams,
    mask: &MaskSpec,
    inputs: &AttnInputs,
) -> Result<AttnShape> {
    validate(
        params,
        mask,
        inputs.q.dims(),
        inputs.k.dims(),
        inputs.v.dims(),
        inputs.q_offset,
    )
}

/// [`validate`] for paged KV (batch 1).
pub fn validate_paged(
    params: &AttnParams,
    mask: &MaskSpec,
    q: &Tensor<4>,
    kv: &PagedKv,
    q_offset: usize,
) -> Result<AttnShape> {
    kv.validate(params.n_head_kv, params.head_dim)?;
    let kd = [1, params.n_head_kv, kv.len, params.head_dim];
    if q.dims()[0] != 1 {
        return Err(Error::InvalidInput(format!(
            "attention: paged KV holds one sequence, q has batch {}",
            q.dims()[0]
        )));
    }
    validate(params, mask, q.dims(), kd, kd, q_offset)
}

/// One attention implementation.
pub trait AttentionKernel: KernelPlugin {
    /// Whether this kernel handles the shape/mask (in addition to `priority(ctx)`).
    fn supports(&self, params: &AttnParams, mask: &MaskSpec) -> bool;

    /// Whether the kernel itself skips keys no query of a block can see (so a caller need not cut a
    /// sliding-window row into blocks to save work). Default: no.
    fn skips_hidden_keys(&self) -> bool {
        false
    }

    /// Returns `[batch, n_head, seq_q, head_dim]`. GQA: `n_head % n_head_kv == 0`, kv head = h / group.
    fn forward(
        &self,
        params: &AttnParams,
        mask: &MaskSpec,
        inputs: AttnInputs,
        ctx: &KernelCtx,
    ) -> Result<Tensor<4>>;

    /// Attention over one sequence whose KV lives in pages. `q` is `[1, n_head, seq_q, head_dim]`.
    /// The default gathers the pages ([`PagedKv::gather`]) and calls [`forward`](Self::forward);
    /// flash kernels override it to read the pages in place.
    fn forward_paged(
        &self,
        params: &AttnParams,
        mask: &MaskSpec,
        q: Tensor<4>,
        kv: &PagedKv,
        q_offset: usize,
        ctx: &KernelCtx,
    ) -> Result<Tensor<4>> {
        validate_paged(params, mask, &q, kv, q_offset)?;
        let (k, v) = kv.gather()?;
        self.forward(params, mask, AttnInputs { q, k, v, q_offset }, ctx)
    }

    /// [`forward_paged`](Self::forward_paged) of ONE query with the gate and the Hadamard of
    /// [`GateHadamardEpilogue`] fused into its last kernel: `Some((gated, transformed))`, both
    /// `[1, n_head · head_dim]`, bit-identical to the attention output followed by
    /// `konyok_ops::tensor::gate_hadamard`; `None` (the default) where the kernel has no such path.
    #[allow(clippy::too_many_arguments)]
    fn forward_paged_gate_hadamard(
        &self,
        params: &AttnParams,
        mask: &MaskSpec,
        q: Tensor<4>,
        kv: &PagedKv,
        q_offset: usize,
        epi: &GateHadamardEpilogue,
        ctx: &KernelCtx,
    ) -> Result<Option<(Tensor<2>, Tensor<2>)>> {
        let _ = (params, mask, q, kv, q_offset, epi, ctx);
        Ok(None)
    }
}

/// The output side of a gated attention layer in decode, for
/// [`AttentionKernel::forward_paged_gate_hadamard`]: `gated = attn · sigmoid(gate)` with the gate
/// read in place (head `h`, dim `i` at `h · g_stride + g_off + i` of `gate`'s single row), then
/// the next matmul's Hadamard input transform (`signs`, the normalised FWHT over `block`s, no
/// permutation).
#[derive(Debug, Clone)]
pub struct GateHadamardEpilogue {
    /// `[1, n_head · g_stride]`.
    pub gate: Tensor<2>,
    pub g_stride: usize,
    pub g_off: usize,
    /// `[n_head · head_dim]`.
    pub signs: Option<Tensor<1>>,
    pub block: usize,
}

declare_registry!(
    /// Every compiled-in attention kernel.
    pub AttentionRegistry => dyn AttentionKernel
);

register!(AttentionRegistry, reference::ReferenceAttention);
register!(AttentionRegistry, burn_sdpa::BurnAttention);
register!(AttentionRegistry, ggml_cpu::GgmlCpuAttention);
register!(AttentionRegistry, host::HostAttention);

konyok_backend::with_cube! {
    register!(AttentionRegistry, cube::FlashCubeAttention);
}

#[cfg(test)]
pub(crate) mod testutil {
    use super::*;
    use burn::tensor::Device;

    pub fn dev() -> Device {
        konyok_backend::open(&"flex".parse().unwrap()).unwrap()
    }

    /// Deterministic pseudo-random values in [-1, 1).
    pub fn data(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 8) as f32 / (1u32 << 23) as f32 - 1.0
            })
            .collect()
    }

    pub fn t4(v: Vec<f32>, s: [usize; 4]) -> Tensor<4> {
        Tensor::from_data(TensorData::new(v, s), &dev())
    }
}

#[cfg(test)]
mod tests {
    use super::testutil::*;
    use super::*;

    fn params() -> AttnParams {
        AttnParams {
            n_head: 4,
            n_head_kv: 2,
            head_dim: 8,
            scale: 0.35,
        }
    }

    #[test]
    fn validation_rejects_bad_shapes() {
        let p = params();
        let m = MaskSpec::causal();
        assert!(validate(&p, &m, [1, 4, 3, 8], [1, 2, 5, 8], [1, 2, 5, 8], 2).is_ok());
        assert!(validate(&p, &m, [1, 3, 3, 8], [1, 2, 5, 8], [1, 2, 5, 8], 2).is_err());
        assert!(validate(&p, &m, [1, 4, 3, 7], [1, 2, 5, 7], [1, 2, 5, 7], 2).is_err());
        assert!(validate(&p, &m, [1, 4, 3, 8], [1, 2, 5, 8], [1, 2, 4, 8], 2).is_err());
        assert!(validate(&p, &m, [1, 4, 3, 8], [1, 2, 5, 8], [1, 2, 5, 8], 3).is_err());
        let mut kl = MaskSpec::bidirectional();
        kl.key_lengths = Some(vec![6]);
        assert!(validate(&p, &kl, [1, 4, 3, 8], [1, 2, 5, 8], [1, 2, 5, 8], 0).is_err());
        let gqa = AttnParams { n_head_kv: 3, ..p };
        assert!(validate(&gqa, &m, [1, 4, 3, 8], [1, 3, 5, 8], [1, 3, 5, 8], 0).is_err());
    }

    #[test]
    fn paged_gather_reassembles_the_sequence() {
        let pool: Vec<f32> = (0..3 * 2 * 4 * 2).map(|i| i as f32).collect();
        let kv = PagedKv {
            page_tokens: 4,
            len: 6,
            block_table: vec![2, 0],
            k_pool: t4(pool.clone(), [3, 2, 4, 2]),
            v_pool: t4(pool, [3, 2, 4, 2]),
            device_table: None,
        };
        kv.validate(2, 2).unwrap();
        let (k, _) = kv.gather().unwrap();
        assert_eq!(k.dims(), [1, 2, 6, 2]);
        let got = konyok_ops::tensor::to_host(k).unwrap();
        let at =
            |page: usize, h: usize, t: usize, d: usize| (((page * 2 + h) * 4 + t) * 2 + d) as f32;
        assert_eq!(got[0], at(2, 0, 0, 0));
        assert_eq!(got[4 * 2], at(0, 0, 0, 0));
        assert_eq!(got[6 * 2 + 1], at(2, 1, 0, 1));
        let bad = PagedKv {
            block_table: vec![2, 3],
            ..kv.clone()
        };
        assert!(bad.validate(2, 2).is_err());
        let short = PagedKv {
            block_table: vec![2],
            ..kv
        };
        assert!(short.validate(2, 2).is_err());
    }
}
