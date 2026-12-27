// SPDX-License-Identifier: Apache-2.0

//! `attn_host`: exact-softmax attention on the host for the plain Flex device (`F32` / `TorchF32`).
//!
//! Per `(batch, head, block of QB queries)` — the rayon tasks, so every core works even for one row
//! — it computes only the keys the block can see: the union `[lo, hi)` of its queries'
//! [`MaskSpec::key_range`]s (a ModernBERT local block of 64 queries reads 64 + 128 keys, not the
//! whole row; a causal block stops at its last query). Then, like torch's math SDPA:
//!
//! ```text
//! S = scale · Q_blk · K[lo..hi]ᵀ        (f32 GEMM, `konyok_ops::host::sgemm`)
//! P = softmax(S) per query over its own visible keys (others 0; no visible key → output 0)
//! O_blk = P · V[lo..hi]
//! ```
//!
//! The softmax is the two-pass exact one (max, `exp(s − max)` with the vectorised
//! `konyok_ops::host::exp_sub_sum` (≤ 2 ulp), f64 sum, `·(1/sum)`), so results equal
//! [`crate::reference`] to f32 GEMM rounding (tests below: 1e-5). Any other device — CubeCL runtimes
//! and the autodiff wrapper (Laya's head LoRA trains through attention) — is served by
//! [`BurnAttention`], which this kernel delegates to.

use crate::burn_sdpa::BurnAttention;
use crate::{AttentionKernel, AttnInputs, AttnParams, MaskSpec, check_host_lens, validate_inputs};
use burn::tensor::{Tensor, TensorData};
use konyok_core::{Error, Plugin, Result};
use konyok_ops::host::{MatRef, exp_sub_sum, sgemm};
use konyok_ops::kernel::{KernelCtx, KernelPlugin, PRIORITY_REFERENCE};
use konyok_ops::numerics::NumericsProfile;
use konyok_ops::tensor::to_host;
use rayon::prelude::*;

/// Queries per task.
pub const QB: usize = 64;

/// Host exact-softmax attention (see the module docs).
#[derive(Debug, Clone, Copy)]
pub struct HostAttention;

impl HostAttention {
    pub const ID: &'static str = "attn_host";
}

impl Plugin for HostAttention {
    fn id(&self) -> &'static str {
        Self::ID
    }
    fn description(&self) -> &'static str {
        "host exact-softmax attention: GEMM per (head, query block) over the visible keys only, \
         rayon-parallel (plain Flex; delegates to attn_burn elsewhere)"
    }
}

impl KernelPlugin for HostAttention {
    fn priority(&self, _ctx: &KernelCtx) -> Option<i32> {
        Some(PRIORITY_REFERENCE + 20)
    }
    fn reproduces(&self, profile: NumericsProfile) -> bool {
        profile != NumericsProfile::GgmlCpu
    }
}

impl AttentionKernel for HostAttention {
    fn supports(&self, _params: &AttnParams, _mask: &MaskSpec) -> bool {
        true
    }

    fn skips_hidden_keys(&self) -> bool {
        true
    }

    fn forward(
        &self,
        params: &AttnParams,
        mask: &MaskSpec,
        inputs: AttnInputs,
        ctx: &KernelCtx,
    ) -> Result<Tensor<4>> {
        let device = inputs.q.device();
        if !konyok_backend::is_flex(&device) {
            return BurnAttention.forward(params, mask, inputs, ctx);
        }
        let s = validate_inputs(params, mask, &inputs)?;
        let q = to_host(inputs.q)?;
        let k = to_host(inputs.k)?;
        let v = to_host(inputs.v)?;
        check_host_lens(&s, &q, &k, &v)?;
        let (sq, sk, d) = (s.seq_q, s.seq_k, s.head_dim);
        let mut out = vec![0.0f32; q.len()];
        for b in 0..s.batch {
            let view = |data, heads: usize, seq: usize| HeadView {
                data,
                base: b * heads * seq * d,
                head_stride: seq * d,
                row_stride: d,
            };
            let seq = HostSeq {
                q: view(&q, s.n_head, sq),
                k: view(&k, s.n_head_kv, sk),
                v: view(&v, s.n_head_kv, sk),
                seq_q: sq,
                seq_k: sk,
                q_offset: s.q_offset,
                batch_index: b,
            };
            let o = &mut out[b * s.n_head * sq * d..(b + 1) * s.n_head * sq * d];
            attention(params, mask, &seq, o, OutLayout::HeadMajor)?;
        }
        Ok(Tensor::from_data(
            TensorData::new(out, [s.batch, s.n_head, sq, d]),
            &device,
        ))
    }
}

/// Where head `h`'s row `i` of a host matrix lives: `data[base + h·head_stride + i·row_stride ..][..d]`.
#[derive(Debug, Clone, Copy)]
pub struct HeadView<'a> {
    pub data: &'a [f32],
    pub base: usize,
    pub head_stride: usize,
    pub row_stride: usize,
}

impl<'a> HeadView<'a> {
    /// Rows `r0..r0 + n` of head `h` as a `[n, d]` GEMM view (bounds checked by `sgemm`).
    fn rows(&self, h: usize, r0: usize, n: usize, d: usize) -> Result<MatRef<'a>> {
        let start = self.base + h * self.head_stride + r0 * self.row_stride;
        let data = self.data.get(start..).ok_or_else(|| {
            Error::InvalidInput(format!(
                "attention: head {h} row {r0} starts past a buffer of {}",
                self.data.len()
            ))
        })?;
        Ok(MatRef {
            data,
            rows: n,
            cols: d,
            rs: self.row_stride,
            cs: 1,
        })
    }
}

/// One sequence on the host: query / key / value views and the mask coordinates.
#[derive(Debug, Clone, Copy)]
pub struct HostSeq<'a> {
    pub q: HeadView<'a>,
    pub k: HeadView<'a>,
    pub v: HeadView<'a>,
    pub seq_q: usize,
    pub seq_k: usize,
    /// Absolute position of query 0 (keys sit at `0..seq_k`).
    pub q_offset: usize,
    /// The sequence's index for [`MaskSpec::key_lengths`].
    pub batch_index: usize,
}

/// Layout of [`attention`]'s output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutLayout {
    /// `[n_head, seq_q, head_dim]`.
    HeadMajor,
    /// `[seq_q, n_head · head_dim]` (token rows, heads concatenated: what an output projection reads).
    TokenMajor,
}

/// Attention of one host sequence into `out` (`n_head · seq_q · head_dim` values in `layout`),
/// parallel over (head, query block). GQA: query head `h` reads kv head `h / (n_head / n_head_kv)`.
pub fn attention(
    params: &AttnParams,
    mask: &MaskSpec,
    seq: &HostSeq<'_>,
    out: &mut [f32],
    layout: OutLayout,
) -> Result<()> {
    let (hq, d) = (params.n_head, params.head_dim);
    let (sq, sk) = (seq.seq_q, seq.seq_k);
    if params.n_head_kv == 0 || !hq.is_multiple_of(params.n_head_kv) || d == 0 {
        return Err(Error::InvalidInput(format!(
            "attention: bad params {params:?}"
        )));
    }
    if out.len() != hq * sq * d {
        return Err(Error::InvalidInput(format!(
            "attention: output of {} values for {hq} heads x {sq} queries x {d}",
            out.len()
        )));
    }
    if sq == 0 {
        return Ok(());
    }
    let group = hq / params.n_head_kv;
    let n_blocks = sq.div_ceil(QB);
    let one = |task: usize, o: &mut [f32]| -> Result<()> {
        let (h, blk) = (task / n_blocks, task % n_blocks);
        let i0 = blk * QB;
        let n = (sq - i0).min(QB);
        let ranges: Vec<(usize, usize)> = (i0..i0 + n)
            .map(|i| mask.key_range(seq.batch_index, seq.q_offset + i, sk))
            .collect();
        let kvh = h / group;
        block(
            seq.q.rows(h, i0, n, d)?,
            |lo, w| seq.k.rows(kvh, lo, w, d),
            |lo, w| seq.v.rows(kvh, lo, w, d),
            params.scale,
            &ranges,
            o,
        )
    };
    match layout {
        OutLayout::HeadMajor => {
            out.par_chunks_mut(sq * d)
                .enumerate()
                .try_for_each(|(h, o_head)| {
                    o_head
                        .par_chunks_mut(QB * d)
                        .enumerate()
                        .try_for_each(|(blk, o)| one(h * n_blocks + blk, o))
                })
        }
        OutLayout::TokenMajor => {
            let parts: Vec<Vec<f32>> = (0..hq * n_blocks)
                .into_par_iter()
                .map(|task| {
                    let i0 = (task % n_blocks) * QB;
                    let mut o = vec![0.0f32; (sq - i0).min(QB) * d];
                    one(task, &mut o).map(|()| o)
                })
                .collect::<Result<_>>()?;
            let width = hq * d;
            out.par_chunks_mut(width).enumerate().for_each(|(i, row)| {
                let (blk, r) = (i / QB, i % QB);
                for h in 0..hq {
                    let src = &parts[h * n_blocks + blk][r * d..(r + 1) * d];
                    row[h * d..(h + 1) * d].copy_from_slice(src);
                }
            });
            Ok(())
        }
    }
}

/// One query block: `q` `[n, d]`; `keys(lo, w)` / `values(lo, w)` the `[w, d]` views of keys
/// `lo..lo + w` of its kv head; `ranges[i]` the visible keys of query `i`; writes `o` `[n, d]`.
fn block<'a>(
    q: MatRef<'_>,
    keys: impl Fn(usize, usize) -> Result<MatRef<'a>>,
    values: impl Fn(usize, usize) -> Result<MatRef<'a>>,
    scale: f32,
    ranges: &[(usize, usize)],
    o: &mut [f32],
) -> Result<()> {
    let (n, d) = (q.rows, q.cols);
    let visible = ranges.iter().filter(|(lo, hi)| lo < hi);
    let lo = visible.clone().map(|r| r.0).min();
    let hi = visible.map(|r| r.1).max();
    let (Some(lo), Some(hi)) = (lo, hi) else {
        o.fill(0.0);
        return Ok(());
    };
    let w = hi - lo;
    let mut sc = vec![0.0f32; n * w];
    sgemm(q, keys(lo, w)?.t(), &mut sc, w, scale, false)?;
    for (row, &(rlo, rhi)) in sc.chunks_exact_mut(w).zip(ranges) {
        if rlo >= rhi {
            row.fill(0.0);
            continue;
        }
        let (a, b) = (rlo - lo, rhi - lo);
        row[..a].fill(0.0);
        row[b..].fill(0.0);
        let vis = &mut row[a..b];
        let max = vis.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum = exp_sub_sum(vis, max);
        let inv = (1.0 / sum) as f32;
        for x in vis.iter_mut() {
            *x *= inv;
        }
    }
    sgemm(
        MatRef::row_major(&sc, n, w),
        values(lo, w)?,
        o,
        d,
        1.0,
        false,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::ReferenceAttention;
    use crate::testutil::*;

    fn ctx() -> KernelCtx {
        KernelCtx {
            caps: Default::default(),
            numerics: NumericsProfile::TorchF32,
        }
    }

    /// Equal to the f64 reference for every mask kind, GQA, a cached-prefix offset, batches with key
    /// padding (including a sequence with no visible key), and rows longer than several blocks.
    #[test]
    fn matches_reference_on_every_mask() {
        let p = AttnParams {
            n_head: 6,
            n_head_kv: 2,
            head_dim: 16,
            scale: 0.25,
        };
        for (mask, b, sq, sk, off) in [
            (MaskSpec::causal(), 1, 5, 9, 4),
            (MaskSpec::causal(), 2, 150, 150, 0),
            (MaskSpec::bidirectional(), 1, 200, 200, 0),
            (MaskSpec::modernbert_local(32), 1, 300, 300, 0),
            (MaskSpec::modernbert_local(128), 1, 1030, 1030, 0),
            (
                MaskSpec::modernbert_local(4).with_key_lengths(vec![7, 3]),
                2,
                9,
                9,
                0,
            ),
            (
                MaskSpec::bidirectional().with_key_lengths(vec![0, 70]),
                2,
                70,
                70,
                0,
            ),
        ] {
            let inp = AttnInputs {
                q: t4(data(b * 6 * sq * 16, 1), [b, 6, sq, 16]),
                k: t4(data(b * 2 * sk * 16, 2), [b, 2, sk, 16]),
                v: t4(data(b * 2 * sk * 16, 3), [b, 2, sk, 16]),
                q_offset: off,
            };
            let want = to_host(
                ReferenceAttention
                    .forward(&p, &mask, inp.clone(), &ctx())
                    .unwrap(),
            )
            .unwrap();
            let got = to_host(HostAttention.forward(&p, &mask, inp, &ctx()).unwrap()).unwrap();
            assert_eq!(got.len(), want.len());
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 1e-5, "{mask:?} {sq}: {g} vs {w}");
            }
        }
    }

    /// The packed token-major entry point (`[q heads | k heads | v heads]` rows, GQA) equals the
    /// tensor path, and rejects a wrong output size.
    #[test]
    fn packed_token_major_equals_the_tensor_path() {
        let p = AttnParams {
            n_head: 4,
            n_head_kv: 2,
            head_dim: 8,
            scale: 0.3,
        };
        let (n, d, hq, hk) = (150, 8, 4, 2);
        let width = (hq + 2 * hk) * d;
        let packed = data(n * width, 7);
        let mask = MaskSpec::modernbert_local(16);
        let heads = |col: usize, nh: usize| -> Vec<f32> {
            let mut v = Vec::with_capacity(nh * n * d);
            for h in 0..nh {
                for i in 0..n {
                    let s = i * width + col + h * d;
                    v.extend_from_slice(&packed[s..s + d]);
                }
            }
            v
        };
        let inp = AttnInputs {
            q: t4(heads(0, hq), [1, hq, n, d]),
            k: t4(heads(hq * d, hk), [1, hk, n, d]),
            v: t4(heads((hq + hk) * d, hk), [1, hk, n, d]),
            q_offset: 0,
        };
        let want = to_host(HostAttention.forward(&p, &mask, inp, &ctx()).unwrap()).unwrap();
        let view = |col| HeadView {
            data: &packed,
            base: col,
            head_stride: d,
            row_stride: width,
        };
        let seq = HostSeq {
            q: view(0),
            k: view(hq * d),
            v: view((hq + hk) * d),
            seq_q: n,
            seq_k: n,
            q_offset: 0,
            batch_index: 0,
        };
        let mut got = vec![0.0; n * hq * d];
        attention(&p, &mask, &seq, &mut got, OutLayout::TokenMajor).unwrap();
        for h in 0..hq {
            for i in 0..n {
                for j in 0..d {
                    assert_eq!(got[i * hq * d + h * d + j], want[(h * n + i) * d + j]);
                }
            }
        }
        let mut short = vec![0.0; 5];
        assert!(attention(&p, &mask, &seq, &mut short, OutLayout::TokenMajor).is_err());
        let bad = HostSeq {
            seq_q: n + 1,
            seq_k: n + 1,
            ..seq
        };
        let mut o = vec![0.0; (n + 1) * hq * d];
        assert!(attention(&p, &mask, &bad, &mut o, OutLayout::TokenMajor).is_err());
    }

    #[test]
    fn is_selected_over_attn_burn_for_torch_f32() {
        let p = AttnParams {
            n_head: 2,
            n_head_kv: 2,
            head_dim: 8,
            scale: 0.35,
        };
        let candidates: Vec<&'static dyn AttentionKernel> = crate::AttentionRegistry::all()
            .into_iter()
            .filter(|k| k.supports(&p, &MaskSpec::bidirectional()))
            .collect();
        let k = konyok_ops::select(candidates, &ctx(), None).unwrap();
        assert_eq!(Plugin::id(k), HostAttention::ID);
    }
}
