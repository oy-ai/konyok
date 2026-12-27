// SPDX-License-Identifier: Apache-2.0

//! Self-attention over a varlen batch: the rows of one call are concatenated along tokens (`[T, ·]`,
//! row `r` = tokens `offsets[r]..offsets[r] + lens[r]`), every projection runs once over all `T`
//! tokens, and attention runs per row — so no padding is computed and no padding mask is needed
//! (the reference pads rows to the longest and masks keys; the padded positions never reach an
//! output it reads).
//!
//! Two exact work savers around the selected [`AttentionKernel`]:
//! * **windowed blocks**: under a bidirectional sliding window `w` (ModernBERT's local layers, `|i −
//!   j| <= w/2`), a row is cut into blocks of `w` queries, each attending to its keys
//!   `[q0 − w/2, q1 + w/2)` with `q_offset = q0 − k0`. The mask is the same `MaskSpec`, evaluated
//!   at the same absolute positions, so every query sees exactly the keys it saw before — only keys
//!   it could never see are not computed (about 5x less work at 1024 tokens). Kernels that skip
//!   hidden keys themselves ([`AttentionKernel::skips_hidden_keys`], `attn_host`) get the whole row;
//! * **rotary tables cached** per row length (the angles depend only on position and θ).

use burn::tensor::{Tensor, TensorData};
use konyok_attn::host::{HeadView, HostAttention, HostSeq, OutLayout};
use konyok_attn::rope::{self, FreqConvention, RopeKind, RopeParams};
use konyok_attn::{AttentionKernel, AttentionRegistry, AttnInputs, AttnParams, MaskSpec};
use konyok_core::{Error, Result};
use konyok_ops::KernelCtx;
use konyok_ops::tensor::to_host;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// The rows of a varlen batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Spans {
    pub offsets: Vec<usize>,
    pub lens: Vec<usize>,
}

impl Spans {
    pub fn new(lens: Vec<usize>) -> Spans {
        let mut offsets = Vec::with_capacity(lens.len());
        let mut o = 0;
        for &l in &lens {
            offsets.push(o);
            o += l;
        }
        Spans { offsets, lens }
    }

    pub fn total(&self) -> usize {
        self.lens.iter().sum()
    }

    pub fn len(&self) -> usize {
        self.lens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lens.is_empty()
    }
}

type RopeTables = Arc<Mutex<HashMap<usize, (Tensor<4>, Tensor<4>)>>>;
/// Host `(cos, sin)` `[n, n_rot/2]` per row length `n`.
type HostRopeTables = Arc<Mutex<HashMap<usize, Arc<(Vec<f32>, Vec<f32>)>>>>;

/// `(cos, sin)` `[n, n_rot/2]` row-major for positions `0..n`, from [`rope::cos_sin`].
fn angle_rows(p: &RopeParams, n: usize) -> Result<(Vec<f32>, Vec<f32>)> {
    let half = p.n_rot / 2;
    let mut cos = Vec::with_capacity(n * half);
    let mut sin = Vec::with_capacity(n * half);
    for position in 0..n as i64 {
        let (row_cos, row_sin) = rope::cos_sin(p, FreqConvention::Hf, rope::text_pos(position))?;
        cos.extend(row_cos);
        sin.extend(row_sin);
    }
    Ok((cos, sin))
}

/// One attention configuration (heads, rotary, mask) with its kernel chosen at load.
#[derive(Clone)]
pub struct SelfAttention {
    pub params: AttnParams,
    pub rope: Option<RopeParams>,
    pub mask: MaskSpec,
    /// Cut rows into query blocks under a bidirectional sliding window (exact; see the module docs).
    pub windowed: bool,
    kernel: &'static dyn AttentionKernel,
    kctx: KernelCtx,
    tables: RopeTables,
    host_tables: HostRopeTables,
}

impl std::fmt::Debug for SelfAttention {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SelfAttention")
            .field("params", &self.params)
            .field("rope", &self.rope)
            .field("mask", &self.mask)
            .field("windowed", &self.windowed)
            .field("kernel", &self.kernel_id())
            .finish()
    }
}

impl SelfAttention {
    /// Select the kernel for `params`/`mask` (`force` = `LoadOptions::kernel_force["attention"]`).
    pub fn new(
        params: AttnParams,
        rope: Option<RopeParams>,
        mask: MaskSpec,
        kctx: KernelCtx,
        force: Option<&str>,
    ) -> Result<SelfAttention> {
        let candidates: Vec<&'static dyn AttentionKernel> = AttentionRegistry::all()
            .into_iter()
            .filter(|k| k.supports(&params, &mask))
            .collect();
        let kernel = konyok_ops::select(candidates, &kctx, force)?;
        let windowed = !mask.causal && mask.key_lengths.is_none() && mask.sliding_window.is_some();
        Ok(SelfAttention {
            params,
            rope,
            mask,
            windowed,
            kernel,
            kctx,
            tables: Arc::default(),
            host_tables: Arc::default(),
        })
    }

    pub fn kernel_id(&self) -> &'static str {
        konyok_core::Plugin::id(self.kernel)
    }

    /// `(cos, sin)` `[1, 1, n, n_rot/2]` for positions `0..n`, from [`rope::cos_sin`] (the angles
    /// `rope::apply` computes), cached per `n`.
    fn tables(&self, p: &RopeParams, n: usize, like: &Tensor<4>) -> Result<(Tensor<4>, Tensor<4>)> {
        let device = like.device();
        let mut g = self
            .tables
            .lock()
            .map_err(|_| Error::Internal("rope table lock poisoned".into()))?;
        if let Some((c, s)) = g.get(&n)
            && c.device() == device
        {
            return Ok((c.clone(), s.clone()));
        }
        let half = p.n_rot / 2;
        let (cos, sin) = angle_rows(p, n)?;
        let c = Tensor::<4>::from_data(TensorData::new(cos, [1, 1, n, half]), &device);
        let s = Tensor::<4>::from_data(TensorData::new(sin, [1, 1, n, half]), &device);
        g.insert(n, (c.clone(), s.clone()));
        Ok((c, s))
    }

    /// NeoX rotation with cached tables (the arithmetic of `rope::apply`); other kinds go through
    /// `rope::apply` itself.
    fn rotate(&self, p: &RopeParams, x: Tensor<4>) -> Result<Tensor<4>> {
        let [_, _, n, d] = x.dims();
        if !matches!(p.kind, RopeKind::Neox)
            || p.n_rot == 0
            || p.n_rot > d
            || !p.n_rot.is_multiple_of(2)
        {
            let pos: Vec<rope::RopePos> = (0..n as i64).map(rope::text_pos).collect();
            return rope::apply(p, FreqConvention::Hf, x, &pos);
        }
        let half = p.n_rot / 2;
        let (c, s) = self.tables(p, n, &x)?;
        let rot = x.clone().narrow(3, 0, p.n_rot);
        let (x0, x1) = (rot.clone().narrow(3, 0, half), rot.narrow(3, half, half));
        let y0 = x0.clone() * c.clone() - x1.clone() * s.clone();
        let y1 = x0 * s + x1 * c;
        let rotated = Tensor::cat(vec![y0, y1], 3);
        Ok(if p.n_rot == d {
            rotated
        } else {
            Tensor::cat(vec![rotated, x.narrow(3, p.n_rot, d - p.n_rot)], 3)
        })
    }

    fn kernel_call(
        &self,
        q: Tensor<4>,
        k: Tensor<4>,
        v: Tensor<4>,
        q_offset: usize,
    ) -> Result<Tensor<4>> {
        self.kernel.forward(
            &self.params,
            &self.mask,
            AttnInputs { q, k, v, q_offset },
            &self.kctx,
        )
    }

    /// Attention of one row (`q`, `k`, `v`: `[1, heads, n, head_dim]`).
    fn row(&self, q: Tensor<4>, k: Tensor<4>, v: Tensor<4>) -> Result<Tensor<4>> {
        let [_, h, n, hd] = q.dims();
        let w = self.mask.sliding_window.unwrap_or(0);
        if !self.windowed || w == 0 || n <= 2 * w || self.kernel.skips_hidden_keys() {
            return self.kernel_call(q, k, v, 0);
        }
        let half = w / 2;
        let mut outs = Vec::with_capacity(n.div_ceil(w));
        let mut q0 = 0;
        while q0 < n {
            let q1 = (q0 + w).min(n);
            let k0 = q0.saturating_sub(half);
            let k1 = (q1 + half).min(n);
            let qs = q.clone().slice([0..1, 0..h, q0..q1, 0..hd]);
            let ks = k.clone().slice([0..1, 0..h, k0..k1, 0..hd]);
            let vs = v.clone().slice([0..1, 0..h, k0..k1, 0..hd]);
            outs.push(self.kernel_call(qs, ks, vs, q0 - k0)?);
            q0 = q1;
        }
        Ok(Tensor::cat(outs, 2))
    }

    /// Host `(cos, sin)` for positions `0..n` (the values [`Self::tables`] uploads), cached per `n`.
    fn host_tables(&self, p: &RopeParams, n: usize) -> Result<Arc<(Vec<f32>, Vec<f32>)>> {
        let mut g = self
            .host_tables
            .lock()
            .map_err(|_| Error::Internal("rope table lock poisoned".into()))?;
        if let Some(t) = g.get(&n) {
            return Ok(t.clone());
        }
        let t = Arc::new(angle_rows(p, n)?);
        g.insert(n, t.clone());
        Ok(t)
    }

    /// Whether [`Self::forward`] runs on the host: the plain Flex device with `attn_host`, and a
    /// rotary (if any) that the host rotation covers (NeoX over an even `n_rot ≤ head_dim`).
    fn host_path(&self, qkv: &Tensor<2>) -> bool {
        let rope_ok = self.rope.as_ref().is_none_or(|p| {
            matches!(p.kind, RopeKind::Neox)
                && p.n_rot > 0
                && p.n_rot <= self.params.head_dim
                && p.n_rot.is_multiple_of(2)
        });
        rope_ok && self.kernel_id() == HostAttention::ID && konyok_backend::is_flex(&qkv.device())
    }

    /// [`Self::forward`] on the host: one download of `qkv`, the NeoX rotation in place (the
    /// arithmetic of [`Self::rotate`]: `x0·cos − x1·sin`, `x0·sin + x1·cos`; the q and k heads are the
    /// first `2·h` head slots of a row), then
    /// `konyok_attn::host::attention` straight on the packed rows (no per-head copies), token-major
    /// output, one upload.
    fn forward_host(&self, qkv: Tensor<2>, spans: &Spans) -> Result<Tensor<2>> {
        let (h, hd) = (self.params.n_head, self.params.head_dim);
        let d = h * hd;
        let device = qkv.device();
        let mut x = to_host(qkv)?;
        if x.len() != spans.total() * 3 * d {
            return Err(Error::Internal(format!(
                "attention: {} host values for {} tokens x {}",
                x.len(),
                spans.total(),
                3 * d
            )));
        }
        let mut out = vec![0.0f32; spans.total() * d];
        for (&o, &n) in spans.offsets.iter().zip(&spans.lens) {
            if n == 0 {
                continue;
            }
            let rows = &mut x[o * 3 * d..(o + n) * 3 * d];
            if let Some(rp) = &self.rope {
                let _p = crate::profile::span("attn.rope");
                let tables = self.host_tables(rp, n)?;
                let (cos, sin) = (&tables.0, &tables.1);
                let half = rp.n_rot / 2;
                rows.par_chunks_mut(3 * d).enumerate().for_each(|(i, row)| {
                    let (c, s) = (
                        &cos[i * half..(i + 1) * half],
                        &sin[i * half..(i + 1) * half],
                    );
                    for head in row[..2 * d].chunks_exact_mut(hd) {
                        let (x0, rest) = head.split_at_mut(half);
                        for (j, (a, b)) in x0.iter_mut().zip(&mut rest[..half]).enumerate() {
                            let (v0, v1) = (*a, *b);
                            *a = v0 * c[j] - v1 * s[j];
                            *b = v0 * s[j] + v1 * c[j];
                        }
                    }
                });
            }
            let _p = crate::profile::span("attn.kernel");
            let view = |base| HeadView {
                data: rows,
                base,
                head_stride: hd,
                row_stride: 3 * d,
            };
            let seq = HostSeq {
                q: view(0),
                k: view(d),
                v: view(2 * d),
                seq_q: n,
                seq_k: n,
                q_offset: 0,
                batch_index: 0,
            };
            konyok_attn::host::attention(
                &self.params,
                &self.mask,
                &seq,
                &mut out[o * d..(o + n) * d],
                OutLayout::TokenMajor,
            )?;
        }
        Ok(Tensor::from_data(
            TensorData::new(out, [spans.total(), d]),
            &device,
        ))
    }

    /// `qkv`: `[T, 3·d]` laid out `[q heads | k heads | v heads]` (HF `Wqkv`, torch `in_proj`).
    /// Returns `[T, d]`.
    pub fn forward(&self, qkv: Tensor<2>, spans: &Spans) -> Result<Tensor<2>> {
        let (h, hd) = (self.params.n_head, self.params.head_dim);
        let d = h * hd;
        let [t, w] = qkv.dims();
        if w != 3 * d || t != spans.total() {
            return Err(Error::InvalidInput(format!(
                "attention: qkv {:?}, expected [{}, {}]",
                qkv.dims(),
                spans.total(),
                3 * d
            )));
        }
        if t == 0 {
            return Err(Error::InvalidInput("attention: no tokens".into()));
        }
        if self.host_path(&qkv) {
            return self.forward_host(qkv, spans);
        }
        let mut outs = Vec::with_capacity(spans.len());
        for (&o, &n) in spans.offsets.iter().zip(&spans.lens) {
            if n == 0 {
                continue;
            }
            let row = qkv.clone().slice([o..o + n, 0..3 * d]);
            let heads = |part: usize| {
                row.clone()
                    .slice([0..n, part * d..(part + 1) * d])
                    .reshape([1, n, h, hd])
                    .swap_dims(1, 2)
            };
            let (mut q, mut k, v) = (heads(0), heads(1), heads(2));
            if let Some(rp) = &self.rope {
                let _p = crate::profile::span("attn.rope");
                q = self.rotate(rp, q)?;
                k = self.rotate(rp, k)?;
            }
            let _p = crate::profile::span("attn.kernel");
            let y = self.row(q, k, v)?;
            outs.push(y.swap_dims(1, 2).reshape([n, d]));
        }
        if outs.is_empty() {
            return Err(Error::InvalidInput("attention: no tokens".into()));
        }
        Ok(if outs.len() == 1 {
            outs.remove(0)
        } else {
            Tensor::cat(outs, 0)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use konyok_ops::NumericsProfile;

    fn data(n: usize, seed: u32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = (i as u32)
                    .wrapping_mul(2654435761)
                    .wrapping_add(seed.wrapping_mul(97));
                (x % 2001) as f32 / 1000.0 - 1.0
            })
            .collect()
    }

    fn ctx() -> KernelCtx {
        KernelCtx {
            caps: Default::default(),
            numerics: NumericsProfile::TorchF32,
        }
    }

    /// Windowed blocks and cached tables equal per-row `rope::apply` + the f64 reference kernel on
    /// the whole row, for rows shorter and longer than two windows: with the default kernel
    /// (`attn_host`: whole rows, it skips hidden keys itself) and `attn_burn` (rows cut into windowed
    /// blocks).
    #[test]
    fn windowed_and_cached_rope_equal_the_plain_path() {
        let params = AttnParams {
            n_head: 2,
            n_head_kv: 2,
            head_dim: 8,
            scale: 8f32.powf(-0.5),
        };
        let rp = RopeParams::modernbert(8, 10000.0);
        let mask = MaskSpec::modernbert_local(8);
        let reference =
            SelfAttention::new(params, None, mask.clone(), ctx(), Some("attn_reference")).unwrap();
        for force in [None, Some("attn_burn")] {
            let fast =
                SelfAttention::new(params, Some(rp.clone()), mask.clone(), ctx(), force).unwrap();
            assert!(fast.windowed);
            assert_eq!(fast.kernel.skips_hidden_keys(), force.is_none());
            check(&fast, &reference, &rp);
        }
    }

    fn check(fast: &SelfAttention, reference: &SelfAttention, rp: &RopeParams) {
        let dev = konyok_backend::open(&"flex".parse().unwrap()).unwrap();
        let spans = Spans::new(vec![5, 37, 16, 17]);
        let t = spans.total();
        let qkv = Tensor::<2>::from_data(TensorData::new(data(t * 48, 3), [t, 48]), &dev);
        let got = |x: Tensor<2>| x.into_data().try_to_vec::<f32>().unwrap();
        let a = got(fast.forward(qkv.clone(), &spans).unwrap());
        let mut want = Vec::new();
        for (&o, &n) in spans.offsets.iter().zip(&spans.lens) {
            let row = qkv.clone().slice([o..o + n, 0..48]);
            let heads = |p: usize| {
                row.clone()
                    .slice([0..n, p * 16..(p + 1) * 16])
                    .reshape([1, n, 2, 8])
                    .swap_dims(1, 2)
            };
            let pos: Vec<rope::RopePos> = (0..n as i64).map(rope::text_pos).collect();
            let q = rope::apply(rp, FreqConvention::Hf, heads(0), &pos).unwrap();
            let k = rope::apply(rp, FreqConvention::Hf, heads(1), &pos).unwrap();
            let y = reference.kernel_call(q, k, heads(2), 0).unwrap();
            want.extend(got(y.swap_dims(1, 2).reshape([n, 16])));
        }
        assert_eq!(a.len(), want.len());
        for (x, y) in a.iter().zip(&want) {
            assert!((x - y).abs() < 1e-5, "{x} vs {y}");
        }
        let again = got(fast.forward(qkv, &spans).unwrap());
        assert_eq!(
            a, again,
            "the cached tables answer a second call identically"
        );
    }
}
