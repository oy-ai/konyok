// SPDX-License-Identifier: Apache-2.0

//! A tiny bonsai-shaped decoder for training tests (and as the worked example of [`Trainable`]).
//!
//! Shape follows qwen35 / bonsai (ARCHITECTURE.md §14, `plugins/konyok-model-qwen35/arch/qwen35.toml`):
//! token embedding, `n_layer` blocks where layer `i` is gated full attention when
//! `(i + 1) % interval == 0` and a GDN-shaped mixer otherwise, each block
//! `h += mixer(attn_norm(h)); h += ffn(post_attn_norm(h))` with a SwiGLU FFN, then `output_norm` and
//! an untied `output` projection. Site names are the arch spec's logical names
//! (`layers.{i}.wq`, `layers.{i}.wqkv`, `layers.{i}.ffn_up`, `output`, ...).
//!
//! Simplifications (documented, test model only): no RoPE (the causal mask alone orders tokens);
//! the GDN-shaped mixer is a causal *linear* attention `o_h = (q_h kᵀ_{h mod n_k} ⊙ causal) v_h`
//! followed by the per-head `ssm_norm` and the `silu(z)` gate, not the gated delta rule (the konyok-gdn
//! kernels have no backward yet). The site set and the weight formats are bonsai's.
//!
//! Weights: [`TinyWeights::F32`] (dense) or [`TinyWeights::Q2_0`] — random Q2_0 codes for every
//! matmul weight and the embedding table, with Prism-style Hadamard folding (block 64, explicit
//! signs per input width) on every matmul input and the inverse after the embedding lookup, run as
//! `HadamardExec::Dense` so it stays inside the autodiff graph.
//!
//! The model serves (and trains) a batch of sequences in one forward: every `Linear` runs once over
//! the concatenated rows with per-sequence [`AdapterSegment`]s, the attention mixes tokens only
//! within a sequence.

use crate::kernel::QMatmulAutodiff;
use crate::{TrainBatch, Trainable};
use burn::tensor::activation;
use burn::tensor::{Bool, Device, Int, Tensor, TensorData};
use konyok_core::{Error, Result, SharedBytes};
use konyok_graph::blocks::{Embedding, EmbeddingTable, GluActivation, GluFfn, GluProj, RmsNorm};
use konyok_graph::{
    AdapterHook, AdapterSegment, ForwardBatch, HadamardExec, Linear, LinearFactory, LinearParts,
    LinearSites, MemoKey, SeqChunk, TransformMemo, segments_for_batch,
};
use konyok_loader::transform::InputTransform;
use konyok_ops::{KernelCtx, NumericsProfile};
use konyok_quant::{QWeight, QuantRegistry};
use std::sync::Arc;

/// Toy hyper-parameters (multiples of 64 wherever a Q2_0 matmul reads them).
#[derive(Debug, Clone, PartialEq)]
pub struct TinyDims {
    pub vocab: usize,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    /// GDN-shaped mixer: k heads, v heads, k head width, v head width.
    pub n_k: usize,
    pub n_v: usize,
    pub d_state: usize,
    pub head_v: usize,
    /// Layer `i` is attention when `(i + 1) % interval == 0`.
    pub interval: usize,
    pub eps: f64,
}

impl Default for TinyDims {
    fn default() -> Self {
        TinyDims {
            vocab: 96,
            n_layer: 4,
            n_embd: 64,
            n_ff: 128,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 16,
            n_k: 2,
            n_v: 4,
            d_state: 16,
            head_v: 16,
            interval: 2,
            eps: 1e-6,
        }
    }
}

impl TinyDims {
    pub fn is_attention(&self, layer: usize) -> bool {
        self.interval > 0 && (layer + 1).is_multiple_of(self.interval)
    }

    fn d_inner(&self) -> usize {
        self.n_v * self.head_v
    }

    fn qkv_dim(&self) -> usize {
        2 * self.n_k * self.d_state + self.d_inner()
    }

    fn validate(&self) -> Result<()> {
        let ok = self.vocab > 0
            && self.n_layer > 0
            && self.n_embd > 0
            && self.n_ff > 0
            && self.n_head > 0
            && self.n_head_kv > 0
            && self.n_head.is_multiple_of(self.n_head_kv)
            && self.head_dim > 0
            && self.n_k > 0
            && self.n_v.is_multiple_of(self.n_k)
            && self.d_state > 0
            && self.head_v > 0;
        if ok {
            Ok(())
        } else {
            Err(Error::InvalidInput(format!("tiny model dims {self:?}")))
        }
    }
}

/// Weight format of the tiny model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TinyWeights {
    /// Dense f32 weights, no transforms.
    F32,
    /// Random Q2_0 codes (bonsai's codec) + Hadamard folding with `block` (every matmul input
    /// width and the embedding width must be a multiple of 64 and of `block`).
    Q2_0 { hadamard_block: usize },
}

/// How the tiny model is built.
#[derive(Debug, Clone, PartialEq)]
pub struct TinyConfig {
    pub dims: TinyDims,
    pub weights: TinyWeights,
    pub seed: u64,
    /// Pin the matmul kernel (`Some(QMatmulAutodiff::ID)` to train; `None` = normal selection).
    pub kernel_force: Option<String>,
}

impl TinyConfig {
    /// A model ready for training: every `Linear` on [`QMatmulAutodiff`].
    pub fn trainable(dims: TinyDims, weights: TinyWeights, seed: u64) -> TinyConfig {
        TinyConfig {
            dims,
            weights,
            seed,
            kernel_force: Some(QMatmulAutodiff::ID.to_string()),
        }
    }

    /// The same model for serving (normal kernel selection under `F32`).
    pub fn serving(dims: TinyDims, weights: TinyWeights, seed: u64) -> TinyConfig {
        TinyConfig {
            dims,
            weights,
            seed,
            kernel_force: None,
        }
    }
}

/// Deterministic xorshift64* for the toy weights.
#[derive(Debug, Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        (u * 2.0 - 1.0) * scale
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.f32(scale)).collect()
    }
    fn signs(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| if self.next_u64() & 1 == 0 { 1.0 } else { -1.0 })
            .collect()
    }
}

/// Builds weights in the configured format.
struct Builder {
    weights: TinyWeights,
    rng: Rng,
    factory: LinearFactory,
    device: Device,
}

impl Builder {
    /// Random weights of scale ~ `1/sqrt(cols)`: unit gain per layer.
    fn qweight(&mut self, name: &str, rows: usize, cols: usize) -> Result<QWeight> {
        let scale = 1.0 / (cols as f32).sqrt();
        match self.weights {
            TinyWeights::F32 => {
                let v = self.rng.vec(rows * cols, scale * 1.7);
                Ok(QWeight {
                    name: name.into(),
                    format: QuantRegistry::require("f32")?,
                    rows,
                    cols,
                    host: SharedBytes::from_vec(v.iter().flat_map(|x| x.to_le_bytes()).collect()),
                    device: None,
                    ternary: false,
                })
            }
            TinyWeights::Q2_0 { .. } => {
                let format = QuantRegistry::require("q2_0")?;
                if !cols.is_multiple_of(format.block_elems()) {
                    return Err(Error::InvalidInput(format!(
                        "{name}: {cols} columns are not a multiple of the q2_0 block"
                    )));
                }
                let blocks = rows * cols / format.block_elems();
                let mut bytes = Vec::with_capacity(blocks * format.block_bytes());
                for _ in 0..blocks {
                    let d = scale * (0.8 + self.rng.f32(0.2));
                    bytes.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
                    for _ in 0..format.block_bytes() - 2 {
                        bytes.push((self.rng.next_u64() & 0xff) as u8);
                    }
                }
                Ok(QWeight {
                    name: name.into(),
                    format,
                    rows,
                    cols,
                    host: SharedBytes::from_vec(bytes),
                    device: None,
                    ternary: false,
                })
            }
        }
    }

    fn transform(&mut self, cols: usize) -> Option<InputTransform> {
        match self.weights {
            TinyWeights::F32 => None,
            TinyWeights::Q2_0 { hadamard_block } => Some(InputTransform::Hadamard {
                block: hadamard_block,
                signs: Some(self.rng.signs(cols)),
                grouped_perm: None,
            }),
        }
    }

    fn linear(&mut self, site: String, rows: usize, cols: usize) -> Result<Linear> {
        let weight = self.qweight(&site, rows, cols)?;
        let input_transform = self.transform(cols);
        self.factory.build(LinearParts {
            site,
            weight,
            bias: None,
            input_transform,
        })
    }

    fn norm(&mut self, n: usize, eps: f64) -> Result<RmsNorm> {
        let v: Vec<f32> = (0..n).map(|_| 1.0 + self.rng.f32(0.1)).collect();
        RmsNorm::new(
            Tensor::<1>::from_data(TensorData::new(v, [n]), &self.device),
            eps,
        )
    }
}

/// The token mixer of a block. Both variants are a handful of `Linear`s of one test model, so boxing
/// buys nothing.
#[allow(clippy::large_enum_variant)]
enum Mixer {
    Attention {
        wq: Linear,
        wk: Linear,
        wv: Linear,
        wo: Linear,
        q_norm: RmsNorm,
        k_norm: RmsNorm,
    },
    Gdn {
        wqkv: Linear,
        wqkv_gate: Linear,
        ssm_norm: RmsNorm,
        ssm_out: Linear,
    },
}

struct Block {
    attn_norm: RmsNorm,
    mixer: Mixer,
    post_attn_norm: RmsNorm,
    ffn: GluFfn,
}

/// The tiny bonsai-shaped decoder (see the module docs).
pub struct TinyLm {
    dims: TinyDims,
    device: Device,
    embd: Embedding,
    blocks: Vec<Block>,
    output_norm: RmsNorm,
    output: Linear,
}

impl std::fmt::Debug for TinyLm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TinyLm").field("dims", &self.dims).finish()
    }
}

/// One sequence of a forward batch.
#[derive(Clone)]
pub struct TinySeq {
    pub tokens: Vec<u32>,
    pub adapter: Option<Arc<dyn AdapterHook>>,
}

impl std::fmt::Debug for TinySeq {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TinySeq")
            .field("tokens", &self.tokens.len())
            .field(
                "adapter",
                &self.adapter.as_ref().map(|a| a.id().to_string()),
            )
            .finish()
    }
}

impl TinyLm {
    /// Build the model from `cfg`; the embedding rows have ~ unit RMS in both weight formats.
    pub fn new(cfg: &TinyConfig, device: &Device) -> Result<TinyLm> {
        let d = &cfg.dims;
        d.validate()?;
        let caps = konyok_backend::BackendCaps::default();
        let kctx = KernelCtx {
            caps,
            numerics: NumericsProfile::F32,
        };
        let factory = LinearFactory::new(kctx, device)
            .with_force(cfg.kernel_force.clone())
            .with_hadamard_exec(HadamardExec::Dense);
        let mut b = Builder {
            weights: cfg.weights,
            rng: Rng::new(cfg.seed),
            factory,
            device: device.clone(),
        };
        let e = d.n_embd;

        let embd = match cfg.weights {
            TinyWeights::F32 => {
                let v = b.rng.vec(d.vocab * e, 1.7);
                let t = Tensor::<2>::from_data(TensorData::new(v, [d.vocab, e]), device);
                let mut mats = b.factory.hadamard_matrices().clone();
                Embedding::new(
                    "token_embd",
                    EmbeddingTable::Dense(t),
                    None,
                    HadamardExec::Dense,
                    &mut mats,
                    device,
                )?
            }
            TinyWeights::Q2_0 { hadamard_block } => {
                let mut q = b.qweight("token_embd", d.vocab, e)?;
                q = rescale_q2(q, (e as f32).sqrt())?;
                let tr = InputTransform::InverseHadamardAfterLookup {
                    block: hadamard_block,
                    signs: Some(b.rng.signs(e)),
                };
                let exec = b.factory.hadamard_exec();
                Embedding::new(
                    "token_embd",
                    EmbeddingTable::Quant(q),
                    Some(tr),
                    exec,
                    b.factory.hadamard_matrices(),
                    device,
                )?
            }
        };

        let mut blocks = Vec::with_capacity(d.n_layer);
        for i in 0..d.n_layer {
            let s = |n: &str| format!("layers.{i}.{n}");
            let attn_norm = b.norm(e, d.eps)?;
            let mixer = if d.is_attention(i) {
                Mixer::Attention {
                    wq: b.linear(s("wq"), 2 * d.n_head * d.head_dim, e)?,
                    wk: b.linear(s("wk"), d.n_head_kv * d.head_dim, e)?,
                    wv: b.linear(s("wv"), d.n_head_kv * d.head_dim, e)?,
                    wo: b.linear(s("wo"), e, d.n_head * d.head_dim)?,
                    q_norm: b.norm(d.head_dim, d.eps)?,
                    k_norm: b.norm(d.head_dim, d.eps)?,
                }
            } else {
                Mixer::Gdn {
                    wqkv: b.linear(s("wqkv"), d.qkv_dim(), e)?,
                    wqkv_gate: b.linear(s("wqkv_gate"), d.d_inner(), e)?,
                    ssm_norm: b.norm(d.head_v, d.eps)?,
                    ssm_out: b.linear(s("ssm_out"), e, d.d_inner())?,
                }
            };
            let post_attn_norm = b.norm(e, d.eps)?;
            let gate = b.linear(s("ffn_gate"), d.n_ff, e)?;
            let up = b.linear(s("ffn_up"), d.n_ff, e)?;
            let down = b.linear(s("ffn_down"), e, d.n_ff)?;
            let ffn = GluFfn::new(
                GluProj::Separate {
                    gate: Box::new(gate),
                    up: Box::new(up),
                },
                down,
                GluActivation::Silu,
            )?;
            blocks.push(Block {
                attn_norm,
                mixer,
                post_attn_norm,
                ffn,
            });
        }
        let output_norm = b.norm(e, d.eps)?;
        let output = b.linear("output".into(), d.vocab, e)?;
        let model = TinyLm {
            dims: d.clone(),
            device: device.clone(),
            embd,
            blocks,
            output_norm,
            output,
        };
        konyok_graph::check_unique_sites(&model)?;
        Ok(model)
    }

    pub fn dims(&self) -> &TinyDims {
        &self.dims
    }

    /// Logits `[total_tokens, vocab]` for the concatenated sequences (each attends only to its
    /// own earlier tokens; each gets its own adapter, if any).
    pub fn logits(&self, seqs: &[TinySeq]) -> Result<Tensor<2>> {
        if seqs.is_empty() || seqs.iter().any(|s| s.tokens.is_empty()) {
            return Err(Error::InvalidInput(
                "tiny model: empty batch or empty sequence".into(),
            ));
        }
        let batch = ForwardBatch {
            seqs: seqs
                .iter()
                .map(|s| SeqChunk {
                    tokens: s.tokens.clone(),
                    pos0: 0,
                    all_logits: true,
                    adapter: s.adapter.clone(),
                    media: Vec::new(),
                })
                .collect(),
        };
        let segs = segments_for_batch(&batch);
        let mut spans = Vec::with_capacity(seqs.len());
        let mut row = 0;
        for s in seqs {
            spans.push(row..row + s.tokens.len());
            row += s.tokens.len();
        }
        let ids: Vec<u32> = seqs.iter().flat_map(|s| s.tokens.iter().copied()).collect();
        let mut memo = TransformMemo::new();
        let mut h = self.embd.forward(&ids)?;
        for (i, blk) in self.blocks.iter().enumerate() {
            let x = blk.attn_norm.forward(h.clone())?;
            let m = self.mixer(i, &blk.mixer, x, &segs, &spans, &mut memo)?;
            h = h + m;
            let x = blk.post_attn_norm.forward(h.clone())?;
            h = h + blk.ffn.forward(x, &segs, &mut memo, i)?;
        }
        let x = self.output_norm.forward(h)?;
        self.output.forward(
            x,
            &segs,
            &mut memo,
            MemoKey::new(self.dims.n_layer, "output_in"),
        )
    }

    /// The mixer output `[n, n_embd]` of one block. Attention: `wq` gives `[n, 2 * n_head * head_dim]`
    /// (`[q | gate]` halves), the scores of a sequence of `t` tokens are `[n_head, t, t]`. GDN: v head
    /// `i` reads k head `i % n_k` (the fork's `iv1 % neq1`), the output of a sequence is
    /// `[t, n_v, head_v]`.
    fn mixer(
        &self,
        layer: usize,
        mixer: &Mixer,
        x: Tensor<2>,
        segs: &[AdapterSegment],
        spans: &[std::ops::Range<usize>],
        memo: &mut TransformMemo,
    ) -> Result<Tensor<2>> {
        let d = &self.dims;
        let key_in = MemoKey::new(layer, "attn_in");
        let n = x.dims()[0];
        match mixer {
            Mixer::Attention {
                wq,
                wk,
                wv,
                wo,
                q_norm,
                k_norm,
            } => {
                let (h, hk, hd) = (d.n_head, d.n_head_kv, d.head_dim);
                let gated_queries = wq.forward(x.clone(), segs, memo, key_in)?;
                let k = wk.forward(x.clone(), segs, memo, key_in)?;
                let v = wv.forward(x, segs, memo, key_in)?;
                let gated_queries = gated_queries.reshape([n, h, 2 * hd]);
                let q = gated_queries.clone().slice([0..n, 0..h, 0..hd]);
                let gate = gated_queries
                    .slice([0..n, 0..h, hd..2 * hd])
                    .reshape([n, h * hd]);
                let q = q_norm.forward(q)?;
                let k = k_norm.forward(k.reshape([n, hk, hd]))?;
                let v = v.reshape([n, hk, hd]);
                let mut outs = Vec::with_capacity(spans.len());
                for sp in spans {
                    let t = sp.len();
                    let query_rows = q.clone().slice([sp.clone(), 0..h, 0..hd]).swap_dims(0, 1);
                    let ks = expand_heads(
                        k.clone().slice([sp.clone(), 0..hk, 0..hd]).swap_dims(0, 1),
                        h / hk,
                    );
                    let vs = expand_heads(
                        v.clone().slice([sp.clone(), 0..hk, 0..hd]).swap_dims(0, 1),
                        h / hk,
                    );
                    let scores = query_rows
                        .matmul(ks.swap_dims(1, 2))
                        .mul_scalar(1.0 / (hd as f64).sqrt());
                    let mask = causal_mask(t, &scores.device()).unsqueeze::<3>();
                    let p = activation::softmax(scores.mask_fill(mask, f32::NEG_INFINITY), 2);
                    let o = p.matmul(vs).swap_dims(0, 1).reshape([t, h * hd]);
                    outs.push(o);
                }
                let o = Tensor::cat(outs, 0) * activation::sigmoid(gate);
                wo.forward(o, segs, memo, MemoKey::new(layer, "attn_out_in"))
            }
            Mixer::Gdn {
                wqkv,
                wqkv_gate,
                ssm_norm,
                ssm_out,
            } => {
                let (nk, nv, ds, hv) = (d.n_k, d.n_v, d.d_state, d.head_v);
                let qkv = wqkv.forward(x.clone(), segs, memo, key_in)?;
                let z = wqkv_gate.forward(x, segs, memo, key_in)?;
                let q = qkv.clone().slice([0..n, 0..nk * ds]).reshape([n, nk, ds]);
                let k = qkv
                    .clone()
                    .slice([0..n, nk * ds..2 * nk * ds])
                    .reshape([n, nk, ds]);
                let v = qkv
                    .slice([0..n, 2 * nk * ds..2 * nk * ds + nv * hv])
                    .reshape([n, nv, hv]);
                let mut outs = Vec::with_capacity(spans.len());
                for sp in spans {
                    let t = sp.len();
                    let query_rows =
                        tile_heads(q.clone().slice([sp.clone(), 0..nk, 0..ds]), nv / nk);
                    let ks = tile_heads(k.clone().slice([sp.clone(), 0..nk, 0..ds]), nv / nk);
                    let vs = v.clone().slice([sp.clone(), 0..nv, 0..hv]).swap_dims(0, 1);
                    let scores = query_rows
                        .matmul(ks.swap_dims(1, 2))
                        .mul_scalar(1.0 / (ds as f64).sqrt());
                    let mask = causal_mask(t, &scores.device()).unsqueeze::<3>();
                    let o = scores.mask_fill(mask, 0.0).matmul(vs).swap_dims(0, 1);
                    outs.push(o);
                }
                let o = ssm_norm
                    .forward(Tensor::cat(outs, 0))?
                    .reshape([n, nv * hv]);
                let o = o * activation::silu(z);
                ssm_out.forward(o, segs, memo, MemoKey::new(layer, "ssm_out_in"))
            }
        }
    }

    /// Mean next-token cross-entropy over every sequence (positions `0..len-1` predict `1..len`).
    pub fn lm_loss(&self, seqs: &[TinySeq]) -> Result<Tensor<1>> {
        if seqs.iter().any(|s| s.tokens.len() < 2) {
            return Err(Error::InvalidInput(
                "tiny model loss: every sequence needs at least 2 tokens".into(),
            ));
        }
        let logits = self.logits(seqs)?;
        let mut rows = Vec::new();
        let mut targets = Vec::new();
        let mut row = 0i32;
        for s in seqs {
            for (j, &t) in s.tokens.iter().enumerate().skip(1) {
                rows.push(row + j as i32 - 1);
                targets.push(t as i32);
            }
            row += s.tokens.len() as i32;
        }
        let m = rows.len();
        let rows = Tensor::<1, Int>::from_data(TensorData::new(rows, [m]), &logits.device());
        let tg = Tensor::<2, Int>::from_data(TensorData::new(targets, [m, 1]), &logits.device());
        let lp = activation::log_softmax(logits.select(0, rows), 1);
        let picked = lp.gather(1, tg);
        Ok(picked.mean().neg())
    }

    /// Parse a [`TrainBatch`] payload `{"tokens": [[ids], ...]}` (ids < vocab).
    pub fn batch_tokens(&self, batch: &TrainBatch) -> Result<Vec<Vec<u32>>> {
        let arr = batch
            .payload
            .get("tokens")
            .and_then(|t| t.as_array())
            .ok_or_else(|| {
                Error::InvalidInput(
                    "tiny model batch: expected {\"tokens\": [[ids...], ...]}".into(),
                )
            })?;
        let mut out = Vec::with_capacity(arr.len());
        for s in arr {
            let ids = s.as_array().ok_or_else(|| {
                Error::InvalidInput("tiny model batch: a sequence is not an array".into())
            })?;
            let mut seq = Vec::with_capacity(ids.len());
            for id in ids {
                let id = id
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .filter(|&v| (v as usize) < self.dims.vocab)
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "tiny model batch: token {id} is not an id below {}",
                            self.dims.vocab
                        ))
                    })?;
                seq.push(id);
            }
            out.push(seq);
        }
        if out.is_empty() {
            return Err(Error::InvalidInput("tiny model batch: no sequences".into()));
        }
        Ok(out)
    }
}

/// `[h_kv, t, d]` → `[h_kv·rep, t, d]`, query head `i` reading kv head `i / rep` (GQA).
fn expand_heads(x: Tensor<3>, rep: usize) -> Tensor<3> {
    if rep == 1 {
        return x;
    }
    let [hk, t, d] = x.dims();
    x.unsqueeze_dim::<4>(1)
        .expand([hk, rep, t, d])
        .reshape([hk * rep, t, d])
}

/// `[t, n_k, d]` → `[n_k·rep, t, d]`, head `i` = k head `i % n_k` (GDN's tiled head mapping).
fn tile_heads(x: Tensor<3>, rep: usize) -> Tensor<3> {
    let x = x.swap_dims(0, 1);
    if rep == 1 {
        return x;
    }
    let [nk, t, d] = x.dims();
    x.unsqueeze_dim::<4>(0)
        .expand([rep, nk, t, d])
        .reshape([rep * nk, t, d])
}

/// `[t, t]` mask, true above the diagonal (future keys).
fn causal_mask(t: usize, device: &Device) -> Tensor<2, Bool> {
    let v: Vec<bool> = (0..t * t).map(|i| i % t > i / t).collect();
    Tensor::<2, Bool>::from_data(TensorData::new(v, [t, t]), device)
}

/// Scale every Q2_0 block's f16 scale by `k` (embedding rows at unit RMS).
fn rescale_q2(mut q: QWeight, k: f32) -> Result<QWeight> {
    let bb = q.format.block_bytes();
    let mut bytes = q.host.as_slice().to_vec();
    for blk in bytes.chunks_exact_mut(bb) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        blk[..2].copy_from_slice(&half::f16::from_f32(d * k).to_le_bytes());
    }
    q.host = SharedBytes::from_vec(bytes);
    Ok(q)
}

impl LinearSites for TinyLm {
    fn visit_linears(&self, f: &mut dyn FnMut(&Linear)) {
        for blk in &self.blocks {
            match &blk.mixer {
                Mixer::Attention { wq, wk, wv, wo, .. } => {
                    f(wq);
                    f(wk);
                    f(wv);
                    f(wo);
                }
                Mixer::Gdn {
                    wqkv,
                    wqkv_gate,
                    ssm_out,
                    ..
                } => {
                    f(wqkv);
                    f(wqkv_gate);
                    f(ssm_out);
                }
            }
            blk.ffn.visit_linears(f);
        }
        f(&self.output);
    }
}

impl Trainable for TinyLm {
    fn device(&self) -> Device {
        self.device.clone()
    }

    fn loss(&self, batch: &TrainBatch, hook: &Arc<dyn AdapterHook>) -> Result<Tensor<1>> {
        let seqs: Vec<TinySeq> = self
            .batch_tokens(batch)?
            .into_iter()
            .map(|tokens| TinySeq {
                tokens,
                adapter: Some(Arc::clone(hook)),
            })
            .collect();
        self.lm_loss(&seqs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_mask_is_strictly_upper() {
        let dev = konyok_backend::open(&"flex".parse().unwrap()).unwrap();
        let m = causal_mask(3, &dev)
            .into_data()
            .try_to_vec::<bool>()
            .unwrap();
        assert_eq!(
            m,
            vec![false, true, true, false, false, true, false, false, false]
        );
    }
}
