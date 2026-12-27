// SPDX-License-Identifier: Apache-2.0

//! The ModernBERT encoder (HF `transformers` 5.19 `modeling_modernbert.py`, the reference's backbone)
//! on konyok-graph blocks, fp32 from F16 weights:
//!
//! ```text
//! h = LayerNorm(tok_embeddings[ids])                                  (no bias)
//! per layer i:  a = attn_norm(h) (Identity on layer 0)
//!               qkv = Wqkv(a) -> q, k, v [heads]; rotary (θ global / local per layer kind)
//!               h = h + Wo(SDPA(q, k, v; global: full, local: |i - j| <= window/2))
//!               h = h + Wo_mlp(gelu_erf(input) * gate),  [input | gate] = Wi(mlp_norm(h))
//!               (Wi's two row halves run as two Linears: sites `wi.input`, `wi.gate`)
//! out = final_norm(h)
//! ```

use crate::attn::{SelfAttention, Spans};
use crate::weights::Weights;
use burn::tensor::Tensor;
use konyok_attn::rope::RopeParams;
use konyok_attn::{AttnParams, MaskSpec};
use konyok_core::{Error, Result};
use konyok_graph::{
    AdapterSegment, Embedding, EmbeddingTable, GluActivation, GluFfn, GluProj, LayerNorm, Linear,
    LinearFactory, LinearParts, LinearSites, MemoKey, TransformMemo,
};
use konyok_loader::arch::ResolvedArch;
use konyok_quant::QWeight;

/// Encoder hyper-parameters (from the resolved spec).
#[derive(Debug, Clone, PartialEq)]
pub struct EncoderConfig {
    pub n_layer: usize,
    pub d_model: usize,
    pub n_head: usize,
    pub d_ff: usize,
    pub vocab: usize,
    pub norm_eps: f64,
    pub local_window: usize,
    pub theta_global: f32,
    pub theta_local: f32,
}

impl EncoderConfig {
    pub fn from_resolved(r: &ResolvedArch) -> Result<EncoderConfig> {
        let u = |k: &str| -> Result<usize> {
            usize::try_from(r.hp_u64(k)?).map_err(|_| Error::Format(format!("{k} overflows")))
        };
        let c = EncoderConfig {
            n_layer: u("n_layer")?,
            d_model: u("d_model")?,
            n_head: u("n_head")?,
            d_ff: u("d_ff")?,
            vocab: u("vocab")?,
            norm_eps: r.hp_f64("norm_eps")?,
            local_window: u("local_window")?,
            theta_global: r.hp_f64("rope_theta_global")? as f32,
            theta_local: r.hp_f64("rope_theta_local")? as f32,
        };
        if c.n_head == 0 || c.d_model == 0 || !c.d_model.is_multiple_of(c.n_head) {
            return Err(Error::Format(format!(
                "laya encoder: hidden size {} not divisible into {} heads",
                c.d_model, c.n_head
            )));
        }
        if c.n_layer != r.layers.len() {
            return Err(Error::Format(format!(
                "laya encoder: {} layers resolved for n_layer {}",
                r.layers.len(),
                c.n_layer
            )));
        }
        Ok(c)
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_head
    }
}

/// One encoder layer.
#[derive(Debug)]
pub struct EncoderLayer {
    attn_norm: Option<LayerNorm>,
    wqkv: Linear,
    wo: Linear,
    mlp_norm: LayerNorm,
    ffn: GluFfn,
    global: bool,
}

/// The encoder.
#[derive(Debug)]
pub struct Encoder {
    pub cfg: EncoderConfig,
    emb: Embedding,
    emb_norm: LayerNorm,
    layers: Vec<EncoderLayer>,
    final_norm: LayerNorm,
    attn_global: SelfAttention,
    attn_local: SelfAttention,
}

fn tensor_name<'a>(r: &'a ResolvedArch, layer: usize, logical: &str) -> Result<&'a str> {
    r.layers
        .get(layer)
        .and_then(|l| l.tensors.get(logical))
        .map(|t| t.name.as_str())
        .ok_or_else(|| Error::Internal(format!("laya spec: layer {layer} has no {logical:?}")))
}

/// The file name of a tensor the arch spec maps once per model.
pub(crate) fn global_name<'a>(r: &'a ResolvedArch, logical: &str) -> Result<&'a str> {
    r.tensors
        .get(logical)
        .map(|t| t.name.as_str())
        .ok_or_else(|| Error::Internal(format!("laya spec: no tensor {logical:?}")))
}

/// Rows `0..h` and `h..2h` of a `[2h, cols]` weight (views of the same bytes). `Wi` holds
/// `[input | gate]` rows: as two Linears each half comes out contiguous (GELU on a strided half is
/// slower on Flex).
fn split_rows(w: &QWeight, h: usize) -> Result<(QWeight, QWeight)> {
    let rb = konyok_quant::row_bytes(w.format, w.cols)?;
    if w.rows != 2 * h {
        return Err(Error::Format(format!(
            "{}: {} rows, expected 2 x {h}",
            w.name, w.rows
        )));
    }
    let half = |r0: usize, tag: &str| -> Result<QWeight> {
        Ok(QWeight {
            name: format!("{}[{tag}]", w.name),
            format: w.format,
            rows: h,
            cols: w.cols,
            host: w.host.slice(r0 * rb..(r0 + h) * rb)?,
            device: None,
            ternary: false,
        })
    };
    Ok((half(0, "input")?, half(h, "gate")?))
}

impl Encoder {
    pub fn load(
        r: &ResolvedArch,
        w: &Weights,
        lf: &mut LinearFactory,
        attn_force: Option<&str>,
    ) -> Result<Encoder> {
        let cfg = EncoderConfig::from_resolved(r)?;
        let (d, eps) = (cfg.d_model, cfg.norm_eps);
        let ln = |name: &str| -> Result<LayerNorm> { LayerNorm::new(w.t1(name, d)?, None, eps) };
        let emb_name = global_name(r, "tok_embeddings")?;
        let emb_table = EmbeddingTable::Quant(w.qweight(emb_name, cfg.vocab, d)?);
        let exec = lf.hadamard_exec();
        let emb = Embedding::new(
            "tok_embeddings",
            emb_table,
            None,
            exec,
            lf.hadamard_matrices(),
            &w.device,
        )?;
        let emb_norm = ln(global_name(r, "emb_norm")?)?;
        let final_norm = ln(global_name(r, "final_norm")?)?;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for (i, rl) in r.layers.iter().enumerate() {
            let site = |s: &str| format!("layers.{i}.{s}");
            let name = |s: &str| tensor_name(r, i, s);
            let attn_norm_name = name("attn_norm")?;
            let attn_norm = if w.has(attn_norm_name) {
                Some(ln(attn_norm_name)?)
            } else {
                None
            };
            let lin = |lf: &mut LinearFactory, logical: &str, rows: usize, cols: usize| {
                lf.build(LinearParts {
                    site: site(logical),
                    weight: w.qweight(tensor_name(r, i, logical)?, rows, cols)?,
                    bias: None,
                    input_transform: None,
                })
            };
            let wqkv = lin(lf, "wqkv", 3 * d, d)?;
            let wo = lin(lf, "wo", d, d)?;
            let wi = w.qweight(name("wi")?, 2 * cfg.d_ff, d)?;
            let (wi_input, wi_gate) = split_rows(&wi, cfg.d_ff)?;
            let build = |lf: &mut LinearFactory, s: &str, weight| {
                lf.build(LinearParts {
                    site: site(s),
                    weight,
                    bias: None,
                    input_transform: None,
                })
            };
            let input = build(lf, "wi.input", wi_input)?;
            let gate = build(lf, "wi.gate", wi_gate)?;
            let wo_mlp = lin(lf, "wo_mlp", d, cfg.d_ff)?;
            let ffn = GluFfn::new(
                GluProj::Separate {
                    gate: Box::new(input),
                    up: Box::new(gate),
                },
                wo_mlp,
                GluActivation::GeluErf,
            )?;
            layers.push(EncoderLayer {
                attn_norm,
                wqkv,
                wo,
                mlp_norm: ln(name("mlp_norm")?)?,
                ffn,
                global: rl.kind == "global",
            });
        }
        let params = AttnParams {
            n_head: cfg.n_head,
            n_head_kv: cfg.n_head,
            head_dim: cfg.head_dim(),
            scale: (cfg.head_dim() as f32).powf(-0.5),
        };
        let kctx = *lf.kctx();
        let attn_global = SelfAttention::new(
            params,
            Some(RopeParams::modernbert(cfg.head_dim(), cfg.theta_global)),
            MaskSpec::bidirectional(),
            kctx,
            attn_force,
        )?;
        let attn_local = SelfAttention::new(
            params,
            Some(RopeParams::modernbert(cfg.head_dim(), cfg.theta_local)),
            MaskSpec::modernbert_local(cfg.local_window),
            kctx,
            attn_force,
        )?;
        Ok(Encoder {
            cfg,
            emb,
            emb_norm,
            layers,
            final_norm,
            attn_global,
            attn_local,
        })
    }

    /// `last_hidden_state` of every row, concatenated: `[Σ len, d]`.
    pub fn forward(
        &self,
        rows: &[Vec<u32>],
        adapters: &[AdapterSegment],
        memo: &mut TransformMemo,
    ) -> Result<Tensor<2>> {
        let spans = Spans::new(rows.iter().map(Vec::len).collect());
        let ids: Vec<u32> = rows.iter().flatten().copied().collect();
        let mut h = {
            let _p = crate::profile::span("enc.embed");
            self.emb_norm.forward(self.emb.forward(&ids)?)?
        };
        for (i, l) in self.layers.iter().enumerate() {
            let a = {
                let _p = crate::profile::span("enc.norm");
                match &l.attn_norm {
                    Some(n) => n.forward(h.clone())?,
                    None => h.clone(),
                }
            };
            let qkv = {
                let _p = crate::profile::span("enc.wqkv");
                l.wqkv
                    .forward(a, adapters, memo, MemoKey::new(i, "attn_in"))?
            };
            let attn = if l.global {
                &self.attn_global
            } else {
                &self.attn_local
            };
            let o = {
                let _p = crate::profile::span(if l.global {
                    "enc.attn_global"
                } else {
                    "enc.attn_local"
                });
                attn.forward(qkv, &spans)?
            };
            {
                let _p = crate::profile::span("enc.wo");
                h = h + l
                    .wo
                    .forward(o, adapters, memo, MemoKey::new(i, "attn_out_in"))?;
            }
            let m = {
                let _p = crate::profile::span("enc.norm");
                l.mlp_norm.forward(h.clone())?
            };
            let _p = crate::profile::span("enc.ffn");
            h = h + l.ffn.forward(m, adapters, memo, i)?;
        }
        let _p = crate::profile::span("enc.final_norm");
        self.final_norm.forward(h)
    }

    /// Ids of the attention kernels in use (global, local).
    pub fn attention_kernels(&self) -> (&'static str, &'static str) {
        (self.attn_global.kernel_id(), self.attn_local.kernel_id())
    }
}

impl LinearSites for Encoder {
    fn visit_linears(&self, f: &mut dyn FnMut(&Linear)) {
        for l in &self.layers {
            f(&l.wqkv);
            f(&l.wo);
            l.ffn.visit_linears(f);
        }
    }
}
