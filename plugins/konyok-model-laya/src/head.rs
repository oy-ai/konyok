// SPDX-License-Identifier: Apache-2.0

//! The decision head of `laya.common.DecisionModel`:
//!
//! ```text
//! h = encoder(ids) + type_emb[qtype]
//! 2 x torch TransformerEncoderLayer (norm_first, ReLU, d/64 heads, FFN 4d, LayerNorm with bias):
//!     h = h + out_proj(MHA(in_proj(norm1(h))));  h = h + linear2(relu(linear1(norm2(h))))
//! logits[k] = scorer(h[marker k])     scorer = LayerNorm -> Linear(d, d) -> GELU -> Linear(d, 1)
//! p = softmax(logits); feats = [top1, top1 - top2, H(p)/log(max(k, 2)), max(k, 2)/255]
//! act = act_head([h[CLS] ; feats])   act_head = Linear(d + 4, 256) -> GELU -> Linear(256, 2)
//! ```
//!
//! Every linear is an `konyok_graph::Linear` site (`head.layers.{l}.{in_proj,out_proj,linear1,linear2}`,
//! `scorer.fc1`, `scorer.fc2`, `act_head.fc1`, `act_head.fc2`), so a per-request LoRA applies to it
//! and `konyok-train` can train it. `feats` are computed from the logits *detached* (torch:
//! `softmax(logits.detach())`), as the reference does.

use crate::attn::{SelfAttention, Spans};
use crate::encoder::global_name;
use crate::weights::Weights;
use burn::tensor::{Int, Tensor, TensorData, activation};
use konyok_attn::{AttnParams, MaskSpec};
use konyok_core::{Error, Result};
use konyok_graph::{
    AdapterSegment, LayerNorm, Linear, LinearFactory, LinearParts, LinearSites, MemoKey,
    TransformMemo,
};
use konyok_loader::arch::ResolvedArch;

/// The default eps of torch's `nn.LayerNorm` (the head's layers and the scorer's).
const TORCH_LAYER_NORM_EPS: f64 = 1e-5;

#[derive(Debug)]
struct HeadLayer {
    norm1: LayerNorm,
    in_proj: Linear,
    out_proj: Linear,
    norm2: LayerNorm,
    linear1: Linear,
    linear2: Linear,
}

/// The head's per-row inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowMeta {
    /// Row length (tokens).
    pub len: usize,
    /// `[MASK]` marker positions inside the row.
    pub markers: Vec<usize>,
    /// `type_emb` row (0 choice, 1 score, 2 noul).
    pub qtype: usize,
}

/// Head outputs, unrounded (f32 as torch computes them).
pub struct HeadOut {
    /// `[Σ markers]` option logits, row by row (graph-carrying when an adapter is attached).
    pub logits: Tensor<1>,
    /// `[rows, 2]` act-head logits.
    pub act_logits: Tensor<2>,
}

impl std::fmt::Debug for HeadOut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HeadOut")
            .field("logits", &self.logits.dims())
            .field("act_logits", &self.act_logits.dims())
            .finish()
    }
}

/// The decision head.
#[derive(Debug)]
pub struct Head {
    d: usize,
    type_emb: Tensor<2>,
    layers: Vec<HeadLayer>,
    attn: SelfAttention,
    scorer_norm: LayerNorm,
    scorer_fc1: Linear,
    scorer_fc2: Linear,
    act_fc1: Linear,
    act_fc2: Linear,
}

impl Head {
    pub fn load(
        r: &ResolvedArch,
        w: &Weights,
        lf: &mut LinearFactory,
        d: usize,
        attn_force: Option<&str>,
    ) -> Result<Head> {
        let n_layers = usize::try_from(r.hp_u64("head_layers")?)
            .map_err(|_| Error::Format("head_layers overflows".into()))?;
        if n_layers != 2 {
            return Err(Error::Unsupported(format!(
                "laya head: {n_layers} layers (the spec maps 2)"
            )));
        }
        let ln = |p: &str| -> Result<LayerNorm> {
            LayerNorm::new(
                w.t1(global_name(r, &format!("{p}_w"))?, d)?,
                Some(w.t1(global_name(r, &format!("{p}_b"))?, d)?),
                TORCH_LAYER_NORM_EPS,
            )
        };
        let lin = |lf: &mut LinearFactory, site: String, p: &str, rows: usize, cols: usize| {
            lf.build(LinearParts {
                site,
                weight: w.qweight(global_name(r, &format!("{p}_w"))?, rows, cols)?,
                bias: Some(w.t1(global_name(r, &format!("{p}_b"))?, rows)?),
                input_transform: None,
            })
        };
        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let p = |s: &str| format!("head{l}_{s}");
            let site = |s: &str| format!("head.layers.{l}.{s}");
            layers.push(HeadLayer {
                norm1: ln(&p("norm1"))?,
                in_proj: lin(lf, site("in_proj"), &p("in_proj"), 3 * d, d)?,
                out_proj: lin(lf, site("out_proj"), &p("out_proj"), d, d)?,
                norm2: ln(&p("norm2"))?,
                linear1: lin(lf, site("linear1"), &p("linear1"), 4 * d, d)?,
                linear2: lin(lf, site("linear2"), &p("linear2"), d, 4 * d)?,
            });
        }
        let act_hidden = w
            .source
            .tensor(global_name(r, "act_fc1_w")?)?
            .shape
            .first()
            .copied()
            .unwrap_or(0);
        let n_head = (d / 64).max(1);
        if !d.is_multiple_of(n_head) {
            return Err(Error::Format(format!("laya head: d {d} vs {n_head} heads")));
        }
        let params = AttnParams {
            n_head,
            n_head_kv: n_head,
            head_dim: d / n_head,
            scale: ((d / n_head) as f32).powf(-0.5),
        };
        let attn = SelfAttention::new(
            params,
            None,
            MaskSpec::bidirectional(),
            *lf.kctx(),
            attn_force,
        )?;
        Ok(Head {
            d,
            type_emb: w.t2(global_name(r, "type_emb")?, 3, d)?,
            layers,
            attn,
            scorer_norm: ln("scorer_norm")?,
            scorer_fc1: lin(lf, "scorer.fc1".into(), "scorer_fc1", d, d)?,
            scorer_fc2: lin(lf, "scorer.fc2".into(), "scorer_fc2", 1, d)?,
            act_fc1: lin(lf, "act_head.fc1".into(), "act_fc1", act_hidden, d + 4)?,
            act_fc2: lin(lf, "act_head.fc2".into(), "act_fc2", 2, act_hidden)?,
        })
    }

    /// `h`: encoder output `[Σ len, d]` of `rows`; `adapter` (one hook for the whole call) is
    /// applied at every head site.
    ///
    /// The outputs read, per row, its CLS then its markers. The last layer's attention runs over
    /// every token (all are keys), but its output projection, FFN and residual are row-wise, so they
    /// run on the read rows only (exact: the other rows' results are never read).
    pub fn forward(
        &self,
        h: Tensor<2>,
        rows: &[RowMeta],
        adapter: Option<&std::sync::Arc<dyn konyok_graph::AdapterHook>>,
        memo: &mut TransformMemo,
    ) -> Result<HeadOut> {
        let spans = Spans::new(rows.iter().map(|r| r.len).collect());
        let [t, d] = h.dims();
        if t != spans.total() || d != self.d {
            return Err(Error::InvalidInput(format!(
                "laya head: hidden {:?}, expected [{}, {}]",
                h.dims(),
                spans.total(),
                self.d
            )));
        }
        let seg = |n: usize| -> Vec<AdapterSegment> {
            adapter
                .map(|a| vec![AdapterSegment::all(n, a.clone())])
                .unwrap_or_default()
        };
        let tok_seg = seg(t);
        let qt: Vec<i32> = rows
            .iter()
            .flat_map(|r| std::iter::repeat_n(r.qtype as i32, r.len))
            .collect();
        if rows.iter().any(|r| r.qtype > 2) {
            return Err(Error::InvalidInput("laya head: qtype out of range".into()));
        }
        let qt = Tensor::<1, Int>::from_data(TensorData::new(qt, [t]), &self.type_emb.device());
        let mut read_idx: Vec<i32> = Vec::new();
        let mut marker_idx: Vec<i32> = Vec::new();
        let mut cls_idx: Vec<i32> = Vec::with_capacity(rows.len());
        for (r, &o) in rows.iter().zip(&spans.offsets) {
            cls_idx.push(read_idx.len() as i32);
            read_idx.push(o as i32);
            for &m in &r.markers {
                if m >= r.len {
                    return Err(Error::InvalidInput(format!(
                        "laya head: marker {m} beyond a {}-token row",
                        r.len
                    )));
                }
                marker_idx.push(read_idx.len() as i32);
                read_idx.push((o + m) as i32);
            }
        }
        let n_read = read_idx.len();
        let read_seg = seg(n_read);
        let mut x = h + self.type_emb.clone().select(0, qt);
        let n_layers = self.layers.len();
        for (l, layer) in self.layers.iter().enumerate() {
            let slot = 1000 + l;
            let a = layer.norm1.forward(x.clone())?;
            let qkv = layer
                .in_proj
                .forward(a, &tok_seg, memo, MemoKey::new(slot, "attn_in"))?;
            let mut o = self.attn.forward(qkv, &spans)?;
            let mut rows_seg = &tok_seg;
            if l + 1 == n_layers {
                let ri = Tensor::<1, Int>::from_data(
                    TensorData::new(read_idx.clone(), [n_read]),
                    &x.device(),
                );
                o = o.select(0, ri.clone());
                x = x.select(0, ri);
                rows_seg = &read_seg;
            }
            x = x + layer
                .out_proj
                .forward(o, rows_seg, memo, MemoKey::new(slot, "attn_out_in"))?;
            let f = layer.norm2.forward(x.clone())?;
            let f = layer
                .linear1
                .forward(f, rows_seg, memo, MemoKey::new(slot, "ffn_in"))?;
            let f = activation::relu(f);
            x = x + layer
                .linear2
                .forward(f, rows_seg, memo, MemoKey::new(slot, "ffn_down_in"))?;
        }
        if n_layers == 0 {
            let ri = Tensor::<1, Int>::from_data(TensorData::new(read_idx, [n_read]), &x.device());
            x = x.select(0, ri);
        }
        let n_m = marker_idx.len();
        if n_m == 0 {
            return Err(Error::InvalidInput("laya head: no option markers".into()));
        }
        let xdev = x.device();
        let mi = Tensor::<1, Int>::from_data(TensorData::new(marker_idx, [n_m]), &xdev);
        let m = x.clone().select(0, mi);
        let m = self.scorer_norm.forward(m)?;
        let mseg = seg(n_m);
        let m = self
            .scorer_fc1
            .forward(m, &mseg, memo, MemoKey::new(2000, "scorer_in"))?;
        let m = activation::gelu(m);
        let logits = self
            .scorer_fc2
            .forward(m, &mseg, memo, MemoKey::new(2000, "scorer_out_in"))?
            .reshape([n_m]);
        let lv = logits
            .clone()
            .try_to_vec_as::<f32>()
            .map_err(|e| Error::Backend(format!("laya head: reading logits: {e:?}")))?;
        let mut feats = Vec::with_capacity(rows.len() * 4);
        let mut at = 0;
        for r in rows {
            let k = r.markers.len();
            feats.extend(act_features(&lv[at..at + k]));
            at += k;
        }
        let n = rows.len();
        let ci = Tensor::<1, Int>::from_data(TensorData::new(cls_idx, [n]), &xdev);
        let pooled = x.select(0, ci);
        let feats = Tensor::<2>::from_data(TensorData::new(feats, [n, 4]), &pooled.device());
        let a = Tensor::cat(vec![pooled, feats], 1);
        let aseg = seg(n);
        let a = self
            .act_fc1
            .forward(a, &aseg, memo, MemoKey::new(3000, "act_in"))?;
        let a = activation::gelu(a);
        let act_logits = self
            .act_fc2
            .forward(a, &aseg, memo, MemoKey::new(3000, "act_out_in"))?;
        Ok(HeadOut { logits, act_logits })
    }
}

/// `[top1, top1 - top2, entropy / log(k), k / 255]` with `k = max(markers, 2)`, from the raw option
/// logits of one row (torch f32: softmax, `log(clamp_min(p, 1e-9))`, `topk`).
pub fn act_features(logits: &[f32]) -> [f32; 4] {
    let k_true = logits.len();
    let p = softmax_f32(logits);
    let k = k_true.max(2) as f32;
    let mut ent = 0.0f32;
    for &x in &p {
        ent += x * x.max(1e-9).ln();
    }
    let ent = -ent / k.ln();
    let mut sorted = p.clone();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let top1 = sorted.first().copied().unwrap_or(0.0);
    let top2 = sorted.get(1).copied().unwrap_or(0.0);
    [top1, top1 - top2, ent, k / 255.0]
}

/// torch `softmax` over one row in f32 (max-subtracted).
pub fn softmax_f32(z: &[f32]) -> Vec<f32> {
    let m = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = z.iter().map(|&x| (x - m).exp()).collect();
    let s: f32 = e.iter().sum();
    e.iter().map(|&x| x / s).collect()
}

impl LinearSites for Head {
    fn visit_linears(&self, f: &mut dyn FnMut(&Linear)) {
        for l in &self.layers {
            f(&l.in_proj);
            f(&l.out_proj);
            f(&l.linear1);
            f(&l.linear2);
        }
        f(&self.scorer_fc1);
        f(&self.scorer_fc2);
        f(&self.act_fc1);
        f(&self.act_fc2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn features_of_one_option_pad_like_the_reference() {
        let f = act_features(&[3.0]);
        assert_eq!(f, [1.0, 1.0, 0.0, 2.0 / 255.0]);
        let f = act_features(&[0.0, 0.0]);
        assert!((f[0] - 0.5).abs() < 1e-7 && f[1] == 0.0 && (f[2] - 1.0).abs() < 1e-6);
    }
}
