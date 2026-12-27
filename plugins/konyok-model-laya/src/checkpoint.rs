// SPDX-License-Identifier: Apache-2.0

//! One Laya checkpoint (`english` = the snapshot root, `multilingual` = its sub-directory), each
//! opened as its own [`WeightSource`]: tokenizer, sequence limits, calibration, encoder and head.

use crate::calibration::Calibration;
use crate::encoder::Encoder;
use crate::head::{Head, RowMeta};
use crate::question::{Row, SeqTokenizer};
use crate::weights::Weights;
use burn::tensor::Tensor;
use konyok_core::{Error, Result};
use konyok_graph::{AdapterHook, LinearFactory, LinearSites, TransformMemo};
use konyok_loader::arch::ResolvedArch;
use konyok_loader::source::WeightSource;
use konyok_ops::KernelCtx;
use konyok_tokenizer::Tokenizer;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The tokenizer facts `build_sequence` needs, from the checkpoint's `tokenizer_config.json`.
#[derive(Debug)]
pub struct LayaTokenizer {
    pub inner: Box<dyn Tokenizer>,
    pub mask_text: String,
    pub mask: u32,
    pub cls: u32,
    pub sep: u32,
    pub pad: u32,
}

impl LayaTokenizer {
    pub fn from_source(source: &dyn WeightSource) -> Result<LayaTokenizer> {
        let inner = konyok_tokenizer::tokenizer_for(source)?;
        let sp = inner.special().clone();
        let need = |what: &str, v: Option<u32>| {
            v.ok_or_else(|| {
                Error::Format(format!(
                    "{}: tokenizer has no {what} token",
                    source.path().display()
                ))
            })
        };
        let mask = need("mask", sp.mask)?;
        let mask_text = String::from_utf8(inner.token_bytes(mask)?)
            .map_err(|_| Error::Format("mask token is not UTF-8".into()))?;
        Ok(LayaTokenizer {
            mask,
            mask_text,
            cls: need("cls", sp.cls)?,
            sep: need("sep", sp.sep)?,
            pad: need("pad", sp.pad)?,
            inner,
        })
    }
}

impl SeqTokenizer for LayaTokenizer {
    fn ids(&self, text: &str) -> Result<Vec<u32>> {
        self.inner.encode(text, false)
    }
    fn mask_text(&self) -> &str {
        &self.mask_text
    }
    fn mask_id(&self) -> u32 {
        self.mask
    }
    fn cls_id(&self) -> u32 {
        self.cls
    }
    fn sep_id(&self) -> u32 {
        self.sep
    }
}

/// One loaded checkpoint.
#[derive(Debug)]
pub struct LayaCheckpoint {
    pub path: PathBuf,
    pub tok: LayaTokenizer,
    pub max_len: usize,
    pub head_max_len: usize,
    pub calibration: Calibration,
    pub encoder: Encoder,
    pub head: Head,
    pub weights_sha256: String,
    pub weights_file_bytes: u64,
    /// Bytes held once loaded: every tensor decoded to f32 except the token embedding (kept in its
    /// stored F16 form and decoded per lookup) — the same rule as the registry estimate.
    pub held_bytes: u64,
    /// The device the weights live on.
    pub device: burn::tensor::Device,
}

/// Raw outputs of one forward over a call's rows.
#[derive(Debug, Clone, PartialEq)]
pub struct RowsOut {
    /// Per row, its option logits (f32).
    pub logits: Vec<Vec<f32>>,
    /// Per row, `softmax(act_logits)[0]` (f32) and the act logits.
    pub act_p0: Vec<f32>,
    pub act_logits: Vec<[f32; 2]>,
}

fn hp_usize(r: &ResolvedArch, k: &str) -> Result<usize> {
    usize::try_from(r.hp_u64(k)?).map_err(|_| Error::Format(format!("{k} overflows")))
}

/// The parsed `rl_agent_config.json` of a checkpoint directory.
pub fn read_agent_config(dir: &Path) -> Result<Value> {
    let p = dir.join("rl_agent_config.json");
    let b = std::fs::read(&p).map_err(|e| Error::io(p.display().to_string(), e))?;
    serde_json::from_slice(&b).map_err(|e| Error::Format(format!("{}: {e}", p.display())))
}

impl LayaCheckpoint {
    /// Build a checkpoint from its resolved spec and source.
    pub fn load(
        path: &Path,
        source: Arc<dyn WeightSource>,
        resolved: &ResolvedArch,
        device: &burn::tensor::Device,
        kctx: KernelCtx,
        qmatmul_force: Option<String>,
        attn_force: Option<&str>,
    ) -> Result<LayaCheckpoint> {
        let dir = if path.is_dir() {
            path.to_path_buf()
        } else {
            path.parent().map(Path::to_path_buf).unwrap_or_default()
        };
        let tok = LayaTokenizer::from_source(source.as_ref())?;
        let weights = Weights::new(source.clone(), device);
        let mut lf = LinearFactory::new(kctx, device).with_force(qmatmul_force);
        let encoder = Encoder::load(resolved, &weights, &mut lf, attn_force)?;
        let head = Head::load(resolved, &weights, &mut lf, encoder.cfg.d_model, attn_force)?;
        konyok_graph::check_unique_sites(&encoder)?;
        konyok_graph::check_unique_sites(&head)?;
        let calibration = Calibration::from_config(&read_agent_config(&dir)?);
        let weights_file_bytes = source
            .tensor_names()
            .iter()
            .map(|n| source.tensor(n).map(|t| t.bytes.len() as u64))
            .sum::<Result<u64>>()?;
        Ok(LayaCheckpoint {
            path: dir,
            max_len: hp_usize(resolved, "max_len")?,
            head_max_len: hp_usize(resolved, "head_max_len")?,
            tok,
            calibration,
            encoder,
            head,
            weights_sha256: source.weights_sha256()?,
            weights_file_bytes,
            held_bytes: crate::checkpoint_estimate(source.as_ref(), resolved)?,
            device: device.clone(),
        })
    }

    /// Run the encoder and the head over `rows` (one call), with `adapter` on every head site.
    pub fn forward_rows(
        &self,
        rows: &[(Row, usize)],
        adapter: Option<&Arc<dyn AdapterHook>>,
    ) -> Result<(Tensor<1>, Tensor<2>)> {
        if rows.is_empty() {
            return Err(Error::InvalidInput("laya: no question rows".into()));
        }
        let mut memo = TransformMemo::new();
        let ids: Vec<Vec<u32>> = rows.iter().map(|(r, _)| r.ids.clone()).collect();
        let h = self.encoder.forward(&ids, &[], &mut memo)?;
        let meta: Vec<RowMeta> = rows
            .iter()
            .map(|(r, qt)| RowMeta {
                len: r.ids.len(),
                markers: r.markers.clone(),
                qtype: *qt,
            })
            .collect();
        let _p = crate::profile::span("head");
        let out = self.head.forward(h, &meta, adapter, &mut memo)?;
        Ok((out.logits, out.act_logits))
    }

    /// [`forward_rows`](Self::forward_rows) read back to the host (serving).
    pub fn run_rows(
        &self,
        rows: &[(Row, usize)],
        adapter: Option<&Arc<dyn AdapterHook>>,
    ) -> Result<RowsOut> {
        let (logits, act) = self.forward_rows(rows, adapter)?;
        let lv = logits
            .try_to_vec_as::<f32>()
            .map_err(|e| Error::Backend(format!("laya: reading logits: {e:?}")))?;
        let av = act
            .try_to_vec_as::<f32>()
            .map_err(|e| Error::Backend(format!("laya: reading act logits: {e:?}")))?;
        let mut out = RowsOut {
            logits: Vec::with_capacity(rows.len()),
            act_p0: Vec::with_capacity(rows.len()),
            act_logits: Vec::with_capacity(rows.len()),
        };
        let mut at = 0;
        for (i, (r, _)) in rows.iter().enumerate() {
            let k = r.markers.len();
            out.logits.push(lv[at..at + k].to_vec());
            at += k;
            let a = [av[2 * i], av[2 * i + 1]];
            let p = crate::head::softmax_f32(&a);
            out.act_p0.push(p[0]);
            out.act_logits.push(a);
        }
        Ok(out)
    }

    /// Every linear site, encoder then head (forward order).
    pub fn sites(&self) -> Vec<konyok_graph::LinearSite> {
        let mut s = self.encoder.linear_sites();
        s.extend(self.head.linear_sites());
        s
    }
}

impl LinearSites for LayaCheckpoint {
    fn visit_linears(&self, f: &mut dyn FnMut(&konyok_graph::Linear)) {
        self.encoder.visit_linears(f);
        self.head.visit_linears(f);
    }
}
