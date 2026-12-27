// SPDX-License-Identifier: Apache-2.0

//! Task EB4 (H), konyok-m2b §5 (line numbers at `4c1df10`): training on a [`GraphModel`].
//! `open` ← `dy:lib.rs:1153–1182`; `Trainable::loss` ← `1356–1381`, with `train_tokens` ←
//! `1119–1150` and `train_logits` ← `1077–1117` (rows from the sequences, an `Eager`, the tiling
//! of `{t: Many, adapters}`, `eager::run::run` with no caches, logits = the value `g.logits`).

use crate::arch::GraphArch;
use crate::eager::cx::Eager;
use crate::eager::liveness::Liveness;
use crate::eager::vals::Dyn;
use crate::model::GraphModel;
use burn::tensor::activation;
use burn::tensor::{Device, Int, Tensor, TensorData};
use konyok_backend::BackendCaps;
use konyok_core::{Error, Result};
use konyok_graph::{
    AdapterHook, ForwardBatch, LoadOptions, LoadRequest, SeqChunk, segments_for_batch,
};
use konyok_ir::kernel::RunCx;
use konyok_ir::ty::SeqRows;
use konyok_ir::{CallClass, SeqBucket, TBucket};
use konyok_loader::MetaValue;
use konyok_loader::source::WeightSource;
use konyok_train::kernel::QMatmulAutodiff;
use konyok_train::{TrainBatch, Trainable};
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

/// Open the checkpoint at `path` as the graph model of compiled-in MDF `id` (the [`Trainable`]
/// view): open → match → resolve → transforms → `GraphModel::load` (through
/// [`GraphArch::load_graph`], so the `extra["mdf"]` overrides apply as when serving).
///
/// On a CubeCL device the matmuls that serving selects are kernels outside the autodiff graph, so
/// the linear layers take [`QMatmulAutodiff`] there unless `options` pin a kernel.
pub fn open(
    id: &str,
    path: &Path,
    device: Device,
    caps: BackendCaps,
    options: &LoadOptions,
) -> Result<GraphModel> {
    std::hint::black_box(konyok_models::__konyok_plugin_anchor());
    let def = konyok_mdf::MdfRegistry::require(id)?.def();
    let source: Arc<dyn WeightSource> = Arc::from(konyok_loader::open_weights(path)?);
    if !builtin_accepts(def.yaml, source.metadata())? {
        return Err(Error::InvalidInput(format!(
            "{}: not a {id} checkpoint",
            path.display()
        )));
    }
    let arch = GraphArch { id: def.id };
    let resolved = konyok_graph::resolve_builtin_mdf(def.id, source.as_ref())?;
    resolved.check_tensors(source.as_ref())?;
    let transforms = konyok_loader::transform::plan_all(source.as_ref())?;
    let mut options = options.clone();
    if !konyok_backend::is_flex(&device) {
        options
            .kernel_force
            .entry("qmatmul".into())
            .or_insert_with(|| QMatmulAutodiff::ID.into());
    }
    arch.load_graph(LoadRequest {
        path,
        source,
        resolved,
        transforms,
        device,
        caps,
        options: &options,
    })
}

/// The built-in MDF's `match` block against `meta` (as `ArchSpec::matches`).
fn builtin_accepts(yaml: &str, meta: &konyok_loader::Metadata) -> Result<bool> {
    let lim = konyok_mdf::Limits::DEFAULT;
    let mdf = konyok_mdf::schema::from_node(&konyok_mdf::yaml::parse(yaml, &lim)?)?;
    let Some(m) = mdf.matcher else {
        return Ok(false);
    };
    let s = |k: &str| meta.get(k).and_then(MetaValue::as_str);
    let lists_empty = m.gguf_architecture.is_empty() && m.hf_model_type.is_empty();
    let listed = s("general.architecture")
        .is_some_and(|a| m.gguf_architecture.iter().any(|x| x == a))
        || s("hf.config.model_type").is_some_and(|t| m.hf_model_type.iter().any(|x| x == t));
    Ok(
        (!lists_empty || !m.metadata_equals.is_empty() || !m.requires_keys.is_empty())
            && (lists_empty || listed)
            && m.metadata_equals
                .iter()
                .all(|(k, v)| meta.get(k).is_some_and(|x| x.loose_eq(v)))
            && m.requires_keys.iter().all(|k| meta.get(k).is_some()),
    )
}

impl GraphModel {
    /// Full-sequence logits `[Σ len, vocab]` without a cache (training path: the eager kernels
    /// are burn ops, so the autodiff graph reaches every adapter, through every loop instance).
    pub fn train_logits(
        &self,
        seqs: &[Vec<u32>],
        hook: Option<&Arc<dyn AdapterHook>>,
    ) -> Result<Tensor<2>> {
        if seqs.is_empty() || seqs.iter().any(Vec::is_empty) {
            return Err(Error::InvalidInput(format!(
                "{}: empty batch or sequence",
                self.info.arch
            )));
        }
        let batch = ForwardBatch {
            seqs: seqs
                .iter()
                .map(|s| SeqChunk {
                    tokens: s.clone(),
                    pos0: 0,
                    all_logits: true,
                    adapter: hook.cloned(),
                    media: Vec::new(),
                })
                .collect(),
        };
        let mut rows = Vec::with_capacity(seqs.len());
        let mut tokens = Vec::new();
        for (i, s) in seqs.iter().enumerate() {
            let r0 = tokens.len();
            tokens.extend_from_slice(s);
            rows.push(SeqRows {
                rows: r0..tokens.len(),
                pos0: 0,
                slot: i,
                shift: 0,
            });
        }
        let n = tokens.len();
        let adapters = segments_for_batch(&batch);
        let mut e = Eager::new(self.ops, self.kctx, self.device.clone(), self.g.vals.len());
        e.out_rows = (0..n).collect();
        e.out_adapters = adapters.clone();
        e.adapters = adapters;
        e.kv_cells = self.kv_cells;
        e.vals[0] = Some(Dyn::Ids(tokens));
        let class = CallClass {
            t: TBucket::Many,
            seqs: if seqs.len() == 1 {
                SeqBucket::One
            } else {
                SeqBucket::Many
            },
            tapped: false,
            adapters: !e.adapters.is_empty(),
            chain: false,
            replay: false,
        };
        let logits = self
            .g
            .logits
            .ok_or_else(|| Error::Internal("graph: no logits".into()))?;
        let tiler = self.tiler();
        tiler.run(
            class,
            tiler.tiling(class)?,
            BTreeSet::new(),
            &mut Liveness::new(&self.g, &[logits]),
            &mut RunCx {
                g: &self.g,
                seqs: &rows,
                caches: &mut [],
                tap: None,
                x: &mut e,
            },
            |_, _| (),
        )?;
        e.vals[logits as usize]
            .as_ref()
            .ok_or_else(|| Error::Internal("logits not computed".into()))?
            .a2()
    }

    /// The sequences of a training batch `{"tokens": [[ids...], ...]}`: every id below the
    /// vocabulary, every sequence at least 2 tokens, at least one sequence.
    fn train_tokens(&self, batch: &TrainBatch) -> Result<Vec<Vec<u32>>> {
        let arch = &self.info.arch;
        let bad = |m: String| Error::InvalidInput(format!("{arch} train batch: {m}"));
        let arr = batch
            .payload
            .get("tokens")
            .and_then(|t| t.as_array())
            .ok_or_else(|| bad("expected {\"tokens\": [[ids...], ...]}".into()))?;
        let vocab = self.info.vocab_size.unwrap_or(0);
        let mut out = Vec::with_capacity(arr.len());
        for s in arr {
            let ids = s
                .as_array()
                .ok_or_else(|| bad("a sequence is not an array".into()))?;
            let seq = ids
                .iter()
                .map(|id| {
                    id.as_u64()
                        .and_then(|v| u32::try_from(v).ok())
                        .filter(|&v| (v as usize) < vocab)
                        .ok_or_else(|| bad(format!("token {id} is not an id below {vocab}")))
                })
                .collect::<Result<Vec<u32>>>()?;
            if seq.len() < 2 {
                return Err(bad("every sequence needs at least 2 tokens".into()));
            }
            out.push(seq);
        }
        if out.is_empty() {
            return Err(bad("no sequences".into()));
        }
        Ok(out)
    }
}

impl Trainable for GraphModel {
    fn device(&self) -> Device {
        self.device.clone()
    }

    /// Mean next-token cross-entropy over every position but each sequence's last.
    fn loss(&self, batch: &TrainBatch, hook: &Arc<dyn AdapterHook>) -> Result<Tensor<1>> {
        let seqs = self.train_tokens(batch)?;
        let logits = self.train_logits(&seqs, Some(hook))?;
        let mut rows = Vec::new();
        let mut targets = Vec::new();
        let mut row = 0i32;
        for s in &seqs {
            for (j, &t) in s.iter().enumerate().skip(1) {
                rows.push(row + j as i32 - 1);
                targets.push(t as i32);
            }
            row += s.len() as i32;
        }
        let m = rows.len();
        let dev = logits.device();
        let rows = Tensor::<1, Int>::from_data(TensorData::new(rows, [m]), &dev);
        let tg = Tensor::<2, Int>::from_data(TensorData::new(targets, [m, 1]), &dev);
        let lp = activation::log_softmax(logits.select(0, rows), 1);
        Ok(lp.gather(1, tg).mean().neg())
    }
}
