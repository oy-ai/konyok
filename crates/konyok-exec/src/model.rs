// SPDX-License-Identifier: Apache-2.0

//! [`GraphModel`]: a `CausalLm` for any resolved MDF. The struct is the contract (D3, O); the
//! bodies are task E06 (S) ← `plugins/konyok-model-qwen35/src/model.rs:460–545` (`Model`,
//! `LinearSites`, `CausalLm::{cache_layout, forward, forward_verify}`), `613–676` (the forward:
//! embed, schedule, layers) and `747–760` (advance the caches) at `4c1df10`.

use crate::eager::cx::{Eager, Loader};
use crate::eager::lightops::LightOps;
use crate::eager::liveness::{LivePeak, Liveness};
use crate::eager::run::{Tiler, kernels, lock};
use crate::eager::vals::Dyn;
use crate::eager::{batch, head};
use burn::tensor::Device;
use konyok_core::{Bytes, DType, Error, MemoryUsage, Result};
use konyok_graph::{
    CacheLayout, CausalLm, ForwardBatch, ForwardCtx, ForwardOutput, LayerSchedule, Linear,
    LinearFactory, LinearSites, LoadOptions, LoadRequest, Model, ModelInfo, SeqChunk,
    SequenceCache, VerifyOutput, segments_for_batch,
};
use konyok_ir::kernel::{Prep, RunCx};
use konyok_ir::ty::{Dim, Graph, NodeId};
use konyok_ir::{CallClass, Kernel, SeqBucket, TBucket};
use konyok_loader::arch::ModelFamily;
use konyok_mdf::Resolved;
use konyok_mdf::resolved::Val;
use konyok_ops::KernelCtx;
use konyok_plan::Step;
use konyok_plan::cache::Plans;
use konyok_tokenizer::{TokenId, Tokenizer};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

/// A lift whose prepared state owns linears outside the loader's memo (`Loader::linears`): its
/// visit hook, so [`GraphModel`]'s `visit_linears` reaches every linear of the model whatever the
/// fusion (LoRA, adapters and training need each site). `visit` answers `false` for a prep that is
/// not its own.
pub trait PrepLinears: konyok_core::Plugin {
    fn visit(&self, p: &Prep, f: &mut dyn FnMut(&Linear)) -> bool;
}

konyok_core::declare_registry!(
    /// The visit hooks of the lifts that own linears (`src/f/*.rs`).
    pub PrepLinearsRegistry => dyn PrepLinears
);

/// A loaded model run by the eager executor.
pub struct GraphModel {
    pub info: ModelInfo,
    pub r: Arc<Resolved>,
    pub g: Graph,
    /// The registered kernels of the eager backend (`Backend::Burn`) that this profile allows.
    pub ks: Vec<&'static dyn Kernel>,
    /// Tilings per call class (`fusion.disable` = the merged map's, a `,`-list of kernel ids:
    /// [`crate::force::merged`]).
    pub plans: Mutex<Plans>,
    /// Prepared state per (kernel id, match root): built once, shared by every class's tiling.
    pub preps: Mutex<BTreeMap<(&'static str, NodeId), Arc<Prep>>>,
    /// The weights loaded so far (kernels prepared later load through it).
    pub ld: Mutex<Loader>,
    pub tokenizer: Box<dyn Tokenizer>,
    pub ops: LightOps,
    pub kctx: KernelCtx,
    pub kv_dtype: DType,
    /// The cache layout under the sequential schedule, one slot per state
    /// (`konyok_ir::build::cache_layout`), resolved at load: what [`CausalLm::cache_layout`] and the
    /// decode replay read.
    pub layout: CacheLayout,
    /// GgmlCpu emulation: the oracle's KV-cell count (`LoadOptions::extra.ggml_kv_cells`, default
    /// `n_ctx`, as `Qwen35Options`).
    pub kv_cells: usize,
    pub device: Device,
    /// The decode replay runner (`crate::replay`, R01).
    pub(crate) replay: Mutex<crate::replay::Runner>,
    /// What the last forward held at most ([`GraphModel::live_peak`]).
    pub(crate) live_peak: Mutex<LivePeak>,
    /// The vision encoder of the model's images (`attach` kind `vision`, V12-21; `None`: text only).
    pub vision: Option<Arc<dyn konyok_media::VisionEncoder>>,
    /// The graph's `inject` uses M-RoPE positions (read once at load, V12-20).
    pub(crate) mrope: bool,
    /// Bytes the vision encoder holds (V12-21; 0 without one), counted in `memory()`.
    pub(crate) vision_bytes: u64,
    /// Encoder rows by image key (V12-20: encoded on first use; a few kept).
    pub(crate) encoded: Mutex<BTreeMap<u64, Arc<konyok_media::Rows>>>,
    /// M6 6S04 (O, 2026-12-09): the model's `plan.lock` state ([`Model::lock_status`]). STUB:
    /// `None` until 6S04a fills it in [`GraphModel::load`] ( row 6S04a).
    pub lock: Option<konyok_graph::LockInfo>,
    /// Why the plan executor did not take the model ([`Model::route`]).
    pub(crate) route_reason: Option<String>,
}

/// Encoded images kept by a [`GraphModel`].
const ENCODED_KEEP: usize = 8;

impl std::fmt::Debug for GraphModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GraphModel")
            .field("info", &self.info)
            .field("nodes", &self.g.nodes.len())
            .finish()
    }
}

/// Task 6S04a (S): the `plan.lock` a [`GraphModel`] loads with, as the [`LockInfo`] its
/// `lock_status` reports plus the lock to pin (`None` = unlocked). `device` is the device class
/// (`format!("{:?}", req.caps.kind).to_lowercase()`: `cpu`, `metal`, ...). The call site in
/// [`GraphModel::load`] (groundwork, in place) pins the returned lock on the `Plans` before the
/// tiling loop, adds the "a pinned kernel declined" note after it and stores the info in
/// `GraphModel::lock`. Return `Ok(Some(..))` in every case (the `Option` is only the stub's
/// `None`); errors are load errors.
///
/// Recipe (this function only; mirror `crates/konyok/src/cmd/mdf/explain.rs` `lock_of`):
/// 1. `mode` = `kernel_force.get("kernels.lock")` (cloned), else
///    `konyok_config::section::<konyok_config::fixed::Kernels>().lock`.
/// 2. `"off"` → `LockInfo { mode, id: None, device, note: None }`, lock `None`.
/// 3. `"auto"` → `crate::lock::pick(r, device)?`: `Some(l)` → id `Some(format!("{}.{device}",
///    r.id))`, note `None`, lock `Some(l)`; `None` → id `None`, note `Some(format!("no built-in
///    lock for {} on {device}", r.id))`, lock `None`.
/// 4. anything else is a file path: `std::fs::read_to_string` (error: `Error::io(path, e)`),
///    `konyok_plan::lock::parse(&text)` (error: `InvalidInput("{path}: {e}")`); then
///    `l.header.mdf != (r.id, r.sha256)` (compare `.0` / `.1`) → `Error::InvalidInput(format!(
///    "plan.lock is for mdf {} {}, not {} {}", ..))`; `l.header.device != device` →
///    `Error::InvalidInput(format!("plan.lock is for device class {}, not {device}", ..))` (the
///    message must name both classes); else id = the file name without `.lock`
///    (`Path::file_name`, `strip_suffix(".lock")`), note `None`, lock `Some(l)`.
///
fn plan_lock(
    r: &Resolved,
    kernel_force: &BTreeMap<String, String>,
    device: &str,
) -> Result<Option<(konyok_graph::LockInfo, Option<konyok_plan::lock::Lock>)>> {
    let info = |mode: String, id: Option<String>, note: Option<String>| konyok_graph::LockInfo {
        mode,
        id,
        device: device.to_string(),
        note,
    };
    let mode = kernel_force
        .get("kernels.lock")
        .cloned()
        .unwrap_or_else(|| {
            konyok_config::section::<konyok_config::fixed::Kernels>()
                .lock
                .clone()
        });
    if mode == "off" {
        return Ok(Some((info(mode, None, None), None)));
    }
    if mode == "auto" {
        let l = crate::lock::pick(r, device)?;
        let id = l.as_ref().map(|_| format!("{}.{}", r.id, device));
        let note = l
            .is_none()
            .then(|| format!("no built-in lock for {} on {device}", r.id));
        return Ok(Some((info(mode, id, note), l)));
    }
    let path = std::path::Path::new(&mode);
    let text = std::fs::read_to_string(path).map_err(|e| Error::io(mode.clone(), e))?;
    let l =
        konyok_plan::lock::parse(&text).map_err(|e| Error::InvalidInput(format!("{mode}: {e}")))?;
    if l.header.mdf != (r.id.clone(), r.sha256.clone()) {
        return Err(Error::InvalidInput(format!(
            "plan.lock is for mdf {} {}, not {} {}",
            l.header.mdf.0, l.header.mdf.1, r.id, r.sha256
        )));
    }
    if l.header.device != device {
        return Err(Error::InvalidInput(format!(
            "plan.lock is for device class {}, not {device}",
            l.header.device
        )));
    }
    let id = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .map(|n| n.strip_suffix(".lock").unwrap_or(&n).to_string());
    Ok(Some((info(mode, id, None), Some(l))))
}

/// R03-why: a model dropped on one thread frees device memory while another may be capturing;
/// the buffers it holds go under the capture lock (the rest of the fields hold none).
impl Drop for GraphModel {
    fn drop(&mut self) {
        let Ok(_g) = konyok_ops::graph::capture_guard(&self.device) else {
            return;
        };
        lock(&self.preps).clear();
        {
            let mut loader = lock(&self.ld);
            loader.linears.clear();
            loader.banks.clear();
            loader.dense.clear();
        }
        *lock(&self.replay) = crate::replay::Runner::default();
    }
}

/// `ggml_kv_cells` (default `n_ctx`) and `skip_sha256` of [`LoadOptions::extra`].
///
/// The draft settings pass where they ask for nothing of the model: it keeps no states to roll back
/// to, and n-gram drafts come from its caller. Drafts from a head are refused.
fn load_extra(options: &LoadOptions) -> Result<(usize, bool)> {
    let (mut kv_cells, mut skip_sha256) = (options.n_ctx, false);
    let none = serde_json::Map::new();
    let extra = match &options.extra {
        serde_json::Value::Null => &none,
        serde_json::Value::Object(m) => m,
        o => return Err(Error::InvalidInput(format!("graph load options: {o}"))),
    };
    for (k, v) in extra {
        let bad = || Error::InvalidInput(format!("graph load options: {k}: {v}"));
        match k.as_str() {
            "ggml_kv_cells" => kv_cells = v.as_u64().ok_or_else(bad)? as usize,
            "skip_sha256" => skip_sha256 = v.as_bool().ok_or_else(bad)?,
            "service" => {}
            "drafter" if v.is_null() || ["none", "off", "ngram"].iter().any(|word| v == word) => {}
            "draft_max" if v.is_null() || v.is_u64() => {}
            "mtp" if v.is_null() || v == false => {}
            "kv_emulate" if v.is_null() || v == "f16" => {}
            "kv_emulate" => return Err(Error::Unsupported(format!("kv_emulate {v}"))),
            _ => {
                return Err(Error::InvalidInput(format!(
                    "graph load options: unknown {k}"
                )));
            }
        }
    }
    Ok((kv_cells, skip_sha256))
}

impl GraphModel {
    /// E06. Build the model of `r` (resolved from `req.source`): `konyok_ir::build::{types, weights,
    /// states}`, the kernels, a [`Loader`], the tokenizer, `ModelInfo` (arch = `r.id`, layers =
    /// `r.kinds.len()`, vocab from the `logits` value type), then tile the call classes
    /// `{t: One}` and `{t: Many}` and prepare their steps, so every weight is loaded here.
    /// Options in `LoadOptions::extra` are `Qwen35Options`' (unknown keys refused).
    ///
    /// Every instance of a looped kind counts as a layer. A `plan.lock` is pinned before the first
    /// tiling and reported after the last one.
    pub fn load(req: LoadRequest<'_>, r: Resolved) -> Result<GraphModel> {
        let (kv_cells, skip_sha256) = load_extra(req.options)?;
        let mut g = konyok_ir::build::types(&r)?;
        konyok_ir::build::weights(&mut g, &r)?;
        konyok_ir::build::states(&mut g)?;
        konyok_ir::build::rows_per_position(&g)?;
        let mut layout = konyok_ir::build::cache_layout(&g, req.options.kv_dtype)?;
        let vocab = match g.logits.and_then(|v| g.vals[v as usize].ty.dims.last()) {
            Some(Dim::C(v)) => *v as usize,
            _ => return Err(Error::Format("graph: no logits of a fixed width".into())),
        };
        let kctx = KernelCtx {
            caps: req.caps,
            numerics: req.options.numerics,
        };
        let ks = kernels();
        let ids: Vec<&str> = ks.iter().map(|kernel| kernel.id()).collect();
        let kernel_force = crate::force::merged(&req.options.kernel_force, &ids)?;
        let mut off = BTreeSet::new();
        for id in kernel_force
            .get("fusion.disable")
            .iter()
            .flat_map(|s| s.split(','))
        {
            let k = ks.iter().find(|k| k.id() == id);
            off.insert(
                k.ok_or_else(|| Error::InvalidInput(format!("fusion.disable: no kernel {id:?}")))?
                    .id(),
            );
        }
        let info = ModelInfo {
            arch: r.id.clone(),
            family: ModelFamily::CausalLm,
            n_layers: g
                .nodes
                .iter()
                .filter_map(|n| n.layer)
                .max()
                .map_or(r.kinds.len(), |l| l as usize + 1),
            vocab_size: Some(vocab),
            n_ctx_train: r
                .hparams
                .get("n_ctx_train")
                .and_then(Val::as_i64)
                .and_then(|n| usize::try_from(n).ok()),
            weights_sha256: if skip_sha256 {
                None
            } else {
                Some(req.source.weights_sha256()?)
            },
            numerics: req.options.numerics,
        };
        for layer in layout.n_slots()..info.n_layers {
            layout.layers.push(konyok_graph::LayerCacheKind::None);
            layout.slot_layer.push(layer);
        }
        let ops = LightOps::new(req.options.numerics);
        let force = kernel_force.get("qmatmul").cloned();
        let ld = Loader {
            source: req.source.clone(),
            r: Arc::new(r),
            factory: LinearFactory::new(kctx, &req.device).with_force(force),
            transforms: req.transforms.clone(),
            kernel_force: kernel_force.clone(),
            device: req.device.clone(),
            kctx,
            ops,
            bytes: 0,
            linears: BTreeMap::new(),
            banks: BTreeMap::new(),
            dense: BTreeMap::new(),
        };
        let mut m = GraphModel {
            info,
            r: ld.r.clone(),
            g,
            plans: Mutex::new(Plans::new(ks.clone(), off)),
            ks,
            preps: Mutex::default(),
            ld: Mutex::new(ld),
            tokenizer: konyok_tokenizer::tokenizer_for(req.source.as_ref())?,
            ops,
            kctx,
            kv_dtype: req.options.kv_dtype,
            layout,
            kv_cells,
            device: req.device.clone(),
            replay: Mutex::default(),
            live_peak: Mutex::default(),
            vision: None,
            vision_bytes: 0,
            mrope: false,
            encoded: Mutex::default(),
            lock: None,
            route_reason: None,
        };
        m.mrope = m.g.nodes.iter().any(|n| {
            n.op == "inject"
                && matches!(n.attrs.get("pos"), Some(konyok_mdf::resolved::AttrVal::Lit(w)) if w == "mrope")
        });
        let device = format!("{:?}", req.caps.kind).to_lowercase();
        let mut pinned = plan_lock(&m.r, &kernel_force, &device)?;
        if let Some((_, Some(l))) = &pinned {
            lock(&m.plans).pin(l)?;
        }
        for t in [TBucket::One, TBucket::Many] {
            let class = CallClass {
                t,
                seqs: SeqBucket::One,
                tapped: false,
                adapters: false,
                chain: false,
                replay: false,
            };
            let held = lock(&m.plans).locked(class);
            let tiler = m.tiler();
            tiler.prepared(&tiler.tiling(class)?)?;
            if let Some((info, Some(_))) = pinned.as_mut()
                && held
                && info.note.is_none()
                && !lock(&m.plans).locked(class)
            {
                info.note = Some(format!("a pinned kernel declined in {class:?}"));
            }
        }
        m.lock = pinned.map(|(info, _)| info);
        Ok(m)
    }

    /// V12-20. The graph inputs `media` (the encoder rows of the images inside this call, in
    /// sequence and span order; [`GraphModel::vision`] encodes an image on first use) and
    /// `media_pos` (`(0, y, x, 0)` per row of each image's grid), empty when there is none.
    fn bind_media(&self, e: &mut Eager, batch: &ForwardBatch, chained: bool) -> Result<()> {
        let inputs = self.r.inputs();
        let id = |name: &str| inputs.iter().find(|(n, _)| *n == name).map(|&(_, v)| v);
        let (Some(mv), Some(pv)) = (id("media"), id("media_pos")) else {
            return Ok(());
        };
        let width = match self.g.vals[mv as usize].ty.dims.last() {
            Some(Dim::C(w)) => *w as usize,
            _ => return Err(Error::Format("graph: `media` has no fixed width".into())),
        };
        let (mut data, mut pos) = (Vec::new(), Vec::new());
        for s in batch.seqs.iter().filter(|_| !chained) {
            let end = s.pos0 + s.tokens.len();
            for sp in s.media.iter().filter(|m| m.at >= s.pos0 && m.at < end) {
                let n = sp.media.n_tokens;
                if sp.at + n > end {
                    return Err(Error::InvalidInput(format!(
                        "image at row {} ({n} rows) is split by a forward call ending at {end}",
                        sp.at
                    )));
                }
                let rows = self.encode(&sp.media)?;
                let [gh, gw] = rows.grid;
                if rows.n != n || rows.dim != width || (gh as usize) * (gw as usize) != n {
                    return Err(Error::Format(format!(
                        "image: {} rows of {} on a {gh}x{gw} grid; the model wants {n} of {width}",
                        rows.n, rows.dim
                    )));
                }
                data.extend_from_slice(&rows.data);
                for y in 0..gh {
                    for x in 0..gw {
                        pos.extend([0, y, x, 0]);
                    }
                }
            }
        }
        let m = data.len() / width;
        e.vals[mv as usize] = Some(Dyn::A2(burn::tensor::Tensor::from_data(
            burn::tensor::TensorData::new(data, [m, width]),
            &self.device,
        )));
        e.vals[pv as usize] = Some(Dyn::Ids(pos));
        Ok(())
    }

    /// The encoder rows of an image, by its key (encoded on first use).
    fn encode(&self, media: &konyok_media::Media) -> Result<Arc<konyok_media::Rows>> {
        if let Some(r) = lock(&self.encoded).get(&media.key) {
            return Ok(r.clone());
        }
        let v = self.vision.as_ref().ok_or_else(|| {
            Error::Unsupported("image input: this model has no vision encoder".into())
        })?;
        let r = Arc::new(v.encode(media)?);
        let mut kept = lock(&self.encoded);
        if kept.len() >= ENCODED_KEEP {
            kept.clear();
        }
        kept.insert(media.key, r.clone());
        Ok(r)
    }

    /// The graph's plans, prepared state and weights.
    pub(crate) fn tiler(&self) -> Tiler<'_> {
        Tiler {
            graph: &self.g,
            plans: &self.plans,
            preps: &self.preps,
            loader: &self.ld,
        }
    }

    /// The most device values and bytes the last forward held between two of its steps (a forward
    /// that replayed a recording leaves it as it was).
    pub fn live_peak(&self) -> LivePeak {
        *lock(&self.live_peak)
    }

    /// E06. The forward (`Qwen35Model::run`): rows (E03), output rows (E04), an [`Eager`]
    /// (crate::Eager) with the tokens in `vals[0]`, the tiling of the call class (with
    /// `chain`: one position per sequence of `caches[0]`; the states recorded per position), E05
    /// with `Declined` handled, `hidden_only` taps return the normed rows, logits per sequence;
    /// caches advanced. Also returns the whole `[n_out, vocab]` logits.
    pub fn run(
        &self,
        batch: &ForwardBatch,
        caches: &mut [&mut dyn SequenceCache],
        ctx: &mut ForwardCtx<'_>,
        chained: bool,
    ) -> Result<(
        ForwardOutput,
        burn::tensor::Tensor<2>,
        Vec<Vec<konyok_graph::SlotState>>,
    )> {
        self.run_in(batch, caches, ctx, chained, None)
    }

    /// One replayable decode step (`crate::replay`, R02): [`GraphModel::run`] with the embedding
    /// rows read from `input` (`[1, width]`, looked up before the step into a buffer that a
    /// recording keeps): the `embed` node does not run, its value is its after-lookup transform
    /// of `input`. `Err` when a kernel other than `k_embed` covers an `embed` node.
    pub(crate) fn run_staged(
        &self,
        batch: &ForwardBatch,
        caches: &mut [&mut dyn SequenceCache],
        ctx: &mut ForwardCtx<'_>,
        input: &burn::tensor::Tensor<2>,
    ) -> Result<ForwardOutput> {
        self.run_in(batch, caches, ctx, false, Some(input))
            .map(|(out, _, _)| out)
    }

    #[allow(clippy::type_complexity)]
    fn run_in(
        &self,
        batch: &ForwardBatch,
        caches: &mut [&mut dyn SequenceCache],
        ctx: &mut ForwardCtx<'_>,
        chained: bool,
        input: Option<&burn::tensor::Tensor<2>>,
    ) -> Result<(
        ForwardOutput,
        burn::tensor::Tensor<2>,
        Vec<Vec<konyok_graph::SlotState>>,
    )> {
        if chained && ctx.tap.is_some() {
            return Err(Error::InvalidInput("verify: no tap".into()));
        }
        let (seqs, tokens) = batch::rows(batch, caches, chained, self.mrope)?;
        let out = head::out_rows(&seqs, batch)?;
        let n = tokens.len();
        let mut e = Eager::new(self.ops, self.kctx, self.device.clone(), self.g.vals.len());
        e.adapters = segments_for_batch(batch);
        e.out_rows = out.idx;
        e.out_adapters = out.adapters;
        e.kv_cells = self.kv_cells;
        e.tapping = ctx.tap.as_deref().is_some_and(|t| t.intermediates());
        e.chain = chained.then(|| vec![Vec::new(); n]);
        e.vals[0] = Some(Dyn::Ids(tokens));
        self.bind_media(&mut e, batch, chained)?;
        let class = CallClass {
            t: match n {
                1 => TBucket::One,
                2..=8 => TBucket::Few,
                _ => TBucket::Many,
            },
            seqs: if seqs.len() == 1 {
                SeqBucket::One
            } else {
                SeqBucket::Many
            },
            tapped: e.tapping,
            adapters: !e.adapters.is_empty(),
            chain: chained,
            replay: false,
        };
        let tiler = self.tiler();
        let mut steps = tiler.tiling(class)?;
        plan_dump(&self.g, class, &steps, None);
        let mut ran = BTreeSet::new();
        if let Some(input) = input {
            for (s, p) in steps.iter().zip(tiler.prepared(&steps)?) {
                let Some(n) =
                    s.m.nodes
                        .iter()
                        .find(|n| self.g.nodes[n.id as usize].op == "embed")
                else {
                    continue;
                };
                let emb = p.0.downcast_ref::<konyok_graph::Embedding>();
                let (true, Some(emb)) = (s.m.nodes.len() == 1, emb) else {
                    return Err(Error::Internal(format!(
                        "replay: embed covered by {}",
                        s.kernel.id()
                    )));
                };
                let out = *self.g.nodes[n.id as usize]
                    .outs
                    .first()
                    .ok_or_else(|| Error::Internal("replay: embed has no output".into()))?;
                e.vals[out as usize] = Some(crate::k::embed::rows(
                    &self.g.nodes[n.id as usize].attrs,
                    emb.after_lookup(input.clone())?,
                )?);
                ran.insert(n.id);
            }
            steps.retain(|s| !s.m.nodes.iter().any(|n| ran.contains(&n.id)));
        }
        let logits_id = self
            .g
            .logits
            .ok_or_else(|| Error::Internal("graph: no logits".into()))?;
        let hidden = ctx.tap.as_deref().is_some_and(|t| t.hidden_only());
        let src = if hidden {
            self.g.vals[logits_id as usize]
                .src
                .and_then(|n| self.g.nodes[n as usize].ins.first().copied())
        } else {
            Some(logits_id)
        };
        let src = src.ok_or_else(|| Error::Internal("logits have no producer".into()))?;
        let mut live = if input.is_some() {
            Liveness::hold_all(&self.g)
        } else {
            Liveness::new(&self.g, &[src])
        };
        tiler.run(
            class,
            steps,
            ran,
            &mut live,
            &mut RunCx {
                g: &self.g,
                seqs: &seqs,
                caches: &mut *caches,
                tap: ctx
                    .tap
                    .as_deref_mut()
                    .map(|t| t as &mut dyn konyok_graph::ActivationTap),
                x: &mut e,
            },
            |steps, id| plan_dump(&self.g, class, steps, Some(id)),
        )?;
        *lock(&self.live_peak) = live.peak();
        let out_t = e.vals[src as usize]
            .as_ref()
            .ok_or_else(|| Error::Internal("output not computed".into()))?
            .a2()?;
        let [_, w] = out_t.dims();
        let per_seq = if chained {
            Vec::new()
        } else {
            out.per_seq
                .into_iter()
                .map(|r| out_t.clone().slice([r, 0..w]))
                .collect()
        };
        if chained {
            caches[0].advance(batch.seqs.len())?;
        } else {
            for (s, c) in batch.seqs.iter().zip(caches.iter_mut()) {
                c.advance(s.tokens.len())?;
            }
        }
        Ok((
            ForwardOutput { logits: per_seq },
            out_t,
            e.chain.unwrap_or_default(),
        ))
    }
}

impl Model for GraphModel {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn route(&self) -> Option<konyok_graph::Route> {
        Some(konyok_graph::Route {
            executor: "graph".into(),
            reason: self.route_reason.clone(),
        })
    }

    fn memory(&self) -> MemoryUsage {
        MemoryUsage {
            weights: Bytes(lock(&self.ld).bytes + self.vision_bytes),
            ..MemoryUsage::default()
        }
    }

    fn as_vision(&self) -> Option<&dyn konyok_media::VisionEncoder> {
        self.vision.as_deref()
    }

    fn as_causal_lm(&self) -> Option<&dyn CausalLm> {
        Some(self)
    }

    fn as_linear_sites(&self) -> Option<&dyn LinearSites> {
        Some(self)
    }

    /// 6S04: [`GraphModel::lock`].
    /// R03-why: the decode-graph runner's refused captures by reason (`/metrics`
    /// `konyok_graph_capture_refused_total`); `None` while there are none.
    fn mem_status(&self) -> Option<serde_json::Value> {
        let refused = crate::replay::refused(self);
        (!refused.is_empty()).then(|| {
            let m: serde_json::Map<String, serde_json::Value> = refused
                .into_iter()
                .map(|(k, v)| (k.to_string(), serde_json::Value::from(v)))
                .collect();
            serde_json::json!({ "graph_capture_refused": m })
        })
    }

    fn lock_status(&self) -> Option<konyok_graph::LockInfo> {
        self.lock.clone()
    }
}

impl LinearSites for GraphModel {
    /// Every loaded linear, in weight order (= node order: today's site order), each site once:
    /// the loop instances of a file layer (dory) bind the same site, and adapters are keyed by
    /// site, so an adapter trainer must see one entry per site (EB4).
    /// Every linear once by site: the loader's memo, then the linears the lifts own (their
    /// [`PrepLinears`] hooks), whatever the fusion.
    fn visit_linears(&self, f: &mut dyn FnMut(&Linear)) {
        let hooks = PrepLinearsRegistry::all();
        let ld = lock(&self.ld);
        let preps = lock(&self.preps);
        let each = |g: &mut dyn FnMut(&Linear)| {
            for l in ld.linears.values() {
                g(l);
            }
            for p in preps.values() {
                for h in &hooks {
                    if h.visit(p, &mut *g) {
                        break;
                    }
                }
            }
        };
        let rank = |site: &str| {
            self.r
                .weights
                .iter()
                .position(|w| w.site == site)
                .unwrap_or(usize::MAX)
        };
        let mut order: Vec<(usize, usize, String)> = Vec::new();
        let mut seen = BTreeSet::new();
        each(&mut |l: &Linear| {
            if seen.insert(l.site().to_string()) {
                order.push((rank(l.site()), order.len(), l.site().to_string()));
            }
        });
        order.sort();
        for (_, _, site) in order {
            let mut done = false;
            each(&mut |l: &Linear| {
                if !done && l.site() == site {
                    done = true;
                    f(l);
                }
            });
        }
    }
}

/// Prompt tokens per step of a model with routed experts on Metal.
const ROUTED_PROMPT_STEP: usize = 2048;

impl CausalLm for GraphModel {
    /// [`GraphModel::layout`] for the sequential schedule. Another schedule maps its slots to
    /// layers, so it is refused when a layer has more than one state.
    fn cache_layout(&self, schedule: &dyn LayerSchedule) -> Result<CacheLayout> {
        if schedule.id() == "sequential" {
            return Ok(self.layout.clone());
        }
        let one_per_layer = self.layout.slot_layer.iter().enumerate();
        for (slot, layer) in one_per_layer {
            if slot != *layer {
                return Err(Error::Unsupported(format!(
                    "schedule {:?}: layer {layer} of {} has more than one state, which only the \
                     sequential schedule runs",
                    schedule.id(),
                    self.info.arch
                )));
            }
        }
        CacheLayout::for_schedule(&self.layout.layers, schedule)
    }

    fn tokenizer(&self) -> &dyn Tokenizer {
        self.tokenizer.as_ref()
    }

    fn lost_work(&self) -> u64 {
        konyok_backend::lost_work()
    }

    /// On Metal a model with routed experts reads [`ROUTED_PROMPT_STEP`] tokens at once: an expert
    /// gets only a few rows of a short step, too few to fill the tiles of its matrix products.
    fn prompt_step(&self) -> Option<usize> {
        let metal = self.kctx.caps.kind == konyok_backend::DeviceKind::Metal;
        let routed = self.g.nodes.iter().any(|node| node.op == "linear_id");
        (metal && routed).then_some(ROUTED_PROMPT_STEP)
    }

    /// [`crate::replay::forward`] first (decode replay), else `release` and [`GraphModel::run`].
    fn forward(
        &self,
        batch: &ForwardBatch,
        caches: &mut [&mut dyn SequenceCache],
        ctx: &mut ForwardCtx<'_>,
    ) -> Result<ForwardOutput> {
        let _g = konyok_ops::graph::capture_guard(&self.device)?;
        if let Some(out) = crate::replay::forward(self, batch, caches, ctx)? {
            return Ok(out);
        }
        crate::replay::release(self);
        self.run(batch, caches, ctx, false).map(|(out, _, _)| out)
    }

    /// One one-token "sequence" per position: every per-token kernel runs its decode form.
    fn forward_verify(
        &self,
        tokens: &[TokenId],
        cache: &mut dyn SequenceCache,
        ctx: &mut ForwardCtx<'_>,
    ) -> Result<VerifyOutput> {
        let _g = konyok_ops::graph::capture_guard(&self.device)?;
        if tokens.is_empty() {
            return Err(Error::InvalidInput("verify: no tokens".into()));
        }
        let base = cache.n_past();
        let seqs = tokens
            .iter()
            .enumerate()
            .map(|(j, &t)| SeqChunk {
                tokens: vec![t],
                pos0: base + j,
                all_logits: false,
                adapter: None,
                media: Vec::new(),
            })
            .collect();
        crate::replay::release(self);
        let (_, logits, states) = self.run(&ForwardBatch { seqs }, &mut [cache], ctx, true)?;
        Ok(VerifyOutput { logits, states })
    }
}

/// `exec.plan_dump` (`KONYOK_PLAN_DUMP=1`, a measurement aid; konyok-mdf-gap.md "Tools"): print each
/// call class's tiling once (per step: kernel id, root node name and op, node count) and every
/// runtime decline, to stderr.
fn plan_dump(g: &Graph, class: CallClass, steps: &[Step], declined: Option<&str>) {
    static SEEN: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());
    if !konyok_config::section::<konyok_config::fixed::Exec>().plan_dump {
        return;
    }
    if let Some(id) = declined {
        eprintln!("plan-dump {class:?}: DECLINED {id}");
        return;
    }
    if !lock(&SEEN).insert(format!("{class:?}")) {
        return;
    }
    let mut out = format!("plan-dump {class:?}: {} steps\n", steps.len());
    for s in steps {
        let root = g.nodes.get(s.m.root as usize);
        out.push_str(&format!(
            "  {} {} {} n={}\n",
            s.kernel.id(),
            root.map_or("?", |n| n.name.as_str()),
            root.map_or("?", |n| n.op),
            s.m.nodes.len()
        ));
    }
    eprint!("{out}");
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_drafts_from_a_head_are_refused() {
        let options = |extra| LoadOptions {
            extra,
            ..LoadOptions::default()
        };
        for extra in [
            json!({"drafter": "ngram", "draft_max": 7}),
            json!({"drafter": "none"}),
            json!({"mtp": false}),
        ] {
            assert!(load_extra(&options(extra.clone())).is_ok(), "{extra}");
        }
        for extra in [json!({"drafter": "model"}), json!({"mtp": true})] {
            assert!(load_extra(&options(extra.clone())).is_err(), "{extra}");
        }
    }
}
