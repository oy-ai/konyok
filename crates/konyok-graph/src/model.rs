// SPDX-License-Identifier: Apache-2.0

//! Architecture plugins and model capabilities.

use crate::adapter::AdapterHook;
use crate::cache::{CacheLayout, SequenceCache};
use crate::schedule::LayerSchedule;
use crate::tap::ActivationTap;
use burn::tensor::{Device, Tensor};
use konyok_backend::BackendCaps;
use konyok_core::{Bytes, DType, Error, MemoryUsage, Plugin, Result, declare_registry};
use konyok_loader::arch::{ArchSpec, ModelFamily, ResolvedArch};
use konyok_loader::source::{Metadata, WeightSource};
use konyok_loader::transform::InputTransform;
use konyok_ops::NumericsProfile;
use konyok_tokenizer::TokenId;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Load-time options (from the model registry entry). Fields left out of a registry entry's
/// `[model.options]` keep their [`Default`] values (`n_ctx = 4096` only is a valid table).
/// A key the table does not know is refused at parse time, naming the key: architecture options
/// belong under `extra`, and the slot count is `[server.scheduler] n_slots`, not a model option.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LoadOptions {
    /// Maximum context per sequence (KV sizing).
    pub n_ctx: usize,
    /// KV cache storage type (`F16` = ggml default; `Quant("q8_0")` later).
    pub kv_dtype: DType,
    pub numerics: NumericsProfile,
    /// Pin kernels per op family (`{"qmatmul": "qmatmul_reference"}`), for golden runs and A/B.
    #[serde(default)]
    pub kernel_force: BTreeMap<String, String>,
    /// Plugin-specific options (e.g. Laya `preload: ["english"]`).
    #[serde(default)]
    pub extra: serde_json::Value,
}

impl Default for LoadOptions {
    fn default() -> Self {
        LoadOptions {
            n_ctx: 4096,
            kv_dtype: DType::F16,
            numerics: NumericsProfile::F32,
            kernel_force: BTreeMap::new(),
            extra: serde_json::Value::Null,
        }
    }
}

/// CONTRACT (O, M6 6S02 / 6S03, decision 2026-12-09): one attachment of a model as its MDF
/// resolves it, header-only ([`ModelArch::attachments`]; `konyok_mdf::attach::AttachPlan` for the
/// crates that do not depend on konyok-mdf / konyok-exec).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Attachment {
    /// `attach.<id>`.
    pub id: String,
    /// `drafter`, `mtp`, `vision` or `lora` (`konyok_mdf::attach::AttachKind`, lower case).
    pub kind: String,
    /// The files the attachment reads (empty for `self: true`, which reads the model's own).
    pub files: Vec<PathBuf>,
}

/// CONTRACT (O, M6 6S04, decision 2026-12-09): the `plan.lock` state of a loaded model
/// ([`Model::lock_status`], `/status`). The lock is per model: `LoadOptions::kernel_force`
/// key `kernels.lock` (per load) over the engine config's `kernels.lock`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockInfo {
    /// `off`, `auto` or the lock file's path, as the load saw it.
    pub mode: String,
    /// The lock applied (a built-in lock's id `<mdf id>.<device class>`, a file's name without
    /// `.lock`); `None` = unlocked.
    pub id: Option<String>,
    /// The device class the model loaded on (`cpu`, `metal`, `cuda`, `vulkan`).
    pub device: String,
    /// Why the model is unlocked although `mode` is not `off` (`auto`: no built-in lock for the
    /// device class; a pinned kernel declined in a class, ...); `None` otherwise.
    pub note: Option<String>,
}

/// Everything an architecture plugin gets to build a model.
pub struct LoadRequest<'a> {
    /// The path the registry entry names (file or directory).
    pub path: &'a Path,
    pub source: Arc<dyn WeightSource>,
    pub resolved: ResolvedArch,
    /// Per-tensor input transforms from weight-transform plugins.
    pub transforms: BTreeMap<String, InputTransform>,
    pub device: Device,
    pub caps: BackendCaps,
    pub options: &'a LoadOptions,
}

impl fmt::Debug for LoadRequest<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadRequest")
            .field("path", &self.path)
            .field("arch", &self.resolved.id)
            .field("device", &self.device)
            .finish()
    }
}

/// An architecture plugin.
pub trait ModelArch: Plugin {
    /// The parsed, embedded spec (parse once; return the cached value).
    fn spec(&self) -> Result<&ArchSpec>;

    /// Spec + the opened source → the resolved architecture, before a weight byte is read
    /// (called by [`PreparedModel::open`]). Default: the TOML spec against the metadata. The
    /// architectures with a compiled-in MDF (`models/<id>.mdf.yaml`) override it with
    /// [`resolve_builtin_mdf`] ( M1-42).
    fn resolve(&self, src: &dyn WeightSource) -> Result<ResolvedArch> {
        self.spec()?.resolve(src.metadata())
    }

    /// Build the model.
    fn load(&self, req: LoadRequest<'_>) -> Result<Box<dyn Model>>;

    /// What loading will take on the device, before loading (the model registry reserves this
    /// first and corrects it to the measured pool delta afterwards, ARCHITECTURE.md §8.1).
    /// Default: the stored bytes of every tensor in `source`. Override when the device copy is
    /// larger (F16 weights computed as F32: x2) or the plugin opens more weight files itself
    /// (Laya's `multilingual/` checkpoint). Caches are reserved by their holders, not here.
    fn estimate_bytes(&self, req: &EstimateRequest<'_>) -> Result<Bytes> {
        stored_bytes(req.source)
    }

    /// Write a tiny synthetic checkpoint of this architecture into `dir` and return its path (the
    /// file or snapshot directory to load). Test fixture for the conformance suites (`causal_lm`
    /// runs every causal-LM architecture on its tiny checkpoint), so a new plugin is covered without
    /// an edit under `crates/`. Default `None`: the plugin ships no writer (konyok-testkit may have one).
    /// Never called by the engine.
    fn tiny_checkpoint(&self, dir: &Path) -> Option<Result<PathBuf>> {
        let _ = dir;
        None
    }

    /// This architecture reads `LoadOptions::extra["mdf"]` (the MDF layering patches the registry
    /// builds from `[[model]] mmproj`, `image_max_tokens`, `spec`, `mdf`; konyok-runtime
    /// `ModelEntry::load_options`): the graph architecture (konyok-exec `GraphArch`). Default false:
    /// the registry hands such an architecture its `extra` without `mdf`, since a native plugin's
    /// option parser may refuse unknown keys (qwen35, dory: `deny_unknown_fields`).
    fn takes_mdf(&self) -> bool {
        false
    }

    /// CONTRACT (O, M6 6S02): every file a load of `req` reads, header-only (the warmer keeps
    /// them in the page cache while the model is unloaded): weight shards, compose members,
    /// attachment files, the `*.mdf.yaml` itself. Default: `req.source.files()`. konyok-exec's
    /// `GraphArch` / `EmbeddedArch` override it from `open::resolve` (6S02a).
    fn member_files(&self, req: &EstimateRequest<'_>) -> Result<Vec<PathBuf>> {
        Ok(req.source.files())
    }

    /// CONTRACT (O, M6 6S03): the attachments a load of `req` would build, header-only (the
    /// server asks whether a model takes images itself). Default: none. konyok-exec's `GraphArch` /
    /// `EmbeddedArch` override it from `open::resolve` (6S03a).
    fn attachments(&self, req: &EstimateRequest<'_>) -> Result<Vec<Attachment>> {
        let _ = req;
        Ok(Vec::new())
    }
}

/// Input of [`ModelArch::estimate_bytes`].
#[derive(Debug)]
pub struct EstimateRequest<'a> {
    pub path: &'a Path,
    pub source: &'a dyn WeightSource,
    pub resolved: &'a ResolvedArch,
    pub options: &'a LoadOptions,
}

/// Resolve `src` with the compiled-in MDF `id` (crate konyok-models): header-only MDF resolution
/// (`konyok_mdf::resolve::resolve`, `main` = `src`, no overrides) converted to the old
/// [`ResolvedArch`] by `konyok_mdf::compat::to_resolved_arch`. The `ModelArch::resolve` of the
/// architectures that have an MDF.
pub fn resolve_builtin_mdf(id: &str, src: &dyn WeightSource) -> Result<ResolvedArch> {
    konyok_mdf::compat::to_resolved_arch(&resolve_builtin_mdf_doc(id, src)?)
}
/// The resolved MDF of built-in architecture `id` (before any executor conversion).
pub fn resolve_builtin_mdf_doc(
    id: &str,
    src: &dyn WeightSource,
) -> Result<konyok_mdf::resolved::Resolved> {
    std::hint::black_box(konyok_models::__konyok_plugin_anchor());
    let def = konyok_mdf::MdfRegistry::require(id)?.def();
    let lim = konyok_mdf::Limits::DEFAULT;
    let doc = konyok_mdf::yaml::parse(def.yaml, &lim)?;
    let srcs = konyok_mdf::resolved::Sources::main(
        src.metadata().clone(),
        konyok_mdf::tensors::index(src)?,
    );
    konyok_mdf::resolve::resolve(doc, &srcs, &[], &lim)
}

/// Sum of the stored (on-disk) bytes of every tensor of `source`.
pub fn stored_bytes(source: &dyn WeightSource) -> Result<Bytes> {
    let mut total = Bytes::ZERO;
    for name in source.tensor_names() {
        let len = source.tensor(&name)?.bytes.len() as u64;
        total = total
            .checked_add(Bytes(len))
            .ok_or_else(|| Error::Format("tensor sizes overflow".into()))?;
    }
    Ok(total)
}

declare_registry!(
    /// Every compiled-in model architecture.
    pub ArchRegistry => dyn ModelArch
);

/// Static facts about a loaded model (`/v1/models`, `/status`, `/health`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelInfo {
    pub arch: String,
    pub family: ModelFamily,
    pub n_layers: usize,
    pub vocab_size: Option<usize>,
    pub n_ctx_train: Option<usize>,
    pub weights_sha256: Option<String>,
    pub numerics: NumericsProfile,
}

/// Which executor runs a loaded model (`/status`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Route {
    /// `metal-plan`: the model's own Metal kernels; `graph`: the general graph executor.
    pub executor: String,
    /// Why a model with Metal kernels of its own runs on the general executor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// A loaded model. Capabilities are discovered with the `as_*` methods.
pub trait Model: Send + Sync + fmt::Debug {
    fn info(&self) -> &ModelInfo;

    /// Current memory held (weights, scratch); caches are accounted by L4.
    fn memory(&self) -> MemoryUsage;

    fn as_causal_lm(&self) -> Option<&dyn CausalLm> {
        None
    }

    fn as_service(&self) -> Option<&dyn ServiceModel> {
        None
    }

    /// The model's vision encoder (`attach` kind `vision`); `None` when it reads text only.
    fn as_vision(&self) -> Option<&dyn konyok_media::VisionEncoder> {
        None
    }

    /// The model's linear sites (fine-tuning, taps, A/B pins); `None` when it exposes none.
    fn as_linear_sites(&self) -> Option<&dyn crate::sites::LinearSites> {
        None
    }

    /// The out-of-process server this model is (a supervised llama.cpp child, a router peer);
    /// `None` for a model the engine runs itself.
    fn as_upstream(&self) -> Option<&dyn Upstream> {
        None
    }

    /// Memory pressure (docs/memory-guard.md): drop what can be rebuilt (host prompt-cache
    /// slots, restored snapshots, scratch) and return about how much was freed. Called from the
    /// pressure monitor's thread while requests may run, so it must be safe to call concurrently
    /// with them; the default holds nothing droppable.
    fn trim_caches(&self) -> konyok_core::Bytes {
        konyok_core::Bytes::ZERO
    }

    /// The model's own memory report (`/api/scheduler` `memory`, `/metrics`): footprint, parts
    /// (resident weights, expert cache, KV, prompt cache, scratch), elastic state; `None` when the
    /// model keeps none beyond [`Model::memory`].
    fn mem_status(&self) -> Option<serde_json::Value> {
        None
    }

    /// CONTRACT (O, M6 6S04): the model's `plan.lock` state (`/status`); `None` for a model that
    /// plans no kernels (native plugins). konyok-exec's `GraphModel` answers it (6S04a).
    fn lock_status(&self) -> Option<LockInfo> {
        None
    }

    /// The executor that runs the model (`/status`); `None` for a model with only one.
    fn route(&self) -> Option<Route> {
        None
    }
}

/// A request's token selection as a model may run it on its own device: llama.cpp's chain
/// `top_k -> top_p -> min_p -> temperature -> dist` (no penalties, grammar or logprobs), after up
/// to [`BAN_MAX`] banned tokens (a logit bias of -inf: llama.cpp's `ignore_eos`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeviceSampling {
    /// `<= 0`: greedy (the first maximum).
    pub temperature: f32,
    /// Candidates kept by top-k (`1..=1024` when sampling; unused when greedy).
    pub top_k: usize,
    /// `>= 1`: off.
    pub top_p: f32,
    /// `<= 0`: off.
    pub min_p: f32,
    /// Tokens never chosen (their logits are -inf before the chain); [`NO_BAN`] entries are
    /// unused. A device that cannot apply them says so ([`DeviceDecode::bans`]).
    pub ban: [u32; BAN_MAX],
}

/// Banned tokens a [`DeviceSampling`] carries.
pub const BAN_MAX: usize = 8;
/// An unused [`DeviceSampling::ban`] entry.
pub const NO_BAN: u32 = u32::MAX;

impl DeviceSampling {
    pub fn greedy(&self) -> bool {
        self.temperature <= 0.0
    }
    /// The banned tokens.
    pub fn banned(&self) -> impl Iterator<Item = u32> + '_ {
        self.ban.iter().copied().filter(|&t| t != NO_BAN)
    }
    /// Some token is banned.
    pub fn has_ban(&self) -> bool {
        self.ban[0] != NO_BAN
    }
}

/// A model served by another process whose residency the engine owns (konyok-runtime `supervise`):
/// requests are forwarded to [`Upstream::base_url`] while a lease is held.
pub trait Upstream: Send + Sync + fmt::Debug {
    /// `http://127.0.0.1:<port>` (loopback only).
    fn base_url(&self) -> &str;
    /// The model name the upstream wants in a request body; `None` keeps the caller's.
    fn upstream_model(&self) -> Option<&str>;
    /// Is it still serving? Cheap and non-blocking (a child that exited is not).
    fn alive(&self) -> bool;
}

/// An image in a sequence: its rows start at row `at` of the sequence (the first placeholder,
/// after the `lead` tokens) and take `media.n_tokens` rows.
#[derive(Debug, Clone)]
pub struct MediaSpan {
    /// First row, in the sequence.
    pub at: usize,
    pub media: Arc<konyok_media::Media>,
}

/// One sequence's slice of a forward batch.
#[derive(Clone)]
pub struct SeqChunk {
    pub tokens: Vec<TokenId>,
    /// Position of `tokens[0]` (= tokens already in this sequence's cache).
    pub pos0: usize,
    /// Return logits for every token (prefill scoring / golden dumps) or only the last.
    pub all_logits: bool,
    /// Per-request adapter (LoRA) for this sequence.
    pub adapter: Option<Arc<dyn AdapterHook>>,
    /// Every media span of the sequence that starts before the end of this chunk.
    pub media: Vec<MediaSpan>,
}

impl fmt::Debug for SeqChunk {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SeqChunk")
            .field("n_tokens", &self.tokens.len())
            .field("pos0", &self.pos0)
            .field("all_logits", &self.all_logits)
            .field("adapter", &self.adapter.is_some())
            .field("media", &self.media.len())
            .finish()
    }
}

/// A batch: chunks of several sequences (continuous batching mixes prefill chunks and decode tokens).
#[derive(Debug, Clone, Default)]
pub struct ForwardBatch {
    pub seqs: Vec<SeqChunk>,
}

/// Per-forward context.
pub struct ForwardCtx<'a> {
    pub schedule: &'a dyn LayerSchedule,
    pub tap: Option<&'a mut dyn ActivationTap>,
}

impl fmt::Debug for ForwardCtx<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ForwardCtx")
            .field("schedule", &self.schedule.id())
            .field("tap", &self.tap.is_some())
            .finish()
    }
}

/// Logits per sequence, on the model's device: `[n_out, vocab]` (n_out = 1 unless `all_logits`).
#[derive(Debug, Clone)]
pub struct ForwardOutput {
    pub logits: Vec<Tensor<2>>,
}

/// What a [`DeviceDecode::verify`] chose: `chosen[j]` = the token after row `j`; `kept[j]` = draft
/// `j + 1` was accepted by the device's speculative sampling (empty without drafts); `logits` =
/// the last row's, for a call that asks for them ([`VerifyCall::logits`], else empty).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Verified {
    pub chosen: Vec<TokenId>,
    pub kept: Vec<bool>,
    pub logits: Vec<f32>,
}

/// Where [`DeviceDecode::draft`] takes its drafts from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftSrc {
    /// The model's own MTP head.
    Mtp,
    /// A separate drafter model.
    Drafter,
}

/// A model that keeps one sequence on its device and can pick tokens there. Positions are the
/// sequence's; `uni` are the request's uniform draws (two per row) for device sampling.
pub trait DeviceDecode: Send {
    /// Positions held.
    fn pos(&self) -> usize;
    /// The clock its calls are timed by, for the choice of how much to draft.
    fn clock(&self) -> std::time::Instant {
        std::time::Instant::now()
    }
    /// Longest sequence it holds.
    fn n_ctx(&self) -> usize;
    /// Token ids it accepts are `< n_vocab()` (drafts past it are cut before a verify).
    fn n_vocab(&self) -> usize;
    /// Most tokens of one prefill call.
    fn chunk(&self) -> usize;
    /// Keep the first `pos` positions. A device whose state cannot rewind there (a recurrent
    /// state) may keep fewer, down to 0: [`DeviceDecode::pos`] says how many it kept.
    fn truncate(&mut self, pos: usize);
    /// Run `toks` (or, with `rows`, those embedding rows at `toks`' positions). With `last`, the
    /// last row is the prompt's: its token is chosen on the device (`samp`, greedy when `None`),
    /// see [`DeviceDecode::chosen`], and its host logits are returned (empty otherwise).
    fn prefill(
        &mut self,
        toks: &[TokenId],
        rows: Option<&konyok_media::Rows>,
        last: bool,
        samp: Option<DeviceSampling>,
        uni: &[f32],
    ) -> Result<Vec<f32>>;
    /// The next [`DeviceDecode::prefill`] ends before the prompt does: `next` follows its rows. A
    /// draft source that keeps state over the sequence's positions (an MTP head) pairs each row
    /// with its next token.
    fn prefill_next(&mut self, next: TokenId) {
        let _ = next;
    }
    /// The token chosen after the last prefill row.
    fn chosen(&self) -> TokenId;
    /// Pipelined plain steps: run `last` and the chosen tokens but the final one; returns `n`.
    fn stretch(&mut self, last: TokenId, n: usize, uni: &[f32]) -> Result<Vec<TokenId>>;
    /// Run `toks` (the newest token, then drafts when `drafts`), every row as a one-token step.
    fn verify(&mut self, toks: &[TokenId], drafts: bool, uni: &[f32]) -> Result<Verified>;
    /// Rows a verify of `m` may take (`<= m`, at least 1).
    fn verify_cap(&self, m: usize) -> usize;
    /// Up to `n` drafts after `last` and their confidences; the sequence is not advanced.
    fn draft(&mut self, src: DraftSrc, last: TokenId, n: usize)
    -> Result<(Vec<TokenId>, Vec<f32>)>;
    /// Restore points ([`DeviceDecode::import`]) are multiples of this.
    fn align(&self) -> usize;
    /// Raw positions before a restore point a snapshot must hold.
    fn window(&self) -> usize;
    /// Copy the state of positions `[0, hi)`, raw keys for `[lo, hi)`.
    fn export(&mut self, lo: usize, hi: usize) -> Result<Snap>;
    /// Resume from `s` at `p` (then `pos() == p`); fails before it writes the device.
    fn import(&mut self, s: &Snap, p: usize) -> Result<()>;
    /// Where a new prompt that shares its first `shared` tokens with the sequence goes on: the
    /// largest position `<= shared` that [`DeviceDecode::truncate`] keeps and from which the rest
    /// of the prompt gives what a prefill from 0 gives (0: nothing is reused). Default: `shared`.
    fn resume_point(&self, shared: usize) -> usize {
        shared
    }
    /// The one position a snapshot of the sequence as it stands can be taken at and resumed at
    /// (0: none), for a device whose snapshots resume only at their end and hold every position
    /// from 0. Default: `None`, a snapshot resumes at every [`DeviceDecode::align`]ed position
    /// that has [`DeviceDecode::window`] raw positions before it.
    fn snapshot_point(&self) -> Option<usize> {
        None
    }
    /// Host bytes of [`DeviceDecode::export`] of `[lo, hi)`, when the device knows them before.
    fn snapshot_bytes(&self, lo: usize, hi: usize) -> Option<usize> {
        let _ = (lo, hi);
        None
    }
    /// How the sections of an [`DeviceDecode::export`] of `[0, hi)` grow with `hi`, in their
    /// order; sections past the end of the list are state. What a layout calls rows has to be the
    /// same bytes in every later export of a sequence that goes on. Default: nothing is known.
    fn snapshot_layout(&self) -> Vec<SectionLayout> {
        Vec::new()
    }
    /// The name of the device when the same build with the same options always runs the same
    /// kernels on it, so that a state goes on in another process bit for bit. `None` (the default)
    /// when a tuner ranks them by time.
    fn fixed_kernels(&self) -> Option<String> {
        None
    }
    /// Whether a request runs on `slot` (`idle`: none does). A device whose slots share memory
    /// may drop the sequence of an idle slot to make room for another's; the slot's
    /// [`DeviceDecode::pos`] is 0 then. Default: nothing.
    fn set_idle(&mut self, slot: usize, idle: bool) {
        let _ = (slot, idle);
    }
    /// Keep room for the first `positions` positions of the selected slot, for the request that
    /// runs on it: no other slot takes it until the next claim or until the slot is idle. `false`,
    /// with nothing changed: other requests hold the memory, the room comes when one of them ends.
    /// `Err` ([`konyok_core::ErrorKind::OutOfMemory`]): the device never has that much. Default:
    /// there is room.
    fn claim(&mut self, positions: usize) -> Result<bool> {
        let _ = positions;
        Ok(true)
    }
    /// What the device could not keep for later requests so far.
    fn resume_counters(&self) -> ResumeCounters {
        ResumeCounters::default()
    }

    /// Sequences it holds at once (slots,  §3). Each slot is a whole
    /// sequence of the methods above; 1 = the one sequence of a single-sequence device.
    fn slots(&self) -> usize {
        1
    }
    /// Make `slot` (`< slots()`) the sequence the methods above act on. Switching never changes
    /// a sequence's results: every slot computes exactly what it would alone.
    fn select(&mut self, slot: usize) -> Result<()> {
        if slot == 0 {
            Ok(())
        } else {
            Err(Error::InvalidInput(format!("device slot {slot} of 1")))
        }
    }
    /// The device applies [`DeviceSampling::ban`] (else a request with banned tokens takes host
    /// logits). Default: no.
    fn bans(&self) -> bool {
        false
    }
    /// Most rows of one [`DeviceDecode::verify_many`] device call, over all its slots: the
    /// scheduler puts the slots that decode into as few calls as hold them. Default: 8.
    fn call_rows(&self) -> usize {
        8
    }
    /// Verifies of several slots, in one device call when the device batches them (each slot with its
    /// own sampling); result `i`
    /// equals `select(calls[i].slot)` + `verify(..)` alone (bit-identical rows). The logits of a
    /// call that asks for them ([`VerifyCall::logits`]) are those [`DeviceDecode::prefill`] of its
    /// one token returns. Default: one after the other.
    fn verify_many(&mut self, calls: &[VerifyCall<'_>]) -> Result<Vec<Verified>> {
        calls
            .iter()
            .map(|c| {
                self.select(c.slot)?;
                if !c.logits {
                    return self.verify(c.toks, c.drafts, c.uni);
                }
                let logits = self.prefill(c.toks, None, true, None, &[])?;
                Ok(Verified {
                    chosen: vec![self.chosen()],
                    kept: Vec::new(),
                    logits,
                })
            })
            .collect()
    }
    /// Drafts of several slots (`(slot, last, n)`, each slot once); result `i` equals `select` +
    /// `draft` alone, but a slot that cannot draft now may give none where `draft` fails. Default: one
    /// after the other.
    fn draft_many(
        &mut self,
        src: DraftSrc,
        calls: &[(usize, TokenId, usize)],
    ) -> Result<Vec<(Vec<TokenId>, Vec<f32>)>> {
        calls
            .iter()
            .map(|&(slot, last, n)| {
                self.select(slot)?;
                self.draft(src, last, n)
            })
            .collect()
    }
    /// The speculation requests on this model follow ([`DeviceDecode::draft`]'s source, draft
    /// lengths): `None` when nothing it can draft from is open (plain decode).
    fn spec(&self) -> Option<konyok_mdf::resolved::Spec> {
        None
    }
    /// The most drafts a request gets in a call it shares with others, of the `most` it could take.
    /// Default: all of them.
    fn shared_drafts(&self, most: usize) -> usize {
        most
    }
    /// The selected sequence's request drafts (`on`) or not: a draft source that keeps state
    /// over the sequence's positions (an MTP head) fills it on its forwards only when it does.
    fn will_draft(&mut self, on: bool) {
        let _ = on;
    }
}

/// What a device could not keep for later requests ([`DeviceDecode::resume_counters`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResumeCounters {
    /// Checkpoints of a prompt that were not taken (no memory for them).
    pub refused: u64,
    /// Sequences of idle slots that were dropped to make room for another slot.
    pub dropped: u64,
}

/// One slot's verify in [`DeviceDecode::verify_many`] (the arguments of [`DeviceDecode::verify`]).
#[derive(Debug, Clone, Copy, Default)]
pub struct VerifyCall<'a> {
    pub slot: usize,
    pub toks: &'a [TokenId],
    pub drafts: bool,
    pub uni: &'a [f32],
    /// The request takes rounded products: a call of such requests alone may multiply in half
    /// precision, where that is faster. Its rows then depend on how many there are.
    pub fast: bool,
    /// The request chooses its next token on the host: its one row is `toks` and comes back with
    /// its logits ([`Verified::logits`]), untouched by any sampling chain. What the device chose
    /// for it means nothing.
    pub logits: bool,
}

/// How a section of a [`Snap`] of positions `[lo, hi)` is laid out: `row` bytes per position from
/// `lo` on, then one pooled row of `pooled` bytes per `ratio` positions from 0 on (the last one may
/// be of fewer positions, and changes until it has them all), then bytes every position changes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SectionLayout {
    pub row: usize,
    pub ratio: usize,
    pub pooled: usize,
}

/// A host copy of a [`DeviceDecode`] sequence: `meta` and `sections` are the model's own.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Snap {
    pub lo: usize,
    pub hi: usize,
    pub meta: Vec<u64>,
    pub sections: Vec<Vec<u8>>,
}

impl Snap {
    /// Host bytes held.
    pub fn bytes(&self) -> usize {
        self.sections.iter().map(Vec::len).sum()
    }
}

/// Autoregressive language model capability.
pub trait CausalLm: Send + Sync {
    /// The model's one device sequence, when it decodes on its own device (then requests run
    /// through `konyok_cache::device::run`, one at a time); `None`: scheduler-driven.
    fn device(&self) -> Option<&std::sync::Mutex<Box<dyn DeviceDecode>>> {
        None
    }

    /// Whether requests may carry a per-request adapter: a model that decodes on its own device
    /// sequence does not apply per-request adapters, so the server refuses them up front.
    fn supports_adapters(&self) -> bool {
        self.device().is_none()
    }

    /// What each cache slot needs per sequence under `schedule` (L4 allocates accordingly).
    /// Implementations combine their per-layer kinds with the schedule's slot map
    /// ([`CacheLayout::for_slots`] + [`LayerSchedule::slot_layers`]).
    fn cache_layout(&self, schedule: &dyn LayerSchedule) -> Result<CacheLayout>;

    fn tokenizer(&self) -> &dyn konyok_tokenizer::Tokenizer;

    /// How often the device lost work it had accepted. A change between two steps means that what
    /// the model's caches hold may be wrong, whichever sequence they belong to.
    fn lost_work(&self) -> u64 {
        0
    }

    /// The prompt tokens per step that suit the model, where no setting names a number. `None`: the
    /// default of the scheduler.
    fn prompt_step(&self) -> Option<usize> {
        None
    }

    /// Run the batch; `caches[i]` belongs to `batch.seqs[i]` and is advanced by its chunk.
    fn forward(
        &self,
        batch: &ForwardBatch,
        caches: &mut [&mut dyn SequenceCache],
        ctx: &mut ForwardCtx<'_>,
    ) -> Result<ForwardOutput>;

    /// Speculative verify: `tokens` (the last accepted token, then the drafts) of ONE sequence at
    /// `cache.n_past()`, each position computed exactly as a one-token decode step at that
    /// position would compute it (bit-identical logits), in one pass over the weights. The cache
    /// is advanced by `tokens.len()`; [`VerifyOutput::states`] holds the recurrent state after
    /// every position so [`rewind_verify`] can keep any prefix. Default: unsupported.
    fn forward_verify(
        &self,
        tokens: &[TokenId],
        cache: &mut dyn SequenceCache,
        ctx: &mut ForwardCtx<'_>,
    ) -> Result<VerifyOutput> {
        let _ = (tokens, cache, ctx);
        Err(Error::Unsupported(
            "this model has no speculative verify path".into(),
        ))
    }
}

/// Recurrent state of one cache slot after one verify position: `(slot, conv window, ssm state)`.
pub type SlotState = (usize, Tensor<2>, Tensor<3>);

/// Result of [`CausalLm::forward_verify`].
#[derive(Debug, Clone)]
pub struct VerifyOutput {
    /// `[tokens, vocab]` on the model's device: row `j` = the logits after `tokens[..=j]`.
    pub logits: Tensor<2>,
    /// Per position `j`: every recurrent slot's state after `tokens[..=j]`.
    pub states: Vec<Vec<SlotState>>,
}

/// Keep the first `keep` (1..=tokens) positions of a verify that started at `base`: K/V and rows
/// are truncated to `base + keep`, every recurrent slot gets position `keep - 1`'s state. Refused,
/// with the cache untouched, when that position misses a recurrent slot of the cache
/// ([`SequenceCache::recurrent_slots`]): a kernel did not record its state, and the slot would keep
/// the state of a refused draft.
pub fn rewind_verify(
    cache: &mut dyn SequenceCache,
    base: usize,
    out: &VerifyOutput,
    keep: usize,
) -> Result<()> {
    let n = out.states.len();
    if keep == 0 || keep > n {
        return Err(Error::InvalidInput(format!(
            "rewind_verify: keep {keep} of {n} verify positions"
        )));
    }
    let states = &out.states[keep - 1];
    for slot in cache.recurrent_slots().unwrap_or_default() {
        if !states.iter().any(|state| state.0 == slot) {
            return Err(Error::Internal(format!(
                "rewind_verify: the verify recorded no state of recurrent cache slot {slot}"
            )));
        }
    }
    if keep == n {
        return Ok(());
    }
    for (slot, conv, ssm) in states {
        cache.state(*slot)?.set(conv.clone(), ssm.clone())?;
    }
    cache.truncate(base + keep)
}

/// Per-call context for service models.
#[derive(Default)]
pub struct ServiceCtx {
    pub adapter: Option<Arc<dyn AdapterHook>>,
}

impl fmt::Debug for ServiceCtx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ServiceCtx")
            .field("adapter", &self.adapter.is_some())
            .finish()
    }
}

/// A non-generative model with its own request/response contract (Laya's `/v1/systemone`).
/// The HTTP route is provided by the plugin through an `konyok_server::ApiPlugin`.
pub trait ServiceModel: Send + Sync {
    /// The service id (`"systemone"`).
    fn service(&self) -> &'static str;

    fn call(&self, request: &serde_json::Value, ctx: &ServiceCtx) -> Result<serde_json::Value>;
}

/// The fallback arch id of a checkpoint whose MDF is embedded (`konyok_exec::arch_embedded`).
const EMBEDDED_MDF_ARCH: &str = "mdf_embedded";

/// Find the architecture plugin that matches `meta`.
pub fn detect_arch(meta: &Metadata) -> Result<&'static dyn ModelArch> {
    let mut found = Vec::new();
    for a in ArchRegistry::all() {
        if a.spec()?.matches(meta) {
            found.push(a);
        }
    }
    if found.len() > 1 {
        found.retain(|a| a.id() != EMBEDDED_MDF_ARCH);
    }
    match found.as_slice() {
        [one] => Ok(*one),
        [] => Err(Error::Unsupported(format!(
            "no architecture plugin matches (general.architecture = {:?}, hf model_type = {:?}; plugins: {:?})",
            meta.get("general.architecture"),
            meta.get("hf.config.model_type"),
            ArchRegistry::ids()
        ))),
        many => Err(Error::Internal(format!(
            "several architecture plugins match: {:?}",
            many.iter().map(|a| a.id()).collect::<Vec<_>>()
        ))),
    }
}

/// A weight source opened, its architecture detected and resolved, not yet loaded: the model
/// registry estimates from it, reserves, then loads (one open of the weight files).
pub struct PreparedModel {
    path: PathBuf,
    source: Arc<dyn WeightSource>,
    arch: &'static dyn ModelArch,
    resolved: ResolvedArch,
}

impl fmt::Debug for PreparedModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PreparedModel")
            .field("path", &self.path)
            .field("arch", &self.arch.id())
            .finish()
    }
}

impl PreparedModel {
    /// Open → detect → resolve.
    pub fn open(path: &Path) -> Result<Self> {
        let source: Arc<dyn WeightSource> = Arc::from(konyok_loader::open_weights(path)?);
        let arch = detect_arch(source.metadata())?;
        let resolved = arch.resolve(source.as_ref())?;
        Ok(PreparedModel {
            path: path.to_path_buf(),
            source,
            arch,
            resolved,
        })
    }

    pub fn arch(&self) -> &'static dyn ModelArch {
        self.arch
    }

    pub fn source(&self) -> &Arc<dyn WeightSource> {
        &self.source
    }

    /// [`ModelArch::estimate_bytes`].
    pub fn estimate_bytes(&self, options: &LoadOptions) -> Result<Bytes> {
        self.arch.estimate_bytes(&EstimateRequest {
            path: &self.path,
            source: self.source.as_ref(),
            resolved: &self.resolved,
            options,
        })
    }

    /// 6S02: [`ModelArch::member_files`] of this model with `options`.
    pub fn member_files(&self, options: &LoadOptions) -> Result<Vec<PathBuf>> {
        self.arch.member_files(&self.estimate_request(options))
    }

    /// 6S03: [`ModelArch::attachments`] of this model with `options`.
    pub fn attachments(&self, options: &LoadOptions) -> Result<Vec<Attachment>> {
        self.arch.attachments(&self.estimate_request(options))
    }

    fn estimate_request<'a>(&'a self, options: &'a LoadOptions) -> EstimateRequest<'a> {
        EstimateRequest {
            path: &self.path,
            source: self.source.as_ref(),
            resolved: &self.resolved,
            options,
        }
    }

    /// Transforms → load.
    pub fn load(
        &self,
        device: Device,
        caps: BackendCaps,
        options: &LoadOptions,
    ) -> Result<Box<dyn Model>> {
        let transforms = konyok_loader::transform::plan_all(self.source.as_ref())?;
        let load = |transforms| {
            self.arch.load(LoadRequest {
                path: &self.path,
                source: self.source.clone(),
                resolved: self.resolved.clone(),
                transforms,
                device: device.clone(),
                caps,
                options,
            })
        };
        if !konyok_config::section::<konyok_config::fixed::Mem>().load_persistent {
            load(transforms)
        } else {
            device.memory_persistent_allocations(transforms, load)
        }
    }
}

/// Composition helper used by the model registry: open → detect → resolve → transforms → load.
pub fn load_model(
    path: &Path,
    device: Device,
    caps: BackendCaps,
    options: &LoadOptions,
) -> Result<Box<dyn Model>> {
    PreparedModel::open(path)?.load(device, caps, options)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_options_accept_a_partial_table() {
        let o: LoadOptions =
            serde_json::from_value(serde_json::json!({"n_ctx": 1024, "numerics": "ggml_cpu"}))
                .unwrap();
        assert_eq!(o.n_ctx, 1024);
        assert_eq!(o.numerics, NumericsProfile::GgmlCpu);
        assert_eq!(o.kv_dtype, DType::F16);
        let d: LoadOptions = serde_json::from_value(serde_json::json!({})).unwrap();
        assert_eq!(d, LoadOptions::default());
    }
}
