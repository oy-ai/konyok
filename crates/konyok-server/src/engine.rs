// SPDX-License-Identifier: Apache-2.0

//! The compute side of the server: one worker thread per causal LM that owns the model's
//! continuous-batching [`Scheduler`] (KV pool, prompt cache), the per-model context (chat template,
//! grammar environment, sampling defaults), per-request adapters, and panic-contained service
//! calls for API plugins.
//!
//! * Compute never runs on the tokio runtime: generation steps run on the model's worker thread
//!   (inside the scheduler's `guard::catch`), request preparation and service calls on tokio's
//!   blocking pool inside [`guard::catch`].
//! * A request's [`Lease`] travels into its scheduler slot and lives until the sequence ends, so a
//!   model is never unloaded under a running stream.
//! * The scheduler (and its KV pool reservation) is bound to one loaded instance of the model. The
//!   registry's unload listener ([`ModelRegistry::on_unload`]) makes the worker drop it before the
//!   model's memory is released, so TTL unloads, evictions and swaps return the KV memory too.
//! * Events reach the request's handler on an unbounded channel: tokens from the request's
//!   [`TokenObserver`](konyok_decode::TokenObserver) (on the worker thread, during the step), then
//!   `Finished` / `Failed` from the worker. A dropped receiver stops the sequence.

use crate::config::ServerOptions;
use crate::toolcall::{ToolCallParser, parser_for_template};
use konyok_cache::persist::DiskOpts;
use konyok_cache::{FinishReason, Scheduler, SchedulerStatus, SeqRequest, SeqStats, TokenSelector};
use konyok_core::{Error, ErrorKind, Result, guard};
use konyok_decode::{GrammarEnv, SamplingParams, TokenLogprob};
use konyok_graph::adapter::AdapterHook;
use konyok_graph::{LoadOptions, Model, ScheduleRegistry, ServiceCtx};
use konyok_runtime::{Lease, ModelEntry, ModelRegistry};
use konyok_tokenizer::TokenId;
use konyok_tokenizer::chat::ChatTemplate;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};
use tokio::sync::mpsc::UnboundedSender;

/// One generated token as the handler sees it.
#[derive(Debug, Clone)]
pub struct TokenEvent {
    pub id: TokenId,
    /// Text that became complete with this token (UTF-8 safe; empty for special tokens).
    pub text: String,
    /// The token's own bytes (OpenAI logprobs `bytes`).
    pub piece: Vec<u8>,
    pub logprob: Option<f32>,
    /// The most likely tokens with their bytes.
    pub top: Vec<(TokenLogprob, Vec<u8>)>,
    /// An end-of-generation token (not text).
    pub eog: bool,
    pub forced: bool,
    pub at: Instant,
}

/// What a request's handler receives.
#[derive(Debug)]
pub enum Event {
    Token(TokenEvent),
    Finished {
        reason: FinishReason,
        stats: SeqStats,
    },
    Failed(Error),
}

/// A generation job for a model's worker.
pub struct Job {
    pub id: u64,
    pub lease: Lease,
    pub prompt: Vec<TokenId>,
    /// Media spans of `prompt` (images).
    pub media: Vec<konyok_graph::MediaSpan>,
    pub max_tokens: usize,
    pub selector: Box<dyn TokenSelector>,
    pub adapter: Option<Arc<dyn AdapterHook>>,
    pub use_prompt_cache: bool,
    /// Whether this request drafts (request field `speculative`), where the server's n-gram drafts or
    /// the model's own are on. Without the field it does, but a request without rounded products takes
    /// the model's own drafts only when a setting of the model or the server asks for them.
    pub speculative: Option<bool>,
    /// Rounded products allowed for this request (request field `fast`, default true; the model
    /// option `fast = false` and `numerics = "exact"` forbid them): where many requests decode at
    /// once and all of them allow it, a step is faster, and the text can depend on how many there are.
    pub fast: bool,
    pub events: UnboundedSender<Event>,
}

impl std::fmt::Debug for Job {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Job")
            .field("id", &self.id)
            .field("model", &self.lease.id())
            .field("prompt_tokens", &self.prompt.len())
            .field("max_tokens", &self.max_tokens)
            .finish()
    }
}

enum Msg {
    Job(Box<Job>),
    Cancel(u64),
    /// The model is being unloaded: drop the scheduler, then ack.
    Unloaded(mpsc::Sender<()>),
    /// A state the scheduler waits for has arrived from its files.
    Files,
    /// Memory pressure: drop the prompt cache and return the allocator's free buffers.
    Trim,
    Shutdown,
}

struct Worker {
    tx: Arc<mpsc::Sender<Msg>>,
    status: Arc<Mutex<Option<SchedulerStatus>>>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Worker {
    /// The thread ended (a panic outside the per-request guards); a worker that was asked to stop
    /// is no longer listed.
    fn is_dead(&self) -> bool {
        self.thread.lock().map_or(true, |thread| {
            thread
                .as_ref()
                .is_some_and(std::thread::JoinHandle::is_finished)
        })
    }
}

/// Per loaded model instance: what request preparation needs, built once.
pub struct ModelCtx {
    pub id: String,
    model: Weak<dyn Model>,
    pub template: Option<ChatTemplate>,
    pub tool_parser: Option<&'static dyn ToolCallParser>,
    /// llama.cpp defaults overridden by the GGUF's `general.sampling.*`.
    pub sampling: SamplingParams,
    pub eog: Vec<TokenId>,
    pub bos_text: Option<String>,
    pub eos_text: Option<String>,
    /// `encode(.., add_special = true)` adds the BOS token itself.
    pub adds_bos: bool,
    pub n_ctx: usize,
    grammar: Mutex<Option<GrammarEnv>>,
}

impl std::fmt::Debug for ModelCtx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelCtx")
            .field("id", &self.id)
            .field("template", &self.template.is_some())
            .field("tool_parser", &self.tool_parser.map(|p| p.id()))
            .finish()
    }
}

fn lock<'a, T>(m: &'a Mutex<T>, what: &str) -> Result<MutexGuard<'a, T>> {
    m.lock()
        .map_err(|_| Error::Internal(format!("{what} mutex poisoned")))
}

/// What a model's device sequence drafts from ([`konyok_graph::DeviceDecode::spec`]); `None`: no
/// device sequence or no draft source.
fn device_spec(model: &dyn Model) -> Option<konyok_mdf::resolved::Spec> {
    let dev = model.as_causal_lm()?.device()?;
    dev.lock().ok()?.spec()
}

fn same_model(w: &Weak<dyn Model>, m: &Arc<dyn Model>) -> bool {
    std::ptr::addr_eq(w.as_ptr(), Arc::as_ptr(m))
}

impl ModelCtx {
    /// The grammar environment (token trie), built on first use.
    pub fn grammar(&self, model: &dyn Model) -> Result<GrammarEnv> {
        let mut g = lock(&self.grammar, "grammar env")?;
        if let Some(e) = g.as_ref() {
            return Ok(e.clone());
        }
        let tok = tokenizer_of(model)
            .ok_or_else(|| Error::Unsupported(format!("model {} is not a causal LM", self.id)))?;
        let env = GrammarEnv::new(tok)?;
        *g = Some(env.clone());
        Ok(env)
    }
}

/// The tokenizer of a language model.
pub fn tokenizer_of(model: &dyn Model) -> Option<&dyn konyok_tokenizer::Tokenizer> {
    model.as_causal_lm().map(|lm| lm.tokenizer())
}

/// `general.sampling.*` from a GGUF header (llama.cpp applies them as defaults).
fn gguf_sampling(path: &std::path::Path) -> SamplingParams {
    let mut p = SamplingParams::default();
    let Ok(src) = konyok_loader::open_weights(path) else {
        return p;
    };
    let m = src.metadata();
    let f = |k: &str| m.get(k).and_then(|v| v.as_f64());
    if let Some(v) = f("general.sampling.temp") {
        p.temperature = v as f32;
    }
    if let Some(v) = f("general.sampling.top_k") {
        p.top_k = v as i32;
    }
    if let Some(v) = f("general.sampling.top_p") {
        p.top_p = v as f32;
    }
    if let Some(v) = f("general.sampling.min_p") {
        p.min_p = v as f32;
    }
    if let Some(v) = f("general.sampling.penalty_last_n") {
        p.repeat_last_n = v as i32;
    }
    if let Some(v) = f("general.sampling.penalty_repeat") {
        p.repeat_penalty = v as f32;
    }
    p
}

/// The engine (shared by every handler).
pub struct Engine {
    pub registry: Arc<ModelRegistry>,
    pub options: ServerOptions,
    /// llama-swap's request activity ring (`/api/metrics/activity`).
    pub activity: Arc<crate::activity::Activity>,
    workers: Mutex<HashMap<String, Arc<Worker>>>,
    ctxs: Mutex<HashMap<String, Arc<ModelCtx>>>,
    adapters: Mutex<HashMap<(String, String), Arc<dyn AdapterHook>>>,
    next_id: AtomicU64,
    shutting_down: AtomicBool,
    started: Instant,
    /// The memory-pressure subscription (ended on drop).
    pressure_sub: Mutex<Option<u64>>,
}

impl Drop for Engine {
    fn drop(&mut self) {
        if let Ok(Some(id)) = self.pressure_sub.lock().map(|mut s| s.take()) {
            konyok_memguard::pressure::unsubscribe(id);
        }
    }
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine")
            .field("registry", &self.registry)
            .finish()
    }
}

impl Engine {
    /// Build the engine and hook it into the registry's unloads.
    pub fn new(registry: Arc<ModelRegistry>, options: ServerOptions) -> Result<Arc<Engine>> {
        for (name, path) in &options.adapters {
            if !path.exists() {
                return Err(Error::InvalidInput(format!(
                    "adapter {name}: {} does not exist",
                    path.display()
                )));
            }
        }
        let activity = Arc::new(crate::activity::Activity::new(options.activity_rows));
        let engine = Arc::new(Engine {
            registry: registry.clone(),
            options,
            activity,
            workers: Mutex::new(HashMap::new()),
            ctxs: Mutex::new(HashMap::new()),
            adapters: Mutex::new(HashMap::new()),
            next_id: AtomicU64::new(1),
            shutting_down: AtomicBool::new(false),
            started: Instant::now(),
            pressure_sub: Mutex::new(None),
        });
        let weak = Arc::downgrade(&engine);
        registry.on_unload(Arc::new(move |id: &str| {
            if let Some(e) = weak.upgrade() {
                e.model_unloading(id);
            }
        }))?;
        let weak = Arc::downgrade(&engine);
        let sub = konyok_memguard::pressure::subscribe(Arc::new(move |level| {
            if level >= konyok_memguard::PressureLevel::Warn
                && let Some(e) = weak.upgrade()
            {
                e.trim();
            }
        }));
        if let Ok(mut s) = engine.pressure_sub.lock() {
            *s = Some(sub);
        }
        Ok(engine)
    }

    /// Memory pressure (WARN or worse, docs/memory-guard.md): every worker drops its prompt
    /// cache (pages back to the KV pool, recurrent-state checkpoints released) and returns the
    /// device allocator's unused buffers to the OS.
    pub fn trim(&self) {
        let workers: Vec<Arc<Worker>> = self
            .workers
            .lock()
            .map(|w| w.values().cloned().collect())
            .unwrap_or_default();
        for w in workers {
            let _ = w.tx.send(Msg::Trim);
        }
    }

    /// New work is refused while the OS reports critical memory pressure (503 + Retry-After).
    pub fn pressure_gate() -> Result<()> {
        if konyok_memguard::pressure::level() == konyok_memguard::PressureLevel::Critical {
            tracing::warn!("memory pressure is critical: a new request was refused");
            return Err(Error::Busy(
                "memory pressure is critical on this machine: new requests are refused until it \
                 eases"
                    .into(),
            ));
        }
        Ok(())
    }

    /// A fresh request id.
    pub fn next_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    pub fn uptime(&self) -> Duration {
        self.started.elapsed()
    }

    pub fn is_shutting_down(&self) -> bool {
        self.shutting_down.load(Ordering::Relaxed)
    }

    /// Returns when the worker holds nothing of the model any more, its conversations written: the
    /// memory counts as free from then on. The worker never waits for the registry meanwhile
    /// ([`konyok_cache::MemoryReservation::reserve_free`]).
    fn model_unloading(&self, id: &str) {
        if let Ok(mut c) = self.ctxs.lock() {
            c.remove(id);
        }
        if let Ok(mut a) = self.adapters.lock() {
            a.retain(|(m, _), _| m != id);
        }
        let worker = self.workers.lock().ok().and_then(|w| w.get(id).cloned());
        if let Some(w) = worker {
            let (ack_tx, ack_rx) = mpsc::channel();
            if w.tx.send(Msg::Unloaded(ack_tx)).is_ok() && ack_rx.recv().is_err() {
                tracing::warn!(
                    model = id,
                    "the worker ended before it released its scheduler"
                );
            }
        }
    }

    /// The per-model context of the leased instance (built on first use).
    pub fn ctx(&self, lease: &Lease) -> Result<Arc<ModelCtx>> {
        let model = lease
            .model_arc()
            .ok_or_else(|| Error::Internal("lease without a model".into()))?;
        let id = lease.id().to_string();
        if let Some(c) = lock(&self.ctxs, "model contexts")?.get(&id)
            && same_model(&c.model, &model)
        {
            return Ok(c.clone());
        }
        let tok = tokenizer_of(model.as_ref())
            .ok_or_else(|| Error::Unsupported(format!("model {id} is not a causal LM")))?;
        let template = match tok.chat_template() {
            Some(t) => Some(ChatTemplate::new(t)?),
            None => None,
        };
        let tool_parser = tok.chat_template().and_then(parser_for_template);
        let special = tok.special();
        let mut eog = special.eot.clone();
        if let Some(e) = special.eos
            && !eog.contains(&e)
        {
            eog.push(e);
        }
        let text_of = |id: Option<TokenId>| {
            id.and_then(|i| tok.token_bytes(i).ok())
                .map(|b| String::from_utf8_lossy(&b).into_owned())
        };
        let adds_bos = special
            .bos
            .is_some_and(|b| tok.encode("", true).ok().and_then(|v| v.first().copied()) == Some(b));
        let entry = lease.entry();
        let ctx = Arc::new(ModelCtx {
            id: id.clone(),
            model: Arc::downgrade(&model),
            template,
            tool_parser,
            sampling: gguf_sampling(&entry.path),
            eog,
            bos_text: text_of(special.bos),
            eos_text: text_of(special.eos),
            adds_bos,
            n_ctx: match model.as_causal_lm().and_then(|lm| lm.device()) {
                Some(d) => {
                    let device = lock(d, "device sequence")?;
                    if let Some(hint) = self.options.ignored_slots(&id, device.slots()) {
                        tracing::warn!(model = id.as_str(), "{hint}");
                    }
                    device.n_ctx()
                }
                None => self.options.scheduler_for(&id, entry.options.n_ctx).n_ctx,
            },
            grammar: Mutex::new(None),
        });
        lock(&self.ctxs, "model contexts")?.insert(id, ctx.clone());
        Ok(ctx)
    }

    /// The adapter `name` (from `[server.adapters]`) on the leased model's device.
    pub fn adapter(&self, lease: &Lease, name: &str) -> Result<Arc<dyn AdapterHook>> {
        let key = (lease.id().to_string(), name.to_string());
        if let Some(a) = lock(&self.adapters, "adapters")?.get(&key) {
            return Ok(a.clone());
        }
        let path = self.options.adapters.get(name).ok_or_else(|| {
            Error::NotFound(format!(
                "adapter {name:?} (configured: {:?})",
                self.options.adapters.keys().collect::<Vec<_>>()
            ))
        })?;
        let spec = konyok_runtime::run_spec(&lease.entry().device.parse()?)?;
        let device = konyok_backend::open(&spec)?;
        let method = konyok_train::FineTuneRegistry::require("lora")?;
        let hook = guard::catch("adapter load", || Ok(method.load(path, &device)?.hook()))?;
        lock(&self.adapters, "adapters")?.insert(key, hook.clone());
        Ok(hook)
    }

    fn worker(self: &Arc<Self>, id: &str) -> Result<Arc<Worker>> {
        let mut workers = lock(&self.workers, "workers")?;
        if let Some(w) = workers.get(id) {
            if !w.is_dead() {
                return Ok(w.clone());
            }
            tracing::error!(model = %id, "the worker thread died; starting a new one");
        }
        let (entry, _) = self.registry.resolve(id)?;
        let mut sizes = self.options.scheduler_sizes(
            &entry.id,
            entry.options.n_ctx,
            self.registry.max_inflight(&entry.id),
        );
        for size in &mut sizes {
            size.prompt_cache.device =
                konyok_cache::snap::CacheOpts::from_extra(&entry.options.extra);
        }
        let device = entry.device.clone();
        let (tx, rx) = mpsc::channel();
        let tx = Arc::new(tx);
        let status = Arc::new(Mutex::new(None));
        let ctx = WorkerCtx {
            id: entry.id.clone(),
            device,
            speculative: self.options.spec.clone(),
            sizes,
            options: self.options.clone(),
            registry: self.registry.clone(),
            status: status.clone(),
            save: (
                Duration::from_secs(self.options.shutdown_save_seconds),
                Duration::from_secs(self.options.unload_save_seconds),
            ),
            tx: Arc::downgrade(&tx),
        };
        let thread = std::thread::Builder::new()
            .name(format!("konyok-worker-{id}"))
            .spawn(move || ctx.run(rx))
            .map_err(|e| Error::io("spawn worker thread", e))?;
        let w = Arc::new(Worker {
            tx,
            status,
            thread: Mutex::new(Some(thread)),
        });
        workers.insert(id.to_string(), w.clone());
        Ok(w)
    }

    /// Queue a generation job on its model's worker.
    pub fn submit(self: &Arc<Self>, job: Job) -> Result<()> {
        if self.is_shutting_down() {
            return Err(Error::Busy("the server is shutting down".into()));
        }
        Self::pressure_gate()?;
        let id = job.lease.id().to_string();
        let w = self.worker(&id)?;
        w.tx.send(Msg::Job(Box::new(job)))
            .map_err(|_| Error::Internal(format!("worker of {id} is gone")))
    }

    /// Drop a queued or running request (the client went away).
    pub fn cancel(&self, model: &str, request: u64) {
        if let Ok(w) = self.workers.lock()
            && let Some(w) = w.get(model)
        {
            let _ = w.tx.send(Msg::Cancel(request));
        }
    }

    /// Scheduler snapshots per model (`/status`).
    pub fn scheduler_status(&self) -> BTreeMap<String, SchedulerStatus> {
        let mut out = BTreeMap::new();
        if let Ok(w) = self.workers.lock() {
            for (id, w) in w.iter() {
                if let Ok(s) = w.status.lock()
                    && let Some(s) = s.as_ref()
                {
                    out.insert(id.clone(), s.clone());
                }
            }
        }
        out
    }

    /// Models that cannot serve right now, with the reason: their worker thread died (the next
    /// request starts a new one), or their device was lost and they are not loaded again yet
    /// ([`ModelRegistry::broken`]).
    pub fn degraded(&self) -> BTreeMap<String, String> {
        let mut out = self.registry.broken();
        if let Ok(workers) = self.workers.lock() {
            for (id, _) in workers.iter().filter(|(_, worker)| worker.is_dead()) {
                out.entry(id.clone())
                    .or_insert_with(|| "the worker thread died".into());
            }
        }
        out
    }

    /// Requests queued or running on any worker.
    pub fn in_flight(&self) -> usize {
        self.scheduler_status()
            .values()
            .map(|s| s.queued + s.slots.iter().filter(|s| s.request.is_some()).count())
            .sum()
    }

    /// A service call (`ServiceModel::call`) on the blocking pool, panic-contained; for API plugins
    /// such as Laya's `/v1/systemone`. `adapter` names a configured adapter.
    pub async fn call_service(
        self: &Arc<Self>,
        model: &str,
        request: serde_json::Value,
        adapter: Option<String>,
    ) -> Result<serde_json::Value> {
        let lease = self.registry.acquire(model).await?;
        let engine = self.clone();
        tokio::task::spawn_blocking(move || {
            guard::catch("service call", || {
                let adapter = match adapter.as_deref() {
                    Some(a) => Some(engine.adapter(&lease, a)?),
                    None => None,
                };
                let svc = lease.model().as_service().ok_or_else(|| {
                    Error::Unsupported(format!("model {} is not a service model", lease.id()))
                })?;
                svc.call(&request, &ServiceCtx { adapter })
            })
        })
        .await
        .map_err(|e| Error::Internal(format!("service task: {e}")))?
    }

    /// Stop accepting work, fail queued requests and join the workers.
    pub fn shutdown(&self) {
        self.shutting_down.store(true, Ordering::Relaxed);
        let workers: Vec<Arc<Worker>> = match self.workers.lock() {
            Ok(mut w) => w.drain().map(|(_, w)| w).collect(),
            Err(_) => Vec::new(),
        };
        for w in &workers {
            let _ = w.tx.send(Msg::Shutdown);
        }
        for w in workers {
            if let Ok(mut t) = w.thread.lock()
                && let Some(t) = t.take()
            {
                let _ = t.join();
            }
        }
    }
}

struct WorkerCtx {
    id: String,
    device: String,
    speculative: konyok_cache::SpecConfig,
    /// Scheduler configs, tried in turn while the memory for one is refused.
    sizes: Vec<konyok_cache::SchedulerConfig>,
    options: ServerOptions,
    registry: Arc<ModelRegistry>,
    status: Arc<Mutex<Option<SchedulerStatus>>>,
    /// [`ServerOptions::shutdown_save_seconds`] and [`ServerOptions::unload_save_seconds`].
    save: (Duration, Duration),
    /// The worker's own messages, while anybody else can still send it some.
    tx: Weak<mpsc::Sender<Msg>>,
}

struct Bound {
    model: Weak<dyn Model>,
    sched: Scheduler,
    /// The speculation of the model's device sequence ([`konyok_graph::DeviceDecode::spec`]).
    spec: Option<konyok_mdf::resolved::Spec>,
    /// A setting asks for it: requests with exact products draft too.
    spec_asked: bool,
}

/// Idle waits (250 ms each) before a worker returns the memory of its unused KV pages: long enough
/// that a conversation's next turn does not pay for mapping them again.
const KV_TRIM_AFTER: u32 = 20;

/// Everything outside the engine that shapes a model's sequence states: its files, its device, the
/// system and its load options, but not those of the prompt cache's own size and place, and only
/// what differs from the defaults, so that an option a new version adds changes nothing. What the
/// engine and its settings make of them shows in the states themselves
/// ([`konyok_cache::persist::probe_states`]).
fn state_identity(entry: &ModelEntry) -> Result<String> {
    let value = |options: &LoadOptions| {
        serde_json::to_value(options)
            .map_err(|e| Error::Internal(format!("options of {}: {e}", entry.id)))
    };
    let mut options = value(&entry.load_options()?)?;
    let usual = value(&LoadOptions::default())?;
    if let Some(options) = options.as_object_mut() {
        options.retain(|key, value| usual.get(key) != Some(value));
    }
    if let Some(extra) = options
        .get_mut("extra")
        .and_then(serde_json::Value::as_object_mut)
    {
        extra.retain(|key, _| !key.starts_with("prompt_cache_") || key == "prompt_cache_exact");
    }
    let extra = &entry.options.extra;
    let file = |key: &str| extra.get(key).and_then(|v| v.as_str()).map(Path::new);
    let vision = entry
        .mmproj
        .as_ref()
        .and_then(|v| v.as_str())
        .map(Path::new);
    let files = konyok_cache::persist::model_ident(
        &entry.path,
        &[("mtp", file("mtp")), ("mmproj", vision.or(file("mmproj")))],
    );
    Ok(format!(
        "{files}; device {}; options {options}; system {}",
        entry.runs_on(),
        konyok_cache::persist::system()
    ))
}

impl WorkerCtx {
    /// The files of the model's prompt cache, when its entry names a directory for them. Made
    /// for every load: the model's own files may have changed since the last one.
    fn disk_opts(&self) -> Result<Option<DiskOpts>> {
        let (entry, _) = self.registry.resolve(&self.id)?;
        let extra = &entry.options.extra;
        let Some(opts) = DiskOpts::from_extra(extra, &entry.id, String::new()) else {
            if extra.get("prompt_cache_dir").is_some() {
                tracing::info!(
                    model = %entry.id,
                    "prompt_cache_dir without prompt_cache_disk = true: no prompt cache on disk"
                );
            }
            return Ok(None);
        };
        Ok(Some(DiskOpts {
            identity: state_identity(entry)?,
            ..opts
        }))
    }

    /// Write a turn that just ended to disk.
    fn persist_ended(&self, bound: Option<&mut Bound>) -> bool {
        let model = bound.as_ref().and_then(|bound| bound.model.upgrade());
        let lm = model.as_ref().and_then(|model| model.as_causal_lm());
        bound
            .zip(lm)
            .is_some_and(|(bound, lm)| bound.sched.persist_ended(lm))
    }

    /// The scheduler is about to go: what no file covers is written first.
    fn persist_all(&self, bound: Option<&mut Bound>, limit: Duration) {
        if let Some(bound) = bound
            && let Some(model) = bound.model.upgrade()
            && let Some(lm) = model.as_causal_lm()
        {
            let files = bound.sched.persist_all(lm, limit);
            if files > 0 {
                tracing::info!(model = %self.id, files, "prompt cache written to disk");
            }
        }
    }

    /// Asks the worker's device to release its cached memory; a device that does not parse or
    /// open is skipped.
    fn device_memory_cleanup(&self) {
        if let Ok(spec) = self
            .device
            .parse()
            .and_then(|spec| konyok_runtime::run_spec(&spec))
            && let Ok(d) = konyok_backend::open(&spec)
        {
            let _ = guard::catch("memory_cleanup", || {
                d.memory_cleanup();
                Ok(())
            });
        }
    }

    /// Memory pressure: drops the prompt cache, the unused KV pages and the device's cached memory.
    fn trim(&self, bound: &mut Option<Bound>) {
        if let Some(b) = bound.as_mut() {
            let n = b.sched.drop_prompt_cache();
            if n > 0 {
                tracing::warn!(model = %self.id, entries = n, "memory pressure: prompt cache dropped");
            }
        }
        self.trim_kv(bound.as_ref());
        self.device_memory_cleanup();
    }

    /// The idle waits so far, `quiet`, or 0 after `messages` or while sequences run; gives the
    /// unused KV pages back at [`KV_TRIM_AFTER`] of them.
    fn trim_quiet(&self, quiet: u32, messages: usize, busy: bool, bound: Option<&Bound>) -> u32 {
        if busy || messages > 0 {
            return 0;
        }
        if quiet == KV_TRIM_AFTER {
            self.trim_kv(bound);
        }
        quiet
    }

    /// Gives the device memory of unused KV pages back.
    fn trim_kv(&self, bound: Option<&Bound>) {
        if let Some(Err(error)) = bound.map(|b| b.sched.store().trim()) {
            tracing::warn!(model = %self.id, %error, "KV trim failed");
        }
    }

    /// Has the registry load the model again. Called before the clients hear of their failed
    /// requests, so a retry waits for the new instance.
    fn report_lost(&self, model: &Arc<dyn Model>, why: &str) {
        if let Err(error) = self.registry.report_broken(&self.id, model, why) {
            tracing::error!(model = %self.id, %error, "the lost device was not reported");
        }
    }

    /// Sends a step's events to their clients. `true` when the step lost the device: the
    /// scheduler and the model instance must be dropped.
    fn deliver(
        &self,
        report: konyok_cache::StepReport,
        model: Option<&Arc<dyn Model>>,
        senders: &mut HashMap<u64, UnboundedSender<Event>>,
    ) -> bool {
        if let (Some(why), Some(model)) = (&report.device_lost, model) {
            self.report_lost(model, why);
        }
        for event in report.events {
            let (request, reply) = match event {
                konyok_cache::Event::Token { .. } => continue,
                konyok_cache::Event::Finished {
                    request,
                    reason,
                    stats,
                    ..
                } => (request, Event::Finished { reason, stats }),
                konyok_cache::Event::Failed { request, error, .. } => {
                    tracing::warn!(model = %self.id, request, %error, "request failed");
                    (request, Event::Failed(error))
                }
            };
            if let Some(client) = senders.remove(&request) {
                let _ = client.send(reply);
            }
        }
        report.device_lost.is_some()
    }

    fn run(self, rx: mpsc::Receiver<Msg>) {
        let mut bound: Option<Bound> = None;
        let mut current: Option<Arc<dyn Model>> = None;
        let mut senders: HashMap<u64, UnboundedSender<Event>> = HashMap::new();
        let mut quiet = 0u32;
        loop {
            let busy = bound.as_ref().is_some_and(|b| !b.sched.is_idle());
            let mut msgs = Vec::new();
            if busy {
                let waits = bound.as_ref().is_some_and(|b| b.sched.waits_for_files());
                if waits {
                    msgs.extend(rx.recv());
                }
                msgs.extend(rx.try_iter());
            } else if let Ok(first) = rx.try_recv() {
                msgs.push(first);
                msgs.extend(rx.try_iter());
            } else if !self.persist_ended(bound.as_mut()) {
                match rx.recv_timeout(Duration::from_millis(250)) {
                    Ok(m) => {
                        msgs.push(m);
                        while let Ok(m) = rx.try_recv() {
                            msgs.push(m);
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => quiet += 1,
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
            quiet = self.trim_quiet(quiet, msgs.len(), busy, bound.as_ref());
            for m in msgs {
                match m {
                    Msg::Job(job) => {
                        self.admit(*job, &mut bound, &mut current, &mut senders);
                    }
                    Msg::Cancel(id) => {
                        if let Some(b) = bound.as_mut() {
                            b.sched.cancel(id);
                        }
                        senders.remove(&id);
                    }
                    Msg::Files => {}
                    Msg::Trim => self.trim(&mut bound),
                    Msg::Unloaded(ack) => {
                        if bound.as_ref().is_none_or(|b| b.sched.is_idle()) {
                            self.persist_all(bound.as_mut(), self.save.1);
                            bound = None;
                            current = None;
                        }
                        let _ = ack.send(());
                    }
                    Msg::Shutdown => {
                        for (_, s) in senders.drain() {
                            let _ = s.send(Event::Failed(Error::Busy(
                                "the server is shutting down".into(),
                            )));
                        }
                        self.persist_all(bound.as_mut(), self.save.0);
                        return;
                    }
                }
            }
            if let Some(b) = bound.as_mut()
                && !b.sched.is_idle()
            {
                let lm = current.as_ref().and_then(|m| m.as_causal_lm());
                let res = match lm {
                    Some(lm) => b.sched.step(lm),
                    None => Err(Error::Internal("worker lost its model".into())),
                };
                match res {
                    Ok(report) => {
                        if self.deliver(report, current.as_ref(), &mut senders) {
                            bound = None;
                            current = None;
                        }
                    }
                    Err(e) => {
                        tracing::error!(model = %self.id, %e, "scheduler failed; dropping it");
                        for (_, s) in senders.drain() {
                            let _ = s.send(Event::Failed(Error::Internal(format!(
                                "scheduler failed: {e}"
                            ))));
                        }
                        bound = None;
                        current = None;
                    }
                }
            }
            if bound.as_ref().is_none_or(|b| b.sched.is_idle()) {
                current = None;
                if bound.as_ref().is_some_and(|b| b.model.strong_count() == 0) {
                    bound = None;
                }
            }
            if let Ok(mut s) = self.status.lock() {
                *s = bound.as_ref().map(|b| b.sched.status());
            }
        }
    }

    fn admit(
        &self,
        job: Job,
        bound: &mut Option<Bound>,
        current: &mut Option<Arc<dyn Model>>,
        senders: &mut HashMap<u64, UnboundedSender<Event>>,
    ) {
        let fail = |job: Job, e: Error| {
            let _ = job.events.send(Event::Failed(e));
        };
        let Some(model) = job.lease.model_arc() else {
            return fail(job, Error::Internal("lease without a model".into()));
        };
        let lost = model
            .as_causal_lm()
            .and_then(|lm| lm.device())
            .is_some_and(Mutex::is_poisoned);
        if lost {
            self.report_lost(&model, "the model's device was lost to a panic");
            return fail(
                job,
                Error::Busy("the model is being loaded again; retry".into()),
            );
        }
        let reuse = bound.as_ref().is_some_and(|b| same_model(&b.model, &model));
        if !reuse {
            if bound.as_ref().is_some_and(|b| !b.sched.is_idle()) {
                return fail(
                    job,
                    Error::Internal("model instance changed while sequences run".into()),
                );
            }
            *bound = None;
            match self.build(&model) {
                Ok(mut sched) => {
                    let tx = self.tx.clone();
                    sched.on_files(Arc::new(move || {
                        if let Some(tx) = tx.upgrade() {
                            let _ = tx.send(Msg::Files);
                        }
                    }));
                    let spec = device_spec(model.as_ref());
                    let spec_asked = self.drafts_asked();
                    tracing::info!(model = %self.id, ?spec, "device speculation");
                    *bound = Some(Bound {
                        model: Arc::downgrade(&model),
                        sched,
                        spec,
                        spec_asked,
                    });
                }
                Err(e) => return fail(job, e),
            }
        }
        let Some(b) = bound.as_mut() else {
            return fail(job, Error::Internal("no scheduler".into()));
        };
        let Job {
            id,
            lease,
            prompt,
            media,
            max_tokens,
            selector,
            adapter,
            use_prompt_cache,
            speculative,
            fast,
            events,
        } = job;
        if !media.is_empty() && model.as_vision().is_none() {
            let e = Error::Unsupported("image input is not supported by this model".into());
            let _ = events.send(Event::Failed(e));
            return;
        }
        let drafter: Option<Box<dyn konyok_cache::Drafter>> =
            (speculative.unwrap_or(true) && self.speculative.enabled).then(|| {
                Box::new(konyok_decode::NgramDrafter::new(
                    konyok_decode::NgramConfig {
                        max_draft: self.speculative.max_draft,
                        ..konyok_decode::NgramConfig::default()
                    },
                )) as Box<dyn konyok_cache::Drafter>
            });
        let drafts = speculative.unwrap_or(fast || b.spec_asked);
        let stream = b
            .spec
            .filter(|_| drafts && adapter.is_none())
            .and_then(|spec| {
                let temp = selector.device_sampling()?.temperature;
                Some(Box::new(konyok_decode::stream::Stream::new(
                    spec,
                    temp.max(0.0),
                    &prompt,
                )) as Box<dyn konyok_cache::DeviceStream>)
            });
        let req = SeqRequest {
            id,
            prompt,
            max_tokens,
            selector,
            adapter,
            lease: Some(Box::new(lease)),
            use_prompt_cache,
            fast,
            drafter,
            stream,
            media,
        };
        match b.sched.submit(req) {
            Ok(()) => {
                senders.insert(id, events);
                *current = Some(model);
            }
            Err(e) => {
                let _ = events.send(Event::Failed(e));
            }
        }
    }

    /// Whether a setting asks for the model's own drafts.
    fn drafts_asked(&self) -> bool {
        self.registry
            .resolve(&self.id)
            .and_then(|(entry, _)| entry.load_options())
            .and_then(|options| konyok_graph::drafts::Drafter::asked_for(&options))
            .is_ok_and(|asked| asked.is_some())
    }

    fn build(&self, model: &Arc<dyn Model>) -> Result<Scheduler> {
        let lm = model
            .as_causal_lm()
            .ok_or_else(|| Error::Unsupported(format!("model {} is not a causal LM", self.id)))?;
        let spec = konyok_runtime::run_spec(&self.device.parse()?)?;
        let device = konyok_backend::open(&spec)?;
        let schedule = ScheduleRegistry::require("sequential")?;
        let reserver = Arc::new(self.registry.reserver(&self.id)?);
        let mut sizes = self.sizes.clone();
        if let Some(tokens) = lm.prompt_step() {
            self.options.suit_prompt_step(&self.id, tokens, &mut sizes);
        }
        let disk = self.disk_opts()?;
        let mut refused = None;
        for (step, size) in sizes.iter().enumerate() {
            let mut size = size.clone();
            size.prompt_cache.disk.clone_from(&disk);
            let sched = guard::catch("scheduler init", || {
                Scheduler::new(lm, schedule, size.clone(), &device, reserver.clone())
            });
            match sched {
                Err(e) if e.kind() == ErrorKind::OutOfMemory => {
                    tracing::warn!(model = %self.id, %e, "KV pool refused by the memory budget");
                    refused = Some(e);
                }
                Ok(sched) => {
                    if step > 0 {
                        tracing::warn!(
                            model = %self.id,
                            slots = size.slots.n_slots,
                            prompt_cache_pages = size.prompt_cache_pages,
                            "little memory: serving with fewer slots or no prompt-cache pages"
                        );
                    }
                    return Ok(sched);
                }
                Err(e) => return Err(e),
            }
        }
        Err(refused.unwrap_or_else(|| Error::Internal("no scheduler size to try".into())))
    }
}
