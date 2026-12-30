// SPDX-License-Identifier: Apache-2.0

//! The `konyok serve --config` file: the model registry ([`RegistryConfig`], llama-swap's
//! basics) plus the server's own sections.
//!
//! ```toml
//! # konyok_runtime::RegistryConfig keys (memory_policy, budgets_mib, sets, [[model]], ...)
//! [[model]]
//! id = "bonsai-2-27b"
//! path = "/models/bonsai/Ternary-Bonsai-2-27B-PQ2_0.gguf"
//! device = "cuda:0"
//!
//! [server]
//! max_body_mib = 32
//! default_max_tokens = 4096
//! max_repeated_calls = 16      # an answer whose tool calls repeat this often ends with an error
//! max_calls = 64               # an answer ends after this many tool calls; 0 = no limit
//! allowed_hosts = ["gpu.lan", ".example.net"]     # Host names a loopback listener answers for
//! allowed_origins = ["http://webui.lan:3000"]  # browser pages that may write (origin guard)
//! [server.scheduler]            # every model (konyok_cache::SchedulerConfig; partial is fine)
//! n_ctx = 16384
//! [engine.spec]                  # konyok_config sections; n-gram drafts + verify, default on
//! min_accept = 0.45              # a request stops drafting below this acceptance for a while
//! # `[engine]` is the file layer of the engine config: environment and command line win over it
//! [server.scheduler_per_model."bonsai-2-27b"]
//! n_ctx = 65536
//! [server.adapters]              # name -> PEFT adapter dir (request field `adapter`)
//! house-style = "/adapters/house-style"
//!
//! [server.limits]               # crate::limits; the defaults suit one machine
//! max_requests = 256             # inference requests at a time; the next one gets 503
//! max_output_tokens = 8192       # most tokens in one answer
//!
//! [[listener]]                   # several allowed; default = one plain listener on --bind
//! bind = "127.0.0.1:8080"        # loopback: every route, no key needed
//! [[listener]]                   # any other address needs a bearer_file or client_ca, or the
//!                                # explicit insecure_open = "api" ("all": admin routes too)
//! bind = "192.0.2.4:8080"
//! bearer_file = "/tls/api-keys"  # one key per line
//! admin_bearer_file = "/tls/admin-key" # optional: these keys may load and unload models here
//! [listener.tls]
//! cert = "/tls/server.crt"
//! key = "/tls/server.key"
//! client_ca = "/tls/ca.crt"      # present = mTLS
//!
//! [capture]                      # opt-in request capture (docs/rfc/sleep-tune.md); off by default
//! enabled = true
//! data_dir = "/var/lib/konyok"
//! allow_keys = ["api-key"]       # API keys that gave consent
//! allow_zones = ["home"]         # zones whose requests may be captured
//! zone_trusted_keys = []         # front-end bearers whose zone claim is honoured
//! ```

use crate::capture::CapturePolicy;
use crate::limits::Limits;
use crate::tls::ListenerConfig;
use konyok_cache::{SchedulerConfig, SpecConfig};
use konyok_config::{
    Section,
    fixed::{Numerics, SpecCfg},
};
use konyok_core::{Error, Result};
use konyok_runtime::RegistryConfig;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The server's own options (`[server]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServerOptions {
    /// Request bodies larger than this are refused (413).
    pub max_body_mib: u64,
    /// `max_tokens` when a request gives none (`None` = up to the context size).
    pub default_max_tokens: Option<usize>,
    /// An answer ends with an error when this many of its tool calls, and at least half of them, repeat
    /// an earlier one word for word (0 = no limit; see [`crate::repeats`]).
    pub max_repeated_calls: usize,
    /// An answer ends after this many tool calls, with the `stop_reason` `max_calls` (0 = no limit).
    pub max_calls: usize,
    /// Scheduler settings for every causal LM (fields left out keep their defaults).
    pub scheduler: SchedulerOverride,
    /// Per-model overrides on top of `scheduler`.
    pub scheduler_per_model: BTreeMap<String, SchedulerOverride>,
    /// Adapters a request may name in its `adapter` field: name -> PEFT directory.
    pub adapters: BTreeMap<String, PathBuf>,
    /// Paths answered without the bearer (TLS client certificates still apply).
    pub bearer_exempt: Vec<String>,
    /// Seconds a graceful shutdown waits for running requests.
    pub shutdown_grace_s: u64,
    /// Seconds after that in which a stopping server still starts to write chats to disk
    /// (`prompt_cache_disk`); the rest is read again after the next start.
    pub shutdown_save_seconds: u64,
    /// The same for a model that is unloaded: the next one waits for it.
    pub unload_save_seconds: u64,
    /// Load `preload = true` models at startup.
    pub preload: bool,
    /// Seconds a llama-swap unload (`/api/models/unload/<id>`, `/unload`) waits for the model's
    /// running requests to finish before it answers 409 (llama-swap would kill them).
    pub unload_drain_s: f64,
    /// Rows kept for llama-swap's `/api/metrics/activity` (in memory; metadata only).
    pub activity_rows: usize,
    /// Native model id -> supervised upstream id that serves its chat requests carrying media
    /// parts (`image_url`, `input_audio`, ...), which the native path does not read yet. The
    /// request is forwarded whole (the variant's defaults merged, the model renamed); text-only
    /// requests stay native. Example: bonsai-2-27b -> a llama.cpp `llama-server --mmproj`.
    pub media_fallback: BTreeMap<String, String>,
    /// Most tokens in one native `/v1/embeddings` forward (inputs are packed up to it; a longer
    /// input is prefilled in chunks of it). Default 1024 (llama-server's `--ubatch-size` for the
    /// embedding model).
    pub embed_batch_tokens: usize,
    /// Host names a request on a loopback listener may carry besides IP literals, `localhost`
    /// and `*.localhost` (`name`, `.suffix`, `*` = any); others get 403 (DNS rebinding).
    pub allowed_hosts: Vec<String>,
    /// Browser origins besides the local ones that may send writes (`http://webui.lan:3000`,
    /// `*` = any); others get 403.
    pub allowed_origins: Vec<String>,
    /// `[server.limits]`: connections, request bodies and requests at a time.
    pub limits: Limits,
    /// Speculative decoding of every model: `[engine.spec]` (set by [`ServeConfig::from_toml`];
    /// `konyok serve` puts the environment and the command line on top, see [`spec_config`]).
    #[serde(skip)]
    pub spec: SpecConfig,
    /// Opt-in request capture: `[capture]` (set by [`ServeConfig::from_toml`]).
    #[serde(skip)]
    pub capture: CapturePolicy,
}

impl Default for ServerOptions {
    fn default() -> Self {
        ServerOptions {
            max_body_mib: 32,
            default_max_tokens: None,
            max_repeated_calls: 16,
            max_calls: 64,
            scheduler: SchedulerOverride::default(),
            scheduler_per_model: BTreeMap::new(),
            adapters: BTreeMap::new(),
            bearer_exempt: vec!["/health".into()],
            shutdown_grace_s: 30,
            shutdown_save_seconds: 20,
            unload_save_seconds: 60,
            preload: true,
            unload_drain_s: 60.0,
            activity_rows: crate::activity::DEFAULT_ROWS,
            media_fallback: BTreeMap::new(),
            embed_batch_tokens: 1024,
            allowed_hosts: Vec::new(),
            allowed_origins: Vec::new(),
            limits: Limits::default(),
            spec: SpecConfig::default(),
            capture: CapturePolicy::default(),
        }
    }
}

/// The `[media]` table: the image-URL download policy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct MediaOptions {
    /// Image URLs in chat requests may point at private LAN addresses (home services serving
    /// images). Default false: such URLs are refused like loopback and link-local ones.
    pub allow_private: bool,
}

/// A partial [`SchedulerConfig`]: only the fields set override.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SchedulerOverride {
    pub n_slots: Option<usize>,
    pub step_tokens: Option<usize>,
    pub prefill_chunk: Option<usize>,
    pub n_ctx: Option<usize>,
    pub page_tokens: Option<usize>,
    pub kv_pages: Option<usize>,
    pub prompt_cache_pages: Option<usize>,
    pub max_queue: Option<usize>,
    pub prompt_cache: Option<bool>,
    pub prompt_cache_entries: Option<usize>,
    pub checkpoint_every: Option<usize>,
}

impl SchedulerOverride {
    pub fn apply(&self, c: &mut SchedulerConfig) {
        if let Some(v) = self.n_slots {
            c.slots.n_slots = v;
        }
        if let Some(v) = self.step_tokens {
            c.slots.step_tokens = v;
        }
        if let Some(v) = self.prefill_chunk {
            c.slots.prefill_chunk = v;
        }
        if let Some(v) = self.n_ctx {
            c.n_ctx = v;
        }
        if let Some(v) = self.page_tokens {
            c.page_tokens = v;
        }
        if self.kv_pages.is_some() {
            c.kv_pages = self.kv_pages;
        }
        if let Some(v) = self.prompt_cache_pages {
            c.prompt_cache_pages = v;
        }
        if let Some(v) = self.max_queue {
            c.max_queue = v;
        }
        if let Some(v) = self.prompt_cache {
            c.prompt_cache.enabled = v;
        }
        if let Some(v) = self.prompt_cache_entries {
            c.prompt_cache.max_entries = v;
        }
        if let Some(v) = self.checkpoint_every {
            c.prompt_cache.checkpoint_every = v;
        }
    }
}

impl ServerOptions {
    /// The scheduler config of model `id` whose load options say `n_ctx`.
    pub fn scheduler_for(&self, id: &str, n_ctx: usize) -> SchedulerConfig {
        self.scheduler_capped(id, n_ctx, None)
    }

    /// [`scheduler_for`](Self::scheduler_for) for a model the request scheduler runs at most
    /// `max_running` requests of at once (`Some(n > 0)`): unless `n_slots` is set, the KV slots
    /// are capped at `n`. A slot holds a whole `n_ctx` of KV, so a slot no request can use is
    /// pure memory (Gemma 4 26B-A4B at n_ctx 135168: 30 GB per slot).
    pub fn scheduler_capped(
        &self,
        id: &str,
        context_len: usize,
        max_running: Option<usize>,
    ) -> SchedulerConfig {
        let mut c = SchedulerConfig {
            n_ctx: context_len,
            owner: id.to_string(),
            speculative: self.spec.clone(),
            ..SchedulerConfig::default()
        };
        if let Some(n) = max_running.filter(|&n| n > 0) {
            c.slots.n_slots = c.slots.n_slots.min(n);
        }
        self.scheduler.apply(&mut c);
        if let Some(o) = self.scheduler_per_model.get(id) {
            o.apply(&mut c);
        }
        c.owner = id.to_string();
        c
    }

    /// The configs a worker tries in turn while the memory for one is refused:
    /// [`scheduler_capped`](Self::scheduler_capped), then without the extra prompt-cache pages,
    /// then also with one slot. Sizes a setting names stay, and a step that changes nothing is
    /// left out.
    pub fn scheduler_sizes(
        &self,
        id: &str,
        context_len: usize,
        max_running: Option<usize>,
    ) -> Vec<SchedulerConfig> {
        let first = self.scheduler_capped(id, context_len, max_running);
        let is_set = |field: fn(&SchedulerOverride) -> Option<usize>| {
            field(&self.scheduler).is_some()
                || self.scheduler_per_model.get(id).and_then(field).is_some()
        };
        let mut smaller = first.clone();
        let mut sizes = vec![first];
        if is_set(|sizes| sizes.kv_pages) {
            return sizes;
        }
        if smaller.prompt_cache_pages > 0 && !is_set(|sizes| sizes.prompt_cache_pages) {
            smaller.prompt_cache_pages = 0;
            sizes.push(smaller.clone());
        }
        if smaller.slots.n_slots > 1 && !is_set(|sizes| sizes.n_slots) {
            smaller.slots.n_slots = 1;
            sizes.push(smaller);
        }
        sizes
    }

    /// Gives `sizes` of model `id` the prompt step that suits the model, unless a table names
    /// `step_tokens` or `prefill_chunk`.
    pub fn suit_prompt_step(&self, id: &str, step: usize, sizes: &mut [SchedulerConfig]) {
        let named = |table: &SchedulerOverride| {
            table.step_tokens.is_some() || table.prefill_chunk.is_some()
        };
        if named(&self.scheduler) || self.scheduler_per_model.get(id).is_some_and(named) {
            return;
        }
        for size in sizes {
            size.slots.step_tokens = step;
            size.slots.prefill_chunk = step;
        }
    }

    /// The warning sentence for model `id` when its `n_slots` setting does not reach the device:
    /// the number comes from `[server.scheduler_per_model.<id>]` first, else from
    /// `[server.scheduler]`, and differs from the `device_slots` the model's device runs. Models
    /// whose device reports its own slot count take the number of requests at once from `slots`
    /// in `[model.options.extra]` (their `extra` refuses unknown keys), so their `n_slots` has
    /// no effect and the sentence names both numbers and that key. `None` when neither table
    /// sets `n_slots` or the number equals `device_slots`.
    pub fn ignored_slots(&self, id: &str, device_slots: usize) -> Option<String> {
        let configured = self
            .scheduler_per_model
            .get(id)
            .and_then(|entry| entry.n_slots)
            .or(self.scheduler.n_slots);
        let configured = configured?;
        if configured == device_slots {
            return None;
        }
        Some(format!(
            "model {id}: n_slots = {configured} has no effect, the device runs \
             {device_slots} requests at once; set slots in [model.options.extra]"
        ))
    }
}

/// The engine defaults of a server: n-gram drafts are on, and the kernel tuner keeps its results
/// in `~/.cache/konyok/tune`, because testing the kernels again at every start made the first
/// answer wait up to half a minute. `KONYOK_TUNE_CACHE=0` or `[engine.tune] cache = "0"` turns
/// that off.
pub fn engine_defaults() -> toml::Table {
    let table = |key: &str, value: &str| {
        toml::Value::Table(toml::Table::from_iter([(key.to_string(), value.into())]))
    };
    toml::Table::from_iter([
        ("spec".to_string(), table("mode", "ngram")),
        ("tune".to_string(), table("cache", "1")),
    ])
}

/// The scheduler's n-gram settings for `[engine.spec]`.
pub fn spec_config(c: &SpecCfg) -> SpecConfig {
    SpecConfig {
        enabled: matches!(c.mode.as_str(), "ngram" | "auto"),
        max_draft: c.n_max as usize,
        min_accept: c.min_accept as f32,
        window: c.window as usize,
        retry_after: c.retry_after as usize,
    }
}

/// The file layer of the engine config in a serve config: `[engine]` with the retired keys folded
/// in (see [`ServeConfig::engine`]). Reads nothing else of the file.
pub fn engine_table(text: &str) -> Result<toml::Table> {
    let mut file: toml::Table = text
        .parse()
        .map_err(|e| Error::InvalidInput(format!("serve config: {e}")))?;
    fold_engine(&mut file)
}

/// Fold `[metal]` into `engine`: `precision` is `numerics` (`half` is a fast mode) and the
/// activations of the prefill GEMM, `prefill_gemm` only the latter (`quant.gemm.tops`). At most
/// one of the two may be set.
fn fold_metal(mut metal: toml::Table, engine: &mut toml::Table) -> Result<()> {
    let bad = |what: String| Error::InvalidInput(format!("serve config [metal]{what}"));
    let precision = metal.remove("precision");
    let mode = metal.remove("prefill_gemm");
    if let Some(key) = metal.keys().next() {
        return Err(bad(format!(
            ": unknown key {key} (known: precision, prefill_gemm)"
        )));
    }
    let mode = match (precision, mode) {
        (Some(_), Some(_)) => {
            return Err(bad(
                ": set either precision or prefill_gemm, not both".into()
            ));
        }
        (Some(precision), None) => {
            let (numerics, mode) = match precision.as_str() {
                Some("fast") => ("fast", "int8"),
                Some("half") => ("fast", "half"),
                Some("exact") => ("exact", "hilo"),
                _ => return Err(bad(format!(" precision {precision}: fast|half|exact"))),
            };
            engine.entry("numerics").or_insert(numerics.into());
            mode.into()
        }
        (None, Some(mode)) => mode,
        (None, None) => return Ok(()),
    };
    let mut at = engine;
    for section in ["quant", "gemm"] {
        at = at
            .entry(section)
            .or_insert_with(|| toml::Table::new().into())
            .as_table_mut()
            .ok_or_else(|| Error::InvalidInput(format!("[engine] {section}: expected a table")))?;
    }
    at.entry("tops").or_insert(mode);
    Ok(())
}

/// Take `[engine]` out of the file and fold the retired keys into it: `[metal]` ([`fold_metal`])
/// and `[server.scheduler] speculative*`, which is `[engine.spec]`. Explicit `[engine]` keys win.
fn fold_engine(v: &mut toml::Table) -> Result<toml::Table> {
    use toml::Value::{String as S, Table as T};
    let bad = |what: &str| Error::InvalidInput(format!("serve config {what}: expected a table"));
    let mut engine = match v.remove("engine") {
        Some(T(t)) => t,
        Some(_) => return Err(bad("[engine]")),
        None => toml::Table::new(),
    };
    match v.remove("metal") {
        Some(T(metal)) => fold_metal(metal, &mut engine)?,
        Some(_) => return Err(bad("[metal]")),
        None => {}
    }
    let mut spec = match engine.remove("spec") {
        Some(T(t)) => t,
        Some(_) => return Err(bad("[engine.spec]")),
        None => toml::Table::new(),
    };
    if let Some(T(sch)) = v.get_mut("server").and_then(|s| s.get_mut("scheduler")) {
        for (old, new) in [
            ("speculative_max_draft", "n_max"),
            ("speculative_min_accept", "min_accept"),
            ("speculative_window", "window"),
            ("speculative_retry_after", "retry_after"),
        ] {
            if let Some(x) = sch.remove(old) {
                spec.entry(new).or_insert(x);
            }
        }
        if let Some(on) = sch.remove("speculative") {
            let mode = if on.as_bool().unwrap_or(true) {
                "ngram"
            } else {
                "off"
            };
            spec.entry("mode").or_insert(S(mode.into()));
        }
    }
    if !spec.is_empty() {
        engine.insert("spec".into(), T(spec));
    }
    Numerics::from_table(&engine).map_err(|e| Error::InvalidInput(format!("[engine]: {e}")))?;
    file_spec(&engine)?;
    Ok(engine)
}

/// Give every model that is not an `upstream` entry and sets no `[model.options].n_ctx` of its
/// own the scheduler's context length: the `[server.scheduler_per_model.<id>]` value first, then
/// `[server.scheduler]`; with neither, nothing is added and the model keeps its load default.
/// Some model readers take the context length only from the load options and never see the
/// scheduler section, so the number is copied into `[model.options]` where both readers find it.
/// A model that sets `n_ctx` itself, 0 included, is left untouched.
fn give_models_the_scheduler_context_len(v: &mut toml::Table, server: &ServerOptions) {
    let Some(models) = v.get_mut("model").and_then(toml::Value::as_array_mut) else {
        return;
    };
    for model in models.iter_mut() {
        let toml::Value::Table(entry) = model else {
            continue;
        };
        if entry.contains_key("upstream") {
            continue;
        }
        let context_len = entry
            .get("id")
            .and_then(toml::Value::as_str)
            .and_then(|id| server.scheduler_per_model.get(id))
            .and_then(|setting| setting.n_ctx)
            .or(server.scheduler.n_ctx);
        let Some(context_len) = context_len else {
            continue;
        };
        let options = entry
            .entry("options")
            .or_insert_with(|| toml::Table::new().into());
        let Some(options) = options.as_table_mut() else {
            continue;
        };
        options
            .entry("n_ctx")
            .or_insert(toml::Value::Integer(context_len as i64));
    }
}

/// [`spec_config`] of a file's `[engine]` table over [`engine_defaults`].
fn file_spec(engine: &toml::Table) -> Result<SpecConfig> {
    let layers = [engine_defaults(), engine.clone()];
    let spec: toml::Table = layers
        .iter()
        .filter_map(|layer| layer.get("spec")?.as_table())
        .flat_map(Clone::clone)
        .collect();
    SpecCfg::from_table(&spec)
        .map(|spec| spec_config(&spec))
        .map_err(|e| Error::InvalidInput(format!("[engine.spec]: {e}")))
}

/// A path that is `~` alone or starts with `~/` moves under `home`; a `~name/...` prefix and a
/// `~` anywhere else stay. Without a home folder such a path is an [`Error::InvalidInput`] naming
/// it.
fn expand_home(path: &Path, home: Option<&Path>) -> Result<PathBuf> {
    let Ok(rest) = path.strip_prefix("~") else {
        return Ok(path.to_path_buf());
    };
    let Some(home) = home else {
        return Err(Error::InvalidInput(format!(
            "path {:?} starts at ~ but no home folder is set",
            path.display()
        )));
    };
    Ok(home.join(rest))
}

/// The whole serve config.
#[derive(Debug, Clone, PartialEq)]
pub struct ServeConfig {
    pub registry: RegistryConfig,
    pub server: ServerOptions,
    /// The `[engine]` table (konyok-config sections), retired keys folded in: `[metal]` and
    /// `[server.scheduler] speculative*`. `konyok serve` installs it as the file layer.
    pub engine: toml::Table,
    pub listeners: Vec<ListenerConfig>,
    /// The `[capture]` section: opt-in request capture.
    pub capture: CapturePolicy,
    /// The `[media]` table: the image-URL download policy.
    pub media: MediaOptions,
}

impl ServeConfig {
    /// Parse the TOML: `[engine]`, `[server]` and `[[listener]]` are the server's, everything else is the
    /// registry's (validated by it). A leading `~/` (or a lone `~`) in a model `path` without
    /// `upstream`, in a listener's `bearer_file`, `admin_bearer_file`, `tls.cert`, `tls.key` and
    /// `tls.client_ca` and in a `[server.adapters]` folder moves under the home folder
    /// (`konyok_config::foreign("HOME")`); without a home folder such a path is an error naming it.
    pub fn from_toml(text: &str) -> Result<ServeConfig> {
        let mut v: toml::Table = text
            .parse()
            .map_err(|e| Error::InvalidInput(format!("serve config: {e}")))?;
        let engine = fold_engine(&mut v)?;
        let spec = file_spec(&engine)?;
        let capture = match v.remove("capture") {
            Some(section) => section
                .try_into::<CapturePolicy>()
                .map_err(|error| Error::InvalidInput(format!("serve config [capture]: {error}")))?,
            None => CapturePolicy::default(),
        };
        let media = match v.remove("media") {
            Some(section) => section
                .try_into::<MediaOptions>()
                .map_err(|error| Error::InvalidInput(format!("serve config [media]: {error}")))?,
            None => MediaOptions::default(),
        };
        crate::media::set_allow_private(media.allow_private);
        let server = match v.remove("server") {
            Some(s) => s
                .try_into::<ServerOptions>()
                .map_err(|e| Error::InvalidInput(format!("serve config [server]: {e}")))?,
            None => ServerOptions::default(),
        };
        let mut server = ServerOptions {
            spec,
            capture: capture.clone(),
            ..server
        };
        let mut listeners = match v.remove("listener") {
            Some(l) => l
                .try_into::<Vec<ListenerConfig>>()
                .map_err(|e| Error::InvalidInput(format!("serve config [[listener]]: {e}")))?,
            None => Vec::new(),
        };
        give_models_the_scheduler_context_len(&mut v, &server);
        let rest = toml::to_string(&v).map_err(|e| Error::Internal(e.to_string()))?;
        let mut registry = RegistryConfig::from_toml(&rest)?;
        for id in server.scheduler_per_model.keys() {
            if !registry.models.iter().any(|m| &m.id == id) {
                return Err(Error::InvalidInput(format!(
                    "[server.scheduler_per_model.{id}]: no model with that id"
                )));
            }
        }
        for (from, to) in &server.media_fallback {
            let model = |id: &str| registry.models.iter().find(|m| m.id == id);
            if model(from).is_none() {
                return Err(Error::InvalidInput(format!(
                    "[server.media_fallback] {from:?}: no model with that id"
                )));
            }
            match model(to) {
                Some(m) if m.upstream.is_some() => {}
                Some(_) => {
                    return Err(Error::InvalidInput(format!(
                        "[server.media_fallback] {from:?} -> {to:?}: the target must be an upstream entry"
                    )));
                }
                None => {
                    return Err(Error::InvalidInput(format!(
                        "[server.media_fallback] {from:?} -> {to:?}: no model with that id"
                    )));
                }
            }
        }
        let home = konyok_config::foreign("HOME").map(PathBuf::from);
        let home = home.as_deref();
        for model in &mut registry.models {
            if model.upstream.is_none() {
                model.path = expand_home(&model.path, home)?;
            }
        }
        for listener in &mut listeners {
            if let Some(file) = &mut listener.bearer_file {
                *file = expand_home(file, home)?;
            }
            if let Some(file) = &mut listener.admin_bearer_file {
                *file = expand_home(file, home)?;
            }
            if let Some(tls) = &mut listener.tls {
                tls.cert = expand_home(&tls.cert, home)?;
                tls.key = expand_home(&tls.key, home)?;
                if let Some(ca) = &mut tls.client_ca {
                    *ca = expand_home(ca, home)?;
                }
            }
        }
        for folder in server.adapters.values_mut() {
            *folder = expand_home(folder, home)?;
        }
        Ok(ServeConfig {
            registry,
            server,
            engine,
            listeners,
            capture,
            media,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_sections() {
        let c = ServeConfig::from_toml(
            r#"
memory_policy = "refuse"
[[model]]
id = "m"
path = "/x"
device = "flex"
[server]
default_max_tokens = 64
max_calls = 0
[server.scheduler]
n_slots = 3
[server.scheduler_per_model.m]
n_ctx = 512
[server.adapters]
a = "/ad"
[[listener]]
bind = "127.0.0.1:0"
"#,
        )
        .unwrap();
        assert_eq!(c.registry.memory_policy.as_deref(), Some("refuse"));
        assert_eq!(c.listeners.len(), 1);
        let s = c.server.scheduler_for("m", 4096);
        let capped = c.server.scheduler_capped("m", 4096, Some(1));
        assert_eq!(capped.slots.n_slots, 3);
        assert_eq!((s.slots.n_slots, s.n_ctx, s.owner.as_str()), (3, 512, "m"));
        assert!(ServeConfig::from_toml("[server]\nnope = 1\n").is_err());
        assert!(ServeConfig::from_toml("[server.scheduler_per_model.x]\nn_ctx = 1\n").is_err());
    }

    #[test]
    fn origin_guard_toml() {
        let c = ServeConfig::from_toml(
            "[server]\nallowed_hosts = [\"gpu.lan\", \".example.net\"]\nallowed_origins = [\"http://webui.lan:3000\"]\n",
        )
        .unwrap();
        assert_eq!(c.server.allowed_hosts, ["gpu.lan", ".example.net"]);
        assert_eq!(c.server.allowed_origins, ["http://webui.lan:3000"]);
        let empty = ServerOptions::default();
        assert!(empty.allowed_hosts.is_empty() && empty.allowed_origins.is_empty());
        assert!(ServeConfig::from_toml("[server]\nallowed_hosts = \"gpu.lan\"\n").is_err());
    }

    #[test]
    fn media_fallback_must_name_an_upstream() {
        let base = r#"
coreside_default = true
[[model]]
id = "m"
path = "/x"
device = "flex"
[[model]]
id = "v"
mem_estimate_mib = 1
[model.upstream]
kind = "process"
cmd = "true ${PORT}"
"#;
        let ok =
            ServeConfig::from_toml(&format!("{base}[server.media_fallback]\nm = \"v\"\n")).unwrap();
        assert_eq!(
            ok.server.media_fallback.get("m").map(String::as_str),
            Some("v")
        );
        assert!(
            ServeConfig::from_toml(&format!("{base}[server.media_fallback]\nm = \"m\"\n")).is_err()
        );
        assert!(
            ServeConfig::from_toml(&format!("{base}[server.media_fallback]\nm = \"nope\"\n"))
                .is_err()
        );
        assert!(
            ServeConfig::from_toml(&format!("{base}[server.media_fallback]\nx = \"v\"\n")).is_err()
        );
    }

    #[test]
    fn engine_table_folds_legacy_keys() {
        let c = ServeConfig::from_toml(
            "[metal]\nprecision = \"exact\"\n[server.scheduler]\nspeculative = false\nspeculative_window = 20\n",
        )
        .unwrap();
        assert_eq!(c.engine["numerics"].as_str(), Some("exact"));
        assert_eq!(c.engine["quant"]["gemm"]["tops"].as_str(), Some("hilo"));
        assert_eq!(c.engine["spec"]["mode"].as_str(), Some("off"));
        let s = c.server.scheduler_for("m", 1);
        assert!(!s.speculative.enabled && s.speculative.window == 20);
        let d = ServeConfig::from_toml("[engine.spec]\nn_max = 5\n").unwrap();
        assert!(d.server.scheduler_for("m", 1).speculative.enabled);
        assert_eq!(d.server.spec.max_draft, 5);
        assert!(ServeConfig::from_toml("[engine.spec]\nn_max = 99\n").is_err());
    }

    #[test]
    fn metal_keys_become_engine_keys() {
        let values = |text: &str| {
            let engine = engine_table(text).unwrap();
            let word = |path| {
                let value = konyok_config::layers::at(&engine, path)?;
                value.as_str().map(str::to_string)
            };
            (word("numerics"), word("quant.gemm.tops"))
        };
        let words = |numerics: Option<&str>, mode: &str| {
            (numerics.map(str::to_string), Some(mode.to_string()))
        };
        for (text, want) in [
            ("precision = \"fast\"", words(Some("fast"), "int8")),
            ("precision = \"half\"", words(Some("fast"), "half")),
            ("precision = \"exact\"", words(Some("exact"), "hilo")),
            ("prefill_gemm = \"hilo\"", words(None, "hilo")),
        ] {
            assert_eq!(values(&format!("[metal]\n{text}\n")), want, "{text}");
        }
        let explicit = "[metal]\nprecision = \"exact\"\n[engine]\nnumerics = \"fast\"\n\
                        [engine.quant.gemm]\ntops = \"half\"\n";
        assert_eq!(values(explicit), words(Some("fast"), "half"));
        assert_eq!(values("[server]\npreload = false\n"), (None, None));
        for (text, named) in [
            ("precision = \"int8\"", "int8"),
            ("precision = \"half\"\nprefill_gemm = \"half\"", "not both"),
            ("prefil_gemm = \"half\"", "prefil_gemm"),
        ] {
            let error = engine_table(&format!("[metal]\n{text}\n")).unwrap_err();
            assert!(error.to_string().contains(named), "{error}");
        }
    }
}
