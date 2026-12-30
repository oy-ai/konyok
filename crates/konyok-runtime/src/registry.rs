// SPDX-License-Identifier: Apache-2.0

//! The model registry: llama-swap's basics, in-process (ARCHITECTURE.md §8.4).
//!
//! Mapping from today's `inference-server/models/llama-cpp.yaml`:
//! | llama-swap | here |
//! |---|---|
//! | `models.<id>` + `aliases` | [`ModelEntry`] `id`, `aliases` |
//! | `ttl` / `globalTTL` (0 = never) | `ttl_s` / [`RegistryConfig::default_ttl_s`] + [`ModelRegistry::spawn_reaper`] |
//! | `hooks.on_startup.preload` | `preload = true` + [`ModelRegistry::preload`] |
//! | `routing.matrix.sets` (who may co-reside) | `sets` (each a list of model ids that may be resident together; a model in no set runs alone) |
//! | `evict_costs` | `evict_cost` |
//! | `setParamsByID` (same process, other defaults) | `variants` (alias -> default request params; a variant named `<id>:<suffix>` also answers to `<alias>:<suffix>`) |
//! | `/api/models/unload/<id>` | [`ModelRegistry::unload`] + `POST /admin/models/{id}/unload` |
//!
//! Plus what llama-swap could not do: memory budgets enforced before loading (see `memory`), no
//! process restarts, one prompt cache across variants, per-model memory on `/status`.
//!
//! # Lifecycle of one acquire
//!
//! [`ModelRegistry::acquire_blocking`] resolves the name, then under the state lock:
//! * `Ready` → a [`Lease`] (the model cannot be unloaded or evicted while any lease lives; the
//!   server keeps the lease for the whole request including an SSE stream);
//! * `Loading`/`Unloading` → wait (single flight: 16 concurrent acquires cause one load; if that
//!   load fails, every waiter gets its error);
//! * `Unloaded`/`Failed` → exclusivity first (idle conflicting models are unloaded, busy ones are
//!   waited for up to `swap_timeout_s`), then the load:
//!   1. open the weights and ask the architecture for an estimate (a plan model: the plan's
//!      `Bytes` total), or use `mem_estimate_mib`, or the bytes measured at the previous load;
//!      every model goes this way (there is no native-loader branch);
//!   2. reserve the estimate in the device's pool; on shortage the [`MemoryPolicy`] refuses or
//!      evicts idle models (by evict cost, then LRU; never a leased one) and the reserve is retried;
//!   3. under the per-device load lock, load inside `Device::memory_persistent_allocations` and
//!      measure the allocator's pool delta;
//!   4. correct the reservation to the measured bytes (the larger of the pool delta and the
//!      model's own report, i.e. a plan model's `Bytes`; the report alone where the backend has
//!      no allocator view, e.g. flex); a model that turns out larger than the pool allows is
//!      unloaded again and the acquire fails `OutOfMemory`.
//!
//! Unload (TTL, eviction, admin, exclusivity): drop the model, `Device::memory_cleanup()`, then
//! release the reservation, so `/status` shows the memory returned.

use crate::memory::{
    Candidate, MemoryManager, MemoryPolicy, MemoryPolicyRegistry, PoolConfig, PoolId, PoolProbe,
    PoolUsage, Reservation, ShortageAction,
};
use crate::sched::{Class, Policy, SchedulerConfig};
use crate::supervise::{self, UpstreamSpec};
use crate::warm::Warmer;
use konyok_backend::{BackendCaps, BackendPlugin, BackendRegistry, Device, DeviceKind, DeviceSpec};
use konyok_core::{Bytes, Clock, Error, ErrorKind, MemoryUsage, Result, SystemClock, guard};
use konyok_graph::{LoadOptions, Model, ModelInfo, PreparedModel};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, Weak};
use std::time::Duration;

/// One model the engine can serve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelEntry {
    pub id: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    /// Weight file or snapshot directory (empty for an `upstream` entry).
    #[serde(default)]
    pub path: PathBuf,
    /// Device selector (`cpu`, `flex`, `metal:0`, `cuda:0`, ...); its pool holds the reservation.
    /// Default `auto`: the `cpu` backend when it is built in, else the only accelerator that uses
    /// the machine's own memory ([`run_spec`]); it reserves from the `host` pool.
    #[serde(default = "default_device")]
    pub device: String,
    /// Idle seconds before unload; 0 = never (backbone). Absent = `default_ttl_s`.
    #[serde(default)]
    pub ttl_s: Option<u64>,
    #[serde(default)]
    pub preload: bool,
    /// Higher = evicted later (backbone 100).
    #[serde(default = "default_evict_cost")]
    pub evict_cost: u32,
    /// Memory estimate used before the first load (the registry learns the real figure after);
    /// absent = the architecture plugin's estimate.
    #[serde(default)]
    pub mem_estimate_mib: Option<u64>,
    #[serde(default)]
    pub options: LoadOptions,
    /// Alias -> default request params (`enable_thinking: false`, ...), served by the same instance.
    #[serde(default)]
    pub variants: BTreeMap<String, serde_json::Value>,
    /// Kept resident: loaded at start (like `preload`), never evicted, swapped or TTL-unloaded,
    /// restarted when its upstream exits; an explicit unload is refused.
    #[serde(default)]
    pub pin: bool,
    /// Served by another process the engine supervises (see [`crate::supervise`]); `path` and
    /// `options` are then unused and `mem_estimate_mib` is required.
    #[serde(default)]
    pub upstream: Option<UpstreamSpec>,
    /// 6S01 (E8): the vision encoder file; becomes the MDF patch `attach.vision.src = {path}`.
    /// `false` removes the attachment (`attach.vision = false`).
    #[serde(default)]
    pub mmproj: Option<serde_json::Value>,
    /// 6S01 (E8): rows of one image; becomes `attach.vision.opts.max_tokens`.
    #[serde(default)]
    pub image_max_tokens: Option<u64>,
    /// 6S01 (E7): `spec = { mode = .., n_max = .. }`; each key `k` becomes the patch `spec.k`.
    #[serde(default)]
    pub spec: Option<serde_json::Value>,
    /// 6S01: raw MDF override patches, `{ set = { "<path>" = <value>, .. } }` (EB3's carrier).
    #[serde(default)]
    pub mdf: Option<serde_json::Value>,
}

impl ModelEntry {
    /// The device the row runs on, for the status: the resolved one for `auto`, the configured
    /// text for a row another process serves and for one that has no device here.
    pub fn runs_on(&self) -> String {
        if self.device != AUTO_DEVICE || self.upstream.is_some() {
            return self.device.clone();
        }
        self.device
            .parse()
            .and_then(|spec| run_spec(&spec))
            .map_or_else(|_| self.device.clone(), |spec| spec.to_string())
    }
    /// 6S01. The load options with the model keys as MDF override patches on EB3's carrier
    /// `extra.mdf.set`: `options.extra.mdf.set` first, then `mdf.set`, then the first-class keys
    /// (`spec.*`, `attach.vision.src` / `attach.vision`, `attach.vision.opts.max_tokens`), a later
    /// one winning on the same path. No such key: the options unchanged.
    pub fn load_options(&self) -> Result<LoadOptions> {
        let mut set = serde_json::Map::new();
        let bad = |what: String| Error::InvalidInput(format!("model {:?}: {what}", self.id));
        let take = |v: &serde_json::Value,
                    what: &str,
                    set: &mut serde_json::Map<String, serde_json::Value>|
         -> Result<()> {
            let t = v
                .as_object()
                .ok_or_else(|| bad(format!("{what}: want a table")))?;
            if let Some(k) = t.keys().find(|k| k.as_str() != "set") {
                return Err(bad(format!("{what}: unknown key {k:?} (only \"set\")")));
            }
            if let Some(s) = t.get("set") {
                let s = s
                    .as_object()
                    .ok_or_else(|| bad(format!("{what}.set: want a table")))?;
                set.extend(s.iter().map(|(k, v)| (k.clone(), v.clone())));
            }
            Ok(())
        };
        if let Some(m) = self.options.extra.get("mdf") {
            take(m, "options.extra.mdf", &mut set)?;
        }
        if let Some(m) = &self.mdf {
            take(m, "mdf", &mut set)?;
        }
        let mut first = false;
        if let Some(sp) = &self.spec {
            let t = sp
                .as_object()
                .ok_or_else(|| bad("spec: want a table".into()))?;
            for (k, v) in t {
                set.insert(format!("spec.{k}"), v.clone());
            }
            first = true;
        }
        match &self.mmproj {
            None => {}
            Some(serde_json::Value::Bool(false)) => {
                set.remove("attach.vision.src");
                set.insert("attach.vision".into(), serde_json::Value::Bool(false));
                first = true;
            }
            Some(serde_json::Value::String(p)) => {
                set.insert("attach.vision.src".into(), serde_json::json!({ "path": p }));
                first = true;
            }
            Some(v) => return Err(bad(format!("mmproj = {v}: want a path or false"))),
        }
        if let Some(n) = self.image_max_tokens {
            if n == 0 {
                return Err(bad("image_max_tokens: want >= 1".into()));
            }
            set.insert("attach.vision.opts.max_tokens".into(), serde_json::json!(n));
            first = true;
        }
        if !first && self.mdf.is_none() {
            return Ok(self.options.clone());
        }
        let mut o = self.options.clone();
        if !o.extra.is_object() {
            o.extra = serde_json::Value::Object(serde_json::Map::new());
        }
        if let Some(x) = o.extra.as_object_mut() {
            x.insert("mdf".into(), serde_json::json!({ "set": set }));
        }
        Ok(o)
    }
}

/// The options `arch` loads `entry` with: [`ModelEntry::load_options`], and for an architecture
/// that does not read MDF patches (`ModelArch::takes_mdf` false: a native plugin) `extra` without
/// `mdf` (as konyok-exec `GraphArch` strips it before `GraphModel::load`), so a plugin that refuses
/// unknown `extra` keys loads with `mmproj`, `spec`, `image_max_tokens`, `mdf` set on its entry.
/// Dropped patches are logged: they would have no effect on such a model.
pub fn options_for(entry: &ModelEntry, arch: &dyn konyok_graph::ModelArch) -> Result<LoadOptions> {
    let mut o = entry.load_options()?;
    if !arch.takes_mdf()
        && let Some(map) = o.extra.as_object_mut()
        && let Some(m) = map.remove("mdf")
    {
        let n = m
            .get("set")
            .and_then(serde_json::Value::as_object)
            .map_or(0, |s| s.len());
        if n > 0 {
            tracing::warn!(model = %entry.id, arch = konyok_core::Plugin::id(arch), patches = n,
                "MDF patches ignored: the architecture is a native plugin (mmproj / spec / image_max_tokens / mdf apply to MDF models)");
        }
    }
    Ok(o)
}

/// The cached answers of [`entry_has_vision`], keyed by (id, path); errors are not cached.
static CACHE: OnceLock<Mutex<HashMap<(String, PathBuf), bool>>> = OnceLock::new();

/// STUB 6S03b (S;  row 6S03b): whether a load of `entry` builds a vision
/// encoder, header-only and cached per entry (a process-wide `Mutex<HashMap<(id, path), bool>>`;
/// computed once). `konyok_graph::PreparedModel::open(&entry.path)?`; when `p.arch().takes_mdf()`
/// or the arch is `mdf_embedded`: any `p.attachments(&options_for(entry, p.arch())?)?` of kind
/// `vision`; otherwise (a native plugin) today's rule: `entry.mmproj` or
/// `entry.options.extra["mmproj"]` is a string. konyok-server's `upstream.rs` (`media_route`,
/// `media_fallback`) and `generate.rs` ask this instead of reading `extra.mmproj` (row 6S03c).
pub fn entry_has_vision(entry: &ModelEntry) -> Result<bool> {
    let key = (entry.id.clone(), entry.path.clone());
    let cache = CACHE.get_or_init(Default::default);
    if let Some(hit) = cache.lock().ok().and_then(|m| m.get(&key).copied()) {
        return Ok(hit);
    }
    let has = has_vision(entry)?;
    if let Ok(mut m) = cache.lock() {
        m.insert(key, has);
    }
    Ok(has)
}

/// The uncached answer: ask the architecture for the attachments a load of `entry` would build
/// (header-only), or fall back to the native-plugin rule (`mmproj` is a path string).
fn has_vision(entry: &ModelEntry) -> Result<bool> {
    let p = PreparedModel::open(&entry.path)?;
    let arch = p.arch();
    if arch.takes_mdf() || arch.id() == "mdf_embedded" {
        let options = options_for(entry, arch)?;
        Ok(p.attachments(&options)?.iter().any(|a| a.kind == "vision"))
    } else {
        let from_field = matches!(entry.mmproj, Some(serde_json::Value::String(_)));
        let from_extra = entry
            .options
            .extra
            .get("mmproj")
            .is_some_and(serde_json::Value::is_string);
        Ok(from_field || from_extra)
    }
}

/// The device selector that leaves the choice to [`run_spec`].
pub const AUTO_DEVICE: &str = "auto";

fn default_device() -> String {
    AUTO_DEVICE.into()
}

fn default_evict_cost() -> u32 {
    1
}

fn default_swap_timeout_s() -> u64 {
    120
}

fn default_freed_memory_wait_seconds() -> f64 {
    2.0
}

fn default_pin_retry_seconds() -> u64 {
    30
}

/// The whole registry config (TOML).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegistryConfig {
    /// TTL for entries without `ttl_s`; absent = 0 = never (llama-swap's `globalTTL` default).
    #[serde(default)]
    pub default_ttl_s: Option<u64>,
    /// Memory policy plugin id (`refuse` | `evict_idle`); absent = `evict_idle`.
    #[serde(default)]
    pub memory_policy: Option<String>,
    /// Pool budgets in MiB (`host`, `cuda:0`, ...); absent = the backend's total minus the reserve.
    #[serde(default)]
    pub budgets_mib: BTreeMap<String, u64>,
    /// Headroom kept free per pool in MiB (applied to the derived budget and to the live device
    /// reading); absent = 2048 for `host`, 512 for devices.
    #[serde(default)]
    pub reserve_mib: BTreeMap<String, u64>,
    /// How long an acquire waits for busy conflicting models (exclusivity sets) to go idle.
    #[serde(default = "default_swap_timeout_s")]
    pub swap_timeout_s: u64,
    /// The OS shows the memory of an unloaded model late (350 GiB: 3 to 4 s) and says nothing when
    /// it is there. A load that needs it waits until there is room, and gives up once the room has
    /// not grown for this long.
    #[serde(default = "default_freed_memory_wait_seconds")]
    pub freed_memory_wait_seconds: f64,
    /// Pause between two attempts to load a pinned model that is not resident.
    #[serde(default = "default_pin_retry_seconds")]
    pub pin_retry_seconds: u64,
    /// Groups of models that may be resident together.
    #[serde(default)]
    pub sets: Vec<Vec<String>>,
    /// Groups of models of which at most one may be resident (checked before `sets`).
    #[serde(default)]
    pub exclusive: Vec<Vec<String>>,
    /// May two models that share no set co-reside? `false` (llama-swap's matrix: a model in no
    /// set runs alone); `true` = only `exclusive` and the memory budget keep models apart.
    #[serde(default)]
    pub coreside_default: bool,
    /// Fair GPU time between models that may not co-reside (`[scheduler]`, see [`crate::sched`]).
    #[serde(default)]
    pub scheduler: SchedulerConfig,
    #[serde(default, rename = "model")]
    pub models: Vec<ModelEntry>,
}

impl Default for RegistryConfig {
    fn default() -> Self {
        RegistryConfig {
            default_ttl_s: None,
            memory_policy: None,
            budgets_mib: BTreeMap::new(),
            reserve_mib: BTreeMap::new(),
            swap_timeout_s: default_swap_timeout_s(),
            freed_memory_wait_seconds: default_freed_memory_wait_seconds(),
            pin_retry_seconds: default_pin_retry_seconds(),
            sets: Vec::new(),
            exclusive: Vec::new(),
            coreside_default: false,
            scheduler: SchedulerConfig::default(),
            models: Vec::new(),
        }
    }
}

impl RegistryConfig {
    pub fn from_toml(text: &str) -> Result<Self> {
        let cfg: RegistryConfig = toml::from_str(text)
            .map_err(|e| Error::InvalidInput(format!("registry config: {e}")))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Ids, aliases and variants unique; sets name known models; device selectors parse; the
    /// memory policy exists.
    pub fn validate(&self) -> Result<()> {
        let mut names = std::collections::BTreeSet::new();
        for m in &self.models {
            for n in std::iter::once(&m.id)
                .chain(&m.aliases)
                .chain(m.variants.keys())
            {
                if !names.insert(n.as_str()) {
                    return Err(Error::InvalidInput(format!(
                        "model name {n:?} defined twice"
                    )));
                }
            }
            m.load_options()?;
            m.device.parse::<DeviceSpec>().map_err(|e| {
                Error::InvalidInput(format!("model {:?}: device {:?}: {e}", m.id, m.device))
            })?;
            match &m.upstream {
                Some(u) => {
                    u.validate(&m.id)?;
                    if m.mem_estimate_mib.is_none() {
                        return Err(Error::InvalidInput(format!(
                            "model {:?}: an upstream entry needs mem_estimate_mib",
                            m.id
                        )));
                    }
                }
                None if m.path.as_os_str().is_empty() => {
                    return Err(Error::InvalidInput(format!(
                        "model {:?}: no path (and no upstream)",
                        m.id
                    )));
                }
                None => {}
            }
        }
        for s in self.sets.iter().chain(&self.exclusive) {
            for id in s {
                if !self.models.iter().any(|m| &m.id == id) {
                    return Err(Error::InvalidInput(format!(
                        "set names unknown model {id:?}"
                    )));
                }
            }
        }
        if let Some(p) = &self.memory_policy {
            MemoryPolicyRegistry::require(p)?;
        }
        self.scheduler.validate()?;
        for id in self
            .scheduler
            .models
            .iter()
            .flatten()
            .chain(self.scheduler.per_model.keys())
        {
            if !self.models.iter().any(|m| &m.id == id) {
                return Err(Error::InvalidInput(format!(
                    "[scheduler] names unknown model {id:?}"
                )));
            }
        }
        Ok(())
    }

    /// The models the scheduler orders (config order): `[scheduler] models`, else every
    /// in-process (non-upstream) model named in an `exclusive` group. Empty when the scheduler is off.
    pub fn scheduled(&self) -> Vec<usize> {
        if !self.scheduler.enabled() {
            return Vec::new();
        }
        self.models
            .iter()
            .enumerate()
            .filter(|(_, m)| match &self.scheduler.models {
                Some(list) => list.contains(&m.id),
                None => m.upstream.is_none() && self.exclusive.iter().any(|g| g.contains(&m.id)),
            })
            .map(|(i, _)| i)
            .collect()
    }

    /// Effective TTL of `entry` (0 = never).
    pub fn ttl(&self, entry: &ModelEntry) -> Duration {
        Duration::from_secs(entry.ttl_s.or(self.default_ttl_s).unwrap_or(0))
    }

    /// May `a` and `b` be resident at the same time? Never when an `exclusive` group names both;
    /// else when some set contains both; else `coreside_default`.
    pub fn may_coreside(&self, a: &str, b: &str) -> bool {
        let both = |s: &Vec<String>| s.iter().any(|x| x == a) && s.iter().any(|x| x == b);
        if a == b {
            return true;
        }
        if self.exclusive.iter().any(both) {
            return false;
        }
        self.sets.iter().any(both) || self.coreside_default
    }
}

/// Lifecycle of one entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelState {
    Unloaded,
    Loading,
    Ready,
    Unloading,
    Failed,
}

/// Why a model was unloaded (counted per model on `/status`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnloadReason {
    /// Admin request.
    Requested,
    /// Idle longer than its TTL.
    Ttl,
    /// Memory policy made room for another model.
    Evicted,
    /// Exclusivity: a model it may not co-reside with was requested.
    Swapped,
    /// Its upstream process exited by itself.
    Exited,
    /// Its device was lost to a panic ([`ModelRegistry::report_broken`]).
    Broken,
    /// The OS reported critical memory pressure and the model was idle (docs/memory-guard.md).
    Pressure,
}

/// Live probe of a device pool through its backend plugin (`cuMemGetInfo` for CUDA) plus the
/// allocator usage of the device this registry opened.
struct BackendProbe {
    plugin: &'static dyn BackendPlugin,
    index: usize,
    device: Arc<Mutex<Option<Device>>>,
}

impl fmt::Debug for BackendProbe {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BackendProbe({}:{})", self.plugin.id(), self.index)
    }
}

impl PoolProbe for BackendProbe {
    fn probe(&self) -> Result<konyok_backend::DeviceMemory> {
        let mut m = self.plugin.memory(self.index)?;
        let ours = self
            .device
            .lock()
            .map_err(|_| Error::Internal("probe device lock poisoned".into()))?
            .as_ref()
            .map(konyok_backend::allocator_reserved)
            .unwrap_or(Bytes::ZERO);
        m.allocator_reserved = m.allocator_reserved.max(ours);
        Ok(m)
    }
}

/// Whether the pool of a `plugin` device is limited by a live probe of the device's memory. A
/// device that uses the machine's own memory is not: a plan model maps its weights and allocates
/// its buffers itself, so they are missing from the free memory and are not the allocator's, and a
/// live limit would count them twice. The system memory guard watches that memory.
fn live_probed(plugin: &dyn BackendPlugin) -> bool {
    plugin.kind() != DeviceKind::Cpu && !plugin.caps().unified_memory
}

/// An opened device and the probe slot that reads its allocator.
#[derive(Debug, Clone)]
struct OpenDevice {
    device: Device,
    caps: BackendCaps,
}

struct Slot {
    state: ModelState,
    model: Option<Arc<dyn Model>>,
    reservation: Option<Reservation>,
    leases: usize,
    last_used: Duration,
    /// Incremented at the start of every load attempt.
    load_gen: u64,
    last_error: Option<(ErrorKind, String)>,
    estimate: Option<Bytes>,
    measured: Option<Bytes>,
    loads: u64,
    unloads: BTreeMap<String, u64>,
    load_time: Option<Duration>,
    /// Clock time of the last load attempt (pinned restarts back off from it).
    last_attempt: Option<Duration>,
    /// A `preload` model pushed out for another (swapped or evicted): loaded again in the
    /// background once nothing stands in its way ([`Shared::restore_due`]).
    restore: bool,
    /// Why the instance cannot serve any more ([`ModelRegistry::report_broken`]); kept until the
    /// next successful load, or until the unload of a model that is not preloaded.
    broken: Option<String>,
}

impl Slot {
    fn new() -> Self {
        Slot {
            state: ModelState::Unloaded,
            model: None,
            reservation: None,
            leases: 0,
            last_used: Duration::ZERO,
            load_gen: 0,
            last_error: None,
            estimate: None,
            measured: None,
            loads: 0,
            unloads: BTreeMap::new(),
            load_time: None,
            last_attempt: None,
            restore: false,
            broken: None,
        }
    }

    /// The resident instance can take requests: its upstream process lives and its device is not
    /// lost. Otherwise it is unloaded once idle (which releases its memory) and loaded again.
    fn usable(&self) -> bool {
        self.broken.is_none() && upstream_alive(self)
    }

    /// Leased, loading or unloading: an unload has to wait.
    fn in_use(&self) -> bool {
        self.leases > 0 || matches!(self.state, ModelState::Loading | ModelState::Unloading)
    }

    /// Why an instance that is not [`Slot::usable`] is unloaded.
    fn loss(&self) -> UnloadReason {
        match self.broken {
            Some(_) => UnloadReason::Broken,
            None => UnloadReason::Exited,
        }
    }
}

/// Room that grew by less than this is noise of other programs, not an unloaded model.
const ROOM_GREW: Bytes = Bytes(64 << 20);
/// Between two looks at the room, which the OS gives no event for.
const ROOM_POLL: Duration = Duration::from_millis(50);
/// Between two looks of a waiting request at the scheduler, whose limits are in seconds.
const TURN_POLL: Duration = Duration::from_millis(250);

struct Shared {
    config: RegistryConfig,
    memory: MemoryManager,
    policy: &'static dyn MemoryPolicy,
    clock: Arc<dyn Clock>,
    state: Mutex<Vec<Slot>>,
    cv: Condvar,
    /// Acquires that wait on `cv` now.
    waiting: AtomicUsize,
    /// One lock per device selector: loads (and the unloads that free memory on that device) are
    /// serialised, so the allocator's pool delta around a load is that model's footprint.
    device_locks: Mutex<BTreeMap<String, Arc<Mutex<()>>>>,
    devices: Mutex<BTreeMap<String, OpenDevice>>,
    /// Device handles the live probes read the allocator usage from.
    probe_devices: Mutex<BTreeMap<String, Arc<Mutex<Option<Device>>>>>,
    /// Pools already configured from the backend.
    pools_ready: Mutex<BTreeMap<PoolId, ()>>,
    /// Probes injected by the embedder or tests; they replace the backend's.
    probe_overrides: Mutex<BTreeMap<PoolId, Arc<dyn PoolProbe>>>,
    /// Called with the model id at every unload, before its memory is released.
    unload_listeners: Mutex<Vec<UnloadListener>>,
    /// The scheduler (`[scheduler] mode = "fair"` with at least two scheduled models).
    sched: Option<SchedRt>,
    /// A model was unloaded, and nobody has seen yet that the OS shows no more of its memory: a
    /// system-guard shortage waits for it instead of failing (docs/memory-guard.md).
    freeing: AtomicBool,
    /// Wakes the reaper when the clock was moved by hand; closed with the registry.
    round: tokio::sync::watch::Sender<()>,
    /// The external GPU lease gate ([`ModelRegistry::gpu_lease`]): every async acquire holds a read
    /// guard for the life of its [`Lease`]; a GPU lease takes the write side. tokio's `RwLock` is
    /// fair, so once a lease waits, new requests queue behind it (nothing is dropped) while the
    /// in-flight ones finish.
    gpu_gate: Arc<tokio::sync::RwLock<()>>,
}

/// The scheduler at run time: the policy, the waiters' wake-up, the warmer.
struct SchedRt {
    policy: Mutex<Policy>,
    notify: tokio::sync::Notify,
    /// Registry index of each policy model.
    reg: Vec<usize>,
    warm: Warmer,
}

impl SchedRt {
    fn pi(&self, index: usize) -> Option<usize> {
        self.reg.iter().position(|&r| r == index)
    }
}

/// A scheduler ticket: waiting, then running; released (and the next one granted) on drop.
struct GateTicket {
    shared: Arc<Shared>,
    id: u64,
}

impl Drop for GateTicket {
    fn drop(&mut self) {
        if let Some(rt) = self.shared.sched.as_ref() {
            let now = self.shared.clock.now();
            if let Ok(mut p) = rt.policy.lock() {
                p.release(self.id, now);
                p.poll(now);
            }
            rt.notify.notify_waiters();
        }
    }
}

/// Counts one waiting acquire while it lives.
struct Waits<'a>(&'a AtomicUsize);

impl<'a> Waits<'a> {
    fn new(waiting: &'a AtomicUsize) -> Waits<'a> {
        waiting.fetch_add(1, Ordering::SeqCst);
        Waits(waiting)
    }
}

impl Drop for Waits<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// A callback run at every unload (see [`ModelRegistry::on_unload`]).
pub type UnloadListener = Arc<dyn Fn(&str) + Send + Sync>;

fn lock<'a, T>(m: &'a Mutex<T>, what: &str) -> Result<MutexGuard<'a, T>> {
    m.lock()
        .map_err(|_| Error::Internal(format!("{what} mutex poisoned")))
}

/// A load error as the callers of the model see it: what the files lack or hold wrongly is a broken
/// checkpoint, not a request for something that does not exist.
fn load_error(error: Error) -> Error {
    match error {
        Error::NotFound(text) | Error::InvalidInput(text) => Error::Format(text),
        other => other,
    }
}

fn error_of(kind: ErrorKind, msg: String) -> Error {
    match kind {
        ErrorKind::InvalidInput => Error::InvalidInput(msg),
        ErrorKind::NotFound => Error::NotFound(msg),
        ErrorKind::Unsupported => Error::Unsupported(msg),
        ErrorKind::Format => Error::Format(msg),
        ErrorKind::OutOfMemory => Error::OutOfMemory(msg),
        ErrorKind::Busy => Error::Busy(msg),
        ErrorKind::Timeout => Error::Timeout(msg),
        ErrorKind::Backend => Error::Backend(msg),
        ErrorKind::Io | ErrorKind::Internal => Error::Internal(msg),
    }
}

/// The pool an entry reserves from: [`pool_of`] its device; for an upstream entry `cpu` is the
/// `host` pool without asking a backend (the engine runs nothing there itself), and any other
/// selector is its own pool (`budgets_mib` must configure it).
pub fn entry_pool(entry: &ModelEntry) -> Result<PoolId> {
    let spec: DeviceSpec = entry.device.parse()?;
    match &entry.upstream {
        Some(_) if spec.backend == "cpu" || spec.backend == AUTO_DEVICE => Ok(PoolId::host()),
        Some(_) => Ok(PoolId(spec.to_string())),
        None => pool_of(&spec),
    }
}

/// The device a row named `spec` runs on: `spec` itself, or for `auto` the `cpu` backend when it is
/// built in, else the one accelerator present that uses the machine's own memory. None or several
/// of them is an error that names the choices.
pub fn run_spec(spec: &DeviceSpec) -> Result<DeviceSpec> {
    if spec.backend != AUTO_DEVICE {
        return Ok(spec.clone());
    }
    if spec.index != 0 {
        return Err(Error::InvalidInput(format!(
            "device {spec}: `auto` takes no index"
        )));
    }
    let present: Vec<(DeviceSpec, bool)> = BackendRegistry::all()
        .into_iter()
        .flat_map(|plugin| {
            let shares = plugin.kind() != DeviceKind::Cpu && plugin.caps().unified_memory;
            (0..plugin.device_count()).map(move |index| {
                let backend = plugin.id().to_string();
                (DeviceSpec { backend, index }, shares)
            })
        })
        .collect();
    choose_device(&present)
}

/// The choice of [`run_spec`] among the devices present, each with whether it is an accelerator
/// that uses the machine's own memory.
fn choose_device(present: &[(DeviceSpec, bool)]) -> Result<DeviceSpec> {
    if let Some((cpu, _)) = present.iter().find(|(spec, _)| spec.backend == "cpu") {
        return Ok(cpu.clone());
    }
    let fits: Vec<&DeviceSpec> = present
        .iter()
        .filter_map(|(spec, shares)| shares.then_some(spec))
        .collect();
    if let [only] = fits.as_slice() {
        return Ok((*only).clone());
    }
    let names = |specs: Vec<&DeviceSpec>| -> String {
        let names: Vec<String> = specs
            .iter()
            .map(|spec| format!("{:?}", spec.to_string()))
            .collect();
        names.join(", ")
    };
    Err(Error::Unsupported(if fits.is_empty() {
        let all = names(present.iter().map(|(spec, _)| spec).collect());
        format!("no `device` given and none can be chosen; set `device` to one of: {all}")
    } else {
        let several = names(fits);
        format!("no `device` given and several fit; set `device` to one of: {several}")
    }))
}

/// The pool a device's memory comes from: `host` for `auto` and every CPU backend, else
/// `<backend>:<index>`.
pub fn pool_of(spec: &DeviceSpec) -> Result<PoolId> {
    if spec.backend == AUTO_DEVICE {
        return Ok(PoolId::host());
    }
    let plugin = BackendRegistry::require(&spec.backend)?;
    Ok(if plugin.kind() == DeviceKind::Cpu {
        PoolId::host()
    } else {
        PoolId(spec.to_string())
    })
}

/// The registry. Shared by the server (`Arc<ModelRegistry>`); every method takes `&self`.
pub struct ModelRegistry {
    /// The validated config (read-only).
    pub config: RegistryConfig,
    /// The memory manager every holder reserves from (KV pools, prompt cache, scratch too).
    pub memory: MemoryManager,
    shared: Arc<Shared>,
}

impl fmt::Debug for ModelRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelRegistry")
            .field(
                "models",
                &self
                    .config
                    .models
                    .iter()
                    .map(|m| m.id.as_str())
                    .collect::<Vec<_>>(),
            )
            .field("policy", &self.shared.policy.id())
            .finish()
    }
}

/// A model in use. While any lease lives the model is neither unloaded nor evicted. `Send +
/// 'static`: move it into the task that streams the response.
pub struct Lease {
    shared: Arc<Shared>,
    index: usize,
    model: Option<Arc<dyn Model>>,
    variant: Option<serde_json::Value>,
    /// The scheduler ticket of a scheduled model's request (released after the lease).
    _ticket: Option<GateTicket>,
    /// The GPU lease gate's read side (async acquires; released with the lease).
    _gate: Option<tokio::sync::OwnedRwLockReadGuard<()>>,
    waited: Option<Duration>,
    loaded: Option<Duration>,
}

impl fmt::Debug for Lease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Lease")
            .field("model", &self.id())
            .field("variant", &self.variant.is_some())
            .finish()
    }
}

impl Lease {
    /// The loaded model.
    pub fn model(&self) -> &dyn Model {
        match &self.model {
            Some(m) => m.as_ref(),
            None => unreachable_model(),
        }
    }

    /// A shared handle to the model (keeps the weights alive, not the lease: hold the lease).
    pub fn model_arc(&self) -> Option<Arc<dyn Model>> {
        self.model.clone()
    }

    pub fn entry(&self) -> &ModelEntry {
        &self.shared.config.models[self.index]
    }

    pub fn id(&self) -> &str {
        &self.entry().id
    }

    /// How long the request waited for its turn in the model scheduler (scheduled models).
    pub fn sched_wait(&self) -> Option<Duration> {
        self.waited
    }

    /// The load this acquire waited for (the model was not resident).
    pub fn loaded_in(&self) -> Option<Duration> {
        self.loaded
    }

    /// Default request params of the variant name the lease was acquired by, if any.
    pub fn variant_params(&self) -> Option<&serde_json::Value> {
        self.variant.as_ref()
    }
}

#[allow(clippy::panic)]
#[cold]
fn unreachable_model() -> ! {
    panic!("lease used after drop")
}

impl Drop for Lease {
    fn drop(&mut self) {
        drop(self.model.take());
        if let Ok(mut g) = self.shared.state.lock() {
            let s = &mut g[self.index];
            s.leases = s.leases.saturating_sub(1);
            s.last_used = self.shared.clock.now();
        }
        self.shared.cv.notify_all();
    }
}

/// The GPU held for an external user ([`ModelRegistry::gpu_lease`]); dropping it gives the GPU
/// back to the models.
pub struct GpuLease {
    _guard: tokio::sync::OwnedRwLockWriteGuard<()>,
    waited: Duration,
}

impl GpuLease {
    /// How long the lease waited for the in-flight requests.
    pub fn waited(&self) -> Duration {
        self.waited
    }
}

impl fmt::Debug for GpuLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuLease")
            .field("waited", &self.waited)
            .finish()
    }
}

/// The registry's memory as `konyok_cache`'s [`MemoryReservation`](konyok_cache::MemoryReservation)
/// hook, for the holders a model creates after its weights (KV page pool, prompt-cache
/// checkpoints, scratch): reservations land in the model's pool under the owner string the cache
/// passes (`"<model>/kv"`, ...), and a shortage goes through the memory policy like a load (idle
/// *other* models may be evicted; the model itself never is).
pub struct PoolReserver {
    shared: Arc<Shared>,
    pool: PoolId,
    index: usize,
}

impl fmt::Debug for PoolReserver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "PoolReserver({} for {})",
            self.pool, self.shared.config.models[self.index].id
        )
    }
}

impl konyok_cache::MemoryReservation for PoolReserver {
    fn reserve(&self, owner: &str, bytes: Bytes) -> Result<konyok_cache::Hold> {
        let r = self
            .shared
            .reserve_with_policy(&self.pool, owner, bytes, self.index)?;
        Ok(konyok_cache::Hold::new(bytes, r))
    }

    fn reserve_free(&self, owner: &str, bytes: Bytes) -> Result<konyok_cache::Hold> {
        let granted = self.shared.memory.reserve(&self.pool, owner, bytes)?;
        Ok(konyok_cache::Hold::new(bytes, granted))
    }
}

/// One model on `/status`.
/// Task 6S04b (S, M6;  row 6S04b): the `plan.lock` state `/status` reports
/// for a model (`Model::lock_status`; `None` while unloaded).
///
/// Recipe (this file only): the body becomes `loaded.and_then(|m| m.lock_status())`; add the
/// field `pub lock: Option<konyok_graph::LockInfo>` as the LAST field of [`ModelStatus`], with
/// `#[serde(default, skip_serializing_if = "Option::is_none")]` and a `///` doc ("the model's
/// `plan.lock` state while loaded (6S04)"); fill it in `ModelRegistry::status` with
/// `lock: lock_status(loaded),`; delete the `#[allow(dead_code)]`.
///
fn lock_status(loaded: Option<&Arc<dyn Model>>) -> Option<konyok_graph::LockInfo> {
    loaded.and_then(|m| m.lock_status())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelStatus {
    pub id: String,
    pub aliases: Vec<String>,
    pub variants: Vec<String>,
    pub device: String,
    pub pool: Option<PoolId>,
    pub state: ModelState,
    pub leases: usize,
    /// Effective TTL in seconds (0 = never).
    pub ttl_s: u64,
    pub evict_cost: u32,
    pub preload: bool,
    /// Bytes reserved for the weights right now (0 when unloaded).
    pub reserved: Bytes,
    /// Pre-load estimate of the last load.
    pub estimate: Option<Bytes>,
    /// Bytes measured at the last load (allocator pool delta, or the model's own report).
    pub measured: Option<Bytes>,
    /// The model's own breakdown while loaded.
    pub memory: Option<MemoryUsage>,
    pub info: Option<ModelInfo>,
    /// Seconds since the last lease ended (loaded models).
    pub idle_s: Option<f64>,
    pub loads: u64,
    /// Unloads by reason.
    pub unloads: BTreeMap<String, u64>,
    pub last_load_s: Option<f64>,
    pub last_error: Option<String>,
    /// The kind of `last_error`, for a server that decides what a client may read.
    #[serde(skip)]
    pub last_error_kind: Option<ErrorKind>,
    /// Kept resident (never evicted, swapped or TTL-unloaded).
    #[serde(default)]
    pub pinned: bool,
    /// `process` | `peer` for a supervised upstream.
    #[serde(default)]
    pub upstream: Option<String>,
    /// The model's `plan.lock` state while loaded (6S04).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lock: Option<konyok_graph::LockInfo>,
    /// The executor that runs the model while loaded ([`Model::route`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route: Option<konyok_graph::Route>,
    /// Why the instance stopped serving, until the model is loaded again
    /// ([`ModelRegistry::report_broken`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub broken: Option<String>,
}

/// The `/status` snapshot: pools and per-model bytes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegistryStatus {
    pub memory_policy: String,
    pub pools: Vec<PoolUsage>,
    pub models: Vec<ModelStatus>,
    /// The system memory guard: reserve, OS headroom, pressure, the other konyok processes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<konyok_memguard::GuardStatus>,
}

enum Conflict {
    None,
    /// Unload this idle model first.
    Unload(usize),
    /// A conflicting model is busy or in transition.
    Wait,
    /// A pinned model it may not co-reside with is resident.
    Pinned(usize),
}

impl ModelRegistry {
    pub fn new(config: RegistryConfig, memory: MemoryManager) -> Result<Self> {
        Self::with_clock(config, memory, Arc::new(SystemClock::default()))
    }

    /// [`Self::new`] with a custom clock (tests drive TTLs with [`ManualClock`]).
    pub fn with_clock(
        config: RegistryConfig,
        memory: MemoryManager,
        clock: Arc<dyn Clock>,
    ) -> Result<Self> {
        config.validate()?;
        let policy =
            MemoryPolicyRegistry::require(config.memory_policy.as_deref().unwrap_or("evict_idle"))?;
        for (pool, mib) in &config.budgets_mib {
            let pool = PoolId(pool.clone());
            if !memory.has_pool(&pool)? {
                memory.configure_pool(
                    pool.clone(),
                    PoolConfig {
                        budget: Bytes::mib(*mib),
                        reserve: Bytes::mib(reserve_mib(&config, &pool)),
                        probe: None,
                    },
                )?;
            }
        }
        let slots = config.models.iter().map(|_| Slot::new()).collect();
        let shared = Arc::new(Shared {
            config: config.clone(),
            memory: memory.clone(),
            policy,
            clock,
            state: Mutex::new(slots),
            cv: Condvar::new(),
            waiting: AtomicUsize::new(0),
            device_locks: Mutex::new(BTreeMap::new()),
            devices: Mutex::new(BTreeMap::new()),
            probe_devices: Mutex::new(BTreeMap::new()),
            pools_ready: Mutex::new(BTreeMap::new()),
            probe_overrides: Mutex::new(BTreeMap::new()),
            unload_listeners: Mutex::new(Vec::new()),
            sched: Self::sched_rt(&config),
            freeing: AtomicBool::new(false),
            round: tokio::sync::watch::Sender::new(()),
            gpu_gate: Arc::new(tokio::sync::RwLock::new(())),
        });
        let weak = Arc::downgrade(&shared);
        shared.clock.on_advance(Box::new(move || {
            if let Some(shared) = weak.upgrade() {
                shared.time_moved();
            }
        }));
        Ok(ModelRegistry {
            config,
            memory,
            shared,
        })
    }

    /// Replace the live probe of `pool` (embedders; tests simulate other processes with it).
    pub fn set_probe(&self, pool: PoolId, probe: Arc<dyn PoolProbe>) -> Result<()> {
        lock(&self.shared.probe_overrides, "probe overrides")?.insert(pool.clone(), probe.clone());
        if self.memory.has_pool(&pool)? {
            self.memory.set_probe(pool, probe)?;
        }
        Ok(())
    }

    /// Run `f(model_id)` at every unload (TTL, eviction, swap, admin), on the unloading thread,
    /// after the model has no lease and *before* its memory is cleaned up and its reservation
    /// released. Holders tied to a loaded model (the server's scheduler with its KV pool) drop
    /// themselves here, so the memory they hold is free when the policy retries a reservation.
    /// `f` must not call back into the registry.
    pub fn on_unload(&self, f: UnloadListener) -> Result<()> {
        lock(&self.shared.unload_listeners, "unload listeners")?.push(f);
        Ok(())
    }

    /// Resolve an id, alias or variant name to `(entry, variant params)`.
    ///
    /// `<alias>:<suffix>` resolves to the variant `<id>:<suffix>` when the model has one (llama-swap
    /// clients name the alias, the config names variants after the id); an exact id, alias or
    /// variant name always wins, and a name that fits more than one variant is an error.
    pub fn resolve(&self, name: &str) -> Result<(&ModelEntry, Option<&serde_json::Value>)> {
        let (i, v) = self.shared.resolve(name)?;
        Ok((&self.config.models[i], v))
    }

    /// The memory hook for the caches of model `name` (its device's pool; see [`PoolReserver`]).
    pub fn reserver(&self, name: &str) -> Result<PoolReserver> {
        let (index, _) = self.shared.resolve(name)?;
        let spec: DeviceSpec = self.config.models[index].device.parse()?;
        let pool = pool_of(&spec)?;
        self.shared.ensure_pool(&spec, &pool)?;
        Ok(PoolReserver {
            shared: self.shared.clone(),
            pool,
            index,
        })
    }

    /// Lease the model `name` names, loading it first if needed (blocking; call from a blocking
    /// thread, never on the tokio runtime).
    pub fn acquire_blocking(&self, name: &str) -> Result<Lease> {
        self.shared.acquire(name)
    }

    /// [`Self::acquire_blocking`] on tokio's blocking pool. A scheduled model's request first
    /// waits for its turn ([`crate::sched`]; class from [`crate::sched::REQUEST_CLASS`], default
    /// interactive): dropping the future while it waits leaves the queue.
    pub async fn acquire(&self, name: &str) -> Result<Lease> {
        self.acquire_as(name, crate::sched::current_class()).await
    }

    /// [`Self::acquire`] with an explicit priority class.
    pub async fn acquire_as(&self, name: &str, class: Class) -> Result<Lease> {
        let (index, _) = self.shared.resolve(name)?;
        let gate = match self.shared.gpu_gate.clone().try_read_owned() {
            Ok(gate) => gate,
            Err(_) => {
                let _waits = Waits::new(&self.shared.waiting);
                self.shared.gpu_gate.clone().read_owned().await
            }
        };
        let clock = &self.shared.clock;
        let asked = clock.now();
        let ticket = match self.shared.sched.as_ref().and_then(|rt| rt.pi(index)) {
            Some(pi) => Some(self.shared.clone().enter(pi, class).await),
            None => None,
        };
        let waited = ticket.as_ref().map(|_| clock.now().saturating_sub(asked));
        let loads_before = self.loads_of(index);
        let shared = self.shared.clone();
        let name = name.to_string();
        let mut lease = tokio::task::spawn_blocking(move || shared.acquire(&name))
            .await
            .map_err(|e| Error::Internal(format!("acquire task: {e}")))??;
        let (loads, took) = self
            .shared
            .state
            .lock()
            .map(|g| (g[index].loads, g[index].load_time))
            .unwrap_or((0, None));
        if loads > loads_before {
            lease.loaded = took;
            if let (Some(rt), Some(_), Some(d)) =
                (self.shared.sched.as_ref(), ticket.as_ref(), took)
                && let Some(pi) = rt.pi(index)
                && let Ok(mut p) = rt.policy.lock()
            {
                p.observe_load(pi, d.as_secs_f64());
            }
            let slots = lease
                .model
                .as_deref()
                .and_then(|m| m.as_causal_lm())
                .and_then(|l| l.device())
                .and_then(|d| d.lock().ok().map(|d| d.slots()))
                .unwrap_or(1);
            if slots > 1
                && let Some(rt) = self.shared.sched.as_ref()
                && let Some(pi) = rt.pi(index)
                && let Ok(mut p) = rt.policy.lock()
            {
                p.model_slots(pi, slots);
            }
        }
        lease._ticket = ticket;
        lease._gate = Some(gate);
        lease.waited = waited;
        Ok(lease)
    }

    /// Take the GPU for an external user (a CI benchmark on the same machine): new requests of
    /// every model queue (nothing is dropped) and the in-flight ones finish; waits up to `wait`
    /// for them, then [`Error::Busy`]. The GPU is back when the [`GpuLease`] drops. The caller
    /// bounds how long it holds it (the server caps a lease at 120 s). Requests that hold one
    /// lease while acquiring a second model wait out `wait` (the lease gives up, they proceed).
    pub async fn gpu_lease(&self, wait: Duration) -> Result<GpuLease> {
        let asked = self.shared.clock.now();
        match tokio::time::timeout(wait, self.shared.gpu_gate.clone().write_owned()).await {
            Ok(guard) => Ok(GpuLease {
                _guard: guard,
                waited: self.shared.clock.now().saturating_sub(asked),
            }),
            Err(_) => Err(Error::Busy(format!(
                "GPU lease: requests still in flight after {} s",
                wait.as_secs()
            ))),
        }
    }

    fn loads_of(&self, index: usize) -> u64 {
        self.shared
            .state
            .lock()
            .map(|g| g[index].loads)
            .unwrap_or(0)
    }

    fn sched_rt(config: &RegistryConfig) -> Option<SchedRt> {
        let reg = config.scheduled();
        if reg.len() < 2 && config.scheduler.models.is_none() {
            return None;
        }
        if reg.is_empty() {
            return None;
        }
        let ids: Vec<String> = reg.iter().map(|&i| config.models[i].id.clone()).collect();
        let policy = Policy::new(config.scheduler.clone(), &ids, |a, b| {
            !config.may_coreside(a, b)
        });
        let files = reg
            .iter()
            .map(|&i| {
                let m = &config.models[i];
                let extra = config
                    .scheduler
                    .per_model
                    .get(&m.id)
                    .map(|p| p.warm_files.clone())
                    .unwrap_or_default();
                (m.id.clone(), crate::warm::model_files(m, &extra))
            })
            .collect();
        tracing::info!(models = ?ids, "scheduler: fair GPU time between these models");
        Some(SchedRt {
            policy: Mutex::new(policy),
            notify: tokio::sync::Notify::new(),
            reg,
            warm: Warmer::new(config.scheduler.warm.clone(), files),
        })
    }

    /// Is the scheduler running (and over which models)?
    pub fn scheduled_models(&self) -> Vec<String> {
        self.shared
            .sched
            .as_ref()
            .map(|rt| {
                rt.reg
                    .iter()
                    .map(|&i| self.config.models[i].id.clone())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Requests of model `id` the scheduler runs at once, when the scheduler governs it (`None`:
    /// not a scheduled model; `Some(0)`: unlimited). The KV slots of a model never need more.
    pub fn max_inflight(&self, id: &str) -> Option<usize> {
        let rt = self.shared.sched.as_ref()?;
        rt.reg
            .iter()
            .any(|&i| self.config.models[i].id == id)
            .then(|| {
                self.config
                    .scheduler
                    .per_model
                    .get(id)
                    .and_then(|p| p.max_inflight)
                    .unwrap_or(self.config.scheduler.max_inflight)
            })
    }

    /// A hint that `name` will be asked for soon (`POST /api/hint`): load it when every model it
    /// may not co-reside with has been idle `hint_idle_s` (and `hint_load`), else warm its files
    /// in the page cache. Returns what was done: `hot` | `loading` | `warming` | `queued` |
    /// `ignored` (not a scheduled model) | `cold` (warming off).
    pub fn hint(&self, name: &str) -> Result<&'static str> {
        let (index, _) = self.shared.resolve(name)?;
        let Some(rt) = self.shared.sched.as_ref() else {
            return Ok("ignored");
        };
        let Some(pi) = rt.pi(index) else {
            return Ok("ignored");
        };
        let ready = self
            .shared
            .state
            .lock()
            .map(|g| matches!(g[index].state, ModelState::Ready | ModelState::Loading))
            .unwrap_or(false);
        if ready {
            return Ok("hot");
        }
        let now = self.shared.clock.now();
        let may_load = rt.warm.cfg.hint_load
            && rt
                .policy
                .lock()
                .map(|p| p.others_idle_for(pi, rt.warm.cfg.hint_idle_s, now) && !p.any_waiting())
                .unwrap_or(false);
        if may_load {
            let shared = self.shared.clone();
            let id = self.config.models[index].id.clone();
            tokio::spawn(async move {
                let asked = shared.clock.now();
                let ticket = shared.clone().enter(pi, Class::Background).await;
                let id2 = id.clone();
                let s2 = shared.clone();
                let r = tokio::task::spawn_blocking(move || s2.acquire(&id2).map(drop)).await;
                drop(ticket);
                let took = shared.clock.now().saturating_sub(asked);
                match r {
                    Ok(Ok(())) => {
                        tracing::info!(model = %id, secs = took.as_secs_f64(), "hint: loaded")
                    }
                    Ok(Err(e)) => tracing::warn!(model = %id, %e, "hint: load failed"),
                    Err(e) => tracing::warn!(model = %id, %e, "hint: load task"),
                }
            });
            return Ok("loading");
        }
        if !rt.warm.cfg.enabled {
            return Ok("cold");
        }
        Ok(if rt.warm.request(pi) {
            "warming"
        } else {
            "queued"
        })
    }

    /// The scheduler's state (`GET /api/scheduler`); `measure` re-reads the page cache of every
    /// scheduled model first (`mincore` over its files: ~1 s for 500 GB). `None` when off.
    pub fn sched_status(&self, measure: bool) -> Option<serde_json::Value> {
        let rt = self.shared.sched.as_ref()?;
        if measure {
            for pi in 0..rt.reg.len() {
                rt.warm.measure(pi);
            }
        }
        let memory: serde_json::Map<String, serde_json::Value> =
            self.mem_reports().into_iter().collect();
        let now = self.shared.clock.now();
        let p = rt.policy.lock().ok()?;
        Some(serde_json::json!({
            "memory": memory,
            "mode": p.config().mode,
            "quantum_s": p.config().quantum_s,
            "min_hold_s": p.config().min_hold_s,
            "idle_grace_s": p.config().idle_grace_s,
            "switches": p.switches,
            "models": p.status(now),
            "recent_switches": p.log,
            "warm": rt.warm.status(),
        }))
    }

    /// The memory reports of the loaded models that keep one ([`Model::mem_status`]: footprint, parts,
    /// expert cache, elastic state), by model id (`/api/scheduler`, `/metrics`).
    pub fn mem_reports(&self) -> Vec<(String, serde_json::Value)> {
        let loaded: Vec<(String, Arc<dyn Model>)> = match self.shared.state.lock() {
            Ok(g) => g
                .iter()
                .enumerate()
                .filter(|(_, s)| s.state == ModelState::Ready)
                .filter_map(|(i, s)| {
                    s.model
                        .clone()
                        .map(|m| (self.config.models[i].id.clone(), m))
                })
                .collect(),
            Err(_) => return Vec::new(),
        };
        loaded
            .into_iter()
            .filter_map(|(id, m)| {
                guard::catch("mem_status", || Ok(m.mem_status()))
                    .ok()
                    .flatten()
                    .map(|v| (id, v))
            })
            .collect()
    }

    /// The scheduler's background pass (every `[scheduler.warm] tick_s`): keep recently used and
    /// habitual models warm, save the habits. `None` when the scheduler is off.
    pub fn spawn_scheduler(&self) -> Option<tokio::task::JoinHandle<()>> {
        let rt = self.shared.sched.as_ref()?;
        if !rt.warm.cfg.enabled {
            return None;
        }
        let period = Duration::from_secs(rt.warm.cfg.tick_s.max(5));
        let weak: Weak<Shared> = Arc::downgrade(&self.shared);
        Some(tokio::spawn(async move {
            let mut tick = tokio::time::interval(period);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tick.tick().await;
                let Some(shared) = weak.upgrade() else { break };
                let _ = tokio::task::spawn_blocking(move || {
                    let Some(rt) = shared.sched.as_ref() else {
                        return;
                    };
                    let hot: Vec<bool> = match shared.state.lock() {
                        Ok(g) => rt
                            .reg
                            .iter()
                            .map(|&i| {
                                !matches!(g[i].state, ModelState::Unloaded | ModelState::Failed)
                            })
                            .collect(),
                        Err(_) => return,
                    };
                    let busy = rt.policy.lock().map(|p| p.any_waiting()).unwrap_or(true);
                    if !busy {
                        for pi in rt.warm.due(&hot, shared.clock.now()) {
                            rt.warm.request(pi);
                        }
                    }
                    rt.warm.save_habits();
                })
                .await;
            }
        }))
    }

    /// Adopt peer models already loaded (see [`Self::adopt_peers`]), then load every
    /// `preload = true` (or `pin = true`) entry (config order); returns the per-model outcome.
    pub fn preload(&self) -> Vec<(String, Result<()>)> {
        let mut out = self.adopt_peers();
        out.extend(
            self.config
                .models
                .iter()
                .filter(|m| m.preload || m.pin)
                .map(|m| (m.id.clone(), self.acquire_blocking(&m.id).map(drop))),
        );
        out
    }

    /// Reconcile router peers (`kind = "peer"`): a peer model the engine holds as unloaded but the
    /// peer reports `loaded` (the engine restarted, or someone loaded it in Llama.app) is adopted:
    /// its memory is reserved (the policy may evict idle models for it, since the memory is
    /// really taken) and it counts as resident. Skipped, with a warning, while a model it may not
    /// co-reside with is resident: the engine does not unload a model for someone else's load.
    /// The reaper calls it on every tick.
    pub fn adopt_peers(&self) -> Vec<(String, Result<()>)> {
        self.shared.adopt_peers()
    }

    /// Re-read the liveness of every resident supervised upstream (outside the state lock) and
    /// unload the idle ones that are gone (a child that exited, a peer model the peer unloaded by
    /// itself); returns their ids. Call before reporting residency so a model the peer dropped is
    /// not answered `resident`.
    pub fn refresh_upstreams(&self) -> Vec<String> {
        self.shared.refresh_alive();
        self.shared.reap_dead()
    }

    /// `instance` of model `id` cannot serve any more (`why`: its device was lost to a panic). New
    /// requests wait until its last lease ends, then load the model again; a preloaded model is
    /// loaded again in the background too. [`Self::broken`] lists it until then. `false` when
    /// `instance` is not the resident one.
    pub fn report_broken(&self, id: &str, instance: &Arc<dyn Model>, why: &str) -> Result<bool> {
        let (index, _) = self.shared.resolve(id)?;
        {
            let mut slots = lock(&self.shared.state, "registry state")?;
            let slot = &mut slots[index];
            let resident = slot
                .model
                .as_ref()
                .is_some_and(|model| Arc::ptr_eq(model, instance));
            if !resident {
                return Ok(false);
            }
            slot.broken = Some(why.to_string());
        }
        self.shared.cv.notify_all();
        tracing::error!(model = %id, %why, "the model's device is lost; it is loaded again");
        Ok(true)
    }

    /// Models whose device was lost and that are not loaded again yet, with the reason.
    pub fn broken(&self) -> BTreeMap<String, String> {
        let Ok(slots) = self.shared.state.lock() else {
            return BTreeMap::new();
        };
        self.config
            .models
            .iter()
            .zip(slots.iter())
            .filter_map(|(entry, slot)| Some((entry.id.clone(), slot.broken.clone()?)))
            .collect()
    }

    /// Unload `name` now. `Ok(false)` when it was not loaded; `Busy` while it has leases or is
    /// loading.
    pub fn unload(&self, name: &str) -> Result<bool> {
        let (i, _) = self.shared.resolve(name)?;
        if self.config.models[i].pin {
            return Err(Error::InvalidInput(format!(
                "model {:?} is pinned (kept resident); unpin it in the config",
                self.config.models[i].id
            )));
        }
        {
            let g = lock(&self.shared.state, "registry state")?;
            let s = &g[i];
            match s.state {
                ModelState::Ready if s.leases > 0 => {
                    return Err(Error::Busy(format!(
                        "model {:?} has {} active lease(s)",
                        self.config.models[i].id, s.leases
                    )));
                }
                ModelState::Loading | ModelState::Unloading => {
                    return Err(Error::Busy(format!(
                        "model {:?} is {:?}",
                        self.config.models[i].id, s.state
                    )));
                }
                _ => {}
            }
        }
        self.shared.unload_idle(i, UnloadReason::Requested)
    }

    /// [`Self::unload`], waiting up to `patience` while the model is leased, loads or unloads.
    pub fn unload_within(&self, name: &str, patience: Duration) -> Result<bool> {
        let (index, _) = self.shared.resolve(name)?;
        let end = self.shared.clock.now() + patience;
        loop {
            match self.unload(name) {
                Err(error) if error.kind() == ErrorKind::Busy => {
                    let slots = lock(&self.shared.state, "registry state")?;
                    if slots[index].in_use() {
                        if self.shared.clock.now() >= end {
                            return Err(error);
                        }
                        drop(self.shared.wait_until(slots, end)?);
                    }
                }
                done => return done,
            }
        }
    }

    /// Unload every idle model, pinned ones included (process shutdown: supervised upstream
    /// children are stopped here, since they run in their own process groups and would outlive
    /// the engine). Returns the ids unloaded; a model still leased or loading is left alone.
    pub fn shutdown(&self) -> Vec<String> {
        crate::supervise::leaving_peers(|| {
            (0..self.config.models.len())
                .filter(|&i| {
                    matches!(
                        self.shared.unload_idle(i, UnloadReason::Requested),
                        Ok(true)
                    )
                })
                .map(|i| self.config.models[i].id.clone())
                .collect()
        })
    }

    /// Acquires that wait now: for a load, for a lease to end, for a model to go idle or for the end of
    /// a [`Self::gpu_lease`]. Requests in
    /// the scheduler's queue are in [`Self::sched_status`].
    pub fn waiting(&self) -> usize {
        self.shared.waiting.load(Ordering::SeqCst)
    }

    /// Unload every idle model whose TTL has passed; returns their ids.
    pub fn reap(&self) -> Vec<String> {
        self.shared.reap()
    }

    /// Load every pinned model that is not resident (first start, failed load, exited upstream;
    /// one attempt per model per [`RegistryConfig::pin_retry_seconds`]). The reaper calls it after every [`Self::reap`].
    pub fn keep_pins(&self) -> Vec<(String, Result<()>)> {
        self.shared.keep_pins()
    }

    /// One round of the reaper: [`Self::reap`], adopt what peers loaded, [`Self::keep_pins`], and
    /// load again what was pushed out. Returns what changed.
    pub fn tend(&self) -> Vec<String> {
        self.shared.tend()
    }

    /// Run [`Self::tend`] periodically on the tokio runtime until the registry is dropped.
    /// The period is a quarter of the shortest TTL, between 100 ms and 10 s; a clock moved by hand
    /// starts a round with every move.
    pub fn spawn_reaper(&self) -> tokio::task::JoinHandle<()> {
        let weak: Weak<Shared> = Arc::downgrade(&self.shared);
        let shortest = self
            .config
            .models
            .iter()
            .map(|m| self.config.ttl(m))
            .filter(|t| !t.is_zero())
            .min()
            .unwrap_or(Duration::from_secs(40));
        let period = (shortest / 4).clamp(Duration::from_millis(100), Duration::from_secs(10));
        let mut moved = self.shared.round.subscribe();
        tokio::spawn(async move {
            while let Some(shared) = weak.upgrade() {
                let clock = shared.clock.clone();
                match tokio::task::spawn_blocking(move || shared.tend()).await {
                    Ok(ids) if !ids.is_empty() => tracing::info!(?ids, "ttl unload"),
                    Ok(_) => {}
                    Err(e) => tracing::warn!(%e, "ttl reaper task failed"),
                }
                let gone = match clock.left(clock.now() + period) {
                    Some(left) => tokio::time::timeout(left, moved.changed()).await,
                    None => Ok(moved.changed().await),
                };
                if let Ok(Err(_)) = gone {
                    break;
                }
            }
        })
    }

    /// Snapshot for `/status`: pools (with live device readings) and every model's bytes.
    pub fn status(&self) -> Result<RegistryStatus> {
        let pools = self.memory.usage()?;
        let now = self.shared.clock.now();
        let g = lock(&self.shared.state, "registry state")?;
        let models = self
            .config
            .models
            .iter()
            .zip(g.iter())
            .map(|(m, s)| {
                let loaded = s.model.as_ref();
                ModelStatus {
                    id: m.id.clone(),
                    aliases: m.aliases.clone(),
                    variants: m.variants.keys().cloned().collect(),
                    device: m.runs_on(),
                    pool: entry_pool(m).ok(),
                    state: s.state,
                    leases: s.leases,
                    ttl_s: self.config.ttl(m).as_secs(),
                    evict_cost: m.evict_cost,
                    preload: m.preload,
                    reserved: s
                        .reservation
                        .as_ref()
                        .map(Reservation::bytes)
                        .unwrap_or(Bytes::ZERO),
                    estimate: s.estimate,
                    measured: s.measured,
                    memory: loaded.map(|m| m.memory()),
                    info: loaded.map(|m| m.info().clone()),
                    idle_s: (s.state == ModelState::Ready && s.leases == 0)
                        .then(|| now.saturating_sub(s.last_used).as_secs_f64()),
                    loads: s.loads,
                    unloads: s.unloads.clone(),
                    last_load_s: s.load_time.map(|d| d.as_secs_f64()),
                    last_error: s.last_error.as_ref().map(|(_, m)| m.clone()),
                    last_error_kind: s.last_error.as_ref().map(|(kind, _)| *kind),
                    pinned: m.pin,
                    upstream: m.upstream.as_ref().map(|u| u.kind().to_string()),
                    lock: lock_status(loaded),
                    route: loaded.and_then(|m| m.route()),
                    broken: s.broken.clone(),
                }
            })
            .collect();
        drop(g);
        Ok(RegistryStatus {
            memory_policy: self.shared.policy.id().to_string(),
            pools,
            models,
            system: self.memory.guard_status(),
        })
    }

    /// React to an OS memory-pressure level (docs/memory-guard.md): `Warn` asks every loaded
    /// model to drop what it can rebuild ([`Model::trim_caches`]: prompt-cache slots, scratch);
    /// `Critical` also unloads every idle model that is not pinned. Returns the unloaded ids.
    pub fn on_pressure(&self, level: konyok_memguard::PressureLevel) -> Vec<String> {
        self.shared.on_pressure(level)
    }

    /// Subscribe [`on_pressure`](Self::on_pressure) to the process's pressure levels
    /// ([`konyok_memguard::pressure`]); the subscription ends with the registry.
    pub fn watch_pressure(self: &Arc<Self>) -> u64 {
        let weak = Arc::downgrade(&self.shared);
        konyok_memguard::pressure::subscribe(Arc::new(move |level| {
            if let Some(sh) = weak.upgrade() {
                std::thread::spawn(move || {
                    let gone = sh.on_pressure(level);
                    if !gone.is_empty() {
                        tracing::warn!(?gone, %level, "memory pressure: idle models unloaded");
                    }
                });
            }
        }))
    }
}

/// Is the slot's upstream (if it has one) still serving? Native models always are.
fn upstream_alive(s: &Slot) -> bool {
    s.model
        .as_ref()
        .and_then(|m| m.as_upstream())
        .is_none_or(|u| u.alive())
}

/// Free memory kept beyond an incoming model's needs when [`Shared::make_room`] drops pages.
const ROOM_MARGIN: u64 = 8 << 30;

fn reserve_mib(config: &RegistryConfig, pool: &PoolId) -> u64 {
    config
        .reserve_mib
        .get(&pool.0)
        .copied()
        .unwrap_or(if *pool == PoolId::host() { 2048 } else { 512 })
}

/// Does `m` answer to `name` as an id or an alias?
fn is_id_or_alias(m: &ModelEntry, name: &str) -> bool {
    m.id == name || m.aliases.iter().any(|a| a == name)
}

impl Shared {
    /// Wait for a scheduled model's turn (policy index `pi`); the ticket is running on return.
    async fn enter(self: Arc<Self>, pi: usize, class: Class) -> GateTicket {
        let Some(rt) = self.sched.as_ref() else {
            return GateTicket {
                shared: self.clone(),
                id: 0,
            };
        };
        let id = match rt.policy.lock() {
            Ok(mut p) => {
                let id = p.arrive(pi, class, self.clock.now());
                rt.warm.record_use(pi, p.name(pi), self.clock.now());
                id
            }
            Err(_) => 0,
        };
        let ticket = GateTicket {
            shared: self.clone(),
            id,
        };
        let asked = self.clock.now();
        loop {
            let notified = rt.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let hot = self.hot_scheduled(rt);
            let (mine, granted) = match rt.policy.lock() {
                Ok(mut p) => {
                    for (k, h) in hot.iter().enumerate() {
                        if let Some(h) = h {
                            p.set_hot(k, *h);
                        }
                    }
                    let g = p.poll(self.clock.now());
                    (p.is_running(id), !g.is_empty())
                }
                Err(_) => (true, false),
            };
            if granted {
                rt.notify.notify_waiters();
            }
            if mine {
                let waited = self.clock.now().saturating_sub(asked).as_secs_f64();
                if waited >= 1.0 {
                    tracing::info!(model = %self.config.models[rt.reg[pi]].id, class = class.as_str(), waited_s = waited, "scheduler: turn");
                }
                return ticket;
            }
            match self.clock.left(self.clock.now() + TURN_POLL) {
                Some(left) => {
                    let _ = tokio::time::timeout(left, notified).await;
                }
                None => notified.await,
            }
        }
    }

    /// Residency of each scheduled model as the registry sees it (`None` while it is loading or
    /// unloading: the policy keeps its own view then).
    fn hot_scheduled(&self, rt: &SchedRt) -> Vec<Option<bool>> {
        match self.state.lock() {
            Ok(g) => rt
                .reg
                .iter()
                .map(|&i| match g[i].state {
                    ModelState::Ready => Some(true),
                    ModelState::Unloaded | ModelState::Failed => Some(false),
                    ModelState::Loading | ModelState::Unloading => None,
                })
                .collect(),
            Err(_) => vec![None; rt.reg.len()],
        }
    }

    /// Read a scheduled model's files into the page cache before its loader runs
    /// (`[scheduler.warm] preread`), unless a sample says they are cached already. Sequential
    /// reads run at the SSD's ~15 GB/s; the loaders fault pages in one at a time (Qwen3.8 cold:
    /// 377 s without, ~11 s with; reading alongside the loader instead competes with its faults).
    fn preread(&self, index: usize) {
        let Some(rt) = self.sched.as_ref() else {
            return;
        };
        let Some(pi) = rt.pi(index) else { return };
        if !rt.warm.cfg.preread {
            return;
        }
        let files = rt.warm.files(pi);
        if files.is_empty() {
            return;
        }
        let asked = self.clock.now();
        let frac = crate::warm::sample_cached(files, 64 << 20);
        if frac >= 0.98 {
            tracing::info!(model = %self.config.models[index].id, cached = frac, secs = self.clock.now().saturating_sub(asked).as_secs_f64(), "warm: load from the page cache");
            return;
        }
        if rt.warm.cfg.drop_exclusive {
            self.make_room(index, files, frac);
        }
        let rep = crate::warm::preread(
            files,
            0,
            &std::sync::atomic::AtomicBool::new(false),
            rt.warm.cfg.preread_threads,
        );
        tracing::info!(
            model = %self.config.models[index].id,
            sampled_cached = frac,
            read_gb = rep.read as f64 / 1e9,
            cached_gb = rep.cached_before as f64 / 1e9,
            total_gb = rep.total as f64 / 1e9,
            secs = rep.secs,
            gb_per_s = rep.read as f64 / 1e9 / rep.secs.max(1e-3),
            cached_after = crate::warm::sample_cached(files, 64 << 20),
            "read ahead of the load"
        );
    }

    /// Drop the page-cache pages of unloaded scheduled models that may not co-reside with
    /// `index` (least recently used first, files the incoming model reads kept) until the free
    /// memory covers what the incoming model still has to read plus its other memory
    /// (`mem_estimate_mib` beyond the files) and [`ROOM_MARGIN`]. See [`crate::warm::drop_cached`].
    fn make_room(&self, index: usize, files: &[std::path::PathBuf], frac: f64) {
        let Some(rt) = self.sched.as_ref() else {
            return;
        };
        let total: u64 = files
            .iter()
            .map(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0))
            .sum();
        let entry = &self.config.models[index];
        let estimate = entry.mem_estimate_mib.map(|m| m << 20).unwrap_or(0);
        let missing = (total as f64 * (1.0 - frac)) as u64;
        let need = missing + estimate.saturating_sub(total) + ROOM_MARGIN;
        let free = crate::warm::free_bytes();
        if free >= need {
            return;
        }
        let mut cands: Vec<(Duration, usize)> = match self.state.lock() {
            Ok(g) => rt
                .reg
                .iter()
                .enumerate()
                .filter(|&(_, &j)| {
                    j != index
                        && matches!(g[j].state, ModelState::Unloaded | ModelState::Failed)
                        && !self
                            .config
                            .may_coreside(&entry.id, &self.config.models[j].id)
                })
                .map(|(pj, &j)| (g[j].last_used, pj))
                .collect(),
            Err(_) => return,
        };
        cands.sort();
        let drop_files: Vec<std::path::PathBuf> = cands
            .iter()
            .flat_map(|&(_, pj)| rt.warm.files(pj).iter().cloned())
            .filter(|p| !files.contains(p))
            .collect();
        if drop_files.is_empty() {
            return;
        }
        let (dropped, n, secs) = crate::warm::drop_cached(&drop_files, need - free);
        tracing::info!(
            model = %entry.id,
            need_gb = need as f64 / 1e9,
            free_gb = free as f64 / 1e9,
            dropped_gb = dropped as f64 / 1e9,
            files = n,
            secs,
            free_after_gb = crate::warm::free_bytes() as f64 / 1e9,
            "made room in the page cache for the load"
        );
    }

    fn resolve(&self, name: &str) -> Result<(usize, Option<&serde_json::Value>)> {
        for (i, m) in self.config.models.iter().enumerate() {
            if is_id_or_alias(m, name) {
                return Ok((i, None));
            }
            if let Some(v) = m.variants.get(name) {
                return Ok((i, Some(v)));
            }
        }
        let mut found: Vec<(usize, String)> = Vec::new();
        for (at, _) in name.match_indices(':') {
            let (base, suffix) = (&name[..at], &name[at + 1..]);
            for (i, m) in self.config.models.iter().enumerate() {
                if !is_id_or_alias(m, base) {
                    continue;
                }
                let key = format!("{}:{suffix}", m.id);
                if m.variants.contains_key(&key) {
                    found.push((i, key));
                }
            }
        }
        match found.as_slice() {
            [] => Err(Error::NotFound(format!("model {name:?}"))),
            [(i, key)] => Ok((*i, self.config.models[*i].variants.get(key))),
            many => Err(Error::InvalidInput(format!(
                "model name {name:?} is ambiguous: {} all match; use the full variant name",
                many.iter()
                    .map(|(_, k)| format!("{k:?}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ))),
        }
    }

    fn lease(
        self: &Arc<Self>,
        s: &mut Slot,
        index: usize,
        variant: Option<&serde_json::Value>,
    ) -> Result<Lease> {
        let model = s
            .model
            .clone()
            .ok_or_else(|| Error::Internal("ready model without weights".into()))?;
        s.leases += 1;
        s.last_used = self.clock.now();
        Ok(Lease {
            shared: self.clone(),
            index,
            model: Some(model),
            variant: variant.cloned(),
            _ticket: None,
            _gate: None,
            waited: None,
            loaded: None,
        })
    }

    fn acquire(self: &Arc<Self>, name: &str) -> Result<Lease> {
        let (index, variant) = self.resolve(name)?;
        let id = &self.config.models[index].id;
        let swap_deadline = self.clock.now() + Duration::from_secs(self.config.swap_timeout_s);
        let mut waited_on_load: Option<u64> = None;
        let mut g = lock(&self.state, "registry state")?;
        loop {
            match g[index].state {
                ModelState::Ready if g[index].leases == 0 && !g[index].usable() => {
                    let reason = g[index].loss();
                    let taken = Self::begin_unload(&mut g[index]);
                    drop(g);
                    self.finish_unload(index, taken, reason)?;
                    g = lock(&self.state, "registry state")?;
                }
                ModelState::Ready if g[index].broken.is_some() => g = self.wait(g)?,
                ModelState::Ready => return self.lease(&mut g[index], index, variant),
                ModelState::Loading => {
                    waited_on_load = Some(g[index].load_gen);
                    g = self.wait(g)?;
                }
                ModelState::Unloading => g = self.wait(g)?,
                ModelState::Failed if waited_on_load == Some(g[index].load_gen) => {
                    let (kind, msg) = g[index]
                        .last_error
                        .clone()
                        .unwrap_or((ErrorKind::Internal, "load failed".into()));
                    return Err(error_of(kind, msg));
                }
                ModelState::Unloaded | ModelState::Failed => match self.conflict(&g, index) {
                    Conflict::Pinned(j) => {
                        return Err(Error::Busy(format!(
                            "model {id:?} cannot be loaded: pinned model {:?} may not co-reside \
                             with it",
                            self.config.models[j].id
                        )));
                    }
                    Conflict::Unload(j) => {
                        let taken = Self::begin_unload(&mut g[j]);
                        drop(g);
                        self.finish_unload(j, taken, UnloadReason::Swapped)?;
                        g = lock(&self.state, "registry state")?;
                    }
                    Conflict::Wait => {
                        if self.clock.now() >= swap_deadline {
                            return Err(Error::Busy(format!(
                                "model {id:?} cannot be loaded: a model it may not co-reside with \
                                 stayed busy for {} s",
                                self.config.swap_timeout_s
                            )));
                        }
                        g = self.wait_until(g, swap_deadline)?;
                    }
                    Conflict::None => {
                        let s = &mut g[index];
                        s.state = ModelState::Loading;
                        s.load_gen += 1;
                        s.last_error = None;
                        s.last_attempt = Some(self.clock.now());
                        let learned = s.measured;
                        drop(g);
                        let started = self.clock.now();
                        let warmer = self.sched.as_ref().map(|rt| &rt.warm);
                        if let Some(w) = warmer {
                            w.loading.begin();
                            w.interrupt();
                        }
                        self.preread(index);
                        let loaded = self.load(index, learned);
                        if let Some(w) = warmer {
                            w.loading.end();
                        }
                        g = lock(&self.state, "registry state")?;
                        let s = &mut g[index];
                        let out = match loaded {
                            Ok((model, reservation, estimate, measured)) => {
                                s.state = ModelState::Ready;
                                s.model = Some(model);
                                s.reservation = Some(reservation);
                                s.estimate = Some(estimate);
                                s.measured = Some(measured);
                                s.loads += 1;
                                s.restore = false;
                                if let Some(why) = s.broken.take() {
                                    tracing::warn!(model = %id, %why, "loaded again after its device was lost");
                                }
                                s.load_time = Some(self.clock.now().saturating_sub(started));
                                self.lease(s, index, variant)
                            }
                            Err((e, estimate)) => {
                                let e = load_error(e);
                                s.state = ModelState::Failed;
                                s.estimate = estimate.or(s.estimate);
                                s.last_error = Some((e.kind(), e.to_string()));
                                Err(e)
                            }
                        };
                        drop(g);
                        self.cv.notify_all();
                        return out;
                    }
                },
            }
        }
    }

    /// See [`ModelRegistry::tend`].
    fn tend(self: &Arc<Self>) -> Vec<String> {
        let mut ids = self.reap();
        for (id, r) in self.adopt_peers() {
            match r {
                Ok(()) => ids.push(format!("{id} (peer, adopted)")),
                Err(e) => tracing::warn!(model = %id, %e, "peer adoption"),
            }
        }
        for (id, r) in self.keep_pins() {
            match r {
                Ok(()) => ids.push(format!("{id} (pinned, restarted)")),
                Err(e) => tracing::warn!(model = %id, %e, "pinned model restart"),
            }
        }
        for (id, r) in self.restore_due() {
            match r {
                Ok(()) => tracing::info!(model = %id, "restored after being pushed out"),
                Err(e) => tracing::warn!(model = %id, %e, "restore after being pushed out"),
            }
        }
        ids
    }

    /// Wake everyone who waits for a moment of the clock.
    fn time_moved(&self) {
        drop(self.state.lock());
        self.cv.notify_all();
        if let Some(rt) = self.sched.as_ref() {
            rt.notify.notify_waiters();
        }
        self.round.send_replace(());
    }

    /// Wait for a change of the models, until `end` on the clock at most.
    fn wait_until<'a>(
        &self,
        g: MutexGuard<'a, Vec<Slot>>,
        end: Duration,
    ) -> Result<MutexGuard<'a, Vec<Slot>>> {
        let left = self.clock.left(end);
        let _waits = Waits::new(&self.waiting);
        match left {
            Some(left) => self
                .cv
                .wait_timeout(g, left)
                .map(|(g, _)| g)
                .map_err(|_| Error::Internal("registry state mutex poisoned".into())),
            None => self.sleep_on(g),
        }
    }

    fn wait<'a>(&self, g: MutexGuard<'a, Vec<Slot>>) -> Result<MutexGuard<'a, Vec<Slot>>> {
        let _waits = Waits::new(&self.waiting);
        self.sleep_on(g)
    }

    fn sleep_on<'a>(&self, g: MutexGuard<'a, Vec<Slot>>) -> Result<MutexGuard<'a, Vec<Slot>>> {
        self.cv
            .wait(g)
            .map_err(|_| Error::Internal("registry state mutex poisoned".into()))
    }

    /// Exclusivity check for loading `index` (called under the state lock).
    fn conflict(&self, g: &[Slot], index: usize) -> Conflict {
        let me = &self.config.models[index].id;
        let mut wait = false;
        for (j, s) in g.iter().enumerate() {
            if j == index || self.config.may_coreside(me, &self.config.models[j].id) {
                continue;
            }
            match s.state {
                ModelState::Unloaded | ModelState::Failed => {}
                _ if self.config.models[j].pin => return Conflict::Pinned(j),
                ModelState::Ready if s.leases == 0 => return Conflict::Unload(j),
                _ => wait = true,
            }
        }
        if wait { Conflict::Wait } else { Conflict::None }
    }

    /// Mark an idle `Ready` slot `Unloading` and take its model and reservation.
    fn begin_unload(s: &mut Slot) -> (Option<Arc<dyn Model>>, Option<Reservation>) {
        s.state = ModelState::Unloading;
        (s.model.take(), s.reservation.take())
    }

    /// Drop the model, clean the device's pools, release the reservation, mark `Unloaded`.
    fn finish_unload(
        &self,
        index: usize,
        taken: (Option<Arc<dyn Model>>, Option<Reservation>),
        reason: UnloadReason,
    ) -> Result<()> {
        let (model, reservation) = taken;
        let device = &self.config.models[index].device;
        let listeners: Vec<UnloadListener> = lock(&self.unload_listeners, "unload listeners")
            .map(|l| l.clone())
            .unwrap_or_default();
        let cleanup = {
            let dl = self.device_lock(device)?;
            let _held = lock(&dl, "device load lock")?;
            let id = &self.config.models[index].id;
            for f in &listeners {
                let _ = guard::catch("unload listener", || {
                    f(id);
                    Ok(())
                });
            }
            drop(model);
            let open = lock(&self.devices, "devices")?.get(device).cloned();
            match open {
                Some(d) => guard::catch("memory_cleanup", || {
                    d.device.memory_cleanup();
                    Ok(())
                }),
                None => Ok(()),
            }
        };
        drop(reservation);
        self.freeing.store(true, Ordering::Release);
        {
            let mut g = lock(&self.state, "registry state")?;
            let s = &mut g[index];
            s.state = ModelState::Unloaded;
            let preload = self.config.models[index].preload;
            s.restore = preload
                && matches!(
                    reason,
                    UnloadReason::Swapped | UnloadReason::Evicted | UnloadReason::Broken
                );
            if !preload {
                s.broken = None;
            }
            let key = serde_json::to_value(reason)
                .ok()
                .and_then(|v| v.as_str().map(str::to_string))
                .unwrap_or_default();
            *s.unloads.entry(key).or_default() += 1;
        }
        self.cv.notify_all();
        tracing::info!(model = %self.config.models[index].id, ?reason, "unloaded");
        cleanup
    }

    /// Unload `index` if it is `Ready` and has no lease; `Ok(false)` otherwise.
    fn unload_idle(&self, index: usize, reason: UnloadReason) -> Result<bool> {
        let (taken, reason) = {
            let mut g = lock(&self.state, "registry state")?;
            let s = &mut g[index];
            if s.state != ModelState::Ready || s.leases > 0 {
                return Ok(false);
            }
            let reason = match reason {
                UnloadReason::Exited => s.loss(),
                asked => asked,
            };
            (Self::begin_unload(s), reason)
        };
        self.finish_unload(index, taken, reason)?;
        Ok(true)
    }

    /// Ask every resident upstream whether it is alive, without the state lock held (a peer
    /// answers over HTTP and caches the answer briefly, so the checks under the lock are cheap).
    fn refresh_alive(&self) {
        let models: Vec<Arc<dyn Model>> = match self.state.lock() {
            Ok(g) => g
                .iter()
                .filter(|s| s.state == ModelState::Ready)
                .filter_map(|s| s.model.clone())
                .collect(),
            Err(_) => return,
        };
        for m in models {
            if let Some(u) = m.as_upstream() {
                let _ = u.alive();
            }
        }
    }

    /// Unload every idle model whose upstream is gone; returns their ids.
    fn reap_dead(&self) -> Vec<String> {
        let dead: Vec<usize> = match self.state.lock() {
            Ok(g) => g
                .iter()
                .enumerate()
                .filter(|(_, s)| s.state == ModelState::Ready && s.leases == 0 && !s.usable())
                .map(|(i, _)| i)
                .collect(),
            Err(_) => return Vec::new(),
        };
        let mut out = Vec::new();
        for i in dead {
            if matches!(self.unload_idle(i, UnloadReason::Exited), Ok(true)) {
                tracing::warn!(model = %self.config.models[i].id, "upstream or device gone; unloaded");
                out.push(self.config.models[i].id.clone());
            }
        }
        out
    }

    fn adopt_peers(self: &Arc<Self>) -> Vec<(String, Result<()>)> {
        let mut out = Vec::new();
        for (i, m) in self.config.models.iter().enumerate() {
            let Some(UpstreamSpec::Peer(spec)) = &m.upstream else {
                continue;
            };
            let free = match self.state.lock() {
                Ok(g) => matches!(g[i].state, ModelState::Unloaded | ModelState::Failed)
                    .then(|| self.conflict(&g, i)),
                Err(_) => None,
            };
            let Some(conflict) = free else { continue };
            if !supervise::peer_reports_loaded(spec) {
                continue;
            }
            if !matches!(conflict, Conflict::None) {
                tracing::warn!(
                    model = %m.id,
                    "the peer has this model loaded while a model it may not co-reside with is \
                     resident; not adopted"
                );
                continue;
            }
            out.push((m.id.clone(), self.acquire(&m.id).map(drop)));
        }
        out
    }

    fn reap(&self) -> Vec<String> {
        self.refresh_alive();
        let now = self.clock.now();
        let (due, dead): (Vec<usize>, Vec<usize>) = match self.state.lock() {
            Ok(g) => {
                let idle = |s: &Slot| s.state == ModelState::Ready && s.leases == 0;
                let due = g
                    .iter()
                    .enumerate()
                    .filter(|(i, s)| {
                        let m = &self.config.models[*i];
                        let ttl = self.config.ttl(m);
                        idle(s)
                            && !m.pin
                            && !ttl.is_zero()
                            && now.saturating_sub(s.last_used) >= ttl
                            && s.usable()
                    })
                    .map(|(i, _)| i)
                    .collect();
                let dead = g
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| idle(s) && !s.usable())
                    .map(|(i, _)| i)
                    .collect();
                (due, dead)
            }
            Err(_) => return Vec::new(),
        };
        let mut out: Vec<String> = due
            .into_iter()
            .filter(|&i| matches!(self.unload_idle(i, UnloadReason::Ttl), Ok(true)))
            .map(|i| self.config.models[i].id.clone())
            .collect();
        for i in dead {
            if matches!(self.unload_idle(i, UnloadReason::Exited), Ok(true)) {
                tracing::warn!(model = %self.config.models[i].id, "upstream or device gone; unloaded");
                out.push(self.config.models[i].id.clone());
            }
        }
        out
    }

    fn keep_pins(self: &Arc<Self>) -> Vec<(String, Result<()>)> {
        self.pins_due()
            .into_iter()
            .map(|i| {
                let id = self.config.models[i].id.clone();
                let r = self.acquire(&id).map(drop);
                (id, r)
            })
            .collect()
    }

    /// Load again, in the background, every `preload` model another model pushed out (swapped
    /// or evicted: bonsai after Hy4), once nothing stands in its way: no model loading or
    /// unloading, nothing waiting in the scheduler, none of the models it may not co-reside with
    /// resident, and its pool has room without evicting anyone. A failed load is retried once per
    /// [`RegistryConfig::pin_retry_seconds`].
    fn restore_due(self: &Arc<Self>) -> Vec<(String, Result<()>)> {
        if let Some(rt) = self.sched.as_ref()
            && rt.policy.lock().map(|p| p.any_waiting()).unwrap_or(true)
        {
            return Vec::new();
        }
        let now = self.clock.now();
        let retry = Duration::from_secs(self.config.pin_retry_seconds);
        let due: Vec<(usize, Bytes)> = match self.state.lock() {
            Ok(g) => {
                if g.iter()
                    .any(|s| matches!(s.state, ModelState::Loading | ModelState::Unloading))
                {
                    return Vec::new();
                }
                (0..g.len())
                    .filter(|&i| {
                        g[i].restore
                            && match g[i].state {
                                ModelState::Unloaded => true,
                                ModelState::Failed => g[i]
                                    .last_attempt
                                    .is_none_or(|t| now.saturating_sub(t) >= retry),
                                _ => false,
                            }
                            && matches!(self.conflict(&g, i), Conflict::None)
                    })
                    .map(|i| {
                        let m = &self.config.models[i];
                        (
                            i,
                            g[i].measured
                                .or(m.mem_estimate_mib.map(Bytes::mib))
                                .unwrap_or(Bytes::ZERO),
                        )
                    })
                    .collect()
            }
            Err(_) => return Vec::new(),
        };
        let mut out = Vec::new();
        for (i, bytes) in due {
            let entry = &self.config.models[i];
            let room = entry_pool(entry)
                .and_then(|pool| self.memory.headroom(&pool))
                .is_ok_and(|h| h >= bytes);
            if !room {
                tracing::debug!(model = %entry.id, %bytes, "restore: no room in its pool yet");
                continue;
            }
            out.push((entry.id.clone(), self.acquire(&entry.id).map(drop)));
        }
        out
    }

    /// Pinned models that are not resident (never loaded, failed, or their upstream exited), at
    /// most one attempt per [`RegistryConfig::pin_retry_seconds`].
    fn pins_due(&self) -> Vec<usize> {
        let now = self.clock.now();
        let retry = Duration::from_secs(self.config.pin_retry_seconds);
        match self.state.lock() {
            Ok(g) => g
                .iter()
                .enumerate()
                .filter(|(i, s)| {
                    self.config.models[*i].pin
                        && matches!(s.state, ModelState::Unloaded | ModelState::Failed)
                        && s.last_attempt
                            .is_none_or(|t| now.saturating_sub(t) >= retry)
                })
                .map(|(i, _)| i)
                .collect(),
            Err(_) => Vec::new(),
        }
    }

    fn device_lock(&self, device: &str) -> Result<Arc<Mutex<()>>> {
        Ok(lock(&self.device_locks, "device locks")?
            .entry(device.to_string())
            .or_default()
            .clone())
    }

    /// Configure `pool` from the backend the first time it is used: budget (configured, else the
    /// device total minus the reserve), reserve, and a live probe for device pools whose backend
    /// reports memory (CUDA: `cuMemGetInfo`).
    fn ensure_pool(&self, spec: &DeviceSpec, pool: &PoolId) -> Result<()> {
        let mut ready = lock(&self.pools_ready, "pools")?;
        if ready.contains_key(pool) {
            return Ok(());
        }
        let plugin = BackendRegistry::require(&run_spec(spec)?.backend)?;
        let reserve = Bytes::mib(reserve_mib(&self.config, pool));
        let reported = plugin.memory(spec.index);
        let budget = match (self.config.budgets_mib.get(&pool.0), &reported) {
            (Some(mib), _) => Bytes::mib(*mib),
            (None, Ok(m)) => m.total.saturating_sub(reserve),
            (None, Err(e)) => {
                return Err(Error::Unsupported(format!(
                    "memory pool {pool}: no budget configured (budgets_mib) and the backend \
                     cannot report one: {e}"
                )));
            }
        };
        let overridden = lock(&self.probe_overrides, "probe overrides")?
            .get(pool)
            .cloned();
        let probe: Option<Arc<dyn PoolProbe>> = match overridden {
            Some(p) => Some(p),
            None if live_probed(plugin) && reported.is_ok() => {
                let slot = lock(&self.probe_devices, "probe devices")?
                    .entry(spec.to_string())
                    .or_default()
                    .clone();
                Some(Arc::new(BackendProbe {
                    plugin,
                    index: spec.index,
                    device: slot,
                }))
            }
            None => None,
        };
        self.memory.configure_pool(
            pool.clone(),
            PoolConfig {
                budget,
                reserve,
                probe,
            },
        )?;
        ready.insert(pool.clone(), ());
        Ok(())
    }

    fn open_device(&self, device: &str, spec: &DeviceSpec) -> Result<OpenDevice> {
        let mut devs = lock(&self.devices, "devices")?;
        if let Some(d) = devs.get(device) {
            return Ok(d.clone());
        }
        let (dev, caps) = guard::catch("open device", || konyok_backend::open_with_caps(spec))?;
        let open = OpenDevice { device: dev, caps };
        devs.insert(device.to_string(), open.clone());
        if let Some(slot) = lock(&self.probe_devices, "probe devices")?.get(&spec.to_string())
            && let Ok(mut s) = slot.lock()
        {
            *s = Some(open.device.clone());
        }
        Ok(open)
    }

    fn on_pressure(&self, level: konyok_memguard::PressureLevel) -> Vec<String> {
        use konyok_memguard::PressureLevel;
        if level == PressureLevel::Normal {
            return Vec::new();
        }
        let loaded: Vec<(usize, Arc<dyn Model>)> = match self.state.lock() {
            Ok(g) => g
                .iter()
                .enumerate()
                .filter(|(_, s)| s.state == ModelState::Ready)
                .filter_map(|(i, s)| s.model.clone().map(|m| (i, m)))
                .collect(),
            Err(_) => return Vec::new(),
        };
        for (i, m) in &loaded {
            let freed = guard::catch("trim_caches", || Ok(m.trim_caches())).unwrap_or_default();
            if freed > Bytes::ZERO {
                tracing::warn!(model = %self.config.models[*i].id, %freed, %level, "memory pressure: caches trimmed");
            }
        }
        drop(loaded);
        if level < PressureLevel::Critical {
            return Vec::new();
        }
        let idle: Vec<usize> = match self.state.lock() {
            Ok(g) => g
                .iter()
                .enumerate()
                .filter(|(i, s)| {
                    s.state == ModelState::Ready && s.leases == 0 && !self.config.models[*i].pin
                })
                .map(|(i, _)| i)
                .collect(),
            Err(_) => return Vec::new(),
        };
        idle.into_iter()
            .filter(|i| matches!(self.unload_idle(*i, UnloadReason::Pressure), Ok(true)))
            .map(|i| self.config.models[i].id.clone())
            .collect()
    }

    /// Look at the room for models until it is `want` or has not grown for
    /// [`RegistryConfig::freed_memory_wait_seconds`]: the OS says nothing when it is done freeing.
    fn wait_for_room(
        &self,
        guard: &konyok_memguard::MemGuard,
        pool: &PoolId,
        want: Bytes,
    ) -> Bytes {
        let patience = Duration::from_secs_f64(self.config.freed_memory_wait_seconds);
        let (mut best, mut grew) = (Bytes::ZERO, self.clock.now());
        loop {
            let room = guard.budget(&pool.0).map_or(Bytes::ZERO, |b| b.room());
            let now = self.clock.now();
            if room >= want {
                return room;
            }
            if room >= best.saturating_add(ROOM_GREW) {
                (best, grew) = (room, now);
            } else if now.saturating_sub(grew) >= patience {
                self.freeing.store(false, Ordering::Release);
                return room;
            }
            self.clock.sleep(ROOM_POLL);
        }
    }

    /// Candidates for the memory policy: loaded models in `pool` other than `except`.
    fn candidates(&self, pool: &PoolId, except: usize) -> Result<Vec<(usize, Candidate)>> {
        self.candidates_where(except, |p| p == pool)
    }

    /// Candidates in every pool `keep` accepts.
    ///
    /// A candidate counts the larger of its reservation and everything its model holds in that
    /// pool (the `<model>/...` cache reservations the unload listeners drop), so the policy sees
    /// the room an eviction actually frees. The state lock is released before the holdings are
    /// read: the two locks are never held together.
    fn candidates_where(
        &self,
        except: usize,
        keep: impl Fn(&PoolId) -> bool,
    ) -> Result<Vec<(usize, Candidate)>> {
        let rows: Vec<(usize, Candidate, PoolId)> = {
            let g = lock(&self.state, "registry state")?;
            g.iter()
                .enumerate()
                .filter(|(i, s)| {
                    *i != except && s.state == ModelState::Ready && !self.config.models[*i].pin
                })
                .filter_map(|(i, s)| {
                    let r = s.reservation.as_ref()?;
                    keep(r.pool()).then(|| {
                        (
                            i,
                            Candidate {
                                model: self.config.models[i].id.clone(),
                                bytes: r.bytes(),
                                leases: s.leases,
                                evict_cost: self.config.models[i].evict_cost,
                                last_used: u64::try_from(s.last_used.as_millis())
                                    .unwrap_or(u64::MAX),
                            },
                            r.pool().clone(),
                        )
                    })
                })
                .collect()
        };
        rows.into_iter()
            .map(|(i, candidate, pool)| {
                let held = self.memory.held_by_model(&pool, &candidate.model)?;
                Ok((
                    i,
                    Candidate {
                        bytes: candidate.bytes.max(held),
                        ..candidate
                    },
                ))
            })
            .collect()
    }

    /// Reserve `bytes` for `owner` in `pool`, applying the memory policy on shortage.
    ///
    /// A shortage the system memory guard reports (the machine, not the pool budget, is short)
    /// may be solved by evicting idle models of any pool that takes RAM (unified memory: `host`
    /// and `metal:0` are the same RAM); after such evictions the retry waits briefly for the OS
    /// to show the freed memory, so one shortage does not evict more models than it needs.
    fn reserve_with_policy(
        &self,
        pool: &PoolId,
        owner: &str,
        bytes: Bytes,
        except: usize,
    ) -> Result<Reservation> {
        self.reserve_with_policy_opt(pool, owner, bytes, except, true)
    }

    /// [`reserve_with_policy`](Self::reserve_with_policy); `guarded = false` skips the system
    /// guard (memory already resident in another process).
    fn reserve_with_policy_opt(
        &self,
        pool: &PoolId,
        owner: &str,
        bytes: Bytes,
        except: usize,
        guarded: bool,
    ) -> Result<Reservation> {
        let mut settled = false;
        loop {
            let reserved = if guarded {
                self.memory.reserve(pool, owner, bytes)
            } else {
                self.memory.reserve_unguarded(pool, owner, bytes)
            };
            let err = match reserved {
                Ok(r) => return Ok(r),
                Err(e) if e.kind() == ErrorKind::OutOfMemory => e,
                Err(e) => return Err(e),
            };
            let system = err.to_string().contains(konyok_memguard::SYSTEM_SHORTAGE);
            let guard = self.memory.guard().filter(|_| system);
            if let Some(g) = &guard
                && !settled
                && self.freeing.load(Ordering::Acquire)
            {
                settled = true;
                let asked = self.clock.now();
                let room = self.wait_for_room(g, pool, bytes);
                let waited = self.clock.now().saturating_sub(asked);
                tracing::info!(
                    %owner,
                    need = %bytes,
                    %room,
                    waited_s = waited.as_secs_f64(),
                    "memory guard: waited for an unload to show"
                );
                continue;
            }
            let (headroom, cands) = match &guard {
                Some(g) => (
                    g.budget(&pool.0).map(|b| b.room()).unwrap_or(Bytes::ZERO),
                    self.candidates_where(except, |p| konyok_memguard::counts_against_ram(&p.0))?,
                ),
                None => (self.memory.headroom(pool)?, self.candidates(pool, except)?),
            };
            let plain: Vec<Candidate> = cands.iter().map(|(_, c)| c.clone()).collect();
            let ShortageAction::Evict(ids) = self.policy.on_shortage(bytes, headroom, &plain)
            else {
                return Err(err);
            };
            let mut evicted = 0;
            let mut freed = Bytes::ZERO;
            for id in ids {
                if let Some((i, c)) = cands.iter().find(|(_, c)| c.model == id)
                    && self.unload_idle(*i, UnloadReason::Evicted)?
                {
                    evicted += 1;
                    freed = freed.saturating_add(c.bytes);
                }
            }
            if evicted == 0 {
                return Err(err);
            }
            if let Some(g) = &guard {
                self.wait_for_room(
                    g,
                    pool,
                    headroom.saturating_add(Bytes(freed.0 / 2)).min(bytes),
                );
            }
        }
    }

    /// Load model `index`: estimate, reserve, load under the device lock, measure, correct.
    #[allow(clippy::type_complexity)]
    fn load(
        &self,
        index: usize,
        learned: Option<Bytes>,
    ) -> std::result::Result<(Arc<dyn Model>, Reservation, Bytes, Bytes), (Error, Option<Bytes>)>
    {
        let entry = &self.config.models[index];
        let fail = |e: Error| (e, None);
        if let Some(up) = &entry.upstream {
            let pool = entry_pool(entry).map_err(fail)?;
            if !self.memory.has_pool(&pool).map_err(fail)? {
                return Err(fail(Error::InvalidInput(format!(
                    "model {:?}: upstream pool {pool} has no budget (set budgets_mib.{})",
                    entry.id, pool.0
                ))));
            }
            let estimate = learned
                .or(entry.mem_estimate_mib.map(Bytes::mib))
                .unwrap_or(Bytes::ZERO);
            let with_estimate = |e: Error| (e, Some(estimate));
            let resident =
                matches!(up, UpstreamSpec::Peer(spec) if supervise::peer_reports_loaded(spec));
            let mut reservation = self
                .reserve_with_policy_opt(&pool, &entry.id, estimate, index, !resident)
                .map_err(with_estimate)?;
            let model =
                supervise::start(&entry.id, up, estimate, &self.clock).map_err(with_estimate)?;
            reservation.release_guard();
            tracing::info!(model = %entry.id, %estimate, %pool, kind = up.kind(), "upstream loaded");
            return Ok((Arc::new(model), reservation, estimate, estimate));
        }
        let spec: DeviceSpec = entry.device.parse().map_err(fail)?;
        let runs_on = run_spec(&spec).map_err(fail)?;
        let pool = pool_of(&spec).map_err(fail)?;
        self.ensure_pool(&spec, &pool).map_err(fail)?;
        let prepared =
            guard::catch("open weights", || PreparedModel::open(&entry.path)).map_err(fail)?;
        let estimate = match (entry.mem_estimate_mib, learned) {
            (_, Some(b)) => b,
            (Some(mib), None) => Bytes::mib(mib),
            (None, None) => guard::catch("estimate", || {
                prepared.estimate_bytes(&options_for(entry, prepared.arch())?)
            })
            .map_err(fail)?,
        };
        let with_estimate = |e: Error| (e, Some(estimate));
        let mut reservation = self
            .reserve_with_policy(&pool, &entry.id, estimate, index)
            .map_err(with_estimate)?;
        let open = self
            .open_device(&entry.device, &runs_on)
            .map_err(with_estimate)?;

        let (model, delta) = {
            let dl = self.device_lock(&entry.device).map_err(with_estimate)?;
            let _held = lock(&dl, "device load lock").map_err(with_estimate)?;
            let before = open.device.memory_pool_usage().map(|u| u.bytes_reserved);
            let loaded = guard::catch("load", || {
                open.device.memory_persistent_allocations((), |()| {
                    prepared.load(
                        open.device.clone(),
                        open.caps,
                        &options_for(entry, prepared.arch())?,
                    )
                })
            });
            let after = open.device.memory_pool_usage().map(|u| u.bytes_reserved);
            match loaded {
                Ok(m) => (
                    Arc::<dyn Model>::from(m),
                    after.zip(before).map(|(a, b)| a.saturating_sub(b)),
                ),
                Err(e) => {
                    let _ = guard::catch("memory_cleanup", || {
                        open.device.memory_cleanup();
                        Ok(())
                    });
                    return Err(with_estimate(e));
                }
            }
        };
        let reported = model.memory().total();
        let delta = Bytes(delta.unwrap_or(0));
        let measured = match delta.max(reported) {
            Bytes::ZERO => estimate,
            m => m,
        };
        reservation.settle();
        let corrected = if measured <= reservation.bytes() {
            reservation.resize(measured)
        } else {
            let extra = Bytes(measured.0 - reservation.bytes().0);
            self.reserve_with_policy(&pool, &entry.id, extra, index)
                .and_then(|r| reservation.absorb(r))
        };
        if let Err(e) = corrected {
            self.finish_unload_untracked(&entry.device, model);
            drop(reservation);
            return Err(with_estimate(Error::OutOfMemory(format!(
                "model {:?} measured {measured} after load (estimate {estimate}) and does not \
                 fit: {e}",
                entry.id
            ))));
        }
        reservation.materialize();
        tracing::info!(model = %entry.id, device = %runs_on, %estimate, %measured, %pool, "loaded");
        Ok((model, reservation, estimate, measured))
    }

    /// Drop a model that never became `Ready` and clean the device.
    fn finish_unload_untracked(&self, device: &str, model: Arc<dyn Model>) {
        if let Ok(dl) = self.device_lock(device)
            && let Ok(_held) = dl.lock()
        {
            drop(model);
            if let Ok(devs) = self.devices.lock()
                && let Some(d) = devs.get(device)
            {
                let _ = guard::catch("memory_cleanup", || {
                    d.device.memory_cleanup();
                    Ok(())
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A row whose backend is not built in is refused with the backends that are; it never runs
    /// on another device.
    #[test]
    fn a_row_without_its_backend_is_refused() {
        for name in ["cpu", "absent"] {
            let spec: DeviceSpec = name.parse().unwrap();
            if BackendRegistry::get(name).is_some() {
                assert_eq!(pool_of(&spec).unwrap(), PoolId::host());
                continue;
            }
            let error = pool_of(&spec).unwrap_err().to_string();
            assert!(
                error.contains(name) && error.contains("registered"),
                "{error}"
            );
        }
    }

    fn present(names: &[(&str, bool)]) -> Vec<(DeviceSpec, bool)> {
        names
            .iter()
            .map(|(name, shares)| (name.parse().unwrap(), *shares))
            .collect()
    }

    #[test]
    fn a_row_without_a_device_takes_the_only_one_that_fits() {
        let pick = |names: &[(&str, bool)]| choose_device(&present(names)).map(|d| d.to_string());
        let shared = [("flex", false), ("metal:0", true)];
        assert_eq!(pick(&shared).unwrap(), "metal:0");
        let with_cpu = [("cpu", false), ("metal:0", true)];
        assert_eq!(pick(&with_cpu).unwrap(), "cpu:0");
        let several = pick(&[("flex", false), ("metal:0", true), ("metal:1", true)]);
        let error = several.unwrap_err().to_string();
        assert!(
            error.contains("metal:0") && error.contains("metal:1"),
            "{error}"
        );
        assert!(!error.contains("flex"), "{error}");
        let error = pick(&[("flex", false), ("cuda:0", false)])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("flex:0") && error.contains("cuda:0"),
            "{error}"
        );
    }

    #[test]
    fn only_a_device_with_its_own_memory_has_a_live_limit() {
        for plugin in BackendRegistry::all() {
            let own = plugin.kind() != DeviceKind::Cpu && !plugin.caps().unified_memory;
            assert_eq!(live_probed(plugin), own, "{}", plugin.id());
        }
        let auto: DeviceSpec = AUTO_DEVICE.parse().unwrap();
        assert_eq!(pool_of(&auto).unwrap(), PoolId::host());
    }

    const CFG: &str = r#"
memory_policy = "evict_idle"
sets = [["bonsai", "second"]]
[budgets_mib]
"cuda:0" = 22000
host = 64000

[[model]]
id = "bonsai"
aliases = ["backbone"]
path = "/models/bonsai/Ternary-Bonsai-2-27B-PQ2_0.gguf"
device = "cuda:0"
ttl_s = 0
preload = true
evict_cost = 100
[model.variants]
"backbone:fast" = { chat_template_kwargs = { enable_thinking = false } }

[[model]]
id = "second"
path = "/models/second/snapshot"
device = "flex"
"#;

    #[test]
    fn parses_and_resolves() {
        let cfg = RegistryConfig::from_toml(CFG).unwrap();
        let reg = ModelRegistry::new(cfg, MemoryManager::new()).unwrap();
        assert_eq!(reg.resolve("backbone").unwrap().0.id, "bonsai");
        assert!(reg.resolve("backbone:fast").unwrap().1.is_some());
        assert!(reg.resolve("nope").is_err());
        let dup = format!("{CFG}\n[[model]]\nid = \"backbone\"\npath = \"x\"\ndevice = \"flex\"\n");
        assert!(RegistryConfig::from_toml(&dup).is_err());
        let bad_dev = CFG.replace("device = \"flex\"", "device = \"FLEX:x\"");
        assert!(RegistryConfig::from_toml(&bad_dev).is_err());
        let bad_policy = CFG.replace("\"evict_idle\"", "\"nope\"");
        assert!(RegistryConfig::from_toml(&bad_policy).is_err());
    }

    #[test]
    fn coresidence_and_ttl() {
        let cfg = RegistryConfig::from_toml(CFG).unwrap();
        assert!(cfg.may_coreside("bonsai", "second"));
        assert!(cfg.may_coreside("second", "second"));
        let mut solo = cfg.clone();
        solo.sets.clear();
        assert!(!solo.may_coreside("bonsai", "second"));
        assert_eq!(cfg.ttl(&cfg.models[0]), Duration::ZERO);
        assert_eq!(cfg.ttl(&cfg.models[1]), Duration::ZERO);
        let mut d = cfg.clone();
        d.default_ttl_s = Some(300);
        assert_eq!(d.ttl(&d.models[1]), Duration::from_secs(300));
        assert_eq!(d.ttl(&d.models[0]), Duration::ZERO);
    }

    #[test]
    fn status_before_any_load() {
        let cfg = RegistryConfig::from_toml(CFG).unwrap();
        let reg = ModelRegistry::new(cfg, MemoryManager::new()).unwrap();
        let s = reg.status().unwrap();
        assert_eq!(s.memory_policy, "evict_idle");
        assert_eq!(s.pools.len(), 2);
        assert!(s.models.iter().all(|m| m.state == ModelState::Unloaded));
        assert_eq!(s.models[1].pool, Some(PoolId::host()));
        let json = serde_json::to_value(&s).unwrap();
        assert!(json["models"][0]["reserved"].is_u64());
    }

    const CACHES_CFG: &str = r#"
memory_policy = "evict_idle"
sets = [["a", "b"]]
[budgets_mib]
host = 300
[reserve_mib]
host = 0

[[model]]
id = "a"
path = "/models/a"
device = "flex"

[[model]]
id = "b"
path = "/models/b"
device = "flex"
"#;

    /// A registry whose slot 0 looks loaded with model `a` (a 100 MiB weights reservation) and
    /// whose 150 MiB of caches are held by `cache_owner`; an unload listener for `a` releases
    /// them, like the holders tied to a loaded model do.
    fn caches_registry(cache_owner: &str) -> ModelRegistry {
        let registry = ModelRegistry::new(
            RegistryConfig::from_toml(CACHES_CFG).unwrap(),
            MemoryManager::new(),
        )
        .unwrap();
        let weights = registry
            .shared
            .memory
            .reserve(&PoolId::host(), "a", Bytes::mib(100))
            .unwrap();
        let caches = Arc::new(Mutex::new(Some(
            registry
                .shared
                .memory
                .reserve(&PoolId::host(), cache_owner, Bytes::mib(150))
                .unwrap(),
        )));
        registry
            .on_unload(Arc::new(move |id: &str| {
                if id == "a"
                    && let Ok(mut held) = caches.lock()
                {
                    *held = None;
                }
            }))
            .unwrap();
        let mut state = lock(&registry.shared.state, "registry state").unwrap();
        state[0].state = ModelState::Ready;
        state[0].reservation = Some(weights);
        drop(state);
        registry
    }

    fn slot_state(registry: &ModelRegistry, index: usize) -> ModelState {
        lock(&registry.shared.state, "registry state")
            .unwrap()
            .get(index)
            .map(|slot| slot.state)
            .unwrap_or(ModelState::Unloaded)
    }

    /// The idle model's caches count towards the room its eviction frees: 50 MiB of headroom plus
    /// 250 MiB held by `a` (weights and caches) covers the 200 MiB request; the unload listeners
    /// drop the caches, so the retry fits and 100 MiB stay free.
    #[test]
    fn model_caches_count_when_room_is_short() {
        let registry = caches_registry("a/kv");
        let reserved = registry
            .shared
            .reserve_with_policy(&PoolId::host(), "b", Bytes::mib(200), 1)
            .unwrap();
        assert_eq!(slot_state(&registry, 0), ModelState::Unloaded);
        let state = lock(&registry.shared.state, "registry state").unwrap();
        assert_eq!(state[0].unloads.get("evicted"), Some(&1));
        drop(state);
        assert_eq!(
            registry.shared.memory.headroom(&PoolId::host()).unwrap(),
            Bytes::mib(100)
        );
        drop(reserved);
    }

    /// Eviction only happens when it actually makes room: a request beyond headroom plus all the
    /// model's holdings, a leased model, or caches held by another model are refused and leave
    /// the slot ready.
    #[test]
    fn model_caches_do_not_evict_in_vain() {
        let refused = |registry: &ModelRegistry, bytes: Bytes| {
            let error = registry
                .shared
                .reserve_with_policy(&PoolId::host(), "b", bytes, 1)
                .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::OutOfMemory);
            assert_eq!(slot_state(registry, 0), ModelState::Ready);
        };
        let too_much = caches_registry("a/kv");
        refused(&too_much, Bytes::mib(301));

        let leased = caches_registry("a/kv");
        lock(&leased.shared.state, "registry state")
            .unwrap()
            .get_mut(0)
            .unwrap()
            .leases = 1;
        refused(&leased, Bytes::mib(200));

        let other_model = caches_registry("ab/kv");
        refused(&other_model, Bytes::mib(200));
    }
}
