// SPDX-License-Identifier: Apache-2.0

//! Model registry acceptance (task runtime) with a test-only architecture plugin.
//!
//! `rtfake` is a real `ModelArch` registered in this test binary only: a tiny GGUF whose metadata
//! says how many bytes the "model" holds (`rtfake.bytes`), what to estimate (`rtfake.estimate`),
//! whether the load waits until the test lets it go on (`rtfake.held`) and whether it fails (`rtfake.fail`). It goes through
//! the real path: `konyok_loader` opens the file, `konyok_graph` detects and resolves the spec, the
//! registry reserves, loads on the opened `flex` device and corrects to the measured bytes.
//! A plan model reports its plan `Bytes` (weights, states, arena and scratch) through
//! `Model::memory`: `rtfake.state` and `rtfake.scratch` add the non-weight parts.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_core::{Bytes, Error, ErrorKind, MemoryUsage, Plugin, Result, register};
use konyok_graph::{ArchRegistry, EstimateRequest, LoadRequest, Model, ModelArch, ModelInfo};
use konyok_loader::ArchSpec;
use konyok_loader::gguf::{GgufValue, GgufWriter};
use konyok_runtime::{
    Clock, Lease, ManualClock, MemoryManager, ModelRegistry, ModelState, PoolId, PoolProbe,
    RegistryConfig,
};
use konyok_testkit::wait::{first_poll, until, until_async};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Condvar, Mutex, OnceLock};
use std::time::Duration;

const SPEC: &str = r#"
id = "rtfake"
description = "konyok-runtime test architecture"
family = "encoder"
[match]
gguf_architecture = ["rtfake"]
[layers]
count = 1
kinds = { uniform = { kind = "x" } }
[tensors]
x = "x"
[blocks.x]
"#;

static LOADS: OnceLock<Mutex<BTreeMap<PathBuf, usize>>> = OnceLock::new();

/// The held loads that may go on.
static RELEASED: Mutex<BTreeSet<PathBuf>> = Mutex::new(BTreeSet::new());
static GO_ON: Condvar = Condvar::new();

fn release(path: &Path) {
    RELEASED.lock().unwrap().insert(path.to_path_buf());
    GO_ON.notify_all();
}

fn loads_of(path: &Path) -> usize {
    LOADS
        .get_or_init(Default::default)
        .lock()
        .unwrap()
        .get(path)
        .copied()
        .unwrap_or(0)
}

#[derive(Debug)]
struct FakeArch;

impl Plugin for FakeArch {
    fn id(&self) -> &'static str {
        "rtfake"
    }
}

fn meta_u64(req_meta: &konyok_loader::source::Metadata, key: &str) -> Option<u64> {
    req_meta.get(key).and_then(|v| v.as_u64())
}

impl ModelArch for FakeArch {
    fn spec(&self) -> Result<&ArchSpec> {
        static S: OnceLock<ArchSpec> = OnceLock::new();
        if let Some(s) = S.get() {
            return Ok(s);
        }
        let s = ArchSpec::from_toml(SPEC)?;
        Ok(S.get_or_init(|| s))
    }

    fn load(&self, req: LoadRequest<'_>) -> Result<Box<dyn Model>> {
        *LOADS
            .get_or_init(Default::default)
            .lock()
            .unwrap()
            .entry(req.path.to_path_buf())
            .or_default() += 1;
        let meta = req.source.metadata();
        if meta.get("rtfake.held").and_then(|v| v.as_bool()) == Some(true) {
            let released = RELEASED.lock().unwrap();
            drop(GO_ON.wait_while(released, |released| !released.contains(req.path)));
        }
        if meta.get("rtfake.fail").and_then(|v| v.as_bool()) == Some(true) {
            return Err(Error::Backend("rtfake: told to fail".into()));
        }
        if meta.get("rtfake.strict_extra").and_then(|v| v.as_bool()) == Some(true)
            && let Some(k) = req
                .options
                .extra
                .as_object()
                .and_then(|m| m.keys().find(|k| k.as_str() != "keep"))
        {
            return Err(Error::InvalidInput(format!("rtfake: unknown option {k:?}")));
        }
        let t = burn::tensor::Tensor::<1>::zeros([16], &req.device);
        Ok(Box::new(FakeModel {
            info: ModelInfo {
                arch: "rtfake".into(),
                family: konyok_loader::arch::ModelFamily::Encoder,
                n_layers: 1,
                vocab_size: None,
                n_ctx_train: None,
                weights_sha256: None,
                numerics: req.options.numerics,
            },
            bytes: Bytes(meta_u64(meta, "rtfake.bytes").unwrap_or(0)),
            state: Bytes(meta_u64(meta, "rtfake.state").unwrap_or(0)),
            scratch: Bytes(meta_u64(meta, "rtfake.scratch").unwrap_or(0)),
            path: {
                RESIDENT.lock().unwrap().insert(
                    req.path.to_path_buf(),
                    meta_u64(meta, "rtfake.bytes").unwrap_or(0),
                );
                req.path.to_path_buf()
            },
            _t: t,
        }))
    }

    fn estimate_bytes(&self, req: &EstimateRequest<'_>) -> Result<Bytes> {
        Ok(Bytes(
            meta_u64(req.source.metadata(), "rtfake.estimate")
                .or_else(|| meta_u64(req.source.metadata(), "rtfake.bytes"))
                .unwrap_or(0),
        ))
    }
}

register!(ArchRegistry, FakeArch);

#[derive(Debug)]
struct FakeModel {
    info: ModelInfo,
    /// Weights (plan `mapped + copied`).
    bytes: Bytes,
    /// Plan `state` (KV and recurrent states at `max_ctx`).
    state: Bytes,
    /// Plan `arena + scratch`.
    scratch: Bytes,
    path: PathBuf,
    _t: burn::tensor::Tensor<1>,
}

/// Bytes of every loaded fake model by file (what "the OS" shows for the guard tests).
static RESIDENT: Mutex<BTreeMap<PathBuf, u64>> = Mutex::new(BTreeMap::new());

impl Drop for FakeModel {
    fn drop(&mut self) {
        RESIDENT.lock().unwrap().remove(&self.path);
    }
}

/// `trim_caches` calls (memory pressure), all fake models.
static TRIMS: AtomicUsize = AtomicUsize::new(0);

impl Model for FakeModel {
    fn info(&self) -> &ModelInfo {
        &self.info
    }
    fn trim_caches(&self) -> Bytes {
        TRIMS.fetch_add(1, Ordering::SeqCst);
        Bytes::mib(1)
    }
    fn memory(&self) -> MemoryUsage {
        MemoryUsage {
            weights: self.bytes,
            kv_cache: self.state,
            scratch: self.scratch,
            ..Default::default()
        }
    }
    fn route(&self) -> Option<konyok_graph::Route> {
        Some(konyok_graph::Route {
            executor: "graph".into(),
            reason: Some("no kernel covers node a (b)".into()),
        })
    }
    /// 6S04b: a locked model (`/status` reports it).
    fn lock_status(&self) -> Option<konyok_graph::LockInfo> {
        Some(konyok_graph::LockInfo {
            mode: "auto".into(),
            id: Some("rtfake.cpu".into()),
            device: "cpu".into(),
            note: None,
        })
    }
}

static DIR_SEQ: AtomicUsize = AtomicUsize::new(0);

struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Dir {
        let d = konyok_testkit::tiny::temp_root().join(format!(
            "konyok-runtime-{}-{tag}-{}",
            std::process::id(),
            DIR_SEQ.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }

    /// A fake model file: `mib` held after load, optional estimate / load held until [`release`] /
    /// failure.
    fn model(
        &self,
        name: &str,
        mib: u64,
        estimate_mib: Option<u64>,
        held: bool,
        fail: bool,
    ) -> PathBuf {
        let mut w = GgufWriter::new();
        w.kv("general.architecture", GgufValue::Str("rtfake".into()))
            .kv("rtfake.bytes", GgufValue::U64(mib << 20))
            .kv("rtfake.held", GgufValue::Bool(held))
            .kv("rtfake.fail", GgufValue::Bool(fail));
        if let Some(e) = estimate_mib {
            w.kv("rtfake.estimate", GgufValue::U64(e << 20));
        }
        w.tensor("x", &[4], konyok_core::GgmlType::F32, vec![0u8; 16]);
        let p = self.0.join(format!("{name}.gguf"));
        w.write(&p).unwrap();
        p
    }

    /// A fake model file whose architecture refuses unknown `extra` keys (a native plugin).
    fn strict_model(&self, name: &str) -> PathBuf {
        let mut w = GgufWriter::new();
        w.kv("general.architecture", GgufValue::Str("rtfake".into()))
            .kv("rtfake.bytes", GgufValue::U64(1 << 20))
            .kv("rtfake.strict_extra", GgufValue::Bool(true));
        w.tensor("x", &[4], konyok_core::GgmlType::F32, vec![0u8; 16]);
        let p = self.0.join(format!("{name}.gguf"));
        w.write(&p).unwrap();
        p
    }

    /// A fake plan model file (`<name>.gguf`): weights, states and scratch in MiB, the
    /// architecture's estimate (the plan total) in MiB.
    fn plan_model(&self, name: &str, weights: u64, state: u64, scratch: u64, est: u64) -> PathBuf {
        let mut w = GgufWriter::new();
        w.kv("general.architecture", GgufValue::Str("rtfake".into()))
            .kv("rtfake.bytes", GgufValue::U64(weights << 20))
            .kv("rtfake.state", GgufValue::U64(state << 20))
            .kv("rtfake.scratch", GgufValue::U64(scratch << 20))
            .kv("rtfake.estimate", GgufValue::U64(est << 20));
        w.tensor("x", &[4], konyok_core::GgmlType::F32, vec![0u8; 16]);
        let p = self.0.join(format!("{name}.gguf"));
        w.write(&p).unwrap();
        p
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn registry(toml: &str) -> ModelRegistry {
    ModelRegistry::new(
        RegistryConfig::from_toml(toml).unwrap(),
        MemoryManager::new(),
    )
    .unwrap()
}

/// [`registry`] on a clock the test moves.
fn registry_on_a_clock(toml: &str) -> (Arc<ModelRegistry>, Arc<ManualClock>) {
    let clock = Arc::new(ManualClock::default());
    let settings = RegistryConfig::from_toml(toml).unwrap();
    let registry =
        ModelRegistry::with_clock(settings, MemoryManager::new(), clock.clone()).unwrap();
    (Arc::new(registry), clock)
}

fn entry(id: &str, path: &Path, extra: &str) -> String {
    format!(
        "[[model]]\nid = \"{id}\"\npath = \"{}\"\ndevice = \"flex\"\n{extra}\n",
        path.display()
    )
}

fn state(reg: &ModelRegistry, id: &str) -> ModelState {
    reg.status()
        .unwrap()
        .models
        .into_iter()
        .find(|m| m.id == id)
        .unwrap()
        .state
}

fn host_used(reg: &ModelRegistry) -> Bytes {
    reg.status()
        .unwrap()
        .pools
        .into_iter()
        .find(|p| p.pool == PoolId::host())
        .map(|p| p.used)
        .unwrap_or(Bytes::ZERO)
}

fn unloads(reg: &ModelRegistry, id: &str, reason: &str) -> u64 {
    reg.status()
        .unwrap()
        .models
        .into_iter()
        .find(|m| m.id == id)
        .unwrap()
        .unloads
        .get(reason)
        .copied()
        .unwrap_or(0)
}

const HOST: &str = "[budgets_mib]\nhost = 1000\n[reserve_mib]\nhost = 0\n";

#[test]
fn loads_on_demand_and_unload_returns_memory() {
    let d = Dir::new("demand");
    let a = d.model("a", 100, None, false, false);
    let reg = registry(&format!(
        "{HOST}{}",
        entry("a", &a, "aliases = [\"alpha\"]")
    ));
    assert_eq!(state(&reg, "a"), ModelState::Unloaded);
    assert_eq!(host_used(&reg), Bytes::ZERO);

    let lease = reg.acquire_blocking("alpha").unwrap();
    assert_eq!(lease.id(), "a");
    assert_eq!(lease.model().info().arch, "rtfake");
    let s = reg.status().unwrap();
    let m = &s.models[0];
    assert_eq!((m.state, m.leases, m.loads), (ModelState::Ready, 1, 1));
    assert_eq!(m.reserved, Bytes::mib(100));
    assert_eq!(m.measured, Some(Bytes::mib(100)));
    assert_eq!(m.memory.as_ref().unwrap().weights, Bytes::mib(100));
    let pool = s.pools.iter().find(|p| p.pool == PoolId::host()).unwrap();
    assert_eq!(pool.used, Bytes::mib(100));
    assert_eq!(pool.by_owner["a"], Bytes::mib(100));

    let json = serde_json::to_value(&s).unwrap();
    assert_eq!(json["pools"][0]["pool"], "host");
    assert_eq!(json["pools"][0]["used"], 100u64 << 20);
    assert_eq!(json["models"][0]["reserved"], 100u64 << 20);

    assert_eq!(reg.unload("a").unwrap_err().kind(), ErrorKind::Busy);
    drop(lease);
    assert!(reg.unload("a").unwrap());
    assert!(!reg.unload("a").unwrap());
    assert_eq!(state(&reg, "a"), ModelState::Unloaded);
    assert_eq!(host_used(&reg), Bytes::ZERO);
    assert_eq!(reg.status().unwrap().models[0].reserved, Bytes::ZERO);
    assert_eq!(unloads(&reg, "a", "requested"), 1);

    drop(reg.acquire_blocking("a").unwrap());
    assert_eq!(loads_of(&a), 2);
    assert!(reg.acquire_blocking("nope").is_err());
}

/// 6S04b (): `ModelStatus::lock` = the loaded model's `Model::lock_status`,
/// left out of the JSON while unloaded. Accept: `cargo test -p konyok-runtime --test registry
/// status_reports_the_lock`.
#[test]
fn status_reports_the_lock_of_a_loaded_model() {
    let d = Dir::new("lock");
    let a = d.model("a", 10, None, false, false);
    let reg = registry(&format!("{HOST}{}", entry("a", &a, "")));
    let json = serde_json::to_value(reg.status().unwrap()).unwrap();
    assert!(json["models"][0].get("lock").is_none(), "{json}");
    let lease = reg.acquire_blocking("a").unwrap();
    let json = serde_json::to_value(reg.status().unwrap()).unwrap();
    let m = &json["models"][0];
    assert_eq!(m["lock"]["mode"], "auto", "{m}");
    assert_eq!(m["lock"]["id"], "rtfake.cpu", "{m}");
    assert_eq!(m["lock"]["device"], "cpu", "{m}");
    drop(lease);
}

#[test]
fn status_reports_the_route_of_a_loaded_model() {
    let d = Dir::new("route");
    let a = d.model("a", 10, None, false, false);
    let reg = registry(&format!("{HOST}{}", entry("a", &a, "")));
    let route = || {
        let json = serde_json::to_value(reg.status().unwrap()).unwrap();
        json["models"][0].get("route").cloned()
    };
    assert_eq!(route(), None);
    let lease = reg.acquire_blocking("a").unwrap();
    let shown = route().unwrap();
    assert_eq!(shown["executor"], "graph", "{shown}");
    assert_eq!(shown["reason"], "no kernel covers node a (b)", "{shown}");
    drop(lease);
}

#[test]
fn single_flight_under_16_concurrent_acquires() {
    let d = Dir::new("flight");
    let a = d.model("a", 50, None, true, false);
    let reg = Arc::new(registry(&format!(
        "{HOST}{}",
        entry(
            "a",
            &a,
            "[model.variants]\n\"a:fast\" = { temperature = 0 }"
        )
    )));
    let start = Arc::new(Barrier::new(16));
    let handles: Vec<_> = (0..16)
        .map(|i| {
            let reg = reg.clone();
            let start = start.clone();
            std::thread::spawn(move || {
                start.wait();
                let name = if i % 2 == 0 { "a" } else { "a:fast" };
                let lease = reg.acquire_blocking(name).unwrap();
                assert_eq!(lease.variant_params().is_some(), i % 2 == 1);
                lease
            })
        })
        .collect();
    until("15 acquires wait for the load of the first", || {
        reg.waiting() == 15
    });
    release(&a);
    let leases: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert_eq!(loads_of(&a), 1, "one load for 16 acquires");
    let m = &reg.status().unwrap().models[0];
    assert_eq!((m.leases, m.loads), (16, 1));
    assert_eq!(host_used(&reg), Bytes::mib(50));
    drop(leases);
    assert_eq!(reg.status().unwrap().models[0].leases, 0);
}

/// A broken instance serves nobody new: an acquire waits for its last lease, then gets a fresh
/// load; the model is listed as broken until then.
#[test]
fn a_broken_instance_is_loaded_again_after_its_last_lease() {
    let scratch = Dir::new("broken");
    let path = scratch.model("a", 50, None, false, false);
    let preloaded = entry("a", &path, "preload = true");
    let reg = Arc::new(registry(&format!("{HOST}{preloaded}")));
    let lease = reg.acquire_blocking("a").unwrap();
    let old = lease.model_arc().unwrap();
    assert!(reg.report_broken("a", &old, "device lost").unwrap());
    assert_eq!(reg.broken()["a"], "device lost");
    let waiting = {
        let reg = reg.clone();
        std::thread::spawn(move || reg.acquire_blocking("a").unwrap())
    };
    until("the acquire waits for the last lease", || {
        assert!(!waiting.is_finished(), "leased the broken instance");
        reg.waiting() == 1
    });
    drop(lease);
    let fresh = waiting.join().unwrap();
    assert!(!Arc::ptr_eq(&fresh.model_arc().unwrap(), &old));
    assert_eq!((loads_of(&path), unloads(&reg, "a", "broken")), (2, 1));
    assert!(reg.broken().is_empty());
    assert!(!reg.report_broken("a", &old, "late").unwrap());
    assert!(reg.broken().is_empty(), "a stale report marks nothing");
    drop(fresh);
    let current = reg.acquire_blocking("a").unwrap().model_arc().unwrap();
    assert!(reg.report_broken("a", &current, "again").unwrap());
    drop(current);
    assert_eq!(reg.reap(), ["a"]);
    assert_eq!(state(&reg, "a"), ModelState::Unloaded);
    assert_eq!(reg.broken()["a"], "again", "down until it is loaded again");
}

#[test]
fn a_failed_load_fails_every_waiter_once_then_retries() {
    let d = Dir::new("fail");
    let f = d.model("f", 10, None, true, true);
    let reg = Arc::new(registry(&format!("{HOST}{}", entry("f", &f, ""))));
    let start = Arc::new(Barrier::new(8));
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let reg = reg.clone();
            let start = start.clone();
            std::thread::spawn(move || {
                start.wait();
                reg.acquire_blocking("f").unwrap_err().kind()
            })
        })
        .collect();
    until("7 acquires wait for the load of the first", || {
        reg.waiting() == 7
    });
    release(&f);
    let errs: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert!(errs.iter().all(|k| *k == ErrorKind::Backend), "{errs:?}");
    assert_eq!(loads_of(&f), 1);
    let m = &reg.status().unwrap().models[0];
    assert_eq!(m.state, ModelState::Failed);
    assert!(m.last_error.as_deref().unwrap().contains("told to fail"));
    assert_eq!(host_used(&reg), Bytes::ZERO, "a failed load holds nothing");
    assert!(reg.acquire_blocking("f").is_err());
    assert_eq!(loads_of(&f), 2);
}

#[test]
fn ttl_eviction_and_ttl_zero_never() {
    let d = Dir::new("ttl");
    let a = d.model("a", 10, None, false, false);
    let b = d.model("b", 10, None, false, false);
    let c = d.model("c", 10, None, false, false);
    let clock = Arc::new(ManualClock::default());
    let cfg = RegistryConfig::from_toml(&format!(
        "default_ttl_s = 10\nsets = [[\"a\", \"b\", \"c\"]]\n{HOST}{}{}{}",
        entry("a", &a, "ttl_s = 0"),
        entry("b", &b, ""),
        entry("c", &c, "ttl_s = 5"),
    ))
    .unwrap();
    let reg = ModelRegistry::with_clock(cfg, MemoryManager::new(), clock.clone()).unwrap();
    drop(reg.acquire_blocking("a").unwrap());
    drop(reg.acquire_blocking("b").unwrap());
    let held_c = reg.acquire_blocking("c").unwrap();
    clock.advance(Duration::from_secs(9));
    assert!(reg.reap().is_empty());
    clock.advance(Duration::from_secs(2));
    assert_eq!(reg.reap(), vec!["b".to_string()]);
    assert_eq!(state(&reg, "b"), ModelState::Unloaded);
    assert_eq!(unloads(&reg, "b", "ttl"), 1);
    drop(held_c);
    clock.advance(Duration::from_secs(4));
    assert!(
        reg.reap().is_empty(),
        "c's idle time starts when its lease ends"
    );
    clock.advance(Duration::from_secs(1));
    assert_eq!(reg.reap(), vec!["c".to_string()]);
    clock.advance(Duration::from_secs(1_000_000));
    assert!(reg.reap().is_empty());
    assert_eq!(
        state(&reg, "a"),
        ModelState::Ready,
        "ttl 0 is never evicted"
    );
    assert_eq!(host_used(&reg), Bytes::mib(10));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_reaper_task_unloads_after_ttl() {
    let d = Dir::new("reaper");
    let a = d.model("a", 10, None, false, false);
    let (reg, clock) = registry_on_a_clock(&format!("{HOST}{}", entry("a", &a, "ttl_s = 1")));
    let reaper = reg.spawn_reaper();
    drop(reg.acquire("a").await.unwrap());
    assert_eq!(state(&reg, "a"), ModelState::Ready);
    clock.advance(Duration::from_secs(1));
    until_async("the reaper unloads a", || {
        state(&reg, "a") == ModelState::Unloaded
    })
    .await;
    assert_eq!(host_used(&reg), Bytes::ZERO);
    drop(reg);
    until_async("the reaper ends with the registry", || reaper.is_finished()).await;
}

#[test]
fn sets_are_enforced_and_the_backbone_goes_last() {
    let d = Dir::new("sets");
    let bb = d.model("backbone", 600, None, false, false);
    let second = d.model("laya", 100, None, false, false);
    let third = d.model("tts", 150, None, false, false);
    let big = d.model("big", 300, None, false, false);
    let solo = d.model("solo", 10, None, false, false);
    let clock = Arc::new(ManualClock::default());
    let cfg = RegistryConfig::from_toml(&format!(
        "swap_timeout_s = 1\nsets = [[\"backbone\", \"laya\", \"tts\", \"big\"], [\"backbone\", \"laya\"]]\n\
         [budgets_mib]\nhost = 800\n[reserve_mib]\nhost = 0\n{}{}{}{}{}",
        entry("backbone", &bb, "evict_cost = 100\nttl_s = 0"),
        entry("laya", &second, ""),
        entry("tts", &third, ""),
        entry("big", &big, ""),
        entry("solo", &solo, ""),
    ))
    .unwrap();
    let reg =
        Arc::new(ModelRegistry::with_clock(cfg, MemoryManager::new(), clock.clone()).unwrap());

    drop(reg.acquire_blocking("backbone").unwrap());
    clock.advance(Duration::from_secs(1));
    drop(reg.acquire_blocking("laya").unwrap());
    clock.advance(Duration::from_secs(1));
    assert_eq!(host_used(&reg), Bytes::mib(700));
    drop(reg.acquire_blocking("tts").unwrap());
    clock.advance(Duration::from_secs(1));
    assert_eq!(state(&reg, "laya"), ModelState::Unloaded);
    assert_eq!(unloads(&reg, "laya", "evicted"), 1);
    assert_eq!(state(&reg, "backbone"), ModelState::Ready);
    assert_eq!(host_used(&reg), Bytes::mib(750));
    drop(reg.acquire_blocking("big").unwrap());
    assert_eq!(unloads(&reg, "tts", "evicted"), 1);
    assert_eq!(unloads(&reg, "backbone", "evicted"), 1);
    assert_eq!(host_used(&reg), Bytes::mib(300));
    assert!(host_used(&reg) <= Bytes::mib(800));

    drop(reg.acquire_blocking("laya").unwrap());
    drop(reg.acquire_blocking("solo").unwrap());
    assert_eq!(state(&reg, "big"), ModelState::Unloaded);
    assert_eq!(state(&reg, "laya"), ModelState::Unloaded);
    assert_eq!(unloads(&reg, "big", "swapped"), 1);
    assert_eq!(host_used(&reg), Bytes::mib(10));
    let held = reg.acquire_blocking("solo").unwrap();
    let refused = {
        let reg = reg.clone();
        std::thread::spawn(move || reg.acquire_blocking("laya").map(drop))
    };
    until("laya waits for solo", || {
        assert!(!refused.is_finished(), "refused before its time");
        reg.waiting() == 1
    });
    clock.advance(Duration::from_secs(1));
    assert_eq!(refused.join().unwrap().unwrap_err().kind(), ErrorKind::Busy);
    assert_eq!(state(&reg, "solo"), ModelState::Ready);
    drop(held);
    drop(reg.acquire_blocking("laya").unwrap());
    assert_eq!(state(&reg, "solo"), ModelState::Unloaded);
}

#[test]
fn refuse_policy_and_leased_models_are_never_evicted() {
    let d = Dir::new("refuse");
    let a = d.model("a", 100, None, false, false);
    let b = d.model("b", 200, None, false, false);
    let models = format!("{}{}", entry("a", &a, ""), entry("b", &b, ""));
    let sets = "sets = [[\"a\", \"b\"]]\n";
    let budget = "[budgets_mib]\nhost = 250\n[reserve_mib]\nhost = 0\n";

    let reg = registry(&format!(
        "memory_policy = \"refuse\"\n{sets}{budget}{models}"
    ));
    drop(reg.acquire_blocking("a").unwrap());
    let e = reg.acquire_blocking("b").unwrap_err();
    assert_eq!(e.kind(), ErrorKind::OutOfMemory, "{e}");
    assert_eq!(state(&reg, "a"), ModelState::Ready);
    assert_eq!(state(&reg, "b"), ModelState::Failed);
    assert_eq!(host_used(&reg), Bytes::mib(100));

    let reg = registry(&format!(
        "memory_policy = \"evict_idle\"\n{sets}{budget}{models}"
    ));
    let held = reg.acquire_blocking("a").unwrap();
    assert_eq!(
        reg.acquire_blocking("b").unwrap_err().kind(),
        ErrorKind::OutOfMemory
    );
    assert_eq!(state(&reg, "a"), ModelState::Ready);
    drop(held);
    drop(reg.acquire_blocking("b").unwrap());
    assert_eq!(state(&reg, "a"), ModelState::Unloaded);
    assert_eq!(host_used(&reg), Bytes::mib(200));
}

#[test]
fn concurrent_loads_never_over_allocate() {
    let d = Dir::new("conc");
    let n = 8;
    let mut models = String::new();
    let mut ids = Vec::new();
    let mut paths = Vec::new();
    for i in 0..n {
        let id = format!("m{i}");
        let path = d.model(&id, 100, None, true, false);
        models += &entry(&id, &path, "");
        paths.push(path);
        ids.push(format!("\"{id}\""));
    }
    let reg = Arc::new(registry(&format!(
        "memory_policy = \"evict_idle\"\nsets = [[{}]]\n[budgets_mib]\nhost = 350\n[reserve_mib]\nhost = 0\n{models}",
        ids.join(", ")
    )));
    let start = Arc::new(Barrier::new(n));
    let done = Arc::new(Barrier::new(n));
    let refused = Arc::new(AtomicUsize::new(0));
    let handles: Vec<_> = (0..n)
        .map(|i| {
            let reg = reg.clone();
            let start = start.clone();
            let done = done.clone();
            let refused = refused.clone();
            std::thread::spawn(move || {
                start.wait();
                let r = reg.acquire_blocking(&format!("m{i}"));
                if r.is_err() {
                    refused.fetch_add(1, Ordering::SeqCst);
                }
                let used = host_used(&reg);
                done.wait();
                (r.map(|l| l.id().to_string()), used)
            })
        })
        .collect();
    until("five models are refused while three load", || {
        refused.load(Ordering::SeqCst) == 5
    });
    assert_eq!(host_used(&reg), Bytes::mib(300));
    paths.iter().for_each(|path| release(path));
    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    let ok = results.iter().filter(|(r, _)| r.is_ok()).count();
    assert_eq!(ok, 3, "{results:?}");
    for (r, used) in &results {
        assert!(*used <= Bytes::mib(350));
        if let Err(e) = r {
            assert_eq!(e.kind(), ErrorKind::OutOfMemory);
        }
    }
}

#[derive(Debug)]
struct ForeignProcess {
    free_mib: AtomicU64,
    ours_mib: AtomicU64,
}

impl PoolProbe for ForeignProcess {
    fn probe(&self) -> Result<konyok_backend::DeviceMemory> {
        Ok(konyok_backend::DeviceMemory {
            total: Bytes::gib(24),
            free: Bytes::mib(self.free_mib.load(Ordering::SeqCst)),
            allocator_reserved: Bytes::mib(self.ours_mib.load(Ordering::SeqCst)),
        })
    }
}

#[test]
fn a_foreign_process_shrinking_free_memory_makes_the_next_reserve_refuse() {
    let d = Dir::new("foreign");
    let a = d.model("a", 100, None, false, false);
    let b = d.model("b", 100, None, false, false);
    let reg = registry(&format!(
        "sets = [[\"a\", \"b\"]]\n[budgets_mib]\nhost = 10000\n[reserve_mib]\nhost = 64\n{}{}",
        entry("a", &a, ""),
        entry("b", &b, "")
    ));
    let probe = Arc::new(ForeignProcess {
        free_mib: AtomicU64::new(1000),
        ours_mib: AtomicU64::new(0),
    });
    reg.set_probe(PoolId::host(), probe.clone()).unwrap();
    let held = reg.acquire_blocking("a").unwrap();
    probe.ours_mib.store(100, Ordering::SeqCst);
    probe.free_mib.store(80, Ordering::SeqCst);
    let e = reg.acquire_blocking("b").unwrap_err();
    assert_eq!(e.kind(), ErrorKind::OutOfMemory);
    assert!(e.to_string().contains("live"), "{e}");
    assert_eq!(loads_of(&b), 0, "nothing was allocated");
    let pool = reg.status().unwrap().pools.remove(0);
    assert_eq!(pool.cap, Bytes::mib(116));
    assert_eq!(pool.live.unwrap().free, Bytes::mib(80));
    probe.free_mib.store(900, Ordering::SeqCst);
    drop(reg.acquire_blocking("b").unwrap());
    drop(held);
}

#[test]
fn the_estimate_is_corrected_to_the_measured_bytes() {
    let d = Dir::new("measure");
    let small = d.model("small", 100, Some(40), false, false);
    let large = d.model("large", 50, Some(300), false, false);
    let huge = d.model("huge", 500, Some(10), false, false);
    let reg = registry(&format!(
        "sets = [[\"small\", \"large\", \"huge\"]]\nmemory_policy = \"refuse\"\n[budgets_mib]\nhost = 400\n[reserve_mib]\nhost = 0\n{}{}{}",
        entry("small", &small, ""),
        entry("large", &large, ""),
        entry("huge", &huge, ""),
    ));
    let s1 = reg.acquire_blocking("small").unwrap();
    let s2 = reg.acquire_blocking("large").unwrap();
    let st = reg.status().unwrap();
    assert_eq!(st.models[0].estimate, Some(Bytes::mib(40)));
    assert_eq!(st.models[0].reserved, Bytes::mib(100));
    assert_eq!(st.models[1].estimate, Some(Bytes::mib(300)));
    assert_eq!(st.models[1].reserved, Bytes::mib(50));
    assert_eq!(host_used(&reg), Bytes::mib(150));
    let e = reg.acquire_blocking("huge").unwrap_err();
    assert_eq!(e.kind(), ErrorKind::OutOfMemory);
    assert!(e.to_string().contains("measured"), "{e}");
    assert_eq!(state(&reg, "huge"), ModelState::Failed);
    assert_eq!(host_used(&reg), Bytes::mib(150));
    drop((s1, s2));
    reg.unload("small").unwrap();
    drop(reg.acquire_blocking("small").unwrap());
    assert_eq!(
        reg.status().unwrap().models[0].estimate,
        Some(Bytes::mib(100))
    );
}

#[test]
fn a_path_loads_through_its_architecture_with_the_estimate_override() {
    let d = Dir::new("plain");
    let m = d.model("m", 60, Some(80), false, false);
    let reg = registry(&format!("{HOST}{}", entry("m", &m, "")));
    let lease = reg.acquire_blocking("m").unwrap();
    assert_eq!(lease.model().info().arch, "rtfake");
    assert_eq!(loads_of(&m), 1);
    let st = reg.status().unwrap();
    assert_eq!(st.models[0].estimate, Some(Bytes::mib(80)));
    assert_eq!(st.models[0].measured, Some(Bytes::mib(60)));
    assert_eq!(st.models[0].reserved, Bytes::mib(60));
    assert_eq!(host_used(&reg), Bytes::mib(60));
    drop(lease);

    let n = d.model("n", 20, Some(80), false, false);
    let reg = registry(&format!(
        "{HOST}{}",
        entry("n", &n, "mem_estimate_mib = 30")
    ));
    drop(reg.acquire_blocking("n").unwrap());
    let st = reg.status().unwrap();
    assert_eq!(st.models[0].estimate, Some(Bytes::mib(30)));
    assert_eq!(st.models[0].measured, Some(Bytes::mib(20)));
}

#[test]
fn the_estimate_and_the_reservation_are_the_plan_bytes() {
    let d = Dir::new("plan");
    let p = d.plan_model("p", 100, 40, 10, 150);
    let reg = registry(&format!("{HOST}{}", entry("p", &p, "")));
    let lease = reg.acquire_blocking("p").unwrap();
    let st = reg.status().unwrap();
    let m = &st.models[0];
    assert_eq!(m.estimate, Some(Bytes::mib(150)));
    assert_eq!(m.measured, Some(Bytes::mib(150)));
    assert_eq!(m.reserved, Bytes::mib(150));
    assert_eq!(host_used(&reg), Bytes::mib(150));
    drop(lease);

    let big = d.plan_model("big", 900, 200, 50, 1150);
    let reg = registry(&format!(
        "memory_policy = \"refuse\"\n{HOST}{}",
        entry("big", &big, "")
    ));
    let e = reg.acquire_blocking("big").unwrap_err();
    assert_eq!(e.kind(), ErrorKind::OutOfMemory);
    assert_eq!(loads_of(&big), 0);
    assert_eq!(host_used(&reg), Bytes::ZERO);

    let under = d.plan_model("under", 800, 200, 100, 100);
    let reg = registry(&format!(
        "memory_policy = \"refuse\"\n{HOST}{}",
        entry("under", &under, "")
    ));
    let e = reg.acquire_blocking("under").unwrap_err();
    assert_eq!(e.kind(), ErrorKind::OutOfMemory);
    assert!(e.to_string().contains("measured"), "{e}");
    assert_eq!(host_used(&reg), Bytes::ZERO);
}

#[test]
fn preload_and_missing_budget() {
    let d = Dir::new("preload");
    let a = d.model("a", 10, None, false, false);
    let b = d.model("b", 10, None, false, false);
    let reg = registry(&format!(
        "sets = [[\"a\", \"b\"]]\n{HOST}{}{}",
        entry("a", &a, "preload = true"),
        entry("b", &b, "")
    ));
    let out = reg.preload();
    assert_eq!(out.len(), 1);
    assert!(out[0].1.is_ok());
    assert_eq!(state(&reg, "a"), ModelState::Ready);
    assert_eq!(state(&reg, "b"), ModelState::Unloaded);

    let reg = registry(&entry("a", &a, ""));
    let r = reg.acquire_blocking("a");
    if cfg!(any(target_os = "linux", target_os = "macos")) {
        drop(r.unwrap());
        let p = reg.status().unwrap().pools.remove(0);
        assert!(p.budget > Bytes::ZERO && p.reserve == Bytes::mib(2048));
    } else {
        assert_eq!(r.unwrap_err().kind(), ErrorKind::Unsupported);
    }
}

#[test]
fn caches_reserve_through_the_registry_and_may_evict_other_idle_models() {
    use konyok_cache::MemoryReservation;
    let d = Dir::new("reserver");
    let a = d.model("a", 300, None, false, false);
    let b = d.model("b", 300, None, false, false);
    let reg = registry(&format!(
        "sets = [[\"a\", \"b\"]]\n[budgets_mib]\nhost = 1000\n[reserve_mib]\nhost = 0\n{}{}",
        entry("a", &a, ""),
        entry("b", &b, "")
    ));
    drop(reg.acquire_blocking("b").unwrap());
    let held = reg.acquire_blocking("a").unwrap();
    let kv = reg.reserver("a").unwrap();
    let hold = kv.reserve("a/kv", Bytes::mib(300)).unwrap();
    assert_eq!(host_used(&reg), Bytes::mib(900));
    let hold2 = kv.reserve("a/prompt_cache", Bytes::mib(200)).unwrap();
    assert_eq!(state(&reg, "b"), ModelState::Unloaded);
    assert_eq!(state(&reg, "a"), ModelState::Ready);
    let by_owner = reg.status().unwrap().pools.remove(0).by_owner;
    assert_eq!(by_owner["a/kv"], Bytes::mib(300));
    assert!(kv.reserve("a/x", Bytes::mib(300)).is_err());
    drop((hold, hold2, held));
    assert_eq!(host_used(&reg), Bytes::mib(300));
}

#[test]
fn unload_listeners_release_model_holders_before_the_policy_retries() {
    use konyok_cache::MemoryReservation;
    let d = Dir::new("listener");
    let a = d.model("a", 100, None, false, false);
    let b = d.model("b", 200, None, false, false);
    let reg = registry(&format!(
        "[budgets_mib]\nhost = 300\n[reserve_mib]\nhost = 0\n{}{}",
        entry("a", &a, ""),
        entry("b", &b, "")
    ));
    drop(reg.acquire_blocking("a").unwrap());
    let kv = reg.reserver("a").unwrap();
    let hold = Arc::new(Mutex::new(Some(
        kv.reserve("a/kv", Bytes::mib(150)).unwrap(),
    )));
    let seen = Arc::new(Mutex::new(Vec::<String>::new()));
    {
        let hold = hold.clone();
        let seen = seen.clone();
        reg.on_unload(Arc::new(move |id: &str| {
            seen.lock().unwrap().push(id.to_string());
            if id == "a" {
                drop(hold.lock().unwrap().take());
            }
        }))
        .unwrap();
    }
    assert_eq!(host_used(&reg), Bytes::mib(250));
    drop(reg.acquire_blocking("b").unwrap());
    assert_eq!(state(&reg, "a"), ModelState::Unloaded);
    assert_eq!(*seen.lock().unwrap(), ["a"]);
    assert_eq!(host_used(&reg), Bytes::mib(200));
    assert!(reg.unload("b").unwrap());
    assert_eq!(*seen.lock().unwrap(), ["a", "b"]);
}

fn sched_registry(d: &Dir, mode: &str) -> (Arc<ModelRegistry>, Arc<ManualClock>) {
    let a = d.model("a", 10, None, false, false);
    let b = d.model("b", 10, None, false, false);
    registry_on_a_clock(&format!(
        "swap_timeout_s = 3\ncoreside_default = true\nexclusive = [[\"a\", \"b\"]]\n{HOST}\
         [scheduler]\nmode = \"{mode}\"\nmodels = [\"a\", \"b\"]\nquantum_s = 1.0\nmin_hold_s = 0.2\n\
         idle_grace_s = 0.3\nmin_wait_s = 0.3\nmax_wait_s = 1.0\ndefault_switch_cost_s = 0.1\n\
         [scheduler.warm]\nenabled = false\n{}{}",
        entry("a", &a, ""),
        entry("b", &b, ""),
    ))
}

/// The scheduler's `field` of model `id`.
fn scheduled(reg: &ModelRegistry, id: &str, field: &str) -> serde_json::Value {
    let status = reg.sched_status(false).unwrap();
    let models = status["models"].as_array().unwrap();
    models.iter().find(|model| model["id"] == id).unwrap()[field].clone()
}

fn acquiring(reg: &Arc<ModelRegistry>, id: &'static str) -> tokio::task::JoinHandle<Result<Lease>> {
    let reg = reg.clone();
    tokio::spawn(async move { reg.acquire(id).await })
}

/// The old behaviour: `b` waits for `a` to go idle, which never happens while a request of `a`
/// releases its lease only once the next one holds its own. `b` is refused after `swap_timeout_s`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn first_come_starves_a_waiting_model() {
    let d = Dir::new("sched-off");
    let (reg, clock) = sched_registry(&d, "off");
    let mut held = reg.acquire("a").await.unwrap();
    let starved = acquiring(&reg, "b");
    until_async("b waits for a", || {
        assert!(!starved.is_finished(), "refused before its time");
        reg.waiting() == 1
    })
    .await;
    for _ in 0..3 {
        assert!(!starved.is_finished(), "refused before its time");
        let next = reg.acquire("a").await.unwrap();
        drop(std::mem::replace(&mut held, next));
        clock.advance(Duration::from_secs(1));
    }
    assert_eq!(
        starved.await.unwrap().unwrap_err().kind(),
        ErrorKind::Busy,
        "first come: starved"
    );
    assert_eq!(state(&reg, "a"), ModelState::Ready);
}

/// Fair: `b` gets the GPU once it waited long enough and the running request ended, whatever `a` has
/// queued by then; `a` gets it back once `b` is idle for the grace.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_scheduler_gives_a_waiting_model_its_turn() {
    let d = Dir::new("sched-fair");
    let (reg, clock) = sched_registry(&d, "fair");
    let running = reg.acquire("a").await.unwrap();
    let turn = acquiring(&reg, "b");
    until_async("b is queued", || scheduled(&reg, "b", "waiting") == 1).await;
    clock.advance(Duration::from_secs(1));
    until_async("a drains for b", || {
        scheduled(&reg, "a", "draining") == true
    })
    .await;
    let next = acquiring(&reg, "a");
    until_async("the next request of a is queued", || {
        scheduled(&reg, "a", "waiting") == 1
    })
    .await;
    assert!(!turn.is_finished(), "b ran beside a");
    drop(running);
    let lease = turn.await.unwrap().unwrap();
    assert_eq!(
        state(&reg, "a"),
        ModelState::Unloaded,
        "a was swapped out at a request boundary"
    );
    assert_eq!(lease.sched_wait(), Some(Duration::from_secs(1)));
    assert!(!next.is_finished());
    drop(lease);
    clock.advance(Duration::from_millis(300));
    drop(next.await.unwrap().unwrap());
    assert_eq!(state(&reg, "a"), ModelState::Ready);
    assert_eq!(state(&reg, "b"), ModelState::Unloaded);
    let status = reg.sched_status(false).unwrap();
    assert_eq!(status["switches"], 2, "{status}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_waiter_that_goes_away_leaves_the_queue_and_classes_order_a_models_queue() {
    use konyok_runtime::sched::Class;
    let d = Dir::new("sched-cancel");
    let (reg, clock) = sched_registry(&d, "fair");
    let held = reg.acquire("a").await.unwrap();
    let mut client = Box::pin(reg.acquire("b"));
    assert!(first_poll(&mut client).await.is_none());
    assert_eq!(scheduled(&reg, "b", "waiting"), 1);
    drop(client);
    assert_eq!(scheduled(&reg, "b", "waiting"), 0);
    drop(held);
    clock.advance(Duration::from_secs(10));
    let held = reg.acquire("a").await.unwrap();
    assert_eq!(state(&reg, "b"), ModelState::Unloaded);
    assert_eq!(reg.sched_status(false).unwrap()["switches"], 0);

    let order = Mutex::new(Vec::new());
    let request = |class: Class, tag: &'static str| {
        let (reg, order) = (&reg, &order);
        Box::pin(async move {
            let lease = reg.acquire_as("a", class).await.unwrap();
            order.lock().unwrap().push(tag);
            drop(lease);
        })
    };
    let mut background = request(Class::Background, "background");
    let mut interactive = request(Class::Interactive, "interactive");
    assert!(first_poll(&mut background).await.is_none());
    assert!(first_poll(&mut interactive).await.is_none());
    assert_eq!(scheduled(&reg, "a", "waiting"), 2);
    drop(held);
    tokio::join!(background, interactive);
    assert_eq!(*order.lock().unwrap(), ["interactive", "background"]);
}

#[test]
fn the_scheduler_section_is_validated() {
    let d = Dir::new("sched-cfg");
    let a = d.model("a", 10, None, false, false);
    let bad = RegistryConfig::from_toml(&format!(
        "[scheduler]\nmodels = [\"nope\"]\n{}",
        entry("a", &a, "")
    ));
    assert!(bad.is_err());
    let off = RegistryConfig::from_toml(&format!(
        "[scheduler]\nmode = \"off\"\n{}",
        entry("a", &a, "")
    ))
    .unwrap();
    assert!(off.scheduled().is_empty());
    let one = registry(&format!(
        "exclusive = [[\"a\"]]\n{HOST}{}",
        entry("a", &a, "")
    ));
    assert!(one.scheduled_models().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_hint_loads_when_the_other_model_is_idle_and_never_takes_a_busy_one() {
    let d = Dir::new("sched-hint");
    let a = d.model("a", 10, None, false, false);
    let b = d.model("b", 10, None, false, false);
    let (reg, clock) = registry_on_a_clock(&format!(
        "coreside_default = true\nexclusive = [[\"a\", \"b\"]]\n{HOST}\
         [scheduler]\nmodels = [\"a\", \"b\"]\nidle_grace_s = 0.3\n\
         [scheduler.warm]\nenabled = false\nhint_idle_s = 0.3\n{}{}",
        entry("a", &a, ""),
        entry("b", &b, ""),
    ));
    assert_eq!(
        reg.hint("a").unwrap(),
        "loading",
        "nothing resident, nothing busy"
    );
    until_async("the hint loads a", || state(&reg, "a") == ModelState::Ready).await;
    assert_eq!(reg.hint("a").unwrap(), "hot");
    let held = reg.acquire("a").await.unwrap();
    assert_eq!(reg.hint("b").unwrap(), "cold");
    drop(held);
    assert_eq!(reg.hint("b").unwrap(), "cold");
    clock.advance(Duration::from_millis(300));
    assert_eq!(reg.hint("b").unwrap(), "loading");
    until_async("the hint loads b", || state(&reg, "b") == ModelState::Ready).await;
    assert_eq!(state(&reg, "a"), ModelState::Unloaded);
}

#[test]
fn a_preload_model_pushed_out_comes_back_once_the_other_is_gone() {
    let d = Dir::new("restore");
    let a = d.model("a", 10, None, false, false);
    let b = d.model("b", 10, None, false, false);
    let (reg, clock) = registry_on_a_clock(&format!(
        "coreside_default = true\nexclusive = [[\"a\", \"b\"]]\n{HOST}{}{}",
        entry("a", &a, "preload = true\nttl_s = 0"),
        entry("b", &b, "ttl_s = 1")
    ));
    assert!(reg.preload().iter().all(|(_, r)| r.is_ok()));
    let lease = reg.acquire_blocking("b").unwrap();
    assert_eq!(state(&reg, "a"), ModelState::Unloaded);
    assert_eq!(unloads(&reg, "a", "swapped"), 1);
    clock.advance(Duration::from_secs(5));
    reg.tend();
    assert_eq!(state(&reg, "a"), ModelState::Unloaded);
    drop(lease);
    clock.advance(Duration::from_millis(999));
    reg.tend();
    assert_eq!(state(&reg, "a"), ModelState::Unloaded);
    clock.advance(Duration::from_millis(1));
    assert_eq!(reg.tend(), ["b"]);
    assert_eq!(state(&reg, "a"), ModelState::Ready);
    assert_eq!(state(&reg, "b"), ModelState::Unloaded);
    assert!(reg.unload("a").unwrap());
    clock.advance(Duration::from_secs(1000));
    reg.tend();
    assert_eq!(state(&reg, "a"), ModelState::Unloaded);
}

/// A machine with `avail_mib` free before the test's models (`files`) load; what they hold while
/// loaded is not available. Processes are unknown (footprint `None`): loads in flight count as
/// pending.
#[derive(Debug)]
struct Machine {
    avail_mib: AtomicU64,
    files: Vec<PathBuf>,
}

impl konyok_memguard::SystemProbe for Machine {
    fn memory(&self) -> Result<konyok_memguard::SystemMemory> {
        let used: u64 = {
            let r = RESIDENT.lock().unwrap();
            self.files.iter().filter_map(|f| r.get(f)).sum()
        };
        let a = Bytes::mib(self.avail_mib.load(Ordering::SeqCst)).saturating_sub(Bytes(used));
        Ok(konyok_memguard::SystemMemory {
            total: Bytes::gib(8),
            available: a,
            free: a,
            ..Default::default()
        })
    }
    fn process(&self, _pid: u32) -> Option<konyok_memguard::ProcInfo> {
        None
    }
}

fn guard_cfg(reserve: &str) -> konyok_memguard::GuardConfig {
    konyok_memguard::GuardConfig {
        enabled: true,
        reserve: Some(konyok_memguard::parse_reserve(reserve).unwrap()),
        min_check: Bytes::mib(1),
        ledger: None,
        label: "registry-test".into(),
    }
}

fn guarded(toml: &str, guard: Arc<konyok_memguard::MemGuard>) -> ModelRegistry {
    ModelRegistry::with_clock(
        RegistryConfig::from_toml(toml).unwrap(),
        MemoryManager::with_guard(guard),
        Arc::new(ManualClock::default()),
    )
    .unwrap()
}

#[test]
fn a_load_bigger_than_the_system_headroom_fails_cleanly() {
    let _g = konyok_memguard::pressure::test_lock();
    let d = Dir::new("guard-refuse");
    let a = d.model("a", 100, None, false, false);
    let guard =
        konyok_memguard::MemGuard::new(guard_cfg("100000G"), Arc::new(konyok_memguard::OsProbe));
    let reg = guarded(&format!("{HOST}{}", entry("a", &a, "")), guard.clone());
    let e = reg.acquire_blocking("a").unwrap_err();
    assert_eq!(e.kind(), ErrorKind::OutOfMemory);
    let msg = e.to_string();
    assert!(msg.contains(konyok_memguard::SYSTEM_SHORTAGE), "{msg}");
    assert!(msg.contains("a needs 100 MiB"), "{msg}");
    assert!(msg.contains("kept in reserve"), "{msg}");
    assert!(msg.contains("--mem-reserve"), "{msg}");
    assert_eq!(loads_of(&a), 0);
    assert_eq!(host_used(&reg), Bytes::ZERO);
    assert_eq!(guard.planned(), Bytes::ZERO);
    let st = reg.status().unwrap();
    let sys = st.system.unwrap();
    assert_eq!(sys.reserve, Bytes::gib(100_000));
    assert_eq!(sys.planned, Bytes::ZERO);
    let ok = konyok_memguard::MemGuard::new(guard_cfg("0"), Arc::new(konyok_memguard::OsProbe));
    let reg = guarded(&format!("{HOST}{}", entry("a", &a, "")), ok.clone());
    let lease = reg.acquire_blocking("a").unwrap();
    assert_eq!(ok.planned(), Bytes::mib(100));
    drop(lease);
    reg.unload("a").unwrap();
    assert_eq!(ok.planned(), Bytes::ZERO);
}

/// After a load only the bytes past the estimate are asked for again, whether the machine shows the
/// mapped weights as less available memory already or not yet.
#[test]
fn a_loaded_model_is_not_counted_as_still_loading() {
    let _g = konyok_memguard::pressure::test_lock();
    let d = Dir::new("guard-correct");
    let a = d.model("a", 700, Some(600), false, false);
    let load = |available: u64, shown: bool| {
        let machine = Arc::new(Machine {
            avail_mib: AtomicU64::new(available),
            files: if shown { vec![a.clone()] } else { Vec::new() },
        });
        let guard = konyok_memguard::MemGuard::new(guard_cfg("100M"), machine);
        let reg = guarded(&format!("{HOST}{}", entry("a", &a, "")), guard.clone());
        let loaded = reg.acquire_blocking("a").map(|_| ());
        (loaded, guard.planned())
    };
    for (shown, too_little) in [(true, 850), (false, 750)] {
        let (loaded, planned) = load(1000, shown);
        loaded.unwrap();
        assert_eq!(planned, Bytes::mib(700));
        let (refused, planned) = load(too_little, shown);
        let refused = refused.unwrap_err().to_string();
        assert!(refused.contains("measured 700 MiB"), "{refused}");
        assert_eq!(planned, Bytes::ZERO);
    }
}

#[test]
fn a_system_shortage_evicts_idle_models_then_refuses() {
    let _g = konyok_memguard::pressure::test_lock();
    let d = Dir::new("guard-evict");
    let a = d.model("a", 400, None, false, false);
    let b = d.model("b", 400, None, false, false);
    let c = d.model("c", 500, None, false, false);
    let huge = d.model("huge", 2000, None, false, false);
    let m = Arc::new(Machine {
        avail_mib: AtomicU64::new(1000),
        files: vec![a.clone(), b.clone(), c.clone(), huge.clone()],
    });
    let guard = konyok_memguard::MemGuard::new(guard_cfg("0"), m.clone());
    let reg = guarded(
        &format!(
            "sets = [[\"a\", \"b\", \"c\", \"huge\"]]\n[budgets_mib]\nhost = 10000\n[reserve_mib]\nhost = 0\n{}{}{}{}",
            entry("a", &a, ""),
            entry("b", &b, ""),
            entry("c", &c, ""),
            entry("huge", &huge, ""),
        ),
        guard.clone(),
    );
    drop(reg.acquire_blocking("a").unwrap());
    let held_b = reg.acquire_blocking("b").unwrap();
    assert_eq!(guard.planned(), Bytes::mib(800));
    drop(reg.acquire_blocking("c").unwrap());
    assert_eq!(state(&reg, "a"), ModelState::Unloaded);
    assert_eq!(unloads(&reg, "a", "evicted"), 1);
    assert_eq!(state(&reg, "b"), ModelState::Ready);
    assert_eq!(state(&reg, "c"), ModelState::Ready);
    assert_eq!(guard.planned(), Bytes::mib(900));
    let e = reg.acquire_blocking("huge").unwrap_err();
    assert_eq!(e.kind(), ErrorKind::OutOfMemory);
    assert!(e.to_string().contains("huge needs"), "{e}");
    assert_eq!(loads_of(&huge), 0);
    assert_eq!(
        state(&reg, "b"),
        ModelState::Ready,
        "a leased model is never evicted"
    );
    drop(held_b);
    m.avail_mib.store(4000, Ordering::SeqCst);
    drop(reg.acquire_blocking("huge").unwrap());
}

#[test]
fn memory_pressure_trims_then_unloads_idle_models() {
    let _g = konyok_memguard::pressure::test_lock();
    use konyok_memguard::PressureLevel;
    use konyok_memguard::pressure::{ManualPressure, Monitor};
    konyok_memguard::pressure::publish(PressureLevel::Normal, Duration::ZERO);
    let d = Dir::new("pressure");
    let idle = d.model("idle", 10, None, false, false);
    let busy = d.model("busy", 10, None, false, false);
    let pinned = d.model("pinned", 10, None, false, false);
    let reg = Arc::new(registry(&format!(
        "sets = [[\"idle\", \"busy\", \"pinned\"]]\n{HOST}{}{}{}",
        entry("idle", &idle, ""),
        entry("busy", &busy, ""),
        entry("pinned", &pinned, "pin = true"),
    )));
    drop(reg.acquire_blocking("idle").unwrap());
    let lease = reg.acquire_blocking("busy").unwrap();
    drop(reg.acquire_blocking("pinned").unwrap());
    let t0 = TRIMS.load(Ordering::SeqCst);
    assert!(reg.on_pressure(PressureLevel::Warn).is_empty());
    assert_eq!(TRIMS.load(Ordering::SeqCst) - t0, 3);
    let sub = reg.watch_pressure();
    let src = Arc::new(ManualPressure::default());
    let mon = Monitor::spawn(
        src.clone(),
        Duration::from_millis(5),
        Duration::from_secs(3600),
    )
    .unwrap();
    src.set(PressureLevel::Critical);
    until("the idle model is unloaded", || {
        state(&reg, "idle") == ModelState::Unloaded
    });
    assert_eq!(state(&reg, "idle"), ModelState::Unloaded);
    assert_eq!(unloads(&reg, "idle", "pressure"), 1);
    assert_eq!(state(&reg, "busy"), ModelState::Ready);
    assert_eq!(state(&reg, "pinned"), ModelState::Ready);
    src.set(PressureLevel::Normal);
    until("the pressure is over", || {
        konyok_memguard::pressure::level() == PressureLevel::Normal
    });
    drop(mon);
    konyok_memguard::pressure::unsubscribe(sub);
    drop(lease);
}

/// A machine whose freed memory shows late (Apple M-series: ~3-4 s after a 350-400 GiB unload): `ghost_mib`
/// stays in use "by the OS" until `shown_at` on the clock.
#[derive(Debug)]
struct LaggyMachine {
    avail_mib: u64,
    ghost_mib: AtomicU64,
    shown_at: Duration,
    clock: Arc<ManualClock>,
    files: Vec<PathBuf>,
}

impl konyok_memguard::SystemProbe for LaggyMachine {
    fn memory(&self) -> Result<konyok_memguard::SystemMemory> {
        let used: u64 = {
            let r = RESIDENT.lock().unwrap();
            self.files.iter().filter_map(|f| r.get(f)).sum()
        };
        let ghost = if self.clock.now() < self.shown_at {
            self.ghost_mib.load(Ordering::SeqCst)
        } else {
            0
        };
        let a = Bytes::mib(self.avail_mib)
            .saturating_sub(Bytes(used))
            .saturating_sub(Bytes::mib(ghost));
        Ok(konyok_memguard::SystemMemory {
            total: Bytes::gib(8),
            available: a,
            free: a,
            ..Default::default()
        })
    }
    fn process(&self, _pid: u32) -> Option<konyok_memguard::ProcInfo> {
        None
    }
}

/// Swap x for y on a machine that shows x's 600 MiB only `shown_at` after the start.
fn swap_on_a_late_machine(name: &str, shown_at: Duration) -> (ModelRegistry, Duration, Result<()>) {
    let _g = konyok_memguard::pressure::test_lock();
    let d = Dir::new(name);
    let x = d.model("x", 600, None, false, false);
    let y = d.model("y", 600, None, false, false);
    let clock = Arc::new(ManualClock::default());
    let machine = Arc::new(LaggyMachine {
        avail_mib: 1000,
        ghost_mib: AtomicU64::new(0),
        shown_at,
        clock: clock.clone(),
        files: vec![x.clone(), y.clone()],
    });
    let guard = konyok_memguard::MemGuard::new(guard_cfg("0"), machine.clone());
    let settings = RegistryConfig::from_toml(&format!(
        "freed_memory_wait_seconds = 2\ncoreside_default = true\nexclusive = [[\"x\", \"y\"]]\n\
         [budgets_mib]\nhost = 10000\n[reserve_mib]\nhost = 0\n{}{}",
        entry("x", &x, ""),
        entry("y", &y, ""),
    ))
    .unwrap();
    let memory = MemoryManager::with_guard(guard);
    let reg = ModelRegistry::with_clock(settings, memory, clock.clone()).unwrap();
    drop(reg.acquire_blocking("x").unwrap());
    machine.ghost_mib.store(600, Ordering::SeqCst);
    let swapped = reg.acquire_blocking("y").map(drop);
    (reg, clock.now(), swapped)
}

#[test]
fn a_swap_waits_for_the_unloaded_memory_to_show() {
    let shown_at = Duration::from_millis(1500);
    let (reg, took, swapped) = swap_on_a_late_machine("guard-swap-lag", shown_at);
    swapped.unwrap();
    assert_eq!(took, shown_at, "it goes on as soon as the memory shows");
    assert_eq!(state(&reg, "x"), ModelState::Unloaded);
    assert_eq!(unloads(&reg, "x", "swapped"), 1);
    assert_eq!(state(&reg, "y"), ModelState::Ready);
}

#[test]
fn a_swap_gives_up_when_the_memory_does_not_come_back() {
    let (reg, took, swapped) = swap_on_a_late_machine("guard-swap-lost", Duration::MAX);
    assert_eq!(swapped.unwrap_err().kind(), ErrorKind::OutOfMemory);
    assert_eq!(
        took,
        Duration::from_secs(2),
        "once, for freed_memory_wait_seconds"
    );
    assert_eq!(state(&reg, "y"), ModelState::Failed);
}

fn first_entry(toml: &str) -> konyok_runtime::registry::ModelEntry {
    RegistryConfig::from_toml(toml).unwrap().models.remove(0)
}

fn set_of(e: &konyok_runtime::registry::ModelEntry) -> serde_json::Map<String, serde_json::Value> {
    let o = e.load_options().unwrap();
    o.extra["mdf"]["set"]
        .as_object()
        .cloned()
        .unwrap_or_default()
}

#[test]
fn registry_model_keys_become_mdf_patches() {
    let e = first_entry(
        r#"
[[model]]
id = "q"
path = "/m/q.gguf"
mmproj = "/m/q-mmproj.gguf"
image_max_tokens = 1024
spec = { mode = "mtp", n_max = 4 }
mdf = { set = { "hparams.img.value" = 9 } }
[model.options]
n_ctx = 4096
[model.options.extra]
keep = "me"
"#,
    );
    let s = set_of(&e);
    assert_eq!(
        s["attach.vision.src"],
        serde_json::json!({ "path": "/m/q-mmproj.gguf" })
    );
    assert_eq!(s["attach.vision.opts.max_tokens"], serde_json::json!(1024));
    assert_eq!(s["spec.mode"], serde_json::json!("mtp"));
    assert_eq!(s["spec.n_max"], serde_json::json!(4));
    assert_eq!(s["hparams.img.value"], serde_json::json!(9));
    let o = e.load_options().unwrap();
    assert_eq!(o.n_ctx, 4096, "the other options are kept");
    assert_eq!(o.extra["keep"], serde_json::json!("me"));
}

#[test]
fn registry_mmproj_false_removes_the_attachment() {
    let s = set_of(&first_entry(
        "[[model]]\nid = \"q\"\npath = \"/m/q.gguf\"\nmmproj = false\n",
    ));
    assert_eq!(s["attach.vision"], serde_json::json!(false));
    assert!(!s.contains_key("attach.vision.src"));
}

#[test]
fn registry_first_class_keys_win_over_raw_patches() {
    let s = set_of(&first_entry(
        r#"
[[model]]
id = "q"
path = "/m/q.gguf"
spec = { mode = "ngram" }
mdf = { set = { "spec.mode" = "mtp" } }
[model.options.extra.mdf.set]
"spec.n_max" = 2
"#,
    ));
    assert_eq!(s["spec.mode"], serde_json::json!("ngram"));
    assert_eq!(
        s["spec.n_max"],
        serde_json::json!(2),
        "options.extra.mdf.set is kept"
    );
}

#[test]
fn registry_no_keys_leave_the_options_alone() {
    let e =
        first_entry("[[model]]\nid = \"q\"\npath = \"/m/q.gguf\"\n[model.options.extra]\na = 1\n");
    assert_eq!(e.load_options().unwrap(), e.options);
}

#[test]
fn registry_bad_keys_are_refused_at_config_time() {
    for bad in [
        "mmproj = true",
        "mmproj = 3",
        "image_max_tokens = 0",
        "mdf = { unset = [\"attach.vision\"] }",
        "spec = 3",
    ] {
        let t = format!("[[model]]\nid = \"q\"\npath = \"/m/q.gguf\"\n{bad}\n");
        assert!(RegistryConfig::from_toml(&t).is_err(), "{bad}");
    }
}

/// 6S01 hardening: `mmproj`, `image_max_tokens`, `spec`, `mdf` on an entry become
/// `options.extra.mdf`; a native plugin (`ModelArch::takes_mdf` false) gets `extra` without it and
/// loads even when it refuses unknown keys; its own keys are kept.
#[test]
fn a_native_plugin_that_refuses_unknown_extra_keys_loads_with_the_mdf_keys() {
    let d = Dir::new("strict");
    let p = d.strict_model("s");
    let reg = registry(&format!(
        "{HOST}{}",
        entry(
            "s",
            &p,
            "mmproj = \"/m/x-mmproj.gguf\"\nimage_max_tokens = 512\nspec = { mode = \"ngram\" }\nmdf = { set = { \"hparams.a.value\" = 1 } }\n[model.options.extra]\nkeep = \"me\"\n[model.options.extra.mdf.set]\n\"hparams.b.value\" = 2"
        )
    ));
    let lease = reg.acquire_blocking("s").unwrap();
    drop(lease);
    assert_eq!(state(&reg, "s"), ModelState::Ready);
    let e = &RegistryConfig::from_toml(&entry(
        "s",
        &p,
        "spec = { mode = \"ngram\" }\n[model.options.extra]\nkeep = 1",
    ))
    .unwrap()
    .models[0];
    let arch = konyok_graph::PreparedModel::open(&p).unwrap().arch();
    let o = konyok_runtime::registry::options_for(e, arch).unwrap();
    assert!(o.extra.get("mdf").is_none(), "{:?}", o.extra);
    assert_eq!(o.extra["keep"], serde_json::json!(1));
    assert!(
        e.load_options().unwrap().extra.get("mdf").is_some(),
        "load_options itself keeps the carrier"
    );
}
