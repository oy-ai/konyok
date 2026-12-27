// SPDX-License-Identifier: Apache-2.0

//! Memory pressure: the OS's level, a process-wide current level, listeners and a polling monitor.
//!
//! * [`PressureSource`]: where levels come from: [`OsPressure`] (macOS
//!   `kern.memorystatus_vm_pressure_level` 1/2/4 together with `kern.memorystatus_level`, the
//!   free percentage; Linux PSI `/proc/pressure/memory`), or a test's own source.
//! * [`publish`] sets the current level ([`level`]) and calls the listeners on every change, and
//!   again every `refire` while the level stays above normal (a cache dropped at WARN may have
//!   been refilled, an idle model unloaded at CRITICAL may have been loaded again).
//! * [`Monitor`]: a thread polling a source (default every 500 ms) and publishing.
//!
//! Who listens (docs/memory-guard.md): the model registry (WARN: models trim their caches;
//! CRITICAL: idle models are unloaded), the server (WARN: prompt caches are dropped and the
//! allocator pools returned; CRITICAL: new requests get 503 + `Retry-After`), and the
//! [`MemGuard`](crate::MemGuard) itself (CRITICAL: no big allocation is admitted).

use konyok_core::Result;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// How hard the OS is pressed for memory.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum PressureLevel {
    #[default]
    Normal,
    /// The OS is compressing/purging: drop what can be rebuilt (prompt caches, scratch).
    Warn,
    /// The OS is about to kill or hang: unload idle models, take no new work.
    Critical,
}

impl PressureLevel {
    fn from_u8(v: u8) -> PressureLevel {
        match v {
            0 => PressureLevel::Normal,
            1 => PressureLevel::Warn,
            _ => PressureLevel::Critical,
        }
    }

    /// From the raw OS reading: the kernel's level (1 normal, 2 warn, 4 critical) and the free
    /// percentage. Below `crit_pct` free is critical, below `warn_pct` is a warning, whatever
    /// the kernel says (the kernel's level lags on machines with a large compressor).
    pub fn from_raw(level: u32, free_pct: Option<u32>, warn_pct: u32, crit_pct: u32) -> Self {
        let by_level = match level {
            0 | 1 => PressureLevel::Normal,
            2 => PressureLevel::Warn,
            _ => PressureLevel::Critical,
        };
        let by_free = match free_pct {
            Some(p) if p < crit_pct => PressureLevel::Critical,
            Some(p) if p < warn_pct => PressureLevel::Warn,
            _ => PressureLevel::Normal,
        };
        by_level.max(by_free)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            PressureLevel::Normal => "normal",
            PressureLevel::Warn => "warn",
            PressureLevel::Critical => "critical",
        }
    }

    /// `normal` | `warn` | `critical` (also `1`/`2`/`4`, the kernel's numbers).
    pub fn parse(s: &str) -> Option<PressureLevel> {
        match s.trim().to_ascii_lowercase().as_str() {
            "normal" | "1" | "0" => Some(PressureLevel::Normal),
            "warn" | "warning" | "2" => Some(PressureLevel::Warn),
            "critical" | "crit" | "4" => Some(PressureLevel::Critical),
            _ => None,
        }
    }
}

impl fmt::Display for PressureLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Where pressure levels come from.
pub trait PressureSource: Send + Sync + fmt::Debug {
    fn level(&self) -> Result<PressureLevel>;
}

/// The OS's pressure (see the module docs). `KONYOK_MEM_PRESSURE=normal|warn|critical` pins the
/// level (testing the reactions on a real server); `KONYOK_MEM_PRESSURE_FILE=<path>` reads it from a
/// file on every poll (drills: change the level while the server runs).
#[derive(Debug, Clone, Copy)]
pub struct OsPressure {
    /// Free percentage below which it is a warning (default 0: the kernel's level decides; a
    /// 512 GB Mac with a 400 GB model resident runs at ~15 % free for hours, which is fine).
    pub warn_pct: u32,
    /// Free percentage below which it is critical whatever the kernel's level says (default 3:
    /// the kernel's level lags on machines with a large compressor).
    pub crit_pct: u32,
}

impl Default for OsPressure {
    fn default() -> Self {
        OsPressure {
            warn_pct: 0,
            crit_pct: 3,
        }
    }
}

impl PressureSource for OsPressure {
    /// A level set in the configuration wins, then the configured file holding the level, which is
    /// read on every poll (drills on a running server write `warn`, `critical` or `normal` into it).
    fn level(&self) -> Result<PressureLevel> {
        if let Some(l) = konyok_config::section::<konyok_config::fixed::Mem>()
            .pressure
            .as_deref()
            .and_then(PressureLevel::parse)
        {
            return Ok(l);
        }
        if let Some(l) = konyok_config::section::<konyok_config::fixed::Mem>()
            .pressure_file
            .as_ref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|v| PressureLevel::parse(v.trim()))
        {
            return Ok(l);
        }
        let (level, free) = crate::sys::raw_pressure()?;
        Ok(PressureLevel::from_raw(
            level,
            free,
            self.warn_pct,
            self.crit_pct,
        ))
    }
}

/// A listener: called with the new level, on the publishing thread. It must not block for long
/// (it runs on the monitor thread) and must not call [`publish`].
pub type Listener = Arc<dyn Fn(PressureLevel) + Send + Sync>;

static LEVEL: AtomicU8 = AtomicU8::new(0);
static TRIM_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Incremented every time listeners run at `Warn` or above. Caches that live on a model's own
/// thread (a native plugin's prompt-cache slots) compare it with the value they saw last at the
/// start of each request and drop what they can rebuild when it moved: no cross-thread call.
pub fn trim_epoch() -> u64 {
    TRIM_EPOCH.load(Ordering::Relaxed)
}

struct State {
    listeners: Vec<(u64, Listener)>,
    next: u64,
    last_fire: Option<Instant>,
}

static STATE: Mutex<State> = Mutex::new(State {
    listeners: Vec::new(),
    next: 0,
    last_fire: None,
});

/// The current level (as last published; `Normal` when nothing publishes).
pub fn level() -> PressureLevel {
    PressureLevel::from_u8(LEVEL.load(Ordering::Relaxed))
}

/// Subscribe to level changes; the id unsubscribes ([`unsubscribe`]).
pub fn subscribe(f: Listener) -> u64 {
    let mut s = STATE.lock().unwrap_or_else(|p| p.into_inner());
    s.next += 1;
    let id = s.next;
    s.listeners.push((id, f));
    id
}

pub fn unsubscribe(id: u64) {
    let mut s = STATE.lock().unwrap_or_else(|p| p.into_inner());
    s.listeners.retain(|(i, _)| *i != id);
}

/// Set the current level; listeners run when it changed, or when it stays above normal and the
/// last call is `refire` ago. Returns whether they ran.
pub fn publish(new: PressureLevel, refire: Duration) -> bool {
    let old = PressureLevel::from_u8(LEVEL.swap(new as u8, Ordering::Relaxed));
    let listeners: Vec<Listener> = {
        let mut s = STATE.lock().unwrap_or_else(|p| p.into_inner());
        let due = new > PressureLevel::Normal && s.last_fire.is_none_or(|t| t.elapsed() >= refire);
        if old == new && !due {
            return false;
        }
        s.last_fire = (new > PressureLevel::Normal).then(Instant::now);
        s.listeners.iter().map(|(_, l)| l.clone()).collect()
    };
    if old != new {
        match new {
            PressureLevel::Normal => tracing::info!(from = %old, "memory pressure back to normal"),
            PressureLevel::Warn => tracing::warn!(from = %old, "memory pressure: warn"),
            PressureLevel::Critical => tracing::error!(from = %old, "memory pressure: CRITICAL"),
        }
    }
    if new > PressureLevel::Normal {
        TRIM_EPOCH.fetch_add(1, Ordering::Relaxed);
    }
    for l in listeners {
        l(new);
    }
    true
}

/// A polling monitor thread; stopped on drop.
#[derive(Debug)]
pub struct Monitor {
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Monitor {
    /// Poll `source` every `every`, publishing each reading (listeners re-run every `refire`
    /// while the level is above normal). A failing source is logged once and read as normal.
    ///
    /// The thread sleeps in small steps, so a drop does not wait a whole period.
    pub fn spawn(
        source: Arc<dyn PressureSource>,
        every: Duration,
        refire: Duration,
    ) -> Result<Monitor> {
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let thread = std::thread::Builder::new()
            .name("konyok-mem-pressure".into())
            .spawn(move || {
                let mut warned = false;
                while !flag.load(Ordering::Relaxed) {
                    let l = match source.level() {
                        Ok(l) => l,
                        Err(e) => {
                            if !warned {
                                tracing::warn!(%e, "memory pressure source failed; assuming normal");
                                warned = true;
                            }
                            PressureLevel::Normal
                        }
                    };
                    publish(l, refire);
                    let until = Instant::now() + every;
                    while !flag.load(Ordering::Relaxed) && Instant::now() < until {
                        std::thread::sleep(Duration::from_millis(20).min(every));
                    }
                }
            })
            .map_err(|e| konyok_core::Error::io("spawn memory pressure monitor", e))?;
        Ok(Monitor {
            stop,
            thread: Some(thread),
        })
    }
}

impl Drop for Monitor {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// A source a test drives.
#[derive(Debug, Default)]
pub struct ManualPressure(AtomicU8);

impl ManualPressure {
    pub fn set(&self, l: PressureLevel) {
        self.0.store(l as u8, Ordering::Relaxed);
    }
}

impl PressureSource for ManualPressure {
    fn level(&self) -> Result<PressureLevel> {
        Ok(PressureLevel::from_u8(self.0.load(Ordering::Relaxed)))
    }
}

/// Serialises the tests (here and in other crates) that publish process-wide levels.
pub fn test_lock() -> std::sync::MutexGuard<'static, ()> {
    static L: Mutex<()> = Mutex::new(());
    L.lock().unwrap_or_else(|p| p.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn raw_readings_map_to_levels() {
        let f = |l, p| PressureLevel::from_raw(l, p, 10, 4);
        assert_eq!(f(1, Some(80)), PressureLevel::Normal);
        assert_eq!(f(2, Some(80)), PressureLevel::Warn);
        assert_eq!(f(4, Some(80)), PressureLevel::Critical);
        assert_eq!(f(1, Some(8)), PressureLevel::Warn);
        assert_eq!(f(1, Some(3)), PressureLevel::Critical);
        assert_eq!(f(2, None), PressureLevel::Warn);
        assert_eq!(
            PressureLevel::parse("CRITICAL"),
            Some(PressureLevel::Critical)
        );
        assert_eq!(PressureLevel::parse("2"), Some(PressureLevel::Warn));
        assert_eq!(PressureLevel::parse("x"), None);
    }

    #[test]
    fn listeners_fire_on_changes_and_refire_while_pressed() {
        let _g = test_lock();
        publish(PressureLevel::Normal, Duration::ZERO);
        let seen = Arc::new(Mutex::new(Vec::new()));
        let s = seen.clone();
        let id = subscribe(Arc::new(move |l| s.lock().unwrap().push(l)));
        let long = Duration::from_secs(3600);
        assert!(!publish(PressureLevel::Normal, long));
        let e0 = trim_epoch();
        assert!(publish(PressureLevel::Warn, long));
        assert_eq!(trim_epoch(), e0 + 1);
        assert!(
            !publish(PressureLevel::Warn, long),
            "no refire before the period"
        );
        assert!(publish(PressureLevel::Warn, Duration::ZERO), "refire");
        assert!(publish(PressureLevel::Critical, long));
        assert_eq!(level(), PressureLevel::Critical);
        assert!(publish(PressureLevel::Normal, long));
        unsubscribe(id);
        assert!(publish(PressureLevel::Warn, long));
        publish(PressureLevel::Normal, long);
        assert_eq!(
            *seen.lock().unwrap(),
            vec![
                PressureLevel::Warn,
                PressureLevel::Warn,
                PressureLevel::Critical,
                PressureLevel::Normal
            ]
        );
    }

    #[test]
    fn the_monitor_polls_an_injected_source() {
        let _g = test_lock();
        publish(PressureLevel::Normal, Duration::ZERO);
        let src = Arc::new(ManualPressure::default());
        let crit = Arc::new(AtomicUsize::new(0));
        let c = crit.clone();
        let id = subscribe(Arc::new(move |l| {
            if l == PressureLevel::Critical {
                c.fetch_add(1, Ordering::SeqCst);
            }
        }));
        let m = Monitor::spawn(
            src.clone(),
            Duration::from_millis(5),
            Duration::from_secs(3600),
        )
        .unwrap();
        src.set(PressureLevel::Critical);
        let t0 = Instant::now();
        while crit.load(Ordering::SeqCst) == 0 && t0.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(level(), PressureLevel::Critical);
        src.set(PressureLevel::Normal);
        while level() != PressureLevel::Normal && t0.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(5));
        }
        drop(m);
        unsubscribe(id);
        assert_eq!(crit.load(Ordering::SeqCst), 1);
        assert_eq!(level(), PressureLevel::Normal);
    }
}
