// SPDX-License-Identifier: Apache-2.0

//! Cold-cache autotuning: rank a kernel's configurations the way `konyok-bench` measures them.
//!
//! CubeCL's autotuner times every candidate on the same buffers, back to back: a decode weight
//! of a few MiB then stays in the system-level cache (SLC / L2) between the candidate's runs, and
//! the ranking favours shapes that are fast on cache-resident data. A decode reads each weight
//! once per token, from DRAM, and the bench cycles cold copies to measure exactly that. On the M6
//! the two rankings disagree: on q8_0 attn_k (1024×4096, 4.25 MiB) CubeCL picked a 38.8 µs shape
//! while the cold-measured best ran at 34.0 µs.
//!
//! [`ColdTuner::pick`] makes device copies of the weight up to a working set larger than the SLC
//! (`KONYOK_TUNE_COLD_MB`, default 256 MiB, at most 64 copies), runs every candidate once (pipeline
//! compile, validity), then times `max(KONYOK_TUNE_REPS, copies)` runs of each one cycling over the
//! copies, as `konyok-bench` cycles its cold copies, so the weight comes from DRAM. Runs are timed by
//! device timestamps (`konyok_backend::stamps`, Metal / Vulkan); where the runtime has no stamps, by a
//! CubeCL profile window (device events on CUDA) around each run, behind a read-only pass over
//! `KONYOK_TUNE_FLUSH_MB` (default 64 MiB) that keeps the device busy while the window is enqueued
//! (back-to-back runs of a 10 µs kernel measure the host's launch path, not the kernel) and evicts
//! the weight from the cache, so this path makes no cold copies (less memory: the copies of a
//! 256 MiB working set left the pool too fragmented for a later 324 MiB prefill allocation on a
//! 24 GB card shared with another server); by host time around a sync where neither works. (A pass over a scratch buffer before each run does not work: on
//! Apple GPUs its write-back drains into the next dispatch's stamped interval.) With stamps,
//! ~30 ms of the first candidate run untimed first (the GPU clocks ramp up over the first
//! milliseconds; without it the first candidates timed up to 3x slow), the copy index keeps
//! rotating across candidates, and the four lowest medians are re-timed in three interleaved
//! rounds (each keeps its best round; one pass picked configurations up to 15% off). The candidate
//! with the lowest median wins, and the winner is cached per (device, kernel, shape key) for the
//! life of the process.
//!
//! **On disk** (`KONYOK_TUNE_CACHE`): unset = process-only, except in `konyok serve`, which sets
//! `1` (`konyok_server::config::engine_defaults`). `1` = the directory `$HOME/.cache/konyok/tune`, any other value = that directory.
//! On Windows `1` is `%LOCALAPPDATA%\konyok\tune`, or `%USERPROFILE%\.cache\konyok\tune` with no `LOCALAPPDATA`;
//! with neither set the results are not kept and the start prints why. One JSON file per device
//! (`<device>.json`, the device's debug name plus a hash of its hardware properties), entries
//! keyed `kernel | version | m<method> | shape key`, the value the winner's display name (not its index:
//! candidate lists change). `version` is the caller's (crate version plus a hash of the kernel's
//! source, [`src_version`]), so an entry from other kernel code is ignored. Writes merge with
//! what is on disk and replace the file atomically (temp file + rename). A disk entry whose name
//! is no longer a candidate is ignored and re-tuned, and so is one measured under another macOS
//! release (`system`; the GPU driver is part of it). Every candidate is ranked by its time relative
//! to a reference candidate timed next to it ([`relative`]), because the device's clock and other
//! programs change during a tuning. Where the reference's own time varied by more than a factor of 3
//! ([`steady`]), the shape is tuned once more at the next start.
//!
//! **A candidate never hangs a device twice.** The validation pass runs and syncs one candidate
//! at a time, and before each candidate's launch the entry gets an in-progress marker (`tuning`:
//! the candidate's name, `pid`). The winner's write clears it. A marker whose process is gone
//! means that process never came back from that candidate: a GPU hang ends in a kill, and an
//! ordinary exit waits for the running candidate (`konyok_backend::trials`). The next process
//! moves the name to the entry's `bad` list and never runs it again (the device stall itself
//! shows in `/health`, `konyok_backend::probe`). Process-only tuning (no disk) has no markers.
//!
//! The stamps are process-wide: do not tune while another stamped window is open (the bench's
//! warm-up runs outside its windows, so the first call tunes there).
//!
//! **Exact numerics** (`numerics = "exact"`, [`exact`]) are promised bit-identical run to run, but
//! the ranking reorders under load and some knobs change an output's summation order (a GEMV's
//! lanes per block and K split). The kernels then hand the tuner only the candidates that sum in
//! their pinned order ([`order_pinned`]): the pick still varies the order-neutral knobs (rows per
//! plane, row groups per cube) and so the speed, never the bits. Exact winners are kept under their
//! own disk keys (`m<method>x`), apart from the default mode's.

use konyok_backend::burn_cubecl::tensor::CubeTensor;
use konyok_backend::cubecl;
use konyok_backend::kernel_output;
use konyok_backend::trials::{TRIALS, Trials};
use konyok_core::{Error, Result};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;

use cubecl::prelude::*;

/// `dst = src` (32-bit words, grid-stride).
#[cube(launch_unchecked)]
fn konyok_tune_copy(src: &Tensor<i32>, dst: &mut Tensor<i32>) {
    let total = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = dst.len();
    let mut i = ABSOLUTE_POS_X as usize;
    while i < n {
        dst[i] = src[i];
        i += total;
    }
}

/// Read every word of `src` (grid-stride) and write `dst[0]` only on an impossible sum: a
/// read-only pass that keeps the device busy (and evicts the weights from the cache) while the
/// host enqueues a timed run, with no dirty lines to write back into it.
#[cube(launch_unchecked)]
fn konyok_tune_flush(src: &Tensor<i32>, dst: &mut Tensor<i32>) {
    let total = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = src.len();
    let mut i = ABSOLUTE_POS_X as usize;
    let mut acc = 0i32;
    while i < n {
        acc ^= src[i];
        i += total;
    }
    if acc == 0x7eadbeef {
        dst[0] = acc;
    }
}

/// Revision of the measurement method, part of every disk entry's key (a change re-tunes).
const METHOD: u32 = 4;

/// FNV-1a of `bytes` (const: hash a kernel's source with `include_str!`).
pub const fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    h
}

/// A tuning-cache version string: the crate version and the hash of the kernel source, e.g.
/// `src_version(env!("CARGO_PKG_VERSION"), include_str!("universal.rs"))`.
pub fn src_version(crate_version: &str, src: &str) -> String {
    src_version_hashed(crate_version, fnv1a(src.as_bytes()))
}

/// [`src_version`] from a hash computed at compile time, so the source text is NOT linked into the
/// binary (release archives ship no sources; `tools/release/leak-gate.sh` fails on them):
/// `const SRC: u64 = fnv1a(include_bytes!("universal.rs"));` then
/// `src_version_hashed(env!("CARGO_PKG_VERSION"), SRC)`. Same string as `src_version` for the same
/// bytes, so existing tuner caches stay valid.
pub fn src_version_hashed(crate_version: &str, src_fnv1a: u64) -> String {
    format!("{crate_version}+{src_fnv1a:016x}")
}

/// Whether exact numerics are on (`numerics = "exact"`, env `KONYOK__NUMERICS=exact`): see the
/// module docs.
pub fn exact() -> bool {
    konyok_config::section::<konyok_config::fixed::Numerics>().numerics == "exact"
}

/// The candidates a tuner may rank. Under [`exact`] numerics only those whose `order` (the knobs
/// that change the summation order of an output) equals `pinned`'s, so the pick cannot change the
/// bits; where none does, those of the first candidate's order. Otherwise all of them.
pub fn order_pinned<C, K: PartialEq>(
    candidates: Vec<C>,
    pinned: &C,
    order: impl Fn(&C) -> K,
) -> Vec<C> {
    if exact() {
        same_order(candidates, pinned, order)
    } else {
        candidates
    }
}

/// The candidates of `pinned`'s order, else of the first candidate's order (see [`order_pinned`]).
fn same_order<C, K: PartialEq>(candidates: Vec<C>, pinned: &C, order: impl Fn(&C) -> K) -> Vec<C> {
    let wanted = order(pinned);
    let key = if candidates.iter().any(|c| order(c) == wanted) {
        wanted
    } else if let Some(first) = candidates.first() {
        order(first)
    } else {
        return candidates;
    };
    candidates.into_iter().filter(|c| order(c) == key).collect()
}

/// A device copy of the word tensor `w` (i32).
fn copy_words(w: &CubeTensor) -> CubeTensor {
    let dst = kernel_output(
        w.client.clone(),
        w.device.clone(),
        w.meta.shape().clone(),
        burn::tensor::DType::I32,
    );
    // SAFETY: src and dst have the same number of elements (dst was allocated with src's shape,
    unsafe {
        konyok_tune_copy::launch_unchecked(
            &w.client,
            CubeCount::Static(1024, 1, 1),
            CubeDim::new_1d(256),
            w.clone().into_tensor_arg(),
            dst.clone().into_tensor_arg(),
        );
    }
    dst
}

fn sync(client: &cubecl::client::Client) {
    let _ = cubecl::future::block_on(client.sync());
}

/// The cache directory (`KONYOK_TUNE_CACHE`), or `None` (process-only).
fn cache_dir() -> Option<PathBuf> {
    static DIR: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    DIR.get_or_init(|| {
        let v = konyok_config::section::<konyok_config::fixed::Tune>()
            .cache
            .as_deref()?;
        match dir_from(Some(v), cfg!(windows), konyok_config::foreign) {
            Ok(dir) => dir,
            Err(message) => {
                eprintln!("konyok-kernel tune: {message}");
                None
            }
        }
    })
    .clone()
}

/// The folder `value` asks for: `None`, `""` and `"0"` ask for none, any other value is that
/// folder, and `"1"` asks for the system's cache folder — on Windows `LOCALAPPDATA`, then
/// `USERPROFILE`, elsewhere `HOME` — read through `get`, where an empty value counts as not set.
/// The error names the variables `"1"` looked for and says the tuning results are not kept.
fn dir_from(
    value: Option<&str>,
    windows: bool,
    get: impl Fn(&str) -> Option<String>,
) -> std::result::Result<Option<PathBuf>, String> {
    let Some(value) = value.filter(|v| !v.is_empty() && *v != "0") else {
        return Ok(None);
    };
    if value != "1" {
        return Ok(Some(PathBuf::from(value)));
    }
    let set = |name: &str| get(name).filter(|value| !value.is_empty());
    if windows {
        if let Some(local) = set("LOCALAPPDATA") {
            return Ok(Some(PathBuf::from(local).join("konyok/tune")));
        }
        if let Some(profile) = set("USERPROFILE") {
            return Ok(Some(PathBuf::from(profile).join(".cache/konyok/tune")));
        }
        return Err(
            "KONYOK_TUNE_CACHE=1, but neither LOCALAPPDATA nor USERPROFILE is set, so tuning results are not kept; KONYOK_TUNE_CACHE can also be a folder"
                .into(),
        );
    }
    match set("HOME") {
        Some(home) => Ok(Some(PathBuf::from(home).join(".cache/konyok/tune"))),
        None => Err(
            "KONYOK_TUNE_CACHE=1, but HOME is not set, so tuning results are not kept; KONYOK_TUNE_CACHE can also be a folder"
                .into(),
        ),
    }
}

/// The device's file stem: its debug name and a hash of its hardware properties.
fn device_id(t: &CubeTensor) -> String {
    let props = format!("{:?}", t.client.properties().hardware);
    let name: String = format!("{:?}", t.device)
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    format!(
        "{}-{:08x}",
        name.trim_matches('_'),
        fnv1a(props.as_bytes()) as u32
    )
}

/// The disk file of `device` (lazy-loaded, merged on write); one lock for every tuner.
struct Disk {
    /// device id → (file entries: "kernel|version|key" → winner)
    files: HashMap<String, HashMap<String, Stored>>,
}

/// A winner on disk: its name, its median in µs, whether nothing else held the device during its
/// tuning ([`steady`]), and how many tunings the entry has seen.
#[derive(Debug, Clone, PartialEq)]
struct Stored {
    pick: String,
    us: Option<f64>,
    steady: bool,
    tunings: u64,
}

impl Stored {
    /// Whether the shape is worth another tuning: something else held the device during the last one,
    /// and there were fewer than [`TUNINGS`].
    fn doubtful(&self) -> bool {
        self.tunings < TUNINGS && !self.steady
    }
}

/// Tunings of one shape at most, so that a device which is always busy does not delay every start.
const TUNINGS: u64 = 2;

/// The winner in entry `v`, unless it was measured under another system than `now`. An entry
/// that names no system is taken.
fn stored(v: &serde_json::Value, now: Option<&str>) -> Option<Stored> {
    let then = v.get("system").and_then(|s| s.as_str());
    if then.is_some() && now.is_some() && then != now {
        return None;
    }
    Some(Stored {
        pick: v.get("pick")?.as_str()?.to_string(),
        us: v.get("us").and_then(|u| u.as_f64()),
        steady: v.get("steady").and_then(|s| s.as_bool()).unwrap_or(true),
        tunings: v.get("tunings").and_then(|t| t.as_u64()).unwrap_or(1),
    })
}

/// Whether the winner of `entry` was measured under another driver than `driver` now: true only
/// when the entry names a `driver`, the current one is known, and they differ. An entry without
/// the field is never stale, so the fixed files under `tools/gates/tune` (which name none) stay
/// valid; a result of another driver is measured again instead of kept.
fn stale(entry: &serde_json::Value, driver: Option<&str>) -> bool {
    match (entry.get("driver").and_then(|d| d.as_str()), driver) {
        (Some(then), Some(now)) => then != now,
        _ => false,
    }
}

/// Candidates timed between two runs of the reference, see [`steady`].
const STRIDE: usize = 8;

/// Whether nothing but the device's own clock changed during a tuning: `times` are those of one
/// candidate, the reference, taken between the others. The clock alone changes them by a factor
/// of 2, which [`relative`] takes out; by more than 3, another program held the device.
fn steady(times: &[f64]) -> bool {
    let low = times.iter().copied().fold(f64::INFINITY, f64::min);
    let high = times.iter().copied().fold(0.0, f64::max);
    high <= low * 3.0
}

/// The time of the `n`th candidate as a multiple of the reference's around it (`times`, one every
/// [`STRIDE`] candidates and one at the end), so that a device that turns slower or faster during
/// the tuning slows no candidate against another.
fn relative(time: f64, n: usize, times: &[f64]) -> f64 {
    let before = times[n / STRIDE];
    let after = times.get(n / STRIDE + 1).copied().unwrap_or(before);
    2.0 * time / (before + after)
}

static DISK: Mutex<Option<Disk>> = Mutex::new(None);

fn read_file(path: &std::path::Path, driver: Option<&str>) -> HashMap<String, Stored> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return HashMap::new();
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
        return HashMap::new();
    };
    if v.get("format").and_then(|f| f.as_u64()) != Some(1) {
        return HashMap::new();
    }
    v.get("entries")
        .and_then(|e| e.as_object())
        .map(|m| {
            let now = konyok_backend::system_release();
            m.iter()
                .filter_map(|(k, v)| {
                    if stale(v, driver) {
                        return None;
                    }
                    Some((k.clone(), stored(v, now.as_deref())?))
                })
                .collect()
        })
        .unwrap_or_default()
}

fn disk_get(dev: &str, entry: &str, driver: Option<&str>) -> Option<Stored> {
    let dir = cache_dir()?;
    let mut g = DISK.lock().unwrap_or_else(|e| e.into_inner());
    let d = g.get_or_insert_with(|| Disk {
        files: HashMap::new(),
    });
    let f = d.files.entry(dev.to_string()).or_insert_with(|| {
        read_file(&dir.join(format!("{dev}.json")), driver)
    });
    f.get(entry).cloned()
}

/// Record `entry → winner` and rewrite the file atomically,
/// merged with what another process may have written meanwhile. Errors are reported, not fatal.
/// The entry's list of candidates that hung (`bad`, see [`ColdTuner::pick`]) is kept; its
/// in-progress marker is cleared.
fn disk_put(dev: &str, entry: &str, winner: &Stored, driver: Option<&str>) {
    disk_edit(dev, entry, driver, |old| {
        let us = winner.us.map(|us| (us * 100.0).round() / 100.0);
        let mut v = serde_json::json!({
            "pick": winner.pick, "us": us, "steady": winner.steady, "tunings": winner.tunings,
        });
        if let Some(system) = konyok_backend::system_release() {
            v["system"] = serde_json::json!(system);
        }
        if let Some(driver) = driver {
            v["driver"] = serde_json::json!(driver);
        }
        if let Some(bad) = old.and_then(|o| o.get("bad")).filter(|b| b.is_array()) {
            v["bad"] = bad.clone();
        }
        Some(v)
    });
}

/// Rewrite `entry` of `dev`'s file as `f(current)` (`None`: remove it), atomically (temp file +
/// rename), merged with what another process wrote meanwhile; the in-memory picks follow.
fn disk_edit(
    dev: &str,
    entry: &str,
    driver: Option<&str>,
    f: impl FnOnce(Option<&serde_json::Value>) -> Option<serde_json::Value>,
) {
    if let Some(dir) = cache_dir() {
        disk_edit_in(&dir, dev, entry, driver, f);
    }
}

fn disk_edit_in(
    dir: &std::path::Path,
    dev: &str,
    entry: &str,
    driver: Option<&str>,
    f: impl FnOnce(Option<&serde_json::Value>) -> Option<serde_json::Value>,
) {
    let mut g = DISK.lock().unwrap_or_else(|e| e.into_inner());
    let d = g.get_or_insert_with(|| Disk {
        files: HashMap::new(),
    });
    let path = dir.join(format!("{dev}.json"));
    let r = (|| -> std::io::Result<()> {
        std::fs::create_dir_all(dir)?;
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let mut root = serde_json::from_str::<serde_json::Value>(&text)
            .ok()
            .filter(|v| v.get("format").and_then(|f| f.as_u64()) == Some(1))
            .unwrap_or_else(|| serde_json::json!({ "format": 1, "entries": {} }));
        let entries = root
            .get_mut("entries")
            .and_then(|e| e.as_object_mut())
            .ok_or_else(|| std::io::Error::other("entries"))?;
        match f(entries.get(entry)) {
            Some(v) => {
                entries.insert(entry.to_string(), v);
            }
            None => {
                entries.remove(entry);
            }
        }
        let f = d.files.entry(dev.to_string()).or_default();
        f.clear();
        let now = konyok_backend::system_release();
        for (k, v) in entries.iter() {
            if stale(v, driver) {
                continue;
            }
            if let Some(winner) = stored(v, now.as_deref()) {
                f.insert(k.clone(), winner);
            }
        }
        let body = serde_json::to_string_pretty(&root).map_err(std::io::Error::other)?;
        let tmp = dir.join(format!(".{dev}.json.{}.tmp", std::process::id()));
        std::fs::write(&tmp, body)?;
        std::fs::rename(&tmp, &path)?;
        Ok(())
    })();
    if let Err(e) = r {
        eprintln!("konyok-kernel tune: cannot write {}: {e}", path.display());
    }
}

/// `entry` of `dev`'s file as it is on disk now (markers included).
fn disk_raw(dir: &std::path::Path, dev: &str, entry: &str) -> Option<serde_json::Value> {
    let text = std::fs::read_to_string(dir.join(format!("{dev}.json"))).ok()?;
    let root = serde_json::from_str::<serde_json::Value>(&text).ok()?;
    root.get("entries")?.get(entry).cloned()
}

/// The candidates of `entry` that must not run again: its `bad` list, plus the candidate an
/// in-progress marker names when the process that wrote it is gone (it died or was killed while
/// that candidate ran: a device hang ends that way). The marker is turned into a `bad` entry.
fn disk_bad(dev: &str, entry: &str) -> Vec<String> {
    cache_dir().map_or_else(Vec::new, |dir| disk_bad_in(&dir, dev, entry))
}

fn disk_bad_in(dir: &std::path::Path, dev: &str, entry: &str) -> Vec<String> {
    let Some(v) = disk_raw(dir, dev, entry) else {
        return Vec::new();
    };
    let mut bad: Vec<String> = v
        .get("bad")
        .and_then(|b| b.as_array())
        .map(|b| {
            b.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let stale = v.get("tuning").and_then(|t| t.as_str()).filter(|_| {
        v.get("pid").and_then(|p| p.as_u64()).is_none_or(|p| {
            p != u64::from(std::process::id()) && !konyok_backend::probe::pid_alive(p)
        })
    });
    if let Some(name) = stale {
        if !bad.iter().any(|b| b == name) {
            bad.push(name.to_string());
        }
        let keep = bad.clone();
        disk_edit_in(dir, dev, entry, None, move |old| {
            let mut v = old.cloned().unwrap_or_else(|| serde_json::json!({}));
            if let Some(o) = v.as_object_mut() {
                o.remove("tuning");
                o.remove("pid");
            }
            v["bad"] = serde_json::json!(keep);
            Some(v)
        });
    }
    bad
}

/// The line a start prints for an entry that carries a ban: the candidates that must not run,
/// the reason they are banned and how to lift the ban. `None` when nothing is banned.
fn ban_line(path: &std::path::Path, entry: &str, bad: &[String]) -> Option<String> {
    if bad.is_empty() {
        return None;
    }
    Some(format!(
        "konyok-kernel tune: {entry}: {} must not run: an earlier process ended without \
         coming back from them (the device hung, or the process was killed). To lift the ban, \
         stop konyok, then delete the bad list of this entry in {}, or the whole file",
        bad.join(", "),
        path.display()
    ))
}

/// Runs candidate `name` of `entry` with `f`, which must sync, behind a marker on disk: if the
/// process never comes back from it, the next one skips that candidate ([`disk_bad`]). `None`
/// when the process is ending ([`Trials::close`]): it measures nothing any more, and
/// [`ColdTuner::pick`] takes the first candidate that runs. The marker is gone before the trial ends, so
/// whoever waits for the trial leaves none behind.
fn marked<R>(
    trials: &Trials,
    dir: Option<&std::path::Path>,
    dev: &str,
    entry: &str,
    name: &str,
    f: impl FnOnce() -> R,
) -> Option<R> {
    let _trial = trials.begin()?;
    if let Some(dir) = dir {
        disk_mark_in(dir, dev, entry, Some(name));
    }
    let r = f();
    if let Some(dir) = dir {
        disk_mark_in(dir, dev, entry, None);
    }
    Some(r)
}

/// Says once per process that a long tuning starts, when its results are kept.
fn announce() {
    static SAID: std::sync::Once = std::sync::Once::new();
    if cache_dir().is_some() {
        SAID.call_once(|| {
            eprintln!(
                "konyok: testing which GPU kernels are fastest for this model. This happens once \
                 per model and can take a minute."
            );
        });
    }
}

fn disk_mark_in(dir: &std::path::Path, dev: &str, entry: &str, name: Option<&str>) {
    disk_edit_in(dir, dev, entry, None, |old| {
        let mut v = old.cloned().unwrap_or_else(|| serde_json::json!({}));
        let o = v.as_object_mut()?;
        match name {
            Some(n) => {
                o.insert("tuning".into(), serde_json::json!(n));
                o.insert("pid".into(), serde_json::json!(std::process::id()));
            }
            None => {
                o.remove("tuning");
                o.remove("pid");
            }
        }
        if o.is_empty() { None } else { Some(v) }
    });
}

/// Compile and validate every candidate of `entry` but the ones `bad` names (what [`disk_bad`]
/// reads for it): the indices that ran. Each launch is synced on its own behind an
/// in-progress marker on disk, so a candidate that hangs the device is named there and skipped
/// by the next process (the hang itself shows as a device stall, `konyok_backend::probe`). While
/// the process is ending ([`Trials::stopping`]) it stops after the first candidate that ran.
fn validate<C: std::fmt::Display>(
    dev: &str,
    entry: &str,
    bad: &[String],
    candidates: &[C],
    weights: &CubeTensor,
    run: &dyn Fn(&C, &CubeTensor) -> Result<()>,
) -> Vec<usize> {
    let mut ok = Vec::new();
    for (i, c) in candidates.iter().enumerate() {
        let name = c.to_string();
        if bad.contains(&name) {
            continue;
        }
        let r = marked(&TRIALS, cache_dir().as_deref(), dev, entry, &name, || {
            let r = run(c, weights);
            sync(&weights.client);
            r
        });
        match r {
            Some(Ok(())) => {
                ok.push(i);
                if TRIALS.stopping() {
                    break;
                }
            }
            Some(Err(_)) => {}
            None => break,
        }
    }
    ok
}

/// How [`ColdTuner::pick`] ranks on a thread ([`with_ranking`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ranking {
    /// Timed cold: the module docs. The only one outside tests, and the one for a test of the tuning.
    Cold,
    /// The first candidate that runs, nothing timed and nothing remembered: for a test of the
    /// kernel's outputs, where every candidate is right and the winner of a timing beside other
    /// tests would be arbitrary.
    First,
}

thread_local! {
    static RANKING: std::cell::Cell<Ranking> = const { std::cell::Cell::new(Ranking::Cold) };
}

/// Runs `f` with this thread's tunings ranked by `ranking` (tests).
pub fn with_ranking<Output>(ranking: Ranking, f: impl FnOnce() -> Output) -> Output {
    struct Restore(Ranking);
    impl Drop for Restore {
        fn drop(&mut self) {
            RANKING.set(self.0);
        }
    }
    let _restore = Restore(RANKING.replace(ranking));
    f()
}

/// How a tuning times its candidates: see the module docs.
struct Timing<'a, C> {
    client: &'a cubecl::client::Client,
    /// The weight and its cold copies.
    copies: Vec<CubeTensor>,
    /// Runs of the kernel, over all candidates: the copy rotates across calls too, so that no
    /// candidate starts on one the previous one left in the cache.
    next: std::cell::Cell<usize>,
    reps: usize,
    /// Whether this build has device timestamps.
    stamped: bool,
    /// Source and destination of the pass that evicts the weight where there are no timestamps.
    flush: Option<(CubeTensor, CubeTensor)>,
    run: &'a dyn Fn(&C, &CubeTensor) -> Result<()>,
}

impl<'a, C> Timing<'a, C> {
    /// With timestamps the weight is copied up to `tune.cold_mb`. Without them the flush pass of
    /// `tune.flush_mb` (0 = off) evicts it, so no copies are made, and one run is timed per
    /// window: more of them, for a stable median.
    fn new(
        weights: &'a CubeTensor,
        weight_bytes: usize,
        run: &'a dyn Fn(&C, &CubeTensor) -> Result<()>,
    ) -> Timing<'a, C> {
        let client = &weights.client;
        let stamped = konyok_backend::stamps::begin() && {
            let _ = konyok_backend::stamps::end_client(client);
            true
        };
        let tune = konyok_config::section::<konyok_config::fixed::Tune>();
        let flush_words = if stamped {
            0
        } else {
            ((tune.flush_mb as usize) << 20) / 4
        };
        let (cold_mb, auto) = if flush_words > 0 {
            (0, 15)
        } else {
            (tune.cold_mb as usize, 5)
        };
        let n = ((cold_mb << 20).div_ceil(weight_bytes.max(1))).clamp(1, 64);
        let mut copies = vec![weights.clone()];
        copies.extend((1..n).map(|_| copy_words(weights)));
        let reps = match tune.reps {
            0 => auto,
            r => r as usize,
        };
        let words = |count: usize| {
            kernel_output(
                client.clone(),
                weights.device.clone(),
                [count].into(),
                burn::tensor::DType::I32,
            )
        };
        Timing {
            client,
            copies,
            next: std::cell::Cell::new(0),
            reps: reps.max(n).min(240),
            stamped,
            flush: (flush_words > 0).then(|| (words(flush_words), words(1))),
            run,
        }
    }

    /// Launches `c` once on the next copy.
    fn launch(&self, c: &C) {
        let i = self.next.get();
        self.next.set(i + 1);
        let _ = (self.run)(c, &self.copies[i % self.copies.len()]);
    }

    /// Runs `c` for 30 ms where the device stamps (Metal / Vulkan): the GPU clocks ramp over the
    /// first few milliseconds of work, which made the first candidates time slow and the pick
    /// depend on candidate order.
    fn ramp(&self, c: &C) {
        let warm = Instant::now();
        while self.stamped && warm.elapsed().as_millis() < 30 {
            for r in 0..self.reps {
                let _ = (self.run)(c, &self.copies[r % self.copies.len()]);
            }
            sync(self.client);
        }
    }

    /// The median time of one launch of `c`, in ns.
    fn median(&self, c: &C) -> f64 {
        let mut times = self.stamps(c);
        if times.is_empty() {
            times = self.windows(c);
        }
        if times.is_empty() {
            times = self.host(c);
        }
        times.sort_by(f64::total_cmp);
        times[times.len() / 2]
    }

    /// Device timestamps; empty where there are none. The runtime encodes queued launches lazily,
    /// so they are flushed while stamping is on.
    fn stamps(&self, c: &C) -> Vec<f64> {
        if !konyok_backend::stamps::begin() {
            return Vec::new();
        }
        for _ in 0..self.reps {
            self.launch(c);
        }
        sync(self.client);
        konyok_backend::stamps::end_client(self.client)
            .stamps
            .iter()
            .filter(|s| s.start_ns > 0.0 && s.end_ns >= s.start_ns)
            .map(|s| s.end_ns - s.start_ns)
            .collect()
    }

    /// A profile window (device events on CUDA) around each run, behind a read-only flush pass
    /// that keeps the device busy while the window is enqueued (else a short kernel's window
    /// measures the host's launch path). Empty without a flush pass or when a window fails.
    fn windows(&self, c: &C) -> Vec<f64> {
        let Some((src, dst)) = &self.flush else {
            return Vec::new();
        };
        let mut pending = Vec::with_capacity(self.reps);
        for _ in 0..self.reps {
            // SAFETY: grid-stride reads below src.len(); one write to dst[0] (1 element).
            unsafe {
                konyok_tune_flush::launch_unchecked(
                    &src.client,
                    CubeCount::Static(1024, 1, 1),
                    CubeDim::new_1d(256),
                    src.clone().into_tensor_arg(),
                    dst.clone().into_tensor_arg(),
                );
            }
            let Ok(window) = self.client.profile_start() else {
                break;
            };
            self.launch(c);
            let Ok(duration) = self.client.profile_end(window) else {
                break;
            };
            pending.push(duration);
        }
        let times: Vec<f64> = pending
            .into_iter()
            .filter_map(|d| cubecl::future::block_on(d.resolve()))
            .map(|t| t.duration().as_nanos() as f64)
            .collect();
        if times.len() < self.reps {
            return Vec::new();
        }
        times
    }

    /// Host time around a sync, where the device cannot time.
    fn host(&self, c: &C) -> Vec<f64> {
        (0..self.reps)
            .map(|_| {
                sync(self.client);
                let start = Instant::now();
                self.launch(c);
                sync(self.client);
                start.elapsed().as_nanos() as f64
            })
            .collect()
    }
}

/// A per-process cache of tuned winners for one kernel family (optionally backed by disk).
#[derive(Debug)]
pub struct ColdTuner {
    name: &'static str,
    cache: Mutex<Option<HashMap<String, usize>>>,
}

impl ColdTuner {
    pub const fn new(name: &'static str) -> ColdTuner {
        ColdTuner {
            name,
            cache: Mutex::new(None),
        }
    }

    /// The cached winner of `key` on `like`'s device, if tuned in this process.
    pub fn cached(&self, like: &CubeTensor, key: &str) -> Option<usize> {
        let k = format!("{:?}/{key}", like.device);
        let g = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        g.as_ref().and_then(|m| m.get(&k).copied())
    }

    fn remember(&self, like: &CubeTensor, key: &str, i: usize) {
        let k = format!("{:?}/{key}", like.device);
        let mut g = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        g.get_or_insert_with(HashMap::new).insert(k, i);
    }

    /// The disk entry of `key` under `version`; exact numerics' winners under their own method
    /// tag (`m<method>x`).
    fn entry(&self, version: &str, key: &str) -> String {
        let mode = if exact() { "x" } else { "" };
        format!("{}|{version}|m{METHOD}{mode}|{key}", self.name)
    }

    /// The index of the fastest of `candidates` for `key` on `weights`' device (cached after the
    /// first call; from disk under the same `version` with `KONYOK_TUNE_CACHE`), timed cold: see the
    /// module docs. `run(c, w)` launches candidate `c` once on weight copy `w` (an `Err` drops
    /// the candidate); `weights` is the i32 word tensor the kernel reads (`weight_bytes` of it
    /// are the weight). `Err` when no candidate runs.
    pub fn pick<C: std::fmt::Display>(
        &self,
        weights: &CubeTensor,
        weight_bytes: usize,
        version: &str,
        key: &str,
        candidates: &[C],
        run: &dyn Fn(&C, &CubeTensor) -> Result<()>,
    ) -> Result<usize> {
        if let Some(i) = self.cached(weights, key) {
            return Ok(i);
        }
        if RANKING.get() == Ranking::First {
            return candidates
                .iter()
                .position(|candidate| run(candidate, weights).is_ok())
                .ok_or_else(|| {
                    Error::Unsupported(format!("{}: no candidate runs for {key}", self.name))
                });
        }
        let debug = konyok_config::section::<konyok_config::fixed::Tune>().debug;
        let dev = device_id(weights);
        let entry = self.entry(version, key);
        let driver = konyok_backend::driver::version(&weights.device);
        let bad = disk_bad(&dev, &entry);
        let file = cache_dir().map(|dir| dir.join(format!("{dev}.json")));
        if let Some(line) = file.as_deref().and_then(|path| ban_line(path, &entry, &bad)) {
            eprintln!("{line}");
        }
        let kept = disk_get(&dev, &entry, driver.as_deref()).and_then(|s| {
            let i = candidates.iter().position(|c| c.to_string() == s.pick)?;
            run(&candidates[i], weights).is_ok().then_some((i, s))
        });
        let tunings = kept.as_ref().map_or(0, |(_, stored)| stored.tunings) + 1;
        if let Some((i, stored)) = kept {
            if debug {
                eprintln!("{} tune {key}: {stored:?} on disk", self.name);
            }
            if !stored.doubtful() {
                self.remember(weights, key, i);
                return Ok(i);
            }
        }
        let timing = Timing::new(weights, weight_bytes, run);
        let dir = cache_dir();
        let time = |c: &C| -> f64 {
            if TRIALS.stopping() {
                return f64::INFINITY;
            }
            marked(&TRIALS, dir.as_deref(), &dev, &entry, &c.to_string(), || {
                timing.median(c)
            })
            .unwrap_or(f64::INFINITY)
        };
        let ramp = |c: &C| {
            let _ = marked(&TRIALS, dir.as_deref(), &dev, &entry, &c.to_string(), || {
                timing.ramp(c)
            });
        };
        announce();
        let ok = validate(&dev, &entry, &bad, candidates, weights, run);
        if ok.is_empty() && TRIALS.closed() {
            return Err(Error::Busy(format!(
                "{}: the process is stopping, no candidate runs for {key}",
                self.name
            )));
        }
        let Some(&lead) = ok.first() else {
            return Err(Error::Unsupported(format!(
                "{}: no candidate runs for {key}",
                self.name
            )));
        };
        if TRIALS.stopping() {
            return Ok(lead);
        }
        ramp(&candidates[lead]);
        let mut reference = Vec::new();
        let mut first: Vec<(f64, usize)> = ok
            .iter()
            .enumerate()
            .map(|(n, &i)| {
                if n % STRIDE == 0 {
                    reference.push(time(&candidates[lead]));
                }
                let t = time(&candidates[i]);
                if debug {
                    eprintln!(
                        "{} tune {key}: {} {:.2} us",
                        self.name,
                        candidates[i],
                        t / 1e3
                    );
                }
                (t, i)
            })
            .collect();
        reference.push(time(&candidates[lead]));
        let steady = steady(&reference);
        for (n, e) in first.iter_mut().enumerate() {
            e.0 = relative(e.0, n, &reference);
        }
        first.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut best = first[0];
        if timing.stamped {
            let top = first.len().min(4);
            let mut fin: Vec<(f64, usize)> =
                first[..top].iter().map(|e| (f64::INFINITY, e.1)).collect();
            for _ in 0..3 {
                for e in fin.iter_mut() {
                    e.0 = e.0.min(time(&candidates[e.1]));
                }
            }
            best = fin
                .iter()
                .copied()
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .unwrap_or(first[0]);
        }
        let us = if timing.stamped {
            best.0
        } else {
            time(&candidates[best.1])
        } / 1e3;
        if debug {
            eprintln!(
                "{} tune {key}: picked {} ({:.2} us, {} of {} candidates ran, {} cold copies, \
                 steady: {steady})",
                self.name,
                candidates[best.1],
                us,
                ok.len(),
                candidates.len(),
                timing.copies.len()
            );
        }
        self.remember(weights, key, best.1);
        if TRIALS.closed() {
            return Ok(best.1);
        }
        let winner = Stored {
            pick: candidates[best.1].to_string(),
            us: Some(us),
            steady,
            tunings,
        };
        disk_put(&dev, &entry, &winner, driver.as_deref());
        Ok(best.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv_is_stable_and_versions_differ() {
        assert_eq!(fnv1a(b""), 0xcbf2_9ce4_8422_2325);
        assert_ne!(src_version("1", "a"), src_version("1", "b"));
        assert_ne!(src_version("1", "a"), src_version("2", "a"));
        const H: u64 = fnv1a(b"a");
        assert_eq!(src_version_hashed("1", H), src_version("1", "a"));
    }

    /// A candidate whose process died while it ran (marker of a dead pid) becomes `bad` and
    /// stays bad across a later pick; this process's own marker and a cleared one are not.
    #[test]
    fn a_candidate_that_never_came_back_is_not_run_again() {
        let dir = std::env::temp_dir().join(format!("konyok-tune-bad-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (dev, e) = ("dev", "k|v|m3|key");
        assert!(disk_bad_in(&dir, dev, e).is_empty());
        disk_mark_in(&dir, dev, e, Some("c1"));
        assert!(disk_bad_in(&dir, dev, e).is_empty(), "own live marker");
        disk_mark_in(&dir, dev, e, None);
        assert!(disk_raw(&dir, dev, e).is_none(), "an empty entry is removed");
        disk_edit_in(&dir, dev, e, None, |_| {
            Some(serde_json::json!({ "tuning": "c2", "pid": u64::from(u32::MAX) }))
        });
        assert_eq!(disk_bad_in(&dir, dev, e), vec!["c2".to_string()]);
        let v = disk_raw(&dir, dev, e).unwrap();
        assert!(v.get("tuning").is_none() && v.get("pid").is_none(), "{v}");
        assert_eq!(disk_bad_in(&dir, dev, e), vec!["c2".to_string()], "stays bad");
        disk_edit_in(&dir, dev, e, None, |old| {
            let mut v = serde_json::json!({ "pick": "c3", "us": 1.0 });
            v["bad"] = old.and_then(|o| o.get("bad")).cloned().unwrap();
            Some(v)
        });
        assert_eq!(read_file(&dir.join("dev.json"), None)[e].pick, "c3");
        assert_eq!(disk_bad_in(&dir, dev, e), vec!["c2".to_string()]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The ban line is one line naming every banned candidate, the entry, the file and the word
    /// `bad`.
    #[test]
    fn tune_ban_line_names_all() {
        let path = std::path::Path::new("/kon/yok/dev.json");
        let bad = vec!["c1".to_string(), "c2".to_string()];
        let line = ban_line(path, "k|v|m3|key", &bad).unwrap();
        assert!(line.contains("c1") && line.contains("c2"), "{line}");
        assert!(line.contains("k|v|m3|key"), "{line}");
        assert!(line.contains("dev.json"), "{line}");
        assert!(line.contains("bad"), "{line}");
        assert!(!line.contains('\n'), "{line}");
        assert!(line.starts_with("konyok-kernel tune: "), "{line}");
    }

    /// With nothing banned there is no line.
    #[test]
    fn tune_ban_line_is_empty_without_a_ban() {
        let path = std::path::Path::new("/kon/yok/dev.json");
        assert!(ban_line(path, "k|v|m3|key", &[]).is_none());
    }

    /// A ban left by a dead process is told on every start that reaches the entry.
    #[test]
    fn tune_ban_of_a_dead_process_is_told_every_time() {
        let dir = std::env::temp_dir().join(format!("konyok-tune-told-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (dev, entry) = ("dev", "k|v|m3|key");
        disk_edit_in(&dir, dev, entry, None, |_| {
            Some(serde_json::json!({ "tuning": "c2", "pid": u64::from(u32::MAX) }))
        });
        let path = dir.join(format!("{dev}.json"));
        let bad = disk_bad_in(&dir, dev, entry);
        assert_eq!(bad, vec!["c2".to_string()]);
        let line = ban_line(&path, entry, &bad).unwrap();
        assert!(line.contains("c2"), "{line}");
        let again = disk_bad_in(&dir, dev, entry);
        assert_eq!(again, bad);
        assert_eq!(ban_line(&path, entry, &again).unwrap(), line);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_ordinary_end_leaves_no_marker_and_starts_nothing() {
        let dir = std::env::temp_dir().join(format!("konyok-tune-end-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let trials = Trials::new();
        let seen = marked(&trials, Some(&dir), "dev", "e", "c1", || {
            disk_raw(&dir, "dev", "e").unwrap()["tuning"].clone()
        });
        assert_eq!(seen.unwrap(), "c1");
        assert!(disk_raw(&dir, "dev", "e").is_none());
        assert!(trials.close(std::time::Duration::ZERO));
        assert!(marked(&trials, Some(&dir), "dev", "e", "c2", || ()).is_none());
        assert!(disk_raw(&dir, "dev", "e").is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A candidate that runs and ends before the process leaves: `stop`, the closure finishes,
    /// `close` waits for nothing; the entry carries no marker and the candidate is not banned.
    #[test]
    fn tune_stop_in_order_bans_nothing() {
        let dir = std::env::temp_dir().join(format!("konyok-tune-stop-ok-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let trials = Trials::new();
        let (started_sender, started_receiver) = std::sync::mpsc::channel();
        let (go_sender, go_receiver) = std::sync::mpsc::channel();
        let trials_ref = &trials;
        let dir_ref = &dir;
        std::thread::scope(|scope| {
            let handle = scope.spawn(move || {
                marked(trials_ref, Some(dir_ref), "dev", "e", "c1", move || {
                    started_sender.send(()).unwrap();
                    go_receiver.recv().unwrap();
                })
            });
            started_receiver.recv().unwrap();
            trials.stop();
            go_sender.send(()).unwrap();
            handle.join().unwrap();
        });
        assert!(trials.close(std::time::Duration::from_secs(5)));
        assert!(disk_raw(&dir, "dev", "e").is_none(), "an in-order end leaves no marker");
        assert!(disk_bad_in(&dir, "dev", "e").is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A candidate that never comes back: `close` gives up after the limit and the marker stays,
    /// naming it; a pid the next process cannot find turns the marker into a `bad` entry.
    #[test]
    fn tune_stop_hanging_candidate_stays_marked() {
        let dir =
            std::env::temp_dir().join(format!("konyok-tune-stop-hang-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let trials = Trials::new();
        let (started_sender, started_receiver) = std::sync::mpsc::channel();
        let (go_sender, go_receiver) = std::sync::mpsc::channel();
        let trials_ref = &trials;
        let dir_ref = &dir;
        std::thread::scope(|scope| {
            let handle = scope.spawn(move || {
                let _ = marked(trials_ref, Some(dir_ref), "dev", "e", "c1", move || {
                    started_sender.send(()).unwrap();
                    let _ = go_receiver.recv();
                });
            });
            started_receiver.recv().unwrap();
            assert!(!trials.close(std::time::Duration::from_millis(50)));
            let entry = disk_raw(&dir, "dev", "e").unwrap();
            assert_eq!(entry["tuning"], serde_json::json!("c1"));
            disk_edit_in(&dir, "dev", "e", None, |_| {
                Some(serde_json::json!({ "tuning": "c1", "pid": u64::from(u32::MAX) }))
            });
            assert_eq!(disk_bad_in(&dir, "dev", "e"), vec!["c1".to_string()]);
            go_sender.send(()).unwrap();
            handle.join().unwrap();
        });
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A killed process leaves its marker: the next one sees the dead pid and bans the candidate,
    /// the same single name on every call.
    #[test]
    fn tune_stop_kill_bans_once() {
        let dir =
            std::env::temp_dir().join(format!("konyok-tune-stop-kill-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("child"), "").unwrap();
        let test_binary = std::env::current_exe().unwrap();
        let mut child = std::process::Command::new(test_binary)
            .args(["--exact", "tune::tests::tune_child_waits"])
            .current_dir(&dir)
            .spawn()
            .unwrap();
        let deadline = Instant::now() + std::time::Duration::from_secs(30);
        loop {
            if disk_raw(&dir, "dev", "e").is_some_and(|entry| entry.get("tuning").is_some()) {
                break;
            }
            assert!(Instant::now() < deadline, "the child never marked its candidate");
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        child.kill().unwrap();
        let _ = child.wait();
        assert_eq!(disk_bad_in(&dir, "dev", "e"), vec!["c1".to_string()]);
        assert_eq!(disk_bad_in(&dir, "dev", "e"), vec!["c1".to_string()]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The child of [`tune_stop_kill_bans_once`]: with a `child` file in the current folder it
    /// marks a candidate and never returns; without one it does nothing, which is the case of
    /// the whole suite running here.
    #[test]
    fn tune_child_waits() {
        let dir = std::env::current_dir().unwrap();
        if !dir.join("child").exists() {
            return;
        }
        let trials = Trials::new();
        let _ = marked(&trials, Some(&dir), "dev", "e", "c1", || {
            std::thread::sleep(std::time::Duration::from_secs(60));
        });
    }

    /// After a close nothing runs: `marked` refuses, the closure never starts, no marker appears.
    #[test]
    fn tune_stop_closed_runs_nothing() {
        let dir =
            std::env::temp_dir().join(format!("konyok-tune-stop-closed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let trials = Trials::new();
        assert!(trials.close(std::time::Duration::ZERO));
        let mut ran = false;
        let result = marked(&trials, Some(&dir), "dev", "e", "c1", || ran = true);
        assert!(result.is_none());
        assert!(!ran);
        assert!(disk_raw(&dir, "dev", "e").is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_winner_of_another_system_is_not_kept() {
        let v = serde_json::json!({ "pick": "a", "us": 9.0, "system": "27.2.0" });
        assert_eq!(stored(&v, Some("27.2.0")).unwrap().pick, "a");
        assert!(stored(&v, None).is_some());
        assert!(stored(&v, Some("27.3.0")).is_none());
        assert!(stored(&serde_json::json!({ "pick": "a" }), Some("27.3.0")).is_some());
        assert!(stored(&serde_json::json!({ "bad": ["a"] }), None).is_none());
    }

    /// An entry measured under one driver is found under that driver, not under another; once a
    /// new result is written under the current driver, it is found under it and the old one is
    /// stale.
    #[test]
    fn tune_driver_change_measures_again() {
        let dir = std::env::temp_dir().join(format!("konyok-tune-again-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (dev, entry) = ("dev", "k|v|m3|key");
        let file = dir.join(format!("{dev}.json"));
        disk_edit_in(&dir, dev, entry, Some("a"), |_| {
            Some(serde_json::json!({ "pick": "c1", "us": 1.0, "driver": "a" }))
        });
        assert_eq!(read_file(&file, Some("a"))[entry].pick, "c1", "found under a");
        assert!(
            !read_file(&file, Some("b")).contains_key(entry),
            "not found under b"
        );
        disk_edit_in(&dir, dev, entry, Some("b"), |_| {
            Some(serde_json::json!({ "pick": "c2", "us": 2.0, "driver": "b" }))
        });
        assert_eq!(
            read_file(&file, Some("b"))[entry].pick,
            "c2",
            "found under b after the new result"
        );
        assert!(
            !read_file(&file, Some("a")).contains_key(entry),
            "stale under a now"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An entry that names no driver is found under any driver, and an entry that names one is
    /// found while the current driver is unknown (`None`).
    #[test]
    fn tune_driver_unknown_keeps_the_entry() {
        let dir = std::env::temp_dir().join(format!("konyok-tune-keep-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (dev, entry) = ("dev", "k|v|m3|key");
        let file = dir.join(format!("{dev}.json"));
        disk_edit_in(&dir, dev, entry, None, |_| {
            Some(serde_json::json!({ "pick": "c1", "us": 1.0 }))
        });
        assert!(
            read_file(&file, Some("a")).contains_key(entry),
            "no driver field: found under a"
        );
        assert!(
            read_file(&file, Some("b")).contains_key(entry),
            "no driver field: found under b"
        );
        assert!(
            read_file(&file, None).contains_key(entry),
            "no driver field: found under none"
        );
        disk_edit_in(&dir, dev, entry, None, |_| {
            Some(serde_json::json!({ "pick": "c2", "us": 1.0, "driver": "a" }))
        });
        assert!(
            read_file(&file, None).contains_key(entry),
            "driver field, current none: found"
        );
        assert!(
            read_file(&file, Some("a")).contains_key(entry),
            "driver field, current a: found"
        );
        assert!(
            !read_file(&file, Some("b")).contains_key(entry),
            "driver field a, current b: stale"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A candidate that hung the card stays banned across a changed driver and a new result: the
    /// ban is not tied to the driver that measured it.
    #[test]
    fn tune_driver_change_keeps_the_ban() {
        let dir = std::env::temp_dir().join(format!("konyok-tune-ban-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (dev, entry) = ("dev", "k|v|m3|key");
        let file = dir.join(format!("{dev}.json"));
        disk_edit_in(&dir, dev, entry, Some("a"), |_| {
            Some(
                serde_json::json!({ "pick": "c1", "us": 1.0, "driver": "a", "bad": ["c1"] }),
            )
        });
        assert_eq!(disk_bad_in(&dir, dev, entry), vec!["c1".to_string()]);
        disk_edit_in(&dir, dev, entry, Some("b"), |old| {
            let mut v = serde_json::json!({ "pick": "c2", "us": 2.0, "driver": "b" });
            v["bad"] = old.and_then(|o| o.get("bad")).cloned().unwrap();
            Some(v)
        });
        assert_eq!(
            disk_bad_in(&dir, dev, entry),
            vec!["c1".to_string()],
            "the ban stays"
        );
        assert_eq!(read_file(&file, Some("b"))[entry].pick, "c2");
        assert!(
            !read_file(&file, Some("a")).contains_key(entry),
            "the old driver's pick is stale"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_doubtful_winner_is_tuned_again_but_not_for_ever() {
        let mut winner = Stored {
            pick: "a".into(),
            us: Some(20.0),
            steady: true,
            tunings: 1,
        };
        assert!(!winner.doubtful());
        winner.steady = false;
        assert!(winner.doubtful());
        winner.tunings = TUNINGS;
        assert!(!winner.doubtful());
    }

    #[test]
    fn a_slower_device_slows_no_candidate_against_another() {
        let times = [10.0, 10.0, 20.0, 20.0];
        assert_eq!(relative(9.0, 0, &times), relative(18.0, 2 * STRIDE, &times));
        assert_eq!(relative(30.0, STRIDE, &times), 2.0);
        assert_eq!(relative(30.0, 3 * STRIDE, &times), 1.5);
    }

    #[test]
    fn a_tuning_beside_another_program_is_unsteady() {
        assert!(steady(&[12.0, 13.0, 12.5, 15.0]));
        assert!(steady(&[12.0, 12.1, 24.0, 12.0]));
        assert!(!steady(&[12.0, 12.1, 40.0, 12.0]));
        assert!(!steady(&[40.0, 12.0]));
        assert!(!steady(&[12.0, f64::INFINITY]));
    }

    #[test]
    fn same_order_keeps_the_pinned_order_only() {
        let cands = vec![(1, 2), (2, 2), (1, 4), (4, 2), (2, 4)];
        let key = |c: &(i32, i32)| c.1;
        assert_eq!(same_order(cands.clone(), &(9, 4), key), vec![(1, 4), (2, 4)]);
        assert_eq!(
            same_order(cands.clone(), &(9, 8), key),
            vec![(1, 2), (2, 2), (4, 2)]
        );
        assert!(same_order(Vec::new(), &(9, 8), key).is_empty());
    }

    #[test]
    fn unknown_format_reads_empty() {
        let dir = std::env::temp_dir().join(format!("konyok-tune-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("x.json");
        std::fs::write(&p, r#"{"format":2,"entries":{"a":{"pick":"b"}}}"#).unwrap();
        assert!(read_file(&p, None).is_empty());
        std::fs::write(&p, r#"{"format":1,"entries":{"a":{"pick":"b","us":1.0}}}"#).unwrap();
        assert_eq!(read_file(&p, None)["a"].pick, "b");
        std::fs::write(&p, "{ cut off").unwrap();
        assert!(read_file(&p, None).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `None`, `""` and `"0"` ask for no folder; any other value is that folder, on both systems.
    #[test]
    fn tune_dir_from_a_value() {
        let none = |_: &str| None;
        for windows in [false, true] {
            assert_eq!(dir_from(None, windows, none).unwrap(), None);
            assert_eq!(dir_from(Some(""), windows, none).unwrap(), None);
            assert_eq!(dir_from(Some("0"), windows, none).unwrap(), None);
            let dir = dir_from(Some("konyok-tune"), windows, none).unwrap();
            assert_eq!(dir, Some(PathBuf::from("konyok-tune")));
        }
    }

    /// `"1"` finds the folder: `HOME` off Windows; on Windows `LOCALAPPDATA`, then
    /// `USERPROFILE`, an empty `LOCALAPPDATA` counting as not set.
    #[test]
    fn tune_dir_from_the_home_folder() {
        let home = |name: &str| {
            if name == "HOME" {
                Some("/data/someone".to_string())
            } else {
                None
            }
        };
        assert_eq!(
            dir_from(Some("1"), false, home).unwrap(),
            Some(PathBuf::from("/data/someone").join(".cache/konyok/tune"))
        );
        let local = |name: &str| {
            if name == "LOCALAPPDATA" {
                Some("/appdata/local".to_string())
            } else if name == "USERPROFILE" {
                Some("/data/someone".to_string())
            } else {
                None
            }
        };
        assert_eq!(
            dir_from(Some("1"), true, local).unwrap(),
            Some(PathBuf::from("/appdata/local").join("konyok/tune"))
        );
        let profile = |name: &str| {
            if name == "USERPROFILE" {
                Some("/data/someone".to_string())
            } else {
                None
            }
        };
        assert_eq!(
            dir_from(Some("1"), true, profile).unwrap(),
            Some(PathBuf::from("/data/someone").join(".cache/konyok/tune"))
        );
        let empty_local = |name: &str| {
            if name == "LOCALAPPDATA" {
                Some(String::new())
            } else if name == "USERPROFILE" {
                Some("/data/someone".to_string())
            } else {
                None
            }
        };
        assert_eq!(
            dir_from(Some("1"), true, empty_local).unwrap(),
            Some(PathBuf::from("/data/someone").join(".cache/konyok/tune"))
        );
    }

    /// `"1"` with nothing set is an error on both systems; the text names each variable asked
    /// for and the knob itself.
    #[test]
    fn tune_dir_says_what_is_missing() {
        let none = |_: &str| None;
        let error = dir_from(Some("1"), false, none).unwrap_err();
        assert!(error.contains("HOME"));
        assert!(error.contains("KONYOK_TUNE_CACHE"));
        let error = dir_from(Some("1"), true, none).unwrap_err();
        assert!(error.contains("LOCALAPPDATA"));
        assert!(error.contains("USERPROFILE"));
        assert!(error.contains("KONYOK_TUNE_CACHE"));
    }

    /// Every variable `"1"` reads through `konyok_config::foreign` is in `FOREIGN`.
    #[test]
    fn tune_dir_names_are_readable() {
        for windows in [false, true] {
            let asked = std::cell::RefCell::new(Vec::new());
            let record = |name: &str| {
                asked.borrow_mut().push(name.to_string());
                None
            };
            let _ = dir_from(Some("1"), windows, record);
            for name in asked.borrow().iter() {
                assert!(konyok_config::FOREIGN.contains(&name.as_str()), "{name}");
            }
        }
    }

    /// The two error texts, exactly.
    #[test]
    fn tune_dir_message_is_exact() {
        let none = |_: &str| None;
        assert_eq!(
            dir_from(Some("1"), false, none).unwrap_err(),
            "KONYOK_TUNE_CACHE=1, but HOME is not set, so tuning results are not kept; KONYOK_TUNE_CACHE can also be a folder"
        );
        assert_eq!(
            dir_from(Some("1"), true, none).unwrap_err(),
            "KONYOK_TUNE_CACHE=1, but neither LOCALAPPDATA nor USERPROFILE is set, so tuning results are not kept; KONYOK_TUNE_CACHE can also be a folder"
        );
    }
}
