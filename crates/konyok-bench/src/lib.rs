// SPDX-License-Identifier: Apache-2.0
#![allow(missing_docs)]

//! `konyok-bench`: support for the workspace's `cargo bench` targets (a dev-dependency only; nothing
//! in the engine links it).
//!
//! * **GPU time from device timestamps** (`gpu` module): every launch of a measured closure is
//!   bracketed by two GPU timestamps (the `stamps` mode of the wgpu runtime, konyok-wgpu-ext,
//!   `vendor/cubecl-wgpu/STAMPS.md`), and a criterion sample is the SUM of the dispatches' device
//!   durations, not host wall time. Host launch overhead, queue gaps and the read-back are not in
//!   the number; all dispatches of an op (activation prep + GEMM) are included. Runtimes
//!   without stamps fall back to host wall time around a device sync, and the summary says so.
//! * **criterion** (`criterion` crate): `iter_custom` with the device duration. divan (the first
//!   choice) has no custom timer: its `Timer` is a closed enum (OS clock or TSC) and its counters
//!   are sealed, so GPU time cannot be fed to it.
//! * **The llama.cpp/ggml kernel as a reference column** (`ggml` module): llama.cpp's own Metal
//!   `kernel_mul_mv_<type>_f32` (and `_id_` for MoE) compiled from its source tree at run time
//!   (`KONYOK_GGML_SRC`, default `~/src/llama.cpp` = llama.cpp-hh), launched through CubeCL's
//!   MSL passthrough on the SAME weight / activation buffers as the hh kernel, timed the same way.
//! * **Results** ([`record`], [`finish`]): a per-group summary table (time, GB/s or TFLOPS, speed
//!   relative to ggml, max error vs ggml) on stderr, and `target/konyok-bench/<bench>.json`, which
//!   `scripts/bench-gate.py` compares against a checked-in baseline.
//!
//! * **Kernels declared with `#[konyok_kernel]`** (`kernels` module): every registered kernel with a
//!   `bench` group is benched from its declaration alone (baselines, the kernel, ggml, and with
//!   `KONYOK_BENCH_SWEEP=1` every knob configuration).
//! * **The read roofline** (`bandwidth` module): a streaming-read probe declared the same way, bench
//!   group `roofline/read`.
//!
//! Defaults are short (10 samples, 0.2 s warm-up, 0.5 s of device time measured: the GPU is usually
//! shared);
//! `KONYOK_BENCH_FULL=1` takes 30 / 2 s / 5 s; criterion's own flags (`--sample-size`,
//! `--measurement-time`, a filter) still apply.

pub mod formats;
pub mod knobs;
pub mod quality;

konyok_backend::with_cube! {
    pub mod ggml;
    pub mod gpu;
    pub mod kernels;
    pub mod bandwidth;
}

use criterion::Criterion;
use serde::Serialize;
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Duration;

/// The amount of work one call does, for throughput columns.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct Work {
    /// Bytes the kernel must read (weights, KV): GB/s.
    pub bytes: f64,
    /// Floating-point operations: TFLOPS.
    pub flops: f64,
}

impl Work {
    /// A bytes-only workload: throughput is reported in GB/s.
    pub fn bytes(bytes: usize) -> Work {
        Work {
            bytes: bytes as f64,
            flops: 0.0,
        }
    }
    /// A FLOP-only workload: throughput is reported in TFLOPS.
    pub fn flops(flops: f64) -> Work {
        Work { bytes: 0.0, flops }
    }
    /// criterion's throughput for this work (FLOPs are reported as elements: Gelem/s = GFLOP/s).
    pub fn throughput(self) -> criterion::Throughput {
        if self.flops > 0.0 {
            criterion::Throughput::Elements(self.flops as u64)
        } else {
            criterion::Throughput::BytesDecimal(self.bytes as u64)
        }
    }
}

/// Samples per bench as configured (criterion's `--sample-size` wins over the default).
fn sample_size() -> usize {
    let mut args = std::env::args();
    while let Some(a) = args.next() {
        if a == "--sample-size" {
            if let Some(n) = args.next().and_then(|v| v.parse().ok()) {
                return n;
            }
        } else if let Some(n) = a
            .strip_prefix("--sample-size=")
            .and_then(|v| v.parse().ok())
        {
            return n;
        }
    }
    if crate::knobs::bench::get().full {
        30
    } else {
        10
    }
}

/// criterion's options that take a value (so the filter is the first other free argument).
const VALUE_FLAGS: &[&str] = &[
    "--sample-size",
    "--warm-up-time",
    "--measurement-time",
    "--nresamples",
    "--noise-threshold",
    "--confidence-level",
    "--significance-level",
    "--save-baseline",
    "--baseline",
    "--baseline-lenient",
    "--load-baseline",
    "--profile-time",
    "--output-format",
    "--format",
    "--color",
    "-c",
    "--plotting-backend",
    "--logfile",
];

/// The bench filter on the command line (`cargo bench -- <filter>`), and whether it is exact.
fn filter() -> Option<(String, bool)> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let exact = args.iter().any(|a| a == "--exact");
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if VALUE_FLAGS.contains(&a.as_str()) {
            i += 2;
            continue;
        }
        if !a.starts_with('-') {
            return Some((a.clone(), exact));
        }
        i += 1;
    }
    None
}

/// Whether any of these bench ids (`group/contender/case`) passes the command-line filter, as
/// criterion matches it (a regex, or the exact id with `--exact`). Benches use it to skip the
/// setup (uploads, compiles) of cases a filtered run will not measure.
pub fn selected(ids: &[String]) -> bool {
    match filter() {
        None => true,
        Some((f, true)) => ids.iter().any(|id| id == &f),
        Some((f, false)) => match regex::Regex::new(&f) {
            Ok(re) => ids.iter().any(|id| re.is_match(id)),
            Err(_) => true,
        },
    }
}

/// criterion configured for GPU kernels: short by default, `KONYOK_BENCH_FULL=1` for a careful run;
/// command-line flags override both.
pub fn criterion() -> Criterion {
    let (warm, meas) = if crate::knobs::bench::get().full {
        (2.0, 5.0)
    } else {
        (0.2, 0.5)
    };
    let n = if crate::knobs::bench::get().full {
        30
    } else {
        10
    };
    Criterion::default()
        .sample_size(n)
        .warm_up_time(Duration::from_secs_f64(warm))
        .measurement_time(Duration::from_secs_f64(meas))
        .noise_threshold(0.03)
        .without_plots()
        .configure_from_args()
}

/// One bench's recorded calls: `(iterations, total device ns)` per criterion call (warm-up calls
/// first, then the samples).
#[derive(Debug, Default)]
struct Entry {
    calls: Vec<(u64, f64)>,
    work: Work,
    note: Option<String>,
    err: Option<f64>,
}

/// Insertion-ordered `name -> value` list.
type Named<V> = Vec<(String, V)>;

fn named<'a, V: Default>(v: &'a mut Named<V>, key: &str) -> &'a mut V {
    let i = match v.iter().position(|(k, _)| k == key) {
        Some(i) => i,
        None => {
            v.push((key.to_string(), V::default()));
            v.len() - 1
        }
    };
    &mut v[i].1
}

#[derive(Debug, Default)]
struct State {
    /// `group -> case -> contender -> entry`, in order of first sight.
    entries: Named<Named<Named<Entry>>>,
    device_timed: Option<bool>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn with_state<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(State::default))
}

fn entry_mut<R>(group: &str, case: &str, contender: &str, f: impl FnOnce(&mut Entry) -> R) -> R {
    with_state(|s| f(named(named(named(&mut s.entries, group), case), contender)))
}

/// Record one criterion call of `group/contender/case`: `iters` iterations took `device_ns`.
pub fn record(
    group: &str,
    case: &str,
    contender: &str,
    work: Work,
    iters: u64,
    device_ns: f64,
    device_timed: bool,
) {
    entry_mut(group, case, contender, |e| {
        e.calls.push((iters, device_ns));
        e.work = work;
    });
    with_state(|s| {
        s.device_timed = Some(s.device_timed.unwrap_or(true) && device_timed);
    });
}

/// A contender that has no kernel for this case (shown as `n/a` with the reason).
pub fn not_available(group: &str, case: &str, contender: &str, why: &str) {
    entry_mut(group, case, contender, |e| e.note = Some(why.to_string()));
}

/// The largest |a − b| / max |b| of this contender's output against the reference (ggml).
pub fn set_error(group: &str, case: &str, contender: &str, err: f64) {
    entry_mut(group, case, contender, |e| e.err = Some(err));
}

/// `max |a − b| / max |b|`.
pub fn rel_err(a: &[f32], b: &[f32]) -> f64 {
    let scale = b
        .iter()
        .fold(0f64, |m, &v| m.max(f64::from(v).abs()))
        .max(1e-30);
    let worst = a.iter().zip(b).fold(0f64, |m, (&x, &y)| {
        m.max((f64::from(x) - f64::from(y)).abs())
    });
    if a.len() != b.len() || a.iter().any(|v| !v.is_finite()) {
        return f64::INFINITY;
    }
    worst / scale
}

/// Summary statistics of one bench (per iteration, ns).
#[derive(Debug, Clone, Serialize)]
pub struct Stats {
    /// Median device nanoseconds per call.
    pub median_ns: f64,
    /// Median absolute deviation.
    pub mad_ns: f64,
    /// Fastest sample, device nanoseconds per call.
    pub min_ns: f64,
    /// Number of samples averaged.
    pub samples: usize,
    /// Bytes the work reads (the GB/s column).
    pub bytes: f64,
    /// FLOPs the work runs (the TFLOPS column).
    pub flops: f64,
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn stats(e: &Entry, n: usize) -> Option<Stats> {
    if e.calls.is_empty() {
        return None;
    }
    let tail = &e.calls[e.calls.len().saturating_sub(n.max(1))..];
    let mut per: Vec<f64> = tail.iter().map(|&(it, ns)| ns / it.max(1) as f64).collect();
    let min_ns = per.iter().copied().fold(f64::INFINITY, f64::min);
    let med = median(&mut per);
    let mut dev: Vec<f64> = per.iter().map(|v| (v - med).abs()).collect();
    Some(Stats {
        median_ns: med,
        mad_ns: median(&mut dev),
        min_ns,
        samples: per.len(),
        bytes: e.work.bytes,
        flops: e.work.flops,
    })
}

fn rate(s: &Stats) -> String {
    if s.flops > 0.0 {
        format!("{:6.1} TFLOPS", s.flops / s.median_ns / 1e3)
    } else if s.bytes > 0.0 {
        format!("{:6.0} GB/s", s.bytes / s.median_ns)
    } else {
        String::new()
    }
}

/// Where the results go: `KONYOK_BENCH_OUT`, else `<target>/konyok-bench/<bench>.json` (the target
/// directory found from the bench executable's path).
fn out_path(bench: &str) -> std::path::PathBuf {
    if let Some(p) = &crate::knobs::bench::get().out {
        return p.clone();
    }
    let target = std::env::var_os("CARGO_TARGET_DIR")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            let exe = std::env::current_exe().ok()?;
            Some(exe.parent()?.parent()?.parent()?.to_path_buf())
        });
    target
        .unwrap_or_else(|| "target".into())
        .join("konyok-bench")
        .join(format!("{bench}.json"))
}

/// Print the summary table (stderr) and write the JSON results (merged into an existing file of
/// the same bench, so a filtered run updates only its own entries).
pub fn finish(bench: &str) {
    let n = sample_size();
    let (table, results, timed) = with_state(|s| {
        let mut table = String::new();
        let mut results = BTreeMap::new();
        for (group, cases) in &s.entries {
            let mut contenders: Vec<&str> = Vec::new();
            for (_, cs) in cases {
                for (c, _) in cs {
                    if !contenders.contains(&c.as_str()) {
                        contenders.push(c);
                    }
                }
            }
            table.push_str(&format!("\n{group}\n"));
            for (case, cs) in cases {
                let get = |c: &str| cs.iter().find(|(n, _)| n == c).map(|(_, e)| e);
                let ref_wrong = get("ggml").and_then(|e| e.err).is_some_and(|v| v > 1e-2);
                let reference = get("ggml").and_then(|e| stats(e, n)).filter(|_| !ref_wrong);
                table.push_str(&format!("  {case}\n"));
                for &c in &contenders {
                    let Some(e) = get(c) else { continue };
                    match (stats(e, n), &e.note) {
                        (Some(st), _) => {
                            let vs = match (&reference, c) {
                                (Some(r), x) if x != "ggml" => {
                                    format!("  {:5.2}x ggml", r.median_ns / st.median_ns)
                                }
                                _ => String::new(),
                            };
                            let mut err =
                                e.err.map(|v| format!("  err {v:.1e}")).unwrap_or_default();
                            if c == "ggml" && ref_wrong {
                                err.push_str("  WRONG OUTPUT: no ratios");
                            }
                            table.push_str(&format!(
                                "    {c:<14} {:10.2} us ±{:5.1}%  {}{vs}{err}\n",
                                st.median_ns / 1e3,
                                100.0 * st.mad_ns / st.median_ns,
                                rate(&st)
                            ));
                            results.insert(format!("{group}/{c}/{case}"), st);
                        }
                        (None, Some(why)) => table.push_str(&format!("    {c:<14} n/a: {why}\n")),
                        (None, None) => {}
                    }
                }
            }
        }
        (table, results, s.device_timed.unwrap_or(true))
    });
    let clock = if timed {
        "GPU time from device timestamps"
    } else {
        "HOST WALL TIME (this runtime has no device stamps)"
    };
    eprintln!(
        "\n== {bench}: median per call, {clock}; ±MAD; speed relative to the ggml column{table}"
    );
    if results.is_empty() {
        return;
    }
    let path = out_path(bench);
    let mut merged: BTreeMap<String, serde_json::Value> = std::fs::read(&path)
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .and_then(|v| v.get("results").cloned())
        .and_then(|v| serde_json::from_value(v).ok())
        .unwrap_or_default();
    for (k, v) in &results {
        if let Ok(v) = serde_json::to_value(v) {
            merged.insert(k.clone(), v);
        }
    }
    let out = serde_json::json!({
        "bench": bench,
        "device": device_name(),
        "device_timed": timed,
        "unix_time": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        "args": std::env::args().skip(1).collect::<Vec<_>>(),
        "results": merged,
    });
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    match serde_json::to_vec_pretty(&out).map(|b| std::fs::write(&path, b)) {
        Ok(Ok(())) => eprintln!("results: {}", path.display()),
        Ok(Err(e)) => eprintln!("results: cannot write {}: {e}", path.display()),
        Err(e) => eprintln!("results: {e}"),
    }
}

/// The machine, for the results file (`sysctl machdep.cpu.brand_string` on macOS).
fn device_name() -> String {
    std::process::Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| std::env::consts::ARCH.to_string())
}

/// A small deterministic generator (xorshift64*) for bench data.
#[derive(Debug, Clone)]
pub struct Rng(pub u64);

impl Rng {
    /// The next 64-bit value.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0.max(1);
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// Fill `out` with bytes from the generator.
    pub fn fill(&mut self, out: &mut [u8]) {
        for c in out.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            c.copy_from_slice(&v[..c.len()]);
        }
    }
    /// `n` activations in about [-1, 1].
    pub fn activations(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| 2.0 * self.unit() - 1.0).collect()
    }
}

/// Weight copies to cycle over so the device's system-level cache cannot hold them (a decode reads
/// every weight once per token): enough copies of `bytes` for `KONYOK_BENCH_COLD_MB` MiB (default
/// 1024; `0` = one cache-warm copy), at most `cap`.
pub fn cold_copies(bytes: usize, cap: usize) -> usize {
    let mb: usize = crate::knobs::bench::get().cold_mb;
    ((mb << 20).div_ceil(bytes.max(1))).clamp(1, cap.max(1))
}
