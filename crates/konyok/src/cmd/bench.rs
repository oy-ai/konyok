// SPDX-License-Identifier: Apache-2.0

//! `konyok bench`: llama-bench's `pp` / `tg` tests on the engine, batch 1, so the two engines
//! are compared like with like (`tools/metal-perf/bench.sh` runs both). Owner: metal-perf.
//!
//! Semantics follow llama-bench (`tools/llama-bench/llama-bench.cpp`, `test_prompt` / `test_gen`):
//! - tokens are pseudo-random ids below the vocabulary size (llama-bench: `std::rand() % n_vocab`);
//! - every test starts from an empty sequence cache (llama-bench clears the memory per rep);
//! - `pp<N>`: one prompt of N tokens in ubatches of `--ubatch`, only the last row's logits are
//!   produced and read back (llama-bench's `n_outputs` = 1 per batch);
//! - `tg<N>`: N single-token decode steps from an empty cache, each picking the next token greedily
//!   where the logits are (a device argmax reads back the id only, what the server's greedy
//!   sampler does; `KONYOK_DEVICE_ARGMAX=0` reads the logits back to the host and scans them, as
//!   `llama_decode` + `llama_get_logits` does);
//! - one untimed warm-up of each test first (llama-bench's default warm-up run), so kernel
//!   compilation and autotune are not counted;
//! - `--reps` timed repetitions; reported as mean ± stddev and median with min–max of tokens/s.
//!
//! `--depth D` (llama-bench `-d`): the tests run behind D cached tokens. llama-bench refills the
//! D tokens before every rep; here one untimed fill serves every test and rep, which then
//! continue the same sequence (pp512 x 4 then tg128 x 4 move a 31k depth by ~2.5k tokens), so
//! a long depth costs one prefill instead of ten.
//!
//! The cache is allocated before the clock starts, as llama-bench allocates its context once.
//! `--profile` (`1`, `sync`, `kernels`, `stamps`) profiles one extra, untimed repetition of each
//! test. `stamps` is the one that leaves the launch stream alone: every dispatch carries two
//! device timestamps and nothing syncs (`konyok_backend::stamps`), so the report has each kernel's
//! device time *and* the device's idle time between kernels; `KONYOK_STAMPS_TRACE=<dir>` writes the
//! raw records to `<dir>/<test>.stamps.csv`.
//!
//! A device model (`CausalLm::device`, the plan executor's) runs both tests on its `DeviceDecode`
//! sequence (M3 W5-12): `pp<N>` as prefills of `--ubatch` tokens (at most its `chunk()`) with the
//! last row read back, `tg<N>` as one `stretch` (the device's pipelined decode, each token chosen
//! on the device). The report is the same (`cache` = `device`), so `tools/gates/perf.sh` reads it
//! as before. `KONYOK_HOST_DEVICE=1` drives a scheduler-driven model that way (`dump::HostDevice`).

use konyok_core::{Bytes, DType, Error, Result};
use konyok_graph::{DeviceDecode, LoadOptions, Model, PreparedModel, ScheduleRegistry};
use std::path::PathBuf;
use std::time::Instant;

use super::dump::{
    Caches, HostDevice, default_numerics, forward_one, forward_one_greedy, host_device,
    parse_numerics,
};

/// Arguments of `konyok bench` (see `main.rs` for the flags).
#[derive(Debug, Clone)]
pub struct BenchArgs {
    pub model: PathBuf,
    pub device: String,
    pub numerics: Option<String>,
    pub n_prompt: usize,
    pub n_gen: usize,
    pub reps: usize,
    pub ubatch: usize,
    pub depth: usize,
    pub seed: u64,
    pub profile: Option<String>,
    /// `family=kernel_id` pins (`LoadOptions::kernel_force`), as `dump --kernel-force`.
    pub kernel_force: Vec<String>,
}

/// llama-bench's token source in spirit: a fixed-seed LCG, ids in `0..n_vocab`.
fn tokens(seed: &mut u64, n: usize, n_vocab: usize) -> Vec<u32> {
    (0..n)
        .map(|_| {
            *seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((*seed >> 33) % n_vocab as u64) as u32
        })
        .collect()
}

/// `toks` into a device sequence in prefills of `ubatch` tokens (at most its `chunk()`); with
/// `last`, the final row's logits come back (llama-bench's one output per batch).
fn device_fill(d: &mut dyn DeviceDecode, toks: &[u32], ubatch: usize, last: bool) -> Result<()> {
    let step = ubatch.min(d.chunk()).max(1);
    let n = toks.len().div_ceil(step);
    for (i, c) in toks.chunks(step).enumerate() {
        d.prefill(c, None, last && i + 1 == n, None, &[])?;
    }
    Ok(())
}

fn mean_sd(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let m = v.iter().sum::<f64>() / n;
    let var = if v.len() > 1 {
        v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - 1.0)
    } else {
        0.0
    };
    (m, var.sqrt())
}

/// (median, min, max) of a non-empty sample: the middle element for an odd count, the mean of the
/// two middle elements for an even one.
fn summary(samples: &[f64]) -> (f64, f64, f64) {
    let mut sorted: Vec<f64> = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    let median = if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    };
    (median, sorted[0], sorted[sorted.len() - 1])
}

/// Run the benchmark; returns a JSON summary (also printed by the CLI).
/// `KONYOK_MEM_TRACE=1`: one stderr line per load phase with this process's physical footprint (now
/// and peak) and what the device allocator holds (live bytes, padding, reserved pages).
fn mem_trace(phase: &str, device: Option<&konyok_backend::Device>) {
    if konyok_config::section::<konyok_config::fixed::Mem>().trace == 0 {
        return;
    }
    let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
    let mut line = format!("mem {phase:<10}");
    if let Some((now, peak)) = konyok_backend::phys_footprint() {
        line += &format!(
            " footprint {:>8.0} MiB peak {:>8.0} MiB",
            mib(now),
            mib(peak)
        );
    }
    if let Some(u) = device.and_then(|d| d.memory_pool_usage()) {
        line += &format!(
            " | pool {} allocs, in use {:.0} MiB, padding {:.0} MiB, reserved {:.0} MiB",
            u.number_allocs,
            mib(u.bytes_in_use),
            mib(u.bytes_padding),
            mib(u.bytes_reserved)
        );
    }
    eprintln!("{line}");
    if konyok_config::section::<konyok_config::fixed::Mem>().trace == 2
        && let Some(pools) = device.and_then(|d| d.memory_pool_report())
    {
        for p in pools.iter().filter(|p| p.pages > 0) {
            eprintln!(
                "    page {:>9.2} MiB x {:>4} (peak {:>4}) = {:>8.0} MiB, largest alloc {:.2} MiB",
                mib(p.page_size),
                p.pages,
                p.pages_peak,
                mib(p.page_size * p.pages),
                mib(p.largest_alloc)
            );
        }
    }
}

pub fn bench(args: &BenchArgs) -> Result<serde_json::Value> {
    if args.reps == 0 || args.ubatch == 0 {
        return Err(Error::InvalidInput(
            "--reps and --ubatch must be > 0".into(),
        ));
    }
    if args.n_prompt == 0 && args.n_gen == 0 {
        return Err(Error::InvalidInput("--n-prompt and --n-gen are 0".into()));
    }
    let spec: konyok_backend::DeviceSpec = args.device.parse()?;
    let numerics = match &args.numerics {
        Some(s) => parse_numerics(s)?,
        None => default_numerics(&spec.backend, false),
    };
    let t_load = Instant::now();
    mem_trace("start", None);
    let prepared = PreparedModel::open(&args.model)?;
    let open_ms = t_load.elapsed().as_secs_f64() * 1e3;
    mem_trace("open", None);
    let need = if args.depth > 0 {
        args.depth + (args.n_prompt + args.n_gen) * (args.reps + 2) + 1
    } else {
        args.n_prompt.max(args.n_gen) + 1
    };
    let n_ctx = need.div_ceil(256) * 256;
    let stage_device = Instant::now();
    let (device, caps) = konyok_backend::open_with_caps(&spec)?;
    let device_ms = stage_device.elapsed().as_secs_f64() * 1e3;
    let dev = device.clone();
    mem_trace("device", Some(&dev));
    let opts = LoadOptions {
        n_ctx,
        kv_dtype: DType::F16,
        numerics,
        kernel_force: args
            .kernel_force
            .iter()
            .map(|kv| {
                kv.split_once('=')
                    .map(|(k, v)| (k.to_string(), v.to_string()))
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "--kernel-force {kv:?}: expected family=kernel_id"
                        ))
                    })
            })
            .collect::<Result<_>>()?,
        extra: serde_json::Value::Null,
    };
    let stage_model = Instant::now();
    let mut weights = super::guard::admit(
        "bench/weights",
        &args.device,
        prepared.estimate_bytes(&opts)?,
    )?;
    let model: Box<dyn Model> = prepared.load(device, caps, &opts)?;
    weights.materialize();
    let lm = model
        .as_causal_lm()
        .ok_or_else(|| Error::Unsupported(format!("{} is not a causal LM", model.info().arch)))?;
    let model_ms = stage_model.elapsed().as_secs_f64() * 1e3;
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
    mem_trace("load", Some(&dev));
    let n_vocab = model.info().vocab_size.unwrap_or(32_000).max(1);
    let schedule = ScheduleRegistry::require("sequential")?;
    let mut guard = match lm.device() {
        Some(m) => Some(
            m.lock()
                .map_err(|_| Error::Internal("device lock poisoned".into()))?,
        ),
        None => None,
    };
    let mut host_dev = if guard.is_none() && host_device() {
        Some(HostDevice::new(lm, schedule, n_ctx, args.ubatch, n_vocab)?)
    } else {
        None
    };
    let seq: Option<&mut dyn DeviceDecode> = match (&mut guard, &mut host_dev) {
        (Some(g), _) => Some(&mut ***g),
        (None, Some(h)) => Some(h),
        (None, None) => None,
    };
    let seq = std::cell::RefCell::new(seq);
    let caches = if seq.borrow().is_some() {
        None
    } else {
        let layout = lm.cache_layout(schedule)?;
        let n_caches = if args.depth > 0 { 2 } else { 1 };
        let kv = super::guard::admit(
            "bench/kv",
            &args.device,
            Bytes(super::guard::cache_bytes(&layout, n_ctx).0 * n_caches),
        )?;
        Some((kv, Caches::new(layout, n_ctx, &dev)?))
    };
    let fwd_caches = || {
        caches
            .as_ref()
            .map(|(_, c)| c)
            .ok_or_else(|| Error::Internal("bench: no sequence cache".into()))
    };
    mem_trace("caches", Some(&dev));
    let mut seed = args.seed;
    if let Some(d) = seq.borrow_mut().as_deref_mut() {
        if d.n_ctx() < need {
            return Err(Error::InvalidInput(format!(
                "the device holds {} positions < the {need} these tests need",
                d.n_ctx()
            )));
        }
        d.truncate(0);
        if args.depth > 0 {
            let toks = tokens(&mut seed, args.depth, n_vocab);
            let t0 = Instant::now();
            device_fill(d, &toks, args.ubatch, false)?;
            tracing::info!(
                depth = args.depth,
                secs = t0.elapsed().as_secs_f64(),
                "bench fill"
            );
        }
    }
    let deep = if args.depth > 0 && caches.is_some() {
        let mut cache = fwd_caches()?.make()?;
        let toks = tokens(&mut seed, args.depth, n_vocab);
        let t0 = Instant::now();
        for chunk in toks.chunks(args.ubatch) {
            forward_one(lm, schedule, cache.as_mut(), chunk, false, None)?;
        }
        tracing::info!(
            depth = args.depth,
            secs = t0.elapsed().as_secs_f64(),
            "bench fill"
        );
        Some(std::cell::RefCell::new(cache))
    } else {
        None
    };

    let mut pp = |seed: &mut u64| -> Result<f64> {
        let toks = tokens(seed, args.n_prompt, n_vocab);
        if let Some(d) = seq.borrow_mut().as_deref_mut() {
            if args.depth == 0 {
                d.truncate(0);
            }
            let t0 = Instant::now();
            device_fill(d, &toks, args.ubatch, true)?;
            return Ok(t0.elapsed().as_secs_f64());
        }
        let mut own;
        let mut shared;
        let cache: &mut dyn konyok_graph::cache::SequenceCache = match &deep {
            Some(c) => {
                shared = c.borrow_mut();
                shared.as_mut()
            }
            None => {
                own = fwd_caches()?.make()?;
                own.as_mut()
            }
        };
        let t0 = Instant::now();
        for chunk in toks.chunks(args.ubatch) {
            forward_one(lm, schedule, cache, chunk, false, None)?;
        }
        Ok(t0.elapsed().as_secs_f64())
    };
    let tg = |seed: &mut u64| -> Result<f64> {
        let first = tokens(seed, 1, n_vocab)[0];
        if let Some(d) = seq.borrow_mut().as_deref_mut() {
            if args.depth == 0 {
                d.truncate(0);
            }
            let t0 = Instant::now();
            d.stretch(first, args.n_gen, &[])?;
            return Ok(t0.elapsed().as_secs_f64());
        }
        let mut own;
        let mut shared;
        let cache: &mut dyn konyok_graph::cache::SequenceCache = match &deep {
            Some(c) => {
                shared = c.borrow_mut();
                shared.as_mut()
            }
            None => {
                own = fwd_caches()?.make()?;
                own.as_mut()
            }
        };
        let t0 = Instant::now();
        let mut t = first;
        let mut trace = step_trace();
        for _ in 0..args.n_gen {
            let t_fwd = uptime_s();
            t = forward_one_greedy(lm, schedule, cache, t)?;
            let t_host = uptime_s();
            if let Some(w) = trace.as_mut() {
                use std::io::Write;
                let _ = writeln!(w, "B,{t_fwd:.7},{t_host:.7},{:.7},{t}", uptime_s());
            }
        }
        Ok(t0.elapsed().as_secs_f64())
    };

    let mut results = Vec::new();
    let mut profiles = serde_json::Map::new();
    let mut run = |name: String,
                   n: usize,
                   f: &mut dyn FnMut(&mut u64) -> Result<f64>,
                   seed: &mut u64|
     -> Result<()> {
        let stage_first = Instant::now();
        f(seed)?;
        let first_run_ms = stage_first.elapsed().as_secs_f64() * 1e3;
        mem_trace(&format!("{name} warm"), Some(&dev));
        let mut samples = Vec::with_capacity(args.reps);
        for _ in 0..args.reps {
            samples.push(n as f64 / f(seed)?);
        }
        let (m, sd) = mean_sd(&samples);
        let (median, lo, hi) = summary(&samples);
        mem_trace(&name, Some(&dev));
        tracing::info!(test = %name, tps = format!("{m:.2} ± {sd:.2}"), "bench");
        results.push(serde_json::json!({
            "test": name, "n_tokens": n, "avg_ts": m, "stddev_ts": sd, "samples_ts": samples,
            "first_run_ms": first_run_ms, "median_ts": median, "min_ts": lo, "max_ts": hi,
        }));
        if args.profile.as_deref() == Some("stamps") {
            if !konyok_backend::stamps::begin() {
                return Err(Error::Unsupported(
                    "--profile stamps: this build has no wgpu runtime".into(),
                ));
            }
            let wall = f(seed);
            let trace = konyok_backend::stamps::end(&dev);
            let wall_ms = wall? * 1e3;
            let report = konyok_backend::stamps::summarize(&trace);
            eprintln!(
                "--- profile stamps: {name} ---\n{}",
                report.format(Some(wall_ms))
            );
            if let Some(dir) = &konyok_config::section::<konyok_config::fixed::Exec>().stamps_trace
            {
                let (dispatches, submits) = konyok_backend::stamps::csv(&trace);
                for (file, text) in [("stamps", dispatches), ("submits", submits)] {
                    let path = PathBuf::from(&dir).join(format!("{name}.{file}.csv"));
                    std::fs::write(&path, text).map_err(|source| Error::Io {
                        context: path.display().to_string(),
                        source,
                    })?;
                }
            }
            profiles.insert(
                name,
                serde_json::json!({ "wall_ms": wall_ms, "stamps": report }),
            );
        } else if let Some(p) = &args.profile {
            konyok_ops::profile::report_and_reset();
            let watch = if p == "kernels" {
                let _ = konyok_backend::kernels::report_and_reset();
                konyok_backend::kernels::watch()
            } else {
                konyok_ops::profile::set_mode(p);
                None
            };
            f(seed)?;
            let ops = konyok_ops::profile::report_and_reset();
            konyok_ops::profile::set_mode("0");
            let kern = if watch.is_some() {
                konyok_backend::kernels::report_and_reset()
            } else {
                String::new()
            };
            #[allow(
                clippy::drop_non_drop,
                reason = "kernels::Watch is a unit struct without a Drop in builds without the kernel profiler"
            )]
            drop(watch);
            if !ops.is_empty() {
                eprintln!("--- profile ops: {name} ---\n{ops}");
            }
            if !kern.is_empty() {
                eprintln!("--- profile kernels: {name} ---\n{kern}");
            }
            profiles.insert(name, serde_json::json!({ "ops": ops, "kernels": kern }));
        }
        Ok(())
    };
    let at = if args.depth > 0 {
        format!(" @ d{}", args.depth)
    } else {
        String::new()
    };
    if args.n_prompt > 0 {
        run(
            format!("pp{}{at}", args.n_prompt),
            args.n_prompt,
            &mut pp,
            &mut seed,
        )?;
    }
    if args.n_gen > 0 {
        let mut tg = tg;
        run(
            format!("tg{}{at}", args.n_gen),
            args.n_gen,
            &mut tg,
            &mut seed,
        )?;
    }
    Ok(serde_json::json!({
        "engine": konyok_core::ident::NAME,
        "version": env!("CARGO_PKG_VERSION"),
        "revision": option_env!("KONYOK_ENGINE_REVISION").unwrap_or("unknown"),
        "model": args.model,
        "device": args.device,
        "numerics": format!("{numerics:?}"),
        "prefill_gemm": super::prefill_gemm::current(),
        "n_ctx": n_ctx,
        "cache": caches.as_ref().map_or("device", |(_, c)| c.kind()),
        "ubatch": args.ubatch,
        "depth": args.depth,
        "reps": args.reps,
        "load_ms": load_ms,
        "open_ms": open_ms,
        "device_ms": device_ms,
        "model_ms": model_ms,
        "results": results,
        "profiles": profiles,
    }))
}

/// `KONYOK_BENCH_TRACE=<file>`: per tg step `B,forward start,token on host,done,token id` (s, the
/// host-uptime clock of `CUBECL_WGPU_NATIVE_TRACE`), appended.
fn step_trace() -> Option<std::io::BufWriter<std::fs::File>> {
    let path = crate::knobs::bench::get().trace.as_ref()?;
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .ok()
        .map(std::io::BufWriter::new)
}

/// Seconds on the clock `NSProcessInfo.systemUptime` reads (mach absolute time).
fn uptime_s() -> f64 {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn clock_gettime_nsec_np(clock_id: u32) -> u64;
        }
        const CLOCK_UPTIME_RAW: u32 = 8;
        // SAFETY: a plain libc clock read.
        unsafe { clock_gettime_nsec_np(CLOCK_UPTIME_RAW) as f64 * 1e-9 }
    }
    #[cfg(not(target_os = "macos"))]
    {
        static T0: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
        T0.get_or_init(Instant::now).elapsed().as_secs_f64()
    }
}

#[cfg(test)]
mod tests {
    use super::summary;

    #[test]
    fn summary_of_unsorted_samples_reports_median_min_max() {
        assert_eq!(summary(&[1.0, 2.0, 9.0, 3.0, 4.0]), (3.0, 1.0, 9.0));
        assert_eq!(summary(&[1.0, 3.0]), (2.0, 1.0, 3.0));
    }
}
