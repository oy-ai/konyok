// SPDX-License-Identifier: Apache-2.0

//! Env-gated per-op profiler for the forward pass (a measurement aid, not a feature).
//!
//! `KONYOK_PROFILE=1` makes [`time`] record wall time per op category; `KONYOK_PROFILE=sync` additionally
//! drains the device queue (`Device::sync`) before and after every recorded op, so the numbers are
//! the device's own time per op instead of the host's enqueue time. [`report_and_reset`] prints the
//! accumulated table (and clears it) — `konyok dump` calls it after every case.
//!
//! Disabled, [`time`] is just `f()`: one `OnceLock` read per op.

use burn::tensor::Device;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// The op categories the forward is timed by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    /// Quantised matmul (`konyok_graph::Linear::forward`).
    Matmul,
    /// The attention kernel (flash attention over the KV cache).
    Attention,
    /// The GDN (delta rule) kernel.
    Gdn,
    /// The short convolution of the GDN block.
    Conv,
    /// KV / recurrent-state append and state update.
    KvAppend,
    /// RMSNorm / L2 / norm+RoPE, fused or not.
    Norm,
    /// Everything else the graph does (embedding, silu/sigmoid gates, output select).
    Other,
}

const N: usize = 7;
const NAMES: [&str; N] = [
    "matmul",
    "attention",
    "gdn",
    "conv",
    "kv_append",
    "norm",
    "other",
];

static NANOS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static COUNT: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

/// One matmul shape: who it is, its shape, nanos, calls, the slowest single call (the first call of
/// a shape carries CubeCL's shader compilation, so the report separates it out).
struct ShapeEntry {
    site: String,
    format: &'static str,
    rows: usize,
    cols: usize,
    tokens: usize,
    ns: u64,
    calls: u64,
    max_ns: u64,
}

static SHAPES: OnceLock<std::sync::Mutex<Vec<ShapeEntry>>> = OnceLock::new();

/// 0 = off, 1 = wall clock, 2 = wall clock with a device sync around every op.
fn parse(s: &str) -> Option<u8> {
    match s.trim() {
        "" | "0" | "off" => Some(0),
        "1" | "on" | "wall" => Some(1),
        "sync" => Some(2),
        _ => None,
    }
}

/// Set by a CLI flag (`konyok dump --profile`), which wins over `KONYOK_PROFILE`.
static OVERRIDE: AtomicU64 = AtomicU64::new(u64::MAX);

/// Force the mode (`"off"`, `"1"`, `"sync"`); an unrecognised value is ignored.
pub fn set_mode(s: &str) {
    if let Some(m) = parse(s) {
        OVERRIDE.store(u64::from(m), Ordering::Relaxed);
    }
}

fn mode() -> u8 {
    let o = OVERRIDE.load(Ordering::Relaxed);
    if o != u64::MAX {
        return o as u8;
    }
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        konyok_config::section::<konyok_config::fixed::Exec>()
            .profile
            .as_deref()
            .and_then(parse)
            .unwrap_or(0)
    })
}

/// Whether `KONYOK_PROFILE` enabled the profiler.
pub fn enabled() -> bool {
    mode() != 0
}

/// Whether every op is surrounded by a `Device::sync` (so the numbers are device time).
pub fn sync_each() -> bool {
    mode() == 2
}

/// Run `f`, recording its time under `op` when the profiler is on.
pub fn time<R>(op: Op, dev: &Device, f: impl FnOnce() -> R) -> R {
    if !enabled() {
        return f();
    }
    if sync_each() {
        let _ = dev.sync();
    }
    let t0 = Instant::now();
    let r = f();
    if sync_each() {
        let _ = dev.sync();
    }
    let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
    NANOS[op as usize].fetch_add(ns, Ordering::Relaxed);
    COUNT[op as usize].fetch_add(1, Ordering::Relaxed);
    r
}

/// Run a `rows × cols` by `[tokens, cols]` matmul, recording it under [`Op::Matmul`] and, when the
/// profiler is on, also under its site and shape (so the report can name the expensive ones).
pub fn time_matmul<R>(
    site: &str,
    format: &'static str,
    rows: usize,
    cols: usize,
    tokens: usize,
    dev: &Device,
    f: impl FnOnce() -> R,
) -> R {
    if !enabled() {
        return f();
    }
    let t0 = Instant::now();
    let r = time(Op::Matmul, dev, f);
    let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let mut shapes = SHAPES
        .get_or_init(|| std::sync::Mutex::new(Vec::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    match shapes
        .iter_mut()
        .find(|s| s.format == format && s.rows == rows && s.cols == cols && s.tokens == tokens)
    {
        Some(s) => {
            s.ns += ns;
            s.calls += 1;
            s.max_ns = s.max_ns.max(ns);
        }
        None => shapes.push(ShapeEntry {
            site: site.to_string(),
            format,
            rows,
            cols,
            tokens,
            ns,
            calls: 1,
            max_ns: ns,
        }),
    }
    r
}

/// The per-site matmul table since the last reset, most expensive first (empty when the profiler is
/// off).
pub fn report_shapes() -> String {
    if !enabled() {
        return String::new();
    }
    let Some(m) = SHAPES.get() else {
        return String::new();
    };
    let shapes = m.lock().unwrap_or_else(|e| e.into_inner());
    let total: u64 = shapes.iter().map(|s| s.ns).sum();
    let mut rows: Vec<&ShapeEntry> = shapes.iter().collect();
    rows.sort_by_key(|a| std::cmp::Reverse(a.ns));
    let mut s = String::new();
    for e in rows.iter().take(20) {
        let steady_n = e.calls.saturating_sub(1).max(1);
        let steady_ns = (e.ns - e.max_ns) as f64 / steady_n as f64;
        let tmacs =
            (e.rows as f64) * (e.cols as f64) * (e.tokens as f64) / steady_ns.max(1.0) / 1e3;
        let share = if total == 0 {
            0.0
        } else {
            100.0 * e.ns as f64 / total as f64
        };
        s.push_str(&format!(
            "{:<26} {:>6}x{:<6} t{:<5} {:<6} {share:>5.1}%  steady {:>9.1} us  first {:>9.1} us  {tmacs:>6.2} TMAC/s  {:>4} calls\n",
            e.site,
            e.rows,
            e.cols,
            e.tokens,
            e.format,
            steady_ns / 1e3,
            e.max_ns as f64 / 1e3,
            e.calls
        ));
    }
    s
}

/// The table since the last reset (empty when the profiler is off).
pub fn report() -> String {
    if !enabled() {
        return String::new();
    }
    let total: u64 = (0..N).map(|i| NANOS[i].load(Ordering::Relaxed)).sum();
    let mut s = String::new();
    for (i, name) in NAMES.iter().enumerate() {
        let ns = NANOS[i].load(Ordering::Relaxed);
        let n = COUNT[i].load(Ordering::Relaxed);
        let share = if total == 0 {
            0.0
        } else {
            100.0 * ns as f64 / total as f64
        };
        let per = if n == 0 {
            0.0
        } else {
            ns as f64 / n as f64 / 1e3
        };
        s.push_str(&format!(
            "{name:<10} {:>9.1} ms  {share:>5.1}%  {n:>6} calls  {per:>8.1} us/call\n",
            ns as f64 / 1e6
        ));
    }
    s.push_str(&format!("{:<10} {:>9.1} ms\n", "total", total as f64 / 1e6));
    s
}

/// [`report`], then clear the counters.
pub fn report_and_reset() -> String {
    if !enabled() {
        return String::new();
    }
    let s = format!("{}{}", report(), report_shapes());
    for i in 0..N {
        NANOS[i].store(0, Ordering::Relaxed);
        COUNT[i].store(0, Ordering::Relaxed);
    }
    if let Some(m) = SHAPES.get() {
        m.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dev() -> Device {
        konyok_backend::open(&"flex".parse().unwrap()).unwrap()
    }

    /// One test, because the mode is process-global (tests share a process): off is transparent and
    /// silent; on still returns `f()`'s value, names the op and the matmul shape, and a reset clears
    /// the counters.
    #[test]
    fn profiler_passes_through_and_records() {
        set_mode("off");
        let dev = dev();
        assert_eq!(time(Op::Matmul, &dev, || 7), 7);
        assert!(!enabled());
        assert!(report_and_reset().is_empty());

        set_mode("1");
        assert_eq!(time(Op::Attention, &dev, || 11), 11);
        assert_eq!(time_matmul("wq", "pq2_0", 64, 128, 3, &dev, || 13), 13);
        let table = report_and_reset();
        assert!(table.contains("attention"), "{table}");
        assert!(table.contains("wq"), "{table}");
        assert!(table.contains("64x128"), "{table}");
        let after = report_and_reset();
        let attn = after.lines().find(|l| l.starts_with("attention")).unwrap();
        assert!(attn.contains(" 0 calls"), "not cleared: {attn}");
        assert!(!after.contains("wq"), "not cleared: {after}");
        set_mode("off");
    }
}
