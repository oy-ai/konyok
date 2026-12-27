// SPDX-License-Identifier: Apache-2.0

//! Per-kernel GPU time, measured by CubeCL itself (a measurement aid, not a feature).
//!
//! `konyok-ops::profile` times *ops* (matmul, attention, ...) on the host clock; this module asks the
//! runtime for each launch's own **device** time, so a report can say which kernel (not which op)
//! the pass spends its time in. It installs a CubeCL
//! [`LaunchObserver`](cubecl::logging::LaunchObserver) that requests
//! [`TimingRequest::Deferred`](cubecl::logging::TimingRequest::Deferred): every launch is bracketed
//! by device timestamps and the measurement is read back after the pass, so the numbers are the
//! kernels' own durations rather than the host's enqueue time. On Metal the read-back waits for the
//! window (the backend's own docs say so), which serialises the launches being measured — the pass
//! under observation runs slower than the real one, but each kernel's figure is its GPU time.
//!
//! Enabled only by `konyok dump --profile kernels` (or `KONYOK_PROFILE=kernels`); with the profiler
//! off nothing here is installed and the launch path keeps its ordinary fast route.

#[cfg(any(
    feature = "cube-cpu",
    feature = "cuda",
    feature = "metal",
    feature = "vulkan",
    feature = "rocm"
))]
pub use with_cube::*;

/// No CubeCL runtime: there is nothing to observe, and the calls are no-ops so callers need no
/// `cfg`. Keeps `dump` free of backend-feature knowledge.
#[cfg(not(any(
    feature = "cube-cpu",
    feature = "cuda",
    feature = "metal",
    feature = "vulkan",
    feature = "rocm"
)))]
pub use without_cube::*;

#[cfg(any(
    feature = "cube-cpu",
    feature = "cuda",
    feature = "metal",
    feature = "vulkan",
    feature = "rocm"
))]
mod with_cube {
    use crate::cubecl::logging::{
        Duration, LaunchObservation, LaunchObserver, ProfileDuration, TimingMethod, TimingRequest,
    };
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex, OnceLock};

    /// One measurement: kept unread (the ordinary `Deferred` path) or already read back by the
    /// launch path (when the profiling logger took it).
    enum Kept {
        Unread(ProfileDuration),
        Read(Duration, TimingMethod),
    }

    struct Times(Mutex<Vec<(&'static str, Kept)>>);

    impl LaunchObserver for Times {
        fn launched(&self, _kernel: &'static str) {}

        fn timing(&self) -> TimingRequest {
            TimingRequest::Deferred
        }

        fn profiled(&self, kernel: &'static str, profile: ProfileDuration) {
            self.0
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((kernel, Kept::Unread(profile)));
        }

        /// The profiling logger reads the measurements instead of us when it is on
        /// (`KONYOK_PROFILE` levels past `ExecutionOnly`); keep the duration so the report is not
        /// silently empty then.
        fn timed(&self, kernel: &'static str, duration: Duration, method: TimingMethod) {
            self.0
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((kernel, Kept::Read(duration, method)));
        }
    }

    fn observer() -> &'static Arc<Times> {
        static OBS: OnceLock<Arc<Times>> = OnceLock::new();
        OBS.get_or_init(|| Arc::new(Times(Mutex::new(Vec::new()))))
    }

    /// A guard that watches every launch until dropped; `None` never (the type is returned so a
    /// caller can keep it alive in a variable without knowing the backend's features).
    #[must_use = "the observation ends as soon as the guard is dropped"]
    #[derive(Debug)]
    pub struct Watch {
        _guard: LaunchObservation,
    }

    /// Start observing kernel launches (process-wide).
    pub fn watch() -> Option<Watch> {
        Some(Watch {
            _guard: LaunchObservation::new(observer().clone()),
        })
    }

    /// The table of kernels launched since the last reset, most expensive first; then clear it.
    /// Empty when nothing was observed.
    pub fn report_and_reset() -> String {
        let taken = {
            let mut v = observer().0.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *v)
        };
        if taken.is_empty() {
            return String::new();
        }
        let mut table: BTreeMap<&'static str, (Duration, usize, TimingMethod)> = BTreeMap::new();
        for (kernel, kept) in taken {
            let (duration, method) = match kept {
                Kept::Read(d, m) => (d, m),
                Kept::Unread(profile) => {
                    let method = profile.timing_method();
                    let Some(ticks) = cubecl_environment::future::block_on(profile.resolve())
                    else {
                        continue;
                    };
                    (ticks.duration(), method)
                }
            };
            let e = table.entry(kernel).or_insert((Duration::ZERO, 0, method));
            e.0 += duration;
            e.1 += 1;
        }
        format_table(&table)
    }

    fn format_table(table: &BTreeMap<&'static str, (Duration, usize, TimingMethod)>) -> String {
        let total: Duration = table.values().map(|(d, _, _)| *d).sum();
        let mut rows: Vec<_> = table.iter().collect();
        rows.sort_by_key(|(_, (d, _, _))| std::cmp::Reverse(*d));
        let mut s = String::new();
        for (name, (d, calls, method)) in rows {
            let share = if total.is_zero() {
                0.0
            } else {
                100.0 * d.as_secs_f64() / total.as_secs_f64()
            };
            let per = d.as_secs_f64() / (*calls as f64).max(1.0) * 1e6;
            let clock = match method {
                TimingMethod::Device => "",
                TimingMethod::System => " (host clock)",
            };
            s.push_str(&format!(
                "{name:<28} {:>9.2} ms  {share:>5.1}%  {calls:>7} calls  {per:>9.1} us/call{clock}\n",
                d.as_secs_f64() * 1e3
            ));
        }
        s.push_str(&format!(
            "{:<28} {:>9.2} ms\n",
            "total",
            total.as_secs_f64() * 1e3
        ));
        s
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// The report ranks by time, counts calls, and marks a host-clock measurement; a reset
        /// clears it. (No observation is installed: tests share the process.)
        #[test]
        fn the_table_ranks_counts_and_marks_the_clock() {
            let mut t: BTreeMap<&'static str, (Duration, usize, TimingMethod)> = BTreeMap::new();
            t.insert(
                "gemv",
                (Duration::from_micros(900), 9, TimingMethod::Device),
            );
            t.insert(
                "norm",
                (Duration::from_micros(100), 4, TimingMethod::System),
            );
            let s = format_table(&t);
            let gemv = s.lines().find(|l| l.starts_with("gemv")).unwrap();
            let norm = s.lines().find(|l| l.starts_with("norm")).unwrap();
            assert!(gemv.contains("100.0 us/call"), "{gemv}");
            assert!(!gemv.contains("host clock"), "{gemv}");
            assert!(norm.contains("25.0 us/call"), "{norm}");
            assert!(norm.contains("host clock"), "{norm}");
            assert!(s.find("gemv").unwrap() < s.find("norm").unwrap());
            assert!(s.contains("total"), "{s}");
        }
    }
}

#[cfg(not(any(
    feature = "cube-cpu",
    feature = "cuda",
    feature = "metal",
    feature = "vulkan",
    feature = "rocm"
)))]
mod without_cube {
    /// See the crate module: no runtime, nothing to watch.
    #[must_use = "the observation ends as soon as the guard is dropped"]
    #[derive(Debug)]
    pub struct Watch;

    /// No CubeCL runtime: nothing to observe.
    pub fn watch() -> Option<Watch> {
        None
    }

    /// No CubeCL runtime: no report.
    pub fn report_and_reset() -> String {
        String::new()
    }
}
