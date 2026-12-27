// SPDX-License-Identifier: Apache-2.0

//! Per-dispatch device timestamps of the ordinary launch stream (a measurement aid, not a
//! feature).
//!
//! [`crate::kernels`] times launches through CubeCL's profiling windows: on Metal each window
//! drains the queue first and resolves after completion, so every measured launch is a host round
//! trip and the measured pass is several times slower than the real one (a 4 s decode summed to
//! 5.8 s of "kernel time"). This module uses the wgpu runtime's *stamps* instead (the
//! `vendor/cubecl-wgpu` patch): every dispatch gets two device timestamps written as the work
//! runs, nothing waits on the host, and the records carry absolute device times. So the report
//! has, besides each kernel's own duration,
//!
//! * `busy`: the union of the kernels' intervals (device time doing our work),
//! * `idle`: the gaps between consecutive kernels inside the stamped span (the device waiting for
//!   the host: launch encoding, submission, a sync or read-back), bucketed by length,
//! * `overlap`: how much the kernels' intervals overlap (sum of durations minus `busy`).
//!
//! On Apple GPUs counters are sampled only at encoder (stage) boundaries, so a stamped dispatch
//! runs in a compute encoder of its own; the per-dispatch encoder costs a few microseconds,
//! which the report shows as the stamped span against the unstamped wall time.
//!
//! Only the wgpu runtimes (`metal`, `vulkan`) have stamps; elsewhere [`begin`] returns `false`.

use serde::Serialize;

/// One stamped dispatch, as the runtime recorded it.
#[derive(Debug, Clone, Serialize)]
pub struct Stamp {
    pub kernel: &'static str,
    pub start_ns: f64,
    pub end_ns: f64,
    pub seq: u64,
}

/// One command-buffer submission: host time (ns, the clock of
/// `konyok_wgpu_ext::stamps::host_now_ns`, which on Apple GPUs is the stamps' clock) and the number of
/// stamped dispatches encoded before it.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct HostSubmit {
    pub host_ns: f64,
    pub seq: u64,
}

/// Everything one stamped pass recorded.
#[derive(Debug, Clone, Default)]
pub struct Trace {
    /// In dispatch order.
    pub stamps: Vec<Stamp>,
    /// In submission order.
    pub submits: Vec<HostSubmit>,
    pub unstamped: u64,
    pub inside_passes: bool,
}

/// Where the device's idle time sits relative to the command-buffer submissions.
#[derive(Debug, Clone, Serialize, Default)]
pub struct SubmitStats {
    pub submissions: u64,
    /// Host `submit` returned -> the submission's first dispatch started (median, p90; us).
    /// Negative values mean the host and device clocks are not one clock: the split below is
    /// then meaningless.
    pub latency_med_us: f64,
    pub latency_p90_us: f64,
    /// Device idle at submission boundaries while the host had not submitted the next
    /// command buffer yet (host-bound: encoding, read-back, sampling).
    pub host_late_ms: f64,
    /// Device idle at submission boundaries after the host had submitted (driver / scheduling
    /// latency of a new command buffer).
    pub after_submit_ms: f64,
    /// Device idle between dispatches of one submission (encoder switches, dependencies).
    pub within_ms: f64,
}

/// One kernel's line of the report.
#[derive(Debug, Clone, Serialize)]
pub struct KernelLine {
    pub kernel: String,
    pub calls: u64,
    pub total_ms: f64,
    pub us_per_call: f64,
    /// Share of the sum of durations, in percent.
    pub share: f64,
}

/// Gaps between consecutive dispatches, by length.
#[derive(Debug, Clone, Serialize, Default)]
pub struct GapBucket {
    pub label: &'static str,
    pub count: u64,
    pub total_ms: f64,
}

/// The stamped pass, summarised.
#[derive(Debug, Clone, Serialize, Default)]
pub struct Report {
    pub dispatches: u64,
    pub unstamped: u64,
    /// `true`: timestamps between dispatches of one pass; `false`: one encoder per dispatch.
    pub inside_passes: bool,
    /// First start to last end.
    pub span_ms: f64,
    /// Union of the dispatch intervals.
    pub busy_ms: f64,
    /// Sum of the dispatch durations.
    pub sum_ms: f64,
    /// Device idle between dispatches, inside the span (`span - busy`).
    pub idle_ms: f64,
    /// `sum - busy`: time two or more dispatches overlapped.
    pub overlap_ms: f64,
    pub gaps: Vec<GapBucket>,
    pub submits: SubmitStats,
    pub kernels: Vec<KernelLine>,
}

/// Start stamping every launch (process-wide). `false`: this build has no stamps.
pub fn begin() -> bool {
    imp::begin()
}

/// Stop stamping, resolve every stamp (this syncs `dev`) and return what was recorded.
pub fn end(dev: &crate::Device) -> Trace {
    imp::end(dev)
}

/// [`end`] for code that holds a CubeCL client rather than a device (kernel-level tuners): the
/// client's queue is synced instead of the device's.
#[cfg(any(feature = "metal", feature = "vulkan"))]
pub fn end_client(client: &crate::cubecl::client::Client) -> Trace {
    imp::end_with(|| {
        let _ = cubecl_environment::future::block_on(client.sync());
    })
}

/// See the other `end_client`: no stamps in this build.
#[cfg(not(any(feature = "metal", feature = "vulkan")))]
pub fn end_client<C>(_client: &C) -> Trace {
    Trace::default()
}

/// Summarise a trace.
pub fn summarize(t: &Trace) -> Report {
    let (stamps, unstamped, inside_passes) = (&t.stamps[..], t.unstamped, t.inside_passes);
    let mut v: Vec<&Stamp> = stamps
        .iter()
        .filter(|s| s.end_ns >= s.start_ns && s.start_ns > 0.0)
        .collect();
    let mut r = Report {
        dispatches: stamps.len() as u64,
        unstamped: unstamped + (stamps.len() - v.len()) as u64,
        inside_passes,
        ..Report::default()
    };
    if v.is_empty() {
        return r;
    }
    v.sort_by(|a, b| a.start_ns.total_cmp(&b.start_ns));
    let first = v[0].start_ns;
    let last = v.iter().map(|s| s.end_ns).fold(f64::MIN, f64::max);
    const BUCKETS: [(&str, f64); 5] = [
        ("< 2 us", 2e3),
        ("2-10 us", 10e3),
        ("10-100 us", 100e3),
        ("100 us-1 ms", 1e6),
        (">= 1 ms", f64::INFINITY),
    ];
    let mut gaps: Vec<GapBucket> = BUCKETS
        .iter()
        .map(|(l, _)| GapBucket {
            label: l,
            ..GapBucket::default()
        })
        .collect();
    let (mut busy, mut sum) = (0.0f64, 0.0f64);
    let (mut cur_s, mut cur_e) = (v[0].start_ns, v[0].end_ns);
    let mut idles: Vec<(f64, &Stamp)> = Vec::new();
    for s in &v {
        sum += s.end_ns - s.start_ns;
        if s.start_ns > cur_e {
            busy += cur_e - cur_s;
            idles.push((cur_e, s));
            let gap = s.start_ns - cur_e;
            let b = BUCKETS.iter().position(|(_, hi)| gap < *hi).unwrap_or(4);
            gaps[b].count += 1;
            gaps[b].total_ms += gap / 1e6;
            cur_s = s.start_ns;
            cur_e = s.end_ns;
        } else {
            cur_e = cur_e.max(s.end_ns);
        }
    }
    busy += cur_e - cur_s;
    let mut by: std::collections::BTreeMap<&str, (u64, f64)> = Default::default();
    for s in &v {
        let e = by.entry(s.kernel).or_default();
        e.0 += 1;
        e.1 += s.end_ns - s.start_ns;
    }
    let mut kernels: Vec<KernelLine> = by
        .into_iter()
        .map(|(k, (calls, ns))| KernelLine {
            kernel: k.to_string(),
            calls,
            total_ms: ns / 1e6,
            us_per_call: ns / 1e3 / calls as f64,
            share: if sum > 0.0 { 100.0 * ns / sum } else { 0.0 },
        })
        .collect();
    kernels.sort_by(|a, b| b.total_ms.total_cmp(&a.total_ms));
    r.span_ms = (last - first) / 1e6;
    r.busy_ms = busy / 1e6;
    r.sum_ms = sum / 1e6;
    r.idle_ms = r.span_ms - r.busy_ms;
    r.overlap_ms = r.sum_ms - r.busy_ms;
    r.gaps = gaps;
    r.kernels = kernels;
    r.submits = submit_stats(&v, &t.submits, &idles);
    r
}

/// Split the device idle time by submission: see [`SubmitStats`]. `v`: the valid stamps;
/// `idles`: each device idle interval as (its start, the dispatch whose start ends it).
///
/// An idle interval ended by the first dispatch of a submission is a submission boundary: the
/// part before the host's `submit` returned is host-late, the rest is after-submit latency. Any
/// other idle interval lies inside a submission. (Idle is the union's: a gap inside one command
/// buffer that the next buffer's dispatches fill is not idle.)
fn submit_stats(v: &[&Stamp], submits: &[HostSubmit], idles: &[(f64, &Stamp)]) -> SubmitStats {
    let mut st = SubmitStats {
        submissions: submits.len() as u64,
        ..SubmitStats::default()
    };
    if submits.is_empty() {
        return st;
    }
    let cb_of = |seq: u64| submits.partition_point(|s| s.seq <= seq);
    let mut first: Vec<Option<(u64, f64)>> = vec![None; submits.len() + 1];
    for s in v {
        let k = cb_of(s.seq);
        if first[k].is_none_or(|(q, _)| s.seq < q) {
            first[k] = Some((s.seq, s.start_ns));
        }
    }
    let mut lat: Vec<f64> = first
        .iter()
        .zip(submits)
        .filter_map(|(f, sub)| f.map(|(_, start)| (start - sub.host_ns) / 1e3))
        .collect();
    for &(from, s) in idles {
        let gap = s.start_ns - from;
        let k = cb_of(s.seq);
        let is_first = first[k].is_some_and(|(q, _)| q == s.seq);
        match submits.get(k) {
            Some(sub) if is_first => {
                let late = (sub.host_ns - from).clamp(0.0, gap);
                st.host_late_ms += late / 1e6;
                st.after_submit_ms += (gap - late) / 1e6;
            }
            _ => st.within_ms += gap / 1e6,
        }
    }
    if !lat.is_empty() {
        lat.sort_by(f64::total_cmp);
        st.latency_med_us = lat[lat.len() / 2];
        st.latency_p90_us = lat[(lat.len() * 9 / 10).min(lat.len() - 1)];
    }
    st
}

impl Report {
    /// The table: totals, gap buckets, kernels by device time.
    pub fn format(&self, wall_ms: Option<f64>) -> String {
        let mut s = String::new();
        let mode = if self.inside_passes {
            "in-pass"
        } else {
            "encoder/dispatch"
        };
        s.push_str(&format!(
            "stamps ({mode}): {} dispatches ({} unstamped)\n",
            self.dispatches, self.unstamped
        ));
        if let Some(w) = wall_ms {
            s.push_str(&format!("host wall          {w:>10.2} ms\n"));
        }
        let pct = |x: f64| {
            if self.span_ms > 0.0 {
                100.0 * x / self.span_ms
            } else {
                0.0
            }
        };
        s.push_str(&format!("device span        {:>10.2} ms\n", self.span_ms));
        s.push_str(&format!(
            "device busy        {:>10.2} ms  {:>5.1}% of span\n",
            self.busy_ms,
            pct(self.busy_ms)
        ));
        s.push_str(&format!(
            "device idle (gaps) {:>10.2} ms  {:>5.1}% of span\n",
            self.idle_ms,
            pct(self.idle_ms)
        ));
        s.push_str(&format!(
            "kernel sum         {:>10.2} ms  (overlap {:.2} ms)\n",
            self.sum_ms, self.overlap_ms
        ));
        let sb = &self.submits;
        if sb.submissions > 0 {
            s.push_str(&format!(
                "submissions {:>8}: submit->start median {:.1} us, p90 {:.1} us\n",
                sb.submissions, sb.latency_med_us, sb.latency_p90_us
            ));
            s.push_str(&format!(
                "  idle, host not yet submitted {:>9.2} ms\n  idle, after submit           {:>9.2} ms\n  idle, inside a submission    {:>9.2} ms\n",
                sb.host_late_ms, sb.after_submit_ms, sb.within_ms
            ));
        }
        for g in &self.gaps {
            if g.count > 0 {
                s.push_str(&format!(
                    "  gaps {:<12} {:>8} x  {:>9.2} ms\n",
                    g.label, g.count, g.total_ms
                ));
            }
        }
        for k in &self.kernels {
            s.push_str(&format!(
                "{:<28} {:>9.2} ms  {:>5.1}%  {:>7} calls  {:>9.1} us/call\n",
                k.kernel, k.total_ms, k.share, k.calls, k.us_per_call
            ));
        }
        s
    }
}

/// The raw trace as two CSVs: the dispatches (`seq,kernel,start_ns,end_ns`) and the
/// submissions (`host_ns,seq`), times relative to the first dispatch's start.
pub fn csv(t: &Trace) -> (String, String) {
    let t0 = t
        .stamps
        .iter()
        .filter(|s| s.start_ns > 0.0)
        .map(|s| s.start_ns)
        .fold(f64::INFINITY, f64::min);
    let t0 = if t0.is_finite() { t0 } else { 0.0 };
    let mut d = String::from("seq,kernel,start_ns,end_ns\n");
    for s in &t.stamps {
        d.push_str(&format!(
            "{},{},{:.0},{:.0}\n",
            s.seq,
            s.kernel,
            s.start_ns - t0,
            s.end_ns - t0
        ));
    }
    let mut sb = String::from("host_ns,seq\n");
    for s in &t.submits {
        sb.push_str(&format!("{:.0},{}\n", s.host_ns - t0, s.seq));
    }
    (d, sb)
}

#[cfg(any(feature = "metal", feature = "vulkan"))]
mod imp {
    use super::{HostSubmit, Stamp, Trace};
    use konyok_wgpu_ext::stamps;

    pub fn begin() -> bool {
        konyok_wgpu_ext::install();
        let _ = stamps::take();
        stamps::set_enabled(true);
        true
    }

    pub fn end(dev: &crate::Device) -> Trace {
        end_with(|| {
            let _ = dev.sync();
        })
    }

    pub fn end_with(sync: impl FnOnce()) -> Trace {
        stamps::set_enabled(false);
        stamps::request_collect();
        sync();
        let taken = stamps::take();
        let mut out: Vec<Stamp> = taken
            .records
            .into_iter()
            .map(|r| Stamp {
                kernel: r.kernel,
                start_ns: r.start_ns,
                end_ns: r.end_ns,
                seq: r.seq,
            })
            .collect();
        out.sort_by_key(|s| s.seq);
        Trace {
            stamps: out,
            submits: taken
                .submits
                .into_iter()
                .map(|s| HostSubmit {
                    host_ns: s.host_ns,
                    seq: s.seq,
                })
                .collect(),
            unstamped: taken.counters.unstamped,
            inside_passes: taken.counters.inside_passes,
        }
    }
}

#[cfg(not(any(feature = "metal", feature = "vulkan")))]
mod imp {
    use super::Trace;

    pub fn begin() -> bool {
        false
    }

    pub fn end(_dev: &crate::Device) -> Trace {
        Trace::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn st(kernel: &'static str, s: f64, e: f64, seq: u64) -> Stamp {
        Stamp {
            kernel,
            start_ns: s,
            end_ns: e,
            seq,
        }
    }

    /// busy is the union, idle the gaps, overlap the double-counted time; kernels rank by time.
    ///
    /// `a` 10 us, 0.5 us idle, `b` 1 us, 100 us idle, `a` 10 us, `c` overlapping it by 2.5 us, and
    /// `z` unstamped. `a` and `b` belong to the first submission (at 500 ns); the second one comes
    /// 50 us after `b` ended, so half of the 100 us gap is host-late and half after submit.
    #[test]
    fn summary_separates_busy_idle_and_overlap() {
        let v = [
            st("a", 1_000.0, 11_000.0, 0),
            st("b", 11_500.0, 12_500.0, 1),
            st("a", 112_500.0, 122_500.0, 2),
            st("c", 120_000.0, 125_000.0, 3),
            st("z", 0.0, 0.0, 4),
        ];
        let t = Trace {
            stamps: v.to_vec(),
            submits: vec![
                HostSubmit {
                    host_ns: 500.0,
                    seq: 2,
                },
                HostSubmit {
                    host_ns: 62_500.0,
                    seq: 5,
                },
            ],
            unstamped: 1,
            inside_passes: false,
        };
        let r = summarize(&t);
        assert_eq!(r.dispatches, 5);
        assert_eq!(r.unstamped, 2);
        assert!((r.span_ms - 0.124).abs() < 1e-9, "{r:?}");
        assert!((r.busy_ms - 0.0235).abs() < 1e-9, "{r:?}");
        assert!((r.sum_ms - 0.026).abs() < 1e-9, "{r:?}");
        assert!((r.overlap_ms - 0.0025).abs() < 1e-9, "{r:?}");
        assert!((r.idle_ms - 0.1005).abs() < 1e-9, "{r:?}");
        assert_eq!(r.gaps[0].count, 1);
        assert_eq!(r.gaps[3].count, 1);
        assert_eq!(r.kernels[0].kernel, "a");
        assert_eq!(r.kernels[0].calls, 2);
        assert_eq!(r.submits.submissions, 2);
        assert!(
            (r.submits.host_late_ms - 0.05).abs() < 1e-9,
            "{:?}",
            r.submits
        );
        assert!(
            (r.submits.after_submit_ms - 0.05).abs() < 1e-9,
            "{:?}",
            r.submits
        );
        assert!(
            (r.submits.within_ms - 0.0005).abs() < 1e-9,
            "{:?}",
            r.submits
        );
        assert!(
            (r.submits.latency_med_us - 50.0).abs() < 1e-9,
            "{:?}",
            r.submits
        );
        let f = r.format(Some(1.0));
        assert!(f.contains("device idle"), "{f}");
        assert!(f.contains("host not yet submitted"), "{f}");
        let (d, sb) = csv(&t);
        assert!(
            d.starts_with("seq,kernel,start_ns,end_ns\n0,a,0,10000\n1,b,10500,11500\n"),
            "{d}"
        );
        assert_eq!(sb, "host_ns,seq\n-500,2\n61500,5\n");
    }

    #[test]
    fn an_empty_pass_is_an_empty_report() {
        let r = summarize(&Trace {
            unstamped: 3,
            inside_passes: true,
            ..Trace::default()
        });
        assert_eq!(r.unstamped, 3);
        assert_eq!(r.span_ms, 0.0);
        assert!(r.kernels.is_empty());
    }
}
