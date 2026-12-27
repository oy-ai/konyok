// SPDX-License-Identifier: Apache-2.0

//! L1 throughput / latency / memory bench: every answered case of the golden corpus, sequentially
//! (one call at a time, as laya-serve's single worker), through the same wire logic as
//! `POST /v1/systemone`; reports median / p95 / max per call, calls per second, and peak RSS
//! (`VmHWM`) with both checkpoints loaded. Run in release on a fixed thread budget:
//!
//! ```sh
//! KONYOK_MOUNT_MODELS=1 KONYOK_THREADS=4 scripts/cargo.sh run --release -p konyok-model-laya --example laya_bench -- \
//!     [--only <case id>] [--requests <jsonl>] [--passes N] [--out /target/laya-bench.json] [--python-bench bench-N.jsonl]
//! ```
//!
//! `--python-bench` reads a laya-serve run of `tools/laya-golden/scripts/record.sh bench N` (same
//! corpus, `latency_ms` per case) measured back to back on the same CPUs, and reports the L1 ratio:
//! the reference's median call time over ours (>= 0.20 passes), and the same over total time.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::print_stdout)]

use konyok_graph::LoadOptions;
use konyok_laya_golden::{Auth, Request, golden_dir, load_corpus};
use konyok_model_laya::systemone;
use konyok_ops::NumericsProfile;
use serde_json::json;
use std::time::Instant;

const SNAPSHOT: &str =
    "hub/models--convaiinnovations--laya/snapshots/7b928d828b7b0e022f929d9bd2e44165aa270148";

fn vm(field: &str) -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = s.lines().find(|l| l.starts_with(field))?;
    line.split_whitespace().nth(1)?.parse().ok()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |k: &str| {
        args.iter()
            .position(|a| a == k)
            .and_then(|i| args.get(i + 1).cloned())
    };
    if let (Some(rust), Some(py)) = (arg("--compare"), arg("--python-bench")) {
        let doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&rust).unwrap()).unwrap();
        let per_case = doc["cases"].as_array().cloned().unwrap_or_default();
        let mut summary = doc["summary"].clone();
        summary["python"] = compare(&per_case, &py);
        println!("{summary:#}");
        if let Some(out) = arg("--out") {
            std::fs::write(
                out,
                serde_json::to_string_pretty(&json!({"summary": summary})).unwrap(),
            )
            .unwrap();
        }
        return;
    }
    let only = arg("--only");
    let passes: usize = arg("--passes").map_or(1, |p| p.parse().unwrap());
    let root = konyok_model_laya::knobs::laya::get()
        .models
        .clone()
        .expect("KONYOK_MODELS_LAYA");
    let t = Instant::now();
    let model = konyok_model_laya::open(
        &root.join(SNAPSHOT),
        "flex",
        &LoadOptions {
            numerics: NumericsProfile::TorchF32,
            ..LoadOptions::default()
        },
    )
    .unwrap();
    let load_s = t.elapsed().as_secs_f64();
    let rss_loaded = vm("VmRSS:");
    let cases: Vec<(String, Request)> = match arg("--requests") {
        Some(path) => std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                let v: serde_json::Value = serde_json::from_str(l).unwrap();
                let id = v["id"].as_str().unwrap().to_string();
                (id, serde_json::from_value(v).unwrap())
            })
            .collect(),
        None => load_corpus(&golden_dir())
            .unwrap()
            .into_iter()
            .filter(|c| c.live.status == 200)
            .map(|c| (c.id, c.request))
            .collect(),
    };
    let key = "bench";
    let mut per_case = Vec::new();
    let mut times = Vec::new();
    let t_all = Instant::now();
    for pass in 0..passes {
        for (id, request) in &cases {
            if request.auth != Auth::Valid {
                continue;
            }
            if only.as_ref().is_some_and(|o| o != id) {
                continue;
            }
            let body = request.body_bytes().unwrap();
            let auth = format!("Bearer {key}");
            let t0 = Instant::now();
            let reply = match systemone::pre_check(Some(key), Some(auth.as_bytes()), &body) {
                Err(r) => r,
                Ok(req) => systemone::reply_of(konyok_graph::ServiceModel::call(
                    &model,
                    &req,
                    &Default::default(),
                )),
            };
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let status = reply.status().as_u16();
            if pass + 1 == passes {
                times.push(ms);
                per_case.push(json!({"id": id, "ms": ms, "status": status,
                    "tokens": reply.body()["usage"]["input_tokens"]}));
            }
            if only.is_some() {
                println!("{id} pass {pass}: {ms:.1} ms (status {status})");
            }
        }
    }
    let total_s = t_all.elapsed().as_secs_f64();
    let mut sorted = times.clone();
    sorted.sort_by(f64::total_cmp);
    let pick = |q: f64| {
        sorted
            .get(((sorted.len() as f64 - 1.0) * q).round() as usize)
            .copied()
    };
    let summary = json!({
        "threads": konyok_config::foreign("RAYON_NUM_THREADS"),
        "load_s": load_s,
        "calls": times.len(),
        "passes": passes,
        "median_ms": pick(0.5),
        "p95_ms": pick(0.95),
        "max_ms": sorted.last(),
        "mean_ms": times.iter().sum::<f64>() / times.len().max(1) as f64,
        "calls_per_s_last_pass": times.len() as f64 / (times.iter().sum::<f64>() / 1e3),
        "over_5s": times.iter().filter(|&&t| t > 5000.0).count(),
        "rss_loaded_kib": rss_loaded,
        "vm_hwm_kib": vm("VmHWM:"),
        "total_s": total_s,
        "loadavg": std::fs::read_to_string("/proc/loadavg").ok(),
    });
    let mut summary = summary;
    if let Some(pb) = arg("--python-bench") {
        summary["python"] = compare(&per_case, &pb);
    }
    println!("{summary:#}");
    for (phase, secs, n) in konyok_model_laya::profile::report() {
        println!("profile {phase:<20} {secs:9.3} s  {n} spans");
    }
    if let Some(out) = arg("--out") {
        std::fs::write(
            out,
            serde_json::to_string_pretty(&json!({"summary": summary, "cases": per_case})).unwrap(),
        )
        .unwrap();
    }
}

/// The L1 ratio against a laya-serve bench run (`record.sh bench N`): matched answered cases.
fn compare(per_case: &[serde_json::Value], python_jsonl: &str) -> serde_json::Value {
    let text = std::fs::read_to_string(python_jsonl).unwrap();
    let ours: std::collections::HashMap<String, f64> = per_case
        .iter()
        .map(|c| {
            (
                c["id"].as_str().unwrap().to_string(),
                c["ms"].as_f64().unwrap(),
            )
        })
        .collect();
    let (mut py, mut rs) = (Vec::new(), Vec::new());
    for l in text.lines().filter(|l| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(l).unwrap();
        let (Some(id), Some(ms)) = (v["id"].as_str(), v["latency_ms"].as_f64()) else {
            continue;
        };
        if v["status"] == 200
            && let Some(&o) = ours.get(id)
        {
            py.push(ms);
            rs.push(o);
        }
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
    };
    let (py_total, rs_total) = (py.iter().sum::<f64>(), rs.iter().sum::<f64>());
    let (pm, rm) = (med(&mut py), med(&mut rs));
    json!({
        "file": python_jsonl, "matched_calls": py.len(), "median_ms": pm, "max_ms": py.last(),
        "over_5s": py.iter().filter(|&&t| t > 5000.0).count(),
        "rust_median_ms": rm, "ratio_median": pm / rm, "ratio_total": py_total / rs_total,
    })
}
