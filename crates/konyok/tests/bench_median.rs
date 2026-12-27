// SPDX-License-Identifier: Apache-2.0

//! The `bench` report's summary fields: the default `-r` is 5 timed reps, and every `results[]`
//! entry carries `median_ts` / `min_ts` / `max_ts` next to `avg_ts` / `stddev_ts` / `samples_ts`,
//! consistent with the samples (an odd count's median is its middle element, an even count's the
//! mean of the two middle ones). Accept: `cargo test -p konyok --test bench_median`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// One `bench` run on the tiny qwen3 checkpoint (no `-r`: the default), shared by both tests.
fn run_bench() -> (PathBuf, serde_json::Value) {
    let dir = konyok_testkit::tiny::scratch_dir("bench-median");
    let model = konyok_testkit::tiny::mdf::write("qwen3", &dir, 7).unwrap();
    let output: Output = Command::new(env!("CARGO_BIN_EXE_konyok"))
        .args([
            "bench",
            "--model",
            model.to_str().unwrap(),
            "--device",
            "flex",
            "--ubatch",
            "4",
            "-p",
            "8",
            "-n",
            "4",
        ])
        .env("KONYOK_MEM_GUARD", "off")
        .env_remove("KONYOK_HOST_DEVICE")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "exit {:?}\nstderr:\n{}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr)
    );
    let doc: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    (dir, doc)
}

/// The shared run's directory and report (the tiny model makes the run take seconds).
fn bench_once() -> (&'static Path, &'static serde_json::Value) {
    static SHARED: std::sync::OnceLock<(PathBuf, serde_json::Value)> = std::sync::OnceLock::new();
    let (dir, doc) = SHARED.get_or_init(run_bench);
    (dir.as_path(), doc)
}

/// The default rep count is 5 and every test reports 5 samples.
#[test]
fn default_reps_is_five_with_five_samples() {
    let (dir, doc) = bench_once();
    assert_eq!(doc["reps"].as_u64(), Some(5), "{doc}");
    let results = doc["results"].as_array().unwrap();
    assert!(!results.is_empty(), "{doc}");
    for entry in results {
        let samples = entry["samples_ts"].as_array().unwrap();
        assert_eq!(samples.len(), 5, "{entry}");
    }
    konyok_testkit::tiny::cleanup(dir);
}

/// `median_ts` / `min_ts` / `max_ts` (and the kept `avg_ts` / `stddev_ts`) match the samples.
#[test]
fn median_min_max_match_the_samples() {
    let (dir, doc) = bench_once();
    for entry in doc["results"].as_array().unwrap() {
        let samples: Vec<f64> = entry["samples_ts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|sample| sample.as_f64().unwrap())
            .collect();
        let mut sorted: Vec<f64> = samples.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let mid = sorted.len() / 2;
        let median = if sorted.len() % 2 == 1 {
            sorted[mid]
        } else {
            (sorted[mid - 1] + sorted[mid]) / 2.0
        };
        let mean = samples.iter().sum::<f64>() / samples.len() as f64;
        let variance = if samples.len() > 1 {
            samples.iter().map(|s| (s - mean) * (s - mean)).sum::<f64>()
                / (samples.len() as f64 - 1.0)
        } else {
            0.0
        };
        let expected = [
            ("avg_ts", mean),
            ("stddev_ts", variance.sqrt()),
            ("median_ts", median),
            ("min_ts", sorted[0]),
            ("max_ts", sorted[sorted.len() - 1]),
        ];
        for (field, want) in expected {
            let got = entry[field].as_f64().unwrap();
            assert!(
                (got - want).abs() < 1e-9,
                "{field}: {got} vs {want} in {entry}"
            );
        }
    }
    konyok_testkit::tiny::cleanup(dir);
}
