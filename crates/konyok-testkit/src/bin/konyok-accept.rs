// SPDX-License-Identifier: Apache-2.0

//! `konyok-accept`: the final acceptance judges (task integration) — every DoD level L1-L7 derived from
//! raw recorded outputs by konyok-testkit code (`konyok_testkit::accept`), never from a component's own
//! claim. `tools/acceptance/verify.sh` runs the whole chain on a clean clone.
//!
//! ```text
//! konyok-accept l1 --corpus DIR --rust F --python F [--rust-server F] [--in-process F] [--jev F] --out F
//! konyok-accept l2 --got DIR --want DIR --out F
//! konyok-accept l3 --result DIR --out F
//! konyok-accept l4 --dir DIR --schema-cases F --corpus DIR --out F
//! konyok-accept l5 --dir DIR --out F          # crates-diff.txt, proof-files.txt, conformance.log, plugin.log
//! konyok-accept l6 --log F... --out F
//! konyok-accept l7 --dir DIR --out F          # ci.log/ci.exit, ci-features.log/ci-features.exit, stubs.txt
//! konyok-accept report --provenance F --out-md F --out-json F VERDICT.json...
//! ```
//! Exit codes: 0 pass, 1 fail, 2 unreadable input. The verdict file is written even on fail.

use clap::{Parser, Subcommand};
use konyok_testkit::accept::{self, LevelVerdict};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// sha256 of `Ternary-Bonsai-2-27B-PQ2_0.gguf` (ARCHITECTURE.md §14; the golden headers carry it).
const BONSAI_SHA256: &str = "3907dc1658db1f78a9826bf8d5bcb8dc65db0d466388937af57f2294fae62ec1";

#[derive(Debug, Parser)]
#[command(
    name = "konyok-accept",
    about = "DoD acceptance judges (konyok-testkit)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Debug, Subcommand)]
enum Cmd {
    /// L1: the Laya corpus over the wire (Rust vs live replies), throughput vs Python, latency, RSS.
    L1 {
        #[arg(long)]
        corpus: PathBuf,
        #[arg(long)]
        rust: PathBuf,
        #[arg(long)]
        python: PathBuf,
        /// JSON with `server_vmhwm_kib` (the Rust server's peak RSS).
        #[arg(long)]
        rust_server: Option<PathBuf>,
        /// The in-process L1 report (`KONYOK_L1_REPORT` of plugins/konyok-model-laya/tests/l1_corpus.rs).
        #[arg(long)]
        in_process: Option<PathBuf>,
        /// the reference client's probe output (tools/acceptance/jev_probe.py, JSON lines).
        #[arg(long)]
        jev: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
    },
    /// L2: engine CPU dump vs the llama.cpp-hh CPU goldens.
    L2 {
        #[arg(long)]
        got: PathBuf,
        #[arg(long)]
        want: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// L3: re-derive the job-runner L3 job's verdict from its dumps.
    L3 {
        #[arg(long)]
        result: PathBuf,
        #[arg(long, default_value_t = 0.20)]
        min_decode_ratio: f64,
        #[arg(long, default_value_t = 8192)]
        min_long_prompt: usize,
        /// `off` (default since the 11-06 amendment: decode/prefill ratios reported, M4 owns
        /// speed) or `on` (decode ≥ --min-decode-ratio gates).
        #[arg(long, default_value = "off", value_parser = ["on", "off"])]
        speed_gate: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// L4: the server on the real models, from the driver transcripts.
    L4 {
        #[arg(long)]
        dir: PathBuf,
        #[arg(long)]
        schema_cases: PathBuf,
        #[arg(long)]
        corpus: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// L5: the third (test-only) architecture plugin added with no change under crates/.
    L5 {
        #[arg(long)]
        dir: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// L6: LoRA training, save/load and per-request serving, from the test logs.
    L6 {
        #[arg(long, num_args = 1..)]
        log: Vec<PathBuf>,
        #[arg(long)]
        out: PathBuf,
    },
    /// L7: the CI gates and the stub grep (Error::not-yet calls) on the definition-of-done paths.
    L7 {
        #[arg(long)]
        dir: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// The verification report from level verdicts.
    Report {
        #[arg(long)]
        provenance: PathBuf,
        #[arg(long)]
        out_md: PathBuf,
        #[arg(long)]
        out_json: PathBuf,
        verdicts: Vec<PathBuf>,
    },
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            eprintln!("konyok-accept: {e}");
            ExitCode::from(2)
        }
    }
}

fn read(p: &Path) -> Result<String, String> {
    std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))
}

fn read_json(p: &Path) -> Result<Value, String> {
    serde_json::from_str(&read(p)?).map_err(|e| format!("{}: {e}", p.display()))
}

fn write(out: &Path, v: &LevelVerdict) -> Result<bool, String> {
    let text = serde_json::to_string_pretty(v).map_err(|e| e.to_string())?;
    std::fs::write(out, text).map_err(|e| format!("{}: {e}", out.display()))?;
    let n = v.checks.iter().filter(|c| c.pass).count();
    eprintln!(
        "{} {} ({n}/{} gates)",
        v.level,
        if v.pass { "PASS" } else { "FAIL" },
        v.checks.len()
    );
    for f in v.failures() {
        let mut f = f;
        if f.len() > 600 {
            let mut cut = 600;
            while !f.is_char_boundary(cut) {
                cut -= 1;
            }
            f.truncate(cut);
        }
        eprintln!("  FAIL {f}");
    }
    Ok(v.pass)
}

fn exit_code(p: &Path) -> Option<i64> {
    std::fs::read_to_string(p).ok()?.trim().parse().ok()
}

fn run(cli: Cli) -> Result<bool, String> {
    match cli.cmd {
        Cmd::L1 {
            corpus,
            rust,
            python,
            rust_server,
            in_process,
            jev,
            out,
        } => {
            let jev_lines: Option<Vec<Value>> = match &jev {
                Some(p) => Some(
                    read(p)?
                        .lines()
                        .filter(|l| !l.trim().is_empty())
                        .map(|l| {
                            serde_json::from_str(l).map_err(|e| format!("{}: {e}", p.display()))
                        })
                        .collect::<Result<_, _>>()?,
                ),
                None => None,
            };
            let corpus = accept::corpus_by_id(&corpus)?;
            let rust = accept::read_wire(&rust)?;
            let python = accept::read_wire(&python)?;
            let vmhwm = match &rust_server {
                Some(p) => read_json(p)?["server_vmhwm_kib"].as_u64(),
                None => None,
            };
            let ip = match &in_process {
                Some(p) => Some(read_json(p)?),
                None => None,
            };
            let v = accept::judge_l1(&accept::L1Inputs {
                corpus: &corpus,
                rust: &rust,
                python: &python,
                rust_vmhwm_kib: vmhwm,
                jev: jev_lines.as_deref(),
                in_process: ip.as_ref(),
            });
            write(&out, &v)
        }
        Cmd::L2 { got, want, out } => write(&out, &accept::judge_l2(&got, &want)),
        Cmd::L3 {
            result,
            min_decode_ratio,
            min_long_prompt,
            speed_gate,
            out,
        } => write(
            &out,
            &accept::judge_l3(
                &result,
                min_decode_ratio,
                min_long_prompt,
                speed_gate == "on",
            ),
        ),
        Cmd::L4 {
            dir,
            schema_cases,
            corpus,
            out,
        } => {
            let main = accept::read_transcript(&dir.join("transcript-main.jsonl"))?;
            let tight = accept::read_transcript(&dir.join("transcript-tight.jsonl"))?;
            let cases = accept::read_schema_cases(&schema_cases)?;
            let corpus = accept::corpus_by_id(&corpus)?;
            let v = accept::judge_l4(&accept::L4Inputs {
                main: &main,
                tight: &tight,
                schema_cases: &cases,
                corpus: &corpus,
                server_exit: [
                    exit_code(&dir.join("server-main.exit")),
                    exit_code(&dir.join("server-tight.exit")),
                ],
                bonsai_sha256: BONSAI_SHA256,
            });
            write(&out, &v)
        }
        Cmd::L5 { dir, out } => write(&out, &judge_l5(&dir)?),
        Cmd::L6 { log, out } => {
            let mut text = String::new();
            for l in &log {
                text.push_str(&read(l)?);
                text.push('\n');
            }
            let checks = vec![
                accept::tests_passed(
                    "L6-lora-tiny-bonsai-shaped",
                    &text,
                    &[
                        "lora_training_meets_the_preregistered_bar",
                        "dense_lora_training_meets_the_bar",
                        "gradients_match_finite_differences_through_the_quantised_base",
                        "save_load_round_trips_bit_exactly",
                        "in_a_mixed_batch_an_adapter_changes_only_its_own_rows",
                        "zero_b_adapter_is_exactly_the_base_model",
                    ],
                ),
                accept::tests_passed(
                    "L6-lora-laya-head",
                    &text,
                    &[
                        "head_lora_meets_the_preregistered_bar_and_is_served_per_request",
                        "real_head_lora_flips_answers_and_is_served_per_request",
                    ],
                ),
                {
                    let skipped = text.contains("skipped: no Laya snapshot");
                    accept::Check {
                        id: "L6-real-checkpoint-ran".into(),
                        pass: !skipped,
                        detail: json!({"skipped_line_present": skipped}),
                    }
                },
                accept::tests_passed(
                    "L6-adapter-served-per-request-e2e",
                    &text,
                    &["adapters_per_request"],
                ),
            ];
            write(&out, &LevelVerdict::new("L6", checks, Value::Null))
        }
        Cmd::L7 { dir, out } => {
            let ci = read(&dir.join("ci.log")).unwrap_or_default();
            let cif = read(&dir.join("ci-features.log")).unwrap_or_default();
            let stubs = read(&dir.join("stubs.txt")).unwrap_or_else(|e| e);
            let steps = |log: &str, names: &[&str]| names.iter().all(|n| log.contains(n));
            let (_, ci_tests_ok, ci_results) = accept::parse_cargo_test_log(&ci);
            let (_, cif_tests_ok, cif_results) = accept::parse_cargo_test_log(&cif);
            let checks = vec![
                accept::Check {
                    id: "L7-ci".into(),
                    pass: exit_code(&dir.join("ci.exit")) == Some(0)
                        && steps(&ci, &["== fmt", "== clippy", "== test"])
                        && ci_tests_ok,
                    detail: json!({"exit": exit_code(&dir.join("ci.exit")), "test_result_lines": ci_results}),
                },
                accept::Check {
                    id: "L7-ci-features".into(),
                    pass: exit_code(&dir.join("ci-features.exit")) == Some(0)
                        && steps(
                            &cif,
                            &[
                                "== clippy, every backend feature",
                                "== kernel tests on cube-cpu",
                            ],
                        )
                        && cif_tests_ok,
                    detail: json!({"exit": exit_code(&dir.join("ci-features.exit")), "test_result_lines": cif_results}),
                },
                accept::Check {
                    id: "L7-no-stub-left".into(),
                    pass: stubs.trim().is_empty(),
                    detail: json!({"matches": stubs.lines().take(20).collect::<Vec<_>>()}),
                },
            ];
            write(&out, &LevelVerdict::new("L7", checks, Value::Null))
        }
        Cmd::Report {
            provenance,
            out_md,
            out_json,
            verdicts,
        } => {
            let prov = read_json(&provenance)?;
            let mut levels = Vec::new();
            for v in &verdicts {
                let l: LevelVerdict = serde_json::from_value(read_json(v)?)
                    .map_err(|e| format!("{}: {e}", v.display()))?;
                levels.push(l);
            }
            let md = accept::report_markdown("konyok M1 verification report", &prov, &levels);
            std::fs::write(&out_md, md).map_err(|e| format!("{}: {e}", out_md.display()))?;
            let all = json!({"provenance": prov, "pass": levels.iter().all(|l| l.pass), "levels": levels});
            std::fs::write(
                &out_json,
                serde_json::to_string_pretty(&all).map_err(|e| e.to_string())?,
            )
            .map_err(|e| format!("{}: {e}", out_json.display()))?;
            Ok(levels.iter().all(|l| l.pass))
        }
    }
}

/// L5 from the proof run's raw outputs (written by `tools/acceptance/l5-proof.sh`).
fn judge_l5(dir: &Path) -> Result<LevelVerdict, String> {
    let diff = read(&dir.join("crates-diff.txt"))?;
    let files = read(&dir.join("proof-files.txt"))?;
    let conf = read(&dir.join("conformance.log"))?;
    let plugin = read(&dir.join("plugin.log"))?;
    let arch = read(&dir.join("arch-id.txt"))?.trim().to_string();
    let touched: Vec<&str> = files.lines().filter(|l| !l.trim().is_empty()).collect();
    let mut checks = vec![accept::Check {
        id: "L5-empty-crates-diff".into(),
        pass: diff.trim().is_empty()
            && !touched.is_empty()
            && touched.iter().all(|f| !f.starts_with("crates/")),
        detail: json!({"crates_diff_bytes": diff.len(), "files": touched}),
    }];
    let covered = conf
        .lines()
        .any(|l| l.contains(&format!("conformance: architecture {arch} ")));
    let mut c = accept::tests_passed(
        "L5-conformance-covers-the-new-arch",
        &conf,
        &[
            "registry::model_plugins_are_registered_through_linking_only",
            "registry::every_architecture_resolves_and_loads_its_tiny_checkpoint",
            "causal_lm::every_causal_arch_has_a_tiny_checkpoint",
            "causal_lm::layout_shapes_and_cache_advance",
            "causal_lm::prefill_equals_incremental_and_chunked",
            "causal_lm::a_batch_equals_separate_forwards",
            "causal_lm::the_scheduler_reproduces_the_forward_loop",
            "causal_lm::bad_input_is_an_error_and_changes_nothing",
        ],
    );
    c.pass &= covered;
    c.detail["arch_line_seen"] = json!(covered);
    checks.push(c);
    checks.push(accept::tests_passed("L5-plugin-own-tests", &plugin, &[]));
    Ok(LevelVerdict::new("L5", checks, json!({"arch": arch})))
}
