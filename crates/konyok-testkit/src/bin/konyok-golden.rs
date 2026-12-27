// SPDX-License-Identifier: Apache-2.0

//! `konyok-golden`: the konyok-testkit golden checks from the command line (oracle spike, job-runner verdicts).
//!
//! ```text
//! konyok-golden compare --rule l2|l3|spike --got DIR --want DIR [--json OUT] [--detail]
//! konyok-golden headers DIR...                    # every golden header has complete provenance
//! konyok-golden digest DIR                        # sha256 of every deterministic file (rerun == bit-identical)
//! konyok-golden same DIR DIR                      # two dumps are bit-identical (digest equality)
//! konyok-golden verdict-l3 --got DIR --want DIR [--want-aa DIR] --cpu DIR --long-got DIR --long-want DIR
//!                    [--speed-gate off|on] --out verdict.json
//! ```
//! Exit codes: 0 pass, 1 fail, 2 usage / unreadable input. A verdict file is written even on fail.

use clap::{Parser, Subcommand};
use konyok_testkit::compare::{self, Rule};
use konyok_testkit::golden::{self, Dump};
use konyok_testkit::l3;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

#[derive(Debug, Parser)]
#[command(name = "konyok-golden", about = "golden comparisons (konyok-testkit)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Debug, Subcommand)]
enum Cmd {
    /// Apply a pre-registered rule to two dumps.
    Compare {
        #[arg(long)]
        rule: String,
        #[arg(long)]
        got: PathBuf,
        #[arg(long)]
        want: PathBuf,
        /// Write the full report as JSON here.
        #[arg(long)]
        json: Option<PathBuf>,
        /// Keep per-position detail in the JSON report.
        #[arg(long)]
        detail: bool,
    },
    /// konyok M4-C7: KL(want ‖ got) and top-1 agreement of every logits position (`quality.sh`).
    Quality {
        #[arg(long)]
        got: PathBuf,
        #[arg(long)]
        want: PathBuf,
        #[arg(long, default_value_t = 0.003)]
        max_kl: f64,
        #[arg(long, default_value_t = 0.97)]
        min_top1: f64,
        #[arg(long)]
        json: Option<PathBuf>,
    },
    /// Check that every golden header of the dumps carries complete provenance.
    Headers { dirs: Vec<PathBuf> },
    /// sha256 of every file of a dump except timing.json.
    Digest { dir: PathBuf },
    /// Two dumps are bit-identical (every file except timing.json).
    Same { a: PathBuf, b: PathBuf },
    /// The L3 job-runner verdict (konyok_testkit::l3; amendment 2026-11-06): the engine on CUDA vs
    /// the llama.cpp-hh CPU dump of the same job, within llama.cpp-hh CUDA's own band against it
    /// (A/A-tightened slack ≤ 10 %), plus the ≥ 8k-token prompt and the prompt-cache probe. Decode /
    /// prefill ratios and the pre-amendment bar (rule L3 vs llama CUDA) are reported.
    VerdictL3 {
        /// konyok CUDA dump.
        #[arg(long)]
        got: PathBuf,
        /// llama.cpp-hh CUDA dump (run A).
        #[arg(long)]
        want: PathBuf,
        /// llama.cpp-hh CUDA dump (run B, the A/A).
        #[arg(long)]
        want_aa: Option<PathBuf>,
        /// llama.cpp-hh CPU dump of the same job (the reference).
        #[arg(long)]
        cpu: PathBuf,
        #[arg(long)]
        long_got: PathBuf,
        #[arg(long)]
        long_want: PathBuf,
        /// `off` (default since 11-06: speed reported, M4 owns it) or `on` (decode ≥ --min-decode-ratio gates).
        #[arg(long, default_value = "off", value_parser = ["on", "off"])]
        speed_gate: String,
        #[arg(long, default_value_t = 0.20)]
        min_decode_ratio: f64,
        #[arg(long, default_value_t = 8192)]
        min_long_prompt: usize,
        #[arg(long)]
        out: PathBuf,
    },
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            eprintln!("konyok-golden: {e}");
            ExitCode::from(2)
        }
    }
}

fn open(dir: &Path) -> Result<Dump, String> {
    Dump::open(dir).map_err(|e| e.to_string())
}

fn write_json(path: &Path, v: &impl serde::Serialize) -> Result<(), String> {
    let bytes = serde_json::to_vec_pretty(v).map_err(|e| e.to_string())?;
    std::fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))
}

#[allow(clippy::print_stdout)]
fn say(line: &str) {
    println!("{line}");
}

fn run(cli: Cli) -> Result<bool, String> {
    match cli.cmd {
        Cmd::Compare {
            rule,
            got,
            want,
            json,
            detail,
        } => {
            let rule: Rule = compare::rule(&rule).ok_or(format!("unknown rule {rule}"))?;
            let r = compare::compare_dumps(&open(&got)?, &open(&want)?, &rule);
            say(&r.summary());
            if let Some(p) = json {
                let r = if detail {
                    r.clone()
                } else {
                    r.without_detail()
                };
                write_json(&p, &r)?;
            }
            Ok(r.pass)
        }
        Cmd::Quality {
            got,
            want,
            max_kl,
            min_top1,
            json,
        } => {
            let r = compare::quality_dumps(&open(&got)?, &open(&want)?, max_kl, min_top1);
            say(&r.summary());
            for p in &r.problems {
                say(&format!("  {p}"));
            }
            if let Some(p) = json {
                write_json(&p, &r)?;
            }
            Ok(r.pass)
        }
        Cmd::Headers { dirs } => {
            let mut ok = true;
            for d in dirs {
                let problems = open(&d)?.header_problems().map_err(|e| e.to_string())?;
                if problems.is_empty() {
                    say(&format!("{}: headers complete", d.display()));
                } else {
                    ok = false;
                    for p in problems {
                        say(&format!("{}: {p}", d.display()));
                    }
                }
            }
            Ok(ok)
        }
        Cmd::Digest { dir } => {
            for (name, sha) in golden::digest_dir(&dir).map_err(|e| e.to_string())? {
                say(&format!("{sha}  {name}"));
            }
            Ok(true)
        }
        Cmd::Same { a, b } => {
            let r = compare::same_dumps(&a, &b).map_err(|e| e.to_string())?;
            say(&format!(
                "{} vs {}: {} ({} files)",
                a.display(),
                b.display(),
                if r.same { "bit-identical" } else { "DIFFERENT" },
                r.files
            ));
            for i in &r.info {
                say(&format!("  info: {i}"));
            }
            for (na, ha, nb, hb) in r.differing.iter().take(10) {
                say(&format!("  {na} {ha} != {nb} {hb}"));
            }
            Ok(r.same)
        }
        Cmd::VerdictL3 {
            got,
            want,
            want_aa,
            cpu,
            long_got,
            long_want,
            speed_gate,
            min_decode_ratio,
            min_long_prompt,
            out,
        } => verdict_l3(
            &got,
            &want,
            want_aa.as_deref(),
            &cpu,
            &long_got,
            &long_want,
            l3::L3Options {
                speed_gate: speed_gate == "on",
                min_decode_ratio,
                min_long_prompt,
            },
            &out,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn verdict_l3(
    got: &Path,
    want: &Path,
    want_aa: Option<&Path>,
    cpu: &Path,
    long_got: &Path,
    long_want: &Path,
    o: l3::L3Options,
    out: &Path,
) -> Result<bool, String> {
    let write = |verdict: &str, evidence: serde_json::Value| -> Result<(), String> {
        write_json(
            out,
            &serde_json::json!({ "verdict": verdict, "evidence": evidence }),
        )
    };
    let aa = want_aa.map(Dump::open).transpose();
    let (g, w, c, aa) = match (Dump::open(got), Dump::open(want), Dump::open(cpu), aa) {
        (Ok(g), Ok(w), Ok(c), Ok(aa)) => (g, w, c, aa),
        (g, w, c, aa) => {
            let ev = serde_json::json!({
                "got": g.err().map(|e| e.to_string()),
                "want": w.err().map(|e| e.to_string()),
                "cpu": c.err().map(|e| e.to_string()),
                "want_aa": aa.err().map(|e| e.to_string()),
            });
            write("inconclusive", ev)?;
            say("L3 INCONCLUSIVE: a dump is missing");
            return Ok(false);
        }
    };
    let (lg, lw) = (Dump::open(long_got).ok(), Dump::open(long_want).ok());
    let v = l3::judge(
        &l3::L3Dumps {
            engine: &g,
            llama_cuda: &w,
            llama_cuda_aa: aa.as_ref(),
            cpu: &c,
            long_engine: lg.as_ref(),
            long_llama_cuda: lw.as_ref(),
        },
        o,
    );
    let ev = serde_json::to_value(&v).map_err(|e| e.to_string())?;
    write(if v.pass { "pass" } else { "fail" }, ev)?;
    say(&v.summary);
    Ok(v.pass)
}
