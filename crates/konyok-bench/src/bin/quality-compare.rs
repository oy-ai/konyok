// SPDX-License-Identifier: Apache-2.0
use konyok_bench::quality;
use std::path::Path;
use std::process::ExitCode;

#[allow(clippy::print_stdout)]
fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: quality-compare <exact.jsonl> <fast.jsonl>");
        return ExitCode::from(2);
    }
    match quality::compare_files(Path::new(&args[1]), Path::new(&args[2])) {
        Ok(report) => {
            println!(
                "prompts {} steps {} mean_kl {:.6} max_kl {:.6} agreement {:.4} worst {}",
                report.prompts,
                report.steps,
                report.mean_kl,
                report.max_kl,
                report.agreement,
                report.worst_prompt
            );
            for problem in &report.problems {
                eprintln!("breach: {problem}");
            }
            if report.pass {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err(err) => {
            eprintln!("quality-compare: {err}");
            ExitCode::from(2)
        }
    }
}
