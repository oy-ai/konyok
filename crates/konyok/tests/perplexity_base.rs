// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! `konyok perplexity` through the binary: a base file made of a tiny model's own logits scores
//! as that model, and the perplexity is the one of the file's next tokens.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_testkit::golden::Dump;
use std::path::Path;
use std::process::Command;

const CONTEXT: usize = 24;

fn run(args: &[&str], paths: &[(&str, &Path)]) -> String {
    let mut command = Command::new(env!("CARGO_BIN_EXE_konyok"));
    command.args(args);
    for (flag, path) in paths {
        command.arg(flag).arg(path);
    }
    let output = command.output().unwrap();
    let errors = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{errors}");
    String::from_utf8(output.stdout).unwrap()
}

fn log_probabilities(logits: &[f32]) -> Vec<f64> {
    let sum: f64 = logits.iter().map(|&logit| f64::from(logit).exp()).sum();
    logits
        .iter()
        .map(|&logit| f64::from(logit) - sum.ln())
        .collect()
}

/// One base row: scale, lowest value, then one `u16` per token, padded to an even count.
fn base_row(row: &[f64]) -> Vec<u8> {
    let highest = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lowest = row.iter().copied().fold(f64::INFINITY, f64::min);
    let lowest = lowest.max(highest - 16.0);
    let scale = (highest - lowest) / 65535.0;
    let mut out = Vec::new();
    out.extend((scale as f32).to_le_bytes());
    out.extend((lowest as f32).to_le_bytes());
    for value in row {
        let code = ((value - lowest) / scale).round().max(0.0) as u16;
        out.extend(code.to_le_bytes());
    }
    if row.len() % 2 == 1 {
        out.extend(0u16.to_le_bytes());
    }
    out
}

#[test]
fn a_model_scores_as_itself() {
    let dir = konyok_testkit::tiny::scratch_dir("perplexity");
    let model = konyok_testkit::tiny::qwen35::write(&dir, 5).unwrap();
    let texts = [
        "the hell in the end, the hello and the rest of it",
        "it is the rest of the hello, and in the end the hell",
    ];
    let prompts = dir.join("prompts.jsonl");
    let lines: Vec<String> = texts
        .iter()
        .enumerate()
        .map(|(index, text)| serde_json::json!({"id": index.to_string(), "text": text}).to_string())
        .collect();
    std::fs::write(&prompts, lines.join("\n")).unwrap();
    let out = dir.join("dump");
    let rows = CONTEXT.to_string();
    run(
        &["dump", "--n-logits", &rows, "--n-greedy", "1"],
        &[
            ("--model", &model),
            ("--prompts", &prompts),
            ("--out", &out),
        ],
    );
    let dump = Dump::open(&out).unwrap();
    let vocabulary = dump.index.n_vocab;
    let (mut tokens, mut data) = (Vec::new(), Vec::new());
    let (mut surprise, mut scored) = (0.0, 0);
    for case in 0..texts.len() {
        let id = case.to_string();
        let prompt = dump.greedy(&id).unwrap().prompt_tokens;
        assert!(prompt.len() >= CONTEXT, "{}", prompt.len());
        let (_, logits) = dump.logits(&id).unwrap();
        for position in CONTEXT / 2..CONTEXT - 1 {
            let row = &logits[position * vocabulary..(position + 1) * vocabulary];
            let row = log_probabilities(row);
            surprise -= row[prompt[position + 1] as usize];
            scored += 1;
            data.extend(base_row(&row));
        }
        tokens.extend(
            prompt[..CONTEXT]
                .iter()
                .flat_map(|token| token.to_le_bytes()),
        );
    }
    let mut bytes = b"_logits_".to_vec();
    for word in [CONTEXT, vocabulary, texts.len()] {
        bytes.extend((word as u32).to_le_bytes());
    }
    bytes.extend(tokens);
    bytes.extend(data);
    let base = dir.join("base.kld");
    std::fs::write(&base, bytes).unwrap();
    for ubatch in ["5", "512"] {
        let text = run(
            &["perplexity", "--ubatch", ubatch],
            &[("--model", &model), ("--kl-divergence-base", &base)],
        );
        let report: serde_json::Value = serde_json::from_str(&text).unwrap();
        let summary = &report["summary"];
        assert_eq!(summary["positions"], scored);
        assert_eq!(summary["chunks"], texts.len());
        assert_eq!(summary["same_top"]["value"], 1.0, "{summary}");
        let divergence = summary["divergence"]["maximum"].as_f64().unwrap();
        assert!(divergence.abs() < 1e-3, "{divergence}");
        let perplexity = summary["perplexity"]["value"].as_f64().unwrap();
        let expected = (surprise / f64::from(scored)).exp();
        assert!(
            (perplexity / expected - 1.0).abs() < 1e-3,
            "{perplexity} {expected}"
        );
    }
    konyok_testkit::tiny::cleanup(&dir);
}
