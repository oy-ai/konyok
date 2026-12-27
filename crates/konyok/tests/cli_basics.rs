// SPDX-License-Identifier: Apache-2.0

//! Command line basics through the binary: a missing model is "not found", and no help text names
//! an internal task id.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

fn konyok() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_konyok"));
    command.stdin(Stdio::null());
    command
}

fn output(command: &mut Command) -> Output {
    command.output().unwrap()
}

fn errors(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("konyok-cli-basics-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn a_missing_model_file_is_not_found() {
    let dir = scratch("missing");
    let out = output(konyok().arg("inspect").arg(dir.join("nonexistent.gguf")));
    assert_eq!(out.status.code(), Some(2), "{}", errors(&out));
    assert!(errors(&out).contains("not found"), "{}", errors(&out));
    let _ = std::fs::remove_dir_all(&dir);
}

/// `6S05`, `5E09`, `V12-25`, `W2-21`.
fn is_task_id(word: &str) -> bool {
    let digits = |part: &str| !part.is_empty() && part.chars().all(|c| c.is_ascii_digit());
    let chars: Vec<char> = word.chars().collect();
    let digit_letter_digit = chars.len() >= 3
        && chars[0].is_ascii_digit()
        && chars[1].is_ascii_uppercase()
        && chars[2].is_ascii_digit();
    let dashed = word.split_once('-').is_some_and(|(head, tail)| {
        let letters = head.trim_end_matches(|c: char| c.is_ascii_digit());
        !letters.is_empty()
            && letters.len() < head.len()
            && letters.chars().all(|c| c.is_ascii_uppercase())
            && digits(tail)
    });
    digit_letter_digit || dashed
}

fn check_help(path: &mut Vec<String>) {
    let out = output(konyok().args(path.iter()).arg("--help"));
    assert!(out.status.success(), "{path:?}: {}", errors(&out));
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let found: Vec<&str> = text
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '-'))
        .filter(|word| is_task_id(word))
        .collect();
    assert!(found.is_empty(), "{path:?} help names task ids: {found:?}");
    let commands: Vec<String> = text
        .lines()
        .skip_while(|line| *line != "Commands:")
        .skip(1)
        .take_while(|line| !line.is_empty())
        .filter(|line| line.starts_with("  ") && !line.starts_with("   "))
        .filter_map(|line| line.split_whitespace().next())
        .filter(|name| *name != "help")
        .map(str::to_string)
        .collect();
    for name in commands {
        path.push(name);
        check_help(path);
        path.pop();
    }
}

#[test]
fn help_names_no_task_ids() {
    check_help(&mut Vec::new());
}
