// SPDX-License-Identifier: Apache-2.0

//! `konyok serve` keeps the results of its kernel tuning on disk, other commands do not.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::process::Command;

/// The words of the `tune.cache` line of `konyok config show`: path, value, source.
fn tune_cache(env: &[(&str, &str)], args: &[&str]) -> Vec<String> {
    let o = Command::new(env!("CARGO_BIN_EXE_konyok"))
        .env_clear()
        .envs(env.iter().copied())
        .args(["config", "show"])
        .args(args)
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    String::from_utf8_lossy(&o.stdout)
        .lines()
        .map(|l| l.split_whitespace().map(str::to_string).collect::<Vec<_>>())
        .find(|words| words.first().is_some_and(|w| w == "tune.cache"))
        .unwrap()
}

fn config(name: &str, body: &str) -> String {
    let file = std::env::temp_dir().join(format!("konyok-tune-{name}-{}.toml", std::process::id()));
    std::fs::write(&file, body).unwrap();
    file.to_str().unwrap().to_string()
}

#[test]
fn a_server_keeps_its_tuning_results() {
    let file = config("keeps", "[server]\npreload = false\n");
    let words = tune_cache(&[], &["--config", &file]);
    assert_eq!(words[1..], ["\"1\"", "command"]);
}

#[test]
fn a_server_can_be_told_not_to() {
    let plain = config("env", "[server]\npreload = false\n");
    let words = tune_cache(&[("KONYOK_TUNE_CACHE", "0")], &["--config", &plain]);
    assert_eq!(words[1], "\"0\"");
    assert_ne!(words[2], "command");
    let off = config("off", "[engine.tune]\ncache = \"0\"\n");
    let words = tune_cache(&[], &["--config", &off]);
    assert_eq!(words[1..], ["\"0\"", "file"]);
}

#[test]
fn without_a_server_nothing_is_kept() {
    assert_eq!(tune_cache(&[], &[]).last().unwrap(), "default");
}
