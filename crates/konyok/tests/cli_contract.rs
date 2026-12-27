// SPDX-License-Identifier: Apache-2.0

//! The CLI contract of the `konyok` binary: `--help` and `--version` exit with code 0 and their
//! output matches the committed snapshots under `tests/snapshots/`; a refused request — an
//! unsupported path the engine cannot take — exits with code 3. The full exit-code map: 0 success,
//! 2 invalid input or not found, 3 unsupported (refusal), 1 anything else.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

/// The binary under test, as built for this test target.
fn konyok() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_konyok"));
    command.stdin(Stdio::null());
    command
}

/// Runs the command and captures its streams.
fn run(command: &mut Command) -> Output {
    command.output().unwrap()
}

/// The captured standard output as text.
fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

/// The captured standard error as text.
fn errors(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// The committed snapshot file `name` under `tests/snapshots/`.
fn snapshot(name: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("snapshots")
        .join(name);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("reading {}: {error}", path.display()))
}

/// The version text with its commit line masked: the sha is baked in at build time and differs
/// per checkout, so only its presence is contractual, not its value.
fn mask_commit(text: &str) -> String {
    let mut masked = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        if line.starts_with("commit: ") {
            masked.push_str("commit: <commit>\n");
        } else {
            masked.push_str(line);
        }
    }
    masked
}

/// A fresh empty directory for a model cache, so no foreign cache can satisfy a lookup.
fn empty_cache(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("konyok-cli-contract-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// `konyok --help` exits 0 and prints the committed help snapshot.
#[test]
fn help_exits_zero_and_matches_its_snapshot() {
    let output = run(konyok().arg("--help"));
    assert_eq!(output.status.code(), Some(0), "{}", errors(&output));
    assert_eq!(stdout(&output), snapshot("help.txt"));
}

/// `konyok --version` exits 0 and prints the committed version snapshot, with the build-time
/// commit sha masked (see [`mask_commit`]).
#[test]
fn version_exits_zero_and_matches_its_snapshot() {
    let output = run(konyok().arg("--version"));
    assert_eq!(output.status.code(), Some(0), "{}", errors(&output));
    assert_eq!(mask_commit(&stdout(&output)), snapshot("version.txt"));
}

/// A refusal exits with code 3: `pull` of a ref that is not cached, asked to stay offline, cannot
/// do anything but refuse — an unsupported path.
#[test]
fn a_refusal_exits_with_code_three() {
    let cache = empty_cache("refusal");
    let output = run(konyok()
        .env("KONYOK_MODELS_DIR", &cache)
        .env("KONYOK_NO_FOREIGN_CACHE", "1")
        .args(["pull", "hf:org/tiny:Q8_0", "--offline"]));
    assert_eq!(output.status.code(), Some(3), "{}", errors(&output));
    assert!(errors(&output).contains("offline"), "{}", errors(&output));
    let _ = std::fs::remove_dir_all(&cache);
}

/// The exit-code map below the refusal: a missing model file is not found, which exits 2.
#[test]
fn a_missing_model_file_exits_with_code_two() {
    let cache = empty_cache("missing");
    let output = run(konyok().arg("inspect").arg(cache.join("nonexistent.gguf")));
    assert_eq!(output.status.code(), Some(2), "{}", errors(&output));
    assert!(errors(&output).contains("not found"), "{}", errors(&output));
    let _ = std::fs::remove_dir_all(&cache);
}
