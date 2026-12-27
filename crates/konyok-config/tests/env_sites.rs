// SPDX-License-Identifier: Apache-2.0

//! M6 6b knob rows (, groundwork 2026-12-11): each row's files read
//! no environment variable any more (`tools/gates/env-names.sh` lists no site in them). One test
//! per row; accept: `cargo test -p konyok-config --test env_sites -- <row>`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::Path;
use std::process::Command;

/// The `tools/gates/env-names.sh` rows (crate, file, line, name) whose file is one of `files`.
fn sites_in(files: &[&str]) -> Vec<String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let out = Command::new("bash")
        .arg("tools/gates/env-names.sh")
        .current_dir(&root)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .filter(|l| files.iter().any(|f| l.split('\t').nth(1) == Some(f)))
        .map(String::from)
        .collect()
}

fn none_in(files: &[&str]) {
    let s = sites_in(files);
    assert!(s.is_empty(), "environment reads left:\n{}", s.join("\n"));
}

/// 6Ka0b: the konyok-attn dev launchers.
#[test]
fn ka0b() {
    none_in(&[
        "crates/konyok-attn/src/dev/combine_gate_hadamard.rs",
        "crates/konyok-attn/src/dev/norm_rope2_kv.rs",
    ]);
}

/// 6Ke4: `konyok mdf explain`.
#[test]
fn ke4() {
    none_in(&["crates/konyok/src/cmd/mdf/explain.rs"]);
}

/// 6Ks1: the server's warm-up.
#[test]
fn ks1() {
    none_in(&["crates/konyok-server/src/openai.rs"]);
}

/// 6Kp1: `PullConfig::from_env`.
#[test]
fn kp() {
    none_in(&["crates/konyok-pull/src/lib.rs"]);
}
