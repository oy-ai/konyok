// SPDX-License-Identifier: Apache-2.0

//! 6T01: `konyok tiny <arch> <out> [--seed N]` writes konyok-testkit's tiny checkpoint and prints
//! its path. Accept: `cargo test -p konyok --test tiny_cli`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_konyok"))
        .args(args)
        .output()
        .unwrap()
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn writes_each_arch_byte_equal_to_the_testkit_writer() {
    let d = konyok_testkit::tiny::scratch_dir("tiny-cli");
    let want_dir = konyok_testkit::tiny::scratch_dir("tiny-cli-want");
    for arch in ["qwen3", "qwen35", "qwen35moe"] {
        let o = run(&["tiny", arch, s(&d), "--seed", "5"]);
        assert!(
            o.status.success(),
            "{arch}: {}",
            String::from_utf8_lossy(&o.stderr)
        );
        let got = PathBuf::from(String::from_utf8_lossy(&o.stdout).trim());
        assert_eq!(got, d.join(format!("tiny-{arch}.gguf")), "{arch}");
        let want = match arch {
            "qwen35" => konyok_testkit::tiny::qwen35::write(&want_dir, 5).unwrap(),
            a => konyok_testkit::tiny::mdf::write(a, &want_dir, 5).unwrap(),
        };
        assert_eq!(
            std::fs::read(&got).unwrap(),
            std::fs::read(&want).unwrap(),
            "{arch}"
        );
        let h = run(&["mdf", "header", "--model", s(&got)]);
        let v: serde_json::Value = serde_json::from_slice(&h.stdout).unwrap();
        assert_eq!(v["metadata"]["general.architecture"], arch);
    }
    let o = run(&["tiny", "qwen3", s(&d)]);
    assert!(o.status.success());
    let want = konyok_testkit::tiny::mdf::write("qwen3", &want_dir, 3).unwrap();
    assert_eq!(
        std::fs::read(d.join("tiny-qwen3.gguf")).unwrap(),
        std::fs::read(want).unwrap()
    );
}

#[test]
fn refuses_an_unknown_arch_and_a_file_as_out() {
    let d = konyok_testkit::tiny::scratch_dir("tiny-cli-bad");
    let o = run(&["tiny", "nope", s(&d)]);
    let e = String::from_utf8_lossy(&o.stderr);
    assert!(
        !o.status.success() && !e.contains("not implemented yet"),
        "{e}"
    );
    assert!(e.contains("nope") && e.contains("qwen35moe"), "{e}");
    let f = d.join("file");
    std::fs::write(&f, b"x").unwrap();
    let o = run(&["tiny", "qwen3", s(&f)]);
    let e = String::from_utf8_lossy(&o.stderr);
    assert!(
        !o.status.success() && !e.contains("not implemented yet"),
        "{e}"
    );
}
