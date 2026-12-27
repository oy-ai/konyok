// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! The settings of `konyok dump`, through the binary, on tiny checkpoints.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_testkit::golden::Dump;
use std::path::Path;
use std::process::{Command, Output};

fn dump(model: &Path, prompts: &Path, out: &Path, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_konyok"))
        .arg("dump")
        .arg("--model")
        .arg(model)
        .arg("--prompts")
        .arg(prompts)
        .arg("--out")
        .arg(out)
        .args(["--n-logits", "4", "--n-greedy", "4", "--top-k", "2"])
        .args(extra)
        .output()
        .unwrap()
}

fn succeeded(run: &Output) {
    let errors = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "{errors}");
}

/// The prompt tokens of case `id` in the dump under `out`.
fn prompt_tokens(out: &Path, id: &str) -> Vec<u32> {
    Dump::open(out).unwrap().greedy(id).unwrap().prompt_tokens
}

/// Special-token text is one token by default. With `--honor-parse-special` it is only in the
/// case that asks for it; the other case reads the same text as characters.
#[test]
fn special_text_follows_the_case_only_when_asked() {
    let dir = konyok_testkit::tiny::scratch_dir("dump-special");
    let model = konyok_testkit::tiny::qwen35::write(&dir, 5).unwrap();
    let prompts = dir.join("prompts.jsonl");
    std::fs::write(
        &prompts,
        "{\"id\": \"plain\", \"text\": \"<|im_start|>hello\"}\n\
         {\"id\": \"parsed\", \"parse_special\": true, \"text\": \"<|im_start|>hello\"}\n",
    )
    .unwrap();
    let start = konyok_testkit::tiny::qwen35::token_id("<|im_start|>").unwrap();
    let (always, asked) = (dir.join("always"), dir.join("asked"));
    succeeded(&dump(&model, &prompts, &always, &[]));
    succeeded(&dump(&model, &prompts, &asked, &["--honor-parse-special"]));
    let parsed = prompt_tokens(&always, "parsed");
    assert!(parsed.contains(&start), "{parsed:?}");
    assert_eq!(prompt_tokens(&always, "plain"), parsed);
    assert_eq!(prompt_tokens(&asked, "parsed"), parsed);
    let plain = prompt_tokens(&asked, "plain");
    assert!(!plain.contains(&start), "{plain:?}");
    assert!(plain.len() > parsed.len(), "{plain:?}");
    konyok_testkit::tiny::cleanup(&dir);
}

/// `--kv-dtype` reaches the model (f32 gives other logits than f16) and is recorded; f16 stays the
/// default, and a type the KV cache or the numerics profile does not take is refused.
#[test]
fn the_kv_type_is_used_and_recorded() {
    let dir = konyok_testkit::tiny::scratch_dir("dump-kv-type");
    let model = konyok_testkit::tiny::qwen35::write(&dir, 5).unwrap();
    let prompts = dir.join("prompts.jsonl");
    std::fs::write(
        &prompts,
        "{\"id\": \"a\", \"text\": \"the hell in the end, the hello and the rest of it\"}\n",
    )
    .unwrap();
    let rows = |name: &str, extra: &[&str], kind: &str| {
        let out = dir.join(name);
        succeeded(&dump(&model, &prompts, &out, extra));
        let opened = Dump::open(&out).unwrap();
        let (header, logits) = opened.logits("a").unwrap();
        let note = format!("{} KV", kind.to_ascii_uppercase());
        assert!(header.notes.contains(&note), "{}", header.notes);
        assert_eq!(opened.index.build.type_k, kind);
        assert_eq!(opened.index.build.type_v, kind);
        logits
    };
    let plain = ["--numerics", "f32"];
    let default = rows("default", &plain, "f16");
    let half = [&plain[..], &["--kv-dtype", "f16"]].concat();
    assert_eq!(rows("half", &half, "f16"), default);
    let full = [&plain[..], &["--kv-dtype", "f32"]].concat();
    assert_ne!(rows("full", &full, "f32"), default);
    for refused in [
        &["--numerics", "f32", "--kv-dtype", "q8_0"][..],
        &["--numerics", "ggml_cpu", "--kv-dtype", "f32"],
    ] {
        let run = dump(&model, &prompts, &dir.join("bad"), refused);
        assert!(!run.status.success(), "{refused:?}");
        assert!(String::from_utf8_lossy(&run.stderr).contains("--kv-dtype"));
    }
    konyok_testkit::tiny::cleanup(&dir);
}
