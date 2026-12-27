// SPDX-License-Identifier: Apache-2.0

//! `konyok dump` / `bench` / `spec` on a device model (M3 W5-11..13): a model whose requests run
//! through `CausalLm::device()` (`konyok_graph::DeviceDecode`), as the plan executor's models do once
//! the native plugins (`ds41-ref`, `ds41-metal`, `ds41-spec`) are gone. On the CPU the device
//! paths run through `KONYOK_HOST_DEVICE=1`: the commands wrap a scheduler-driven model (the tiny MDF
//! qwen3) in their host `DeviceDecode`, so the same code drives it. Accept: `cargo test -p
//! konyok --test cli_device`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_testkit::golden::Dump;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const PROMPTS: &str = "{\"id\": \"a\", \"text\": \"the hell in the end, the hello and the rest of it\"}\n\
                       {\"id\": \"b\", \"text\": \"hello hello the end\"}\n";

/// A scratch dir with the tiny MDF qwen3 checkpoint and a two-prompt file.
fn setup(tag: &str) -> (PathBuf, PathBuf, PathBuf) {
    let dir = konyok_testkit::tiny::scratch_dir(tag);
    let model = konyok_testkit::tiny::mdf::write("qwen3", &dir, 7).unwrap();
    let prompts = dir.join("p.jsonl");
    std::fs::write(&prompts, PROMPTS).unwrap();
    (dir, model, prompts)
}

/// `konyok <args>`; `device`: through the host `DeviceDecode` (`KONYOK_HOST_DEVICE=1`).
fn engine(device: bool, args: &[&str]) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_konyok"));
    c.args(args).env("KONYOK_MEM_GUARD", "off");
    if device {
        c.env("KONYOK_HOST_DEVICE", "1");
    } else {
        c.env_remove("KONYOK_HOST_DEVICE");
    }
    c.output().unwrap()
}

/// The command's JSON summary (stdout); panics with stderr when it failed.
fn ok_json(o: &Output) -> serde_json::Value {
    assert!(
        o.status.success(),
        "exit {:?}\nstderr:\n{}",
        o.status.code(),
        String::from_utf8_lossy(&o.stderr)
    );
    serde_json::from_slice(&o.stdout).unwrap()
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// `dump` with the flags of a parity run: every position its own step (`--ubatch 1`), so the
/// scheduler-driven path and the device path compute every row the same way.
fn dump(device: bool, model: &Path, prompts: &Path, out: &Path, extra: &[&str]) -> Output {
    let mut a = vec![
        "dump",
        "--model",
        s(model),
        "--prompts",
        s(prompts),
        "--out",
        s(out),
        "--device",
        "flex",
        "--n-logits",
        "4",
        "--n-tail",
        "2",
        "--n-greedy",
        "5",
        "--top-k",
        "3",
        "--ubatch",
        "1",
    ];
    a.extend_from_slice(extra);
    engine(device, &a)
}

/// W5-11: the device path writes the dump files of the scheduler-driven path, bit for bit.
#[test]
fn dump_device_equals_forward() {
    let (dir, model, prompts) = setup("dump-dev");
    ok_json(&dump(false, &model, &prompts, &dir.join("fwd"), &[]));
    let fwd = ok_json(&dump(false, &model, &prompts, &dir.join("fwd2"), &[]));
    assert_eq!(fwd["path"], "forward", "{fwd}");
    let sum = ok_json(&dump(true, &model, &prompts, &dir.join("dev"), &[]));
    assert_eq!(sum["cases"], 2, "{sum}");
    assert_eq!(sum["path"], "device", "{sum}");
    let f = Dump::open(&dir.join("fwd")).unwrap();
    let d = Dump::open(&dir.join("dev")).unwrap();
    assert!(d.header_problems().unwrap().is_empty());
    assert_eq!(d.index.n_vocab, f.index.n_vocab);
    assert!(d.index.n_vocab > 0);
    for id in ["a", "b"] {
        assert_eq!(d.case(id).unwrap().files, f.case(id).unwrap().files);
        let (hd, ld) = d.logits(id).unwrap();
        let (hf, lf) = f.logits(id).unwrap();
        assert_eq!(hd.tokens, hf.tokens);
        assert_eq!(hd.shape, vec![4, d.index.n_vocab]);
        assert_eq!(ld, lf, "{id}: head logits");
        let (td, tl) = d.logits_tail(id).unwrap();
        assert_eq!(td.first_position, Some(hd.tokens.len() - 2));
        assert_eq!(tl, f.logits_tail(id).unwrap().1, "{id}: tail logits");
        let (gd, gf) = (d.greedy(id).unwrap(), f.greedy(id).unwrap());
        assert_eq!(gd.tokens.len(), 5);
        assert_eq!(gd.tokens, gf.tokens, "{id}: greedy");
        assert_eq!(gd.top, gf.top, "{id}: top-k");
    }
    let t = d.timing().unwrap();
    assert_eq!(t.cases.len(), 2);
    assert!(t.cases.iter().all(|c| c.decode_steps == 4));
    konyok_testkit::tiny::cleanup(&dir);
}

/// W5-11: `--prompts` naming a reference dump directory (ds41-ref's `--ref`) takes its prompts'
/// token ids (no tokenizer between the two runs), and the files are ds41-ref's.
#[test]
fn dump_device_reads_a_reference_dir() {
    let (dir, model, prompts) = setup("dump-ref");
    let reff = dir.join("ref");
    ok_json(&dump(false, &model, &prompts, &reff, &[]));
    let out = dir.join("dev");
    ok_json(&dump(true, &model, &reff, &out, &["--only", "b"]));
    let r = Dump::open(&reff).unwrap();
    let d = Dump::open(&out).unwrap();
    assert_eq!(d.index.cases.len(), 1);
    assert_eq!(
        d.greedy("b").unwrap().prompt_tokens,
        r.greedy("b").unwrap().prompt_tokens
    );
    assert_eq!(d.greedy("b").unwrap().tokens, r.greedy("b").unwrap().tokens);
    for f in [
        "b.logits.f32",
        "b.logits.json",
        "b.logits_tail.f32",
        "b.greedy.json",
        "index.json",
        "timing.json",
    ] {
        assert!(out.join(f).is_file(), "{f}");
    }
    let o = dump(true, &model, &dir, &dir.join("bad"), &[]);
    assert_eq!(
        o.status.code(),
        Some(2),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    konyok_testkit::tiny::cleanup(&dir);
}

/// W5-11: what a device sequence cannot give is reported, not faked: taps are listed as skipped,
/// the prompt-cache probe (a scheduler measurement) is refused as unsupported.
#[test]
fn dump_device_skips_taps_and_refuses_the_probe() {
    let (dir, model, prompts) = setup("dump-taps");
    let out = dir.join("dev");
    ok_json(&dump(
        true,
        &model,
        &prompts,
        &out,
        &["--taps", "l_out,result_norm"],
    ));
    let d = Dump::open(&out).unwrap();
    let c = d.case("a").unwrap();
    assert_eq!(
        c.taps_skipped,
        vec!["l_out".to_string(), "result_norm".to_string()]
    );
    assert!(
        c.files.iter().all(|f| !f.contains(".tap.")),
        "{:?}",
        c.files
    );
    let o = dump(
        true,
        &model,
        &prompts,
        &dir.join("probe"),
        &["--prompt-cache-probe"],
    );
    assert_eq!(
        o.status.code(),
        Some(3),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    konyok_testkit::tiny::cleanup(&dir);
}

/// `bench` on the tiny model (`-r` reps, `--ubatch 4`).
fn bench(device: bool, model: &Path, extra: &[&str]) -> Output {
    let mut a = vec![
        "bench",
        "--model",
        s(model),
        "--device",
        "flex",
        "--ubatch",
        "4",
    ];
    a.extend_from_slice(extra);
    engine(device, &a)
}

/// The fields `tools/gates/perf.sh` reads from a bench report: `results[]` with `test` = `pp<N>` /
/// `tg<N>` and a positive `avg_ts`.
fn perf_tps(doc: &serde_json::Value) -> Vec<(String, f64, usize)> {
    doc["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let samples = r["samples_ts"].as_array().unwrap().len();
            (
                r["test"].as_str().unwrap().to_string(),
                r["avg_ts"].as_f64().unwrap(),
                samples,
            )
        })
        .collect()
}

/// W5-12: a device model's bench report has perf.sh's fields; its pp and tg run on the device
/// sequence (`cache` = `device`).
#[test]
fn bench_device_writes_the_perf_json() {
    let (dir, model, _) = setup("bench-dev");
    let doc = ok_json(&bench(true, &model, &["-p", "8", "-n", "4", "-r", "2"]));
    assert_eq!(doc["cache"], "device", "{doc}");
    let r = perf_tps(&doc);
    assert_eq!(
        r.iter().map(|x| x.0.as_str()).collect::<Vec<_>>(),
        ["pp8", "tg4"]
    );
    assert!(
        r.iter().all(|x| x.1.is_finite() && x.1 > 0.0 && x.2 == 2),
        "{r:?}"
    );
    for k in [
        "engine", "model", "device", "n_ctx", "ubatch", "reps", "load_ms",
    ] {
        assert!(!doc[k].is_null(), "{k}: {doc}");
    }
    let fwd = ok_json(&bench(false, &model, &["-p", "8", "-n", "4", "-r", "1"]));
    assert_eq!(fwd["cache"], "contiguous", "{fwd}");
    konyok_testkit::tiny::cleanup(&dir);
}

/// W5-12: `--depth` fills the device sequence once; the tests continue it.
#[test]
fn bench_device_depth() {
    let (dir, model, _) = setup("bench-depth");
    let doc = ok_json(&bench(
        true,
        &model,
        &["-p", "4", "-n", "3", "-r", "1", "-d", "6"],
    ));
    assert_eq!(doc["cache"], "device", "{doc}");
    let r = perf_tps(&doc);
    assert_eq!(
        r.iter().map(|x| x.0.as_str()).collect::<Vec<_>>(),
        ["pp4 @ d6", "tg3 @ d6"]
    );
    assert!(r.iter().all(|x| x.1 > 0.0), "{r:?}");
    konyok_testkit::tiny::cleanup(&dir);
}

/// `spec` on the tiny model: n-gram drafts from a one-token match, so short prompts verify.
fn spec(device: bool, model: &Path, prompts: &Path, extra: &[&str]) -> Output {
    let mut a = vec![
        "spec",
        "--model",
        s(model),
        "--device",
        "flex",
        "--prompts",
        s(prompts),
        "-n",
        "24",
        "--min-match",
        "1",
        "--long-match",
        "2",
        "--short-draft",
        "2",
        "--max-draft",
        "4",
        "--ubatch",
        "4",
    ];
    a.extend_from_slice(extra);
    engine(device, &a)
}

/// W5-13: the speculative greedy run of a device model (n-gram drafts, `DeviceDecode::verify`,
/// greedy acceptance, `truncate` to the kept rows) equals its plain run token for token: the
/// check of `spec` (`greedy_identical_all`). A device returns no logits rows, so
/// `logits_identical` is not claimed.
#[test]
fn spec_check_device_equals_plain() {
    let (dir, model, prompts) = setup("spec-dev");
    let doc = ok_json(&spec(true, &model, &prompts, &[]));
    assert_eq!(doc["path"], "device", "{doc}");
    assert_eq!(doc["greedy_identical_all"], true, "{doc}");
    let cases = doc["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 2);
    for c in cases {
        assert_eq!(c["tokens_identical"], true, "{c}");
        assert!(c["logits_identical"].is_null(), "{c}");
        assert!(c["plain_tps"].as_f64().unwrap() > 0.0, "{c}");
    }
    let verifies: u64 = cases.iter().map(|c| c["verifies"].as_u64().unwrap()).sum();
    assert!(verifies > 0, "no verify ran: {doc}");
    let fwd = ok_json(&spec(false, &model, &prompts, &[]));
    assert_eq!(fwd["path"], "forward", "{fwd}");
    assert_eq!(fwd["greedy_identical_all"], true, "{fwd}");
    konyok_testkit::tiny::cleanup(&dir);
}

/// W5-13: `--verify-bench` times device verifies of 1..=8 tokens; sampled speculation
/// (`--temp > 0`) on a device model is refused as unsupported.
#[test]
fn spec_device_verify_bench_and_sampling() {
    let (dir, model, prompts) = setup("spec-vb");
    let doc = ok_json(&spec(true, &model, &prompts, &["--verify-bench", "1"]));
    let ms = doc["verify_ms"].as_array().unwrap();
    assert_eq!(ms.len(), 8, "{doc}");
    assert!(ms.iter().all(|v| v.as_f64().unwrap() >= 0.0), "{doc}");
    let o = spec(true, &model, &prompts, &["--temp", "0.7"]);
    assert_eq!(
        o.status.code(),
        Some(3),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    konyok_testkit::tiny::cleanup(&dir);
}
