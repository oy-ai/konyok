// SPDX-License-Identifier: Apache-2.0

//! `konyok mdf ...` (M1-31 `check_*`, M1-32 `explain_*`, M1-33 `extract_*`, M1-34 `header_*`,
//! M1-35 `embed_roundtrip`, W2-21 `trace_*`). Accept: `cargo test -p konyok --test mdf_cli <prefix>`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_core::{GgmlType, SharedBytes};
use konyok_loader::WeightSource;
use konyok_loader::gguf::{GgufFile, GgufValue, GgufWriter};
use konyok_loader::source::sha256_hex;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const TOY: &str = r#"mdf: 1
opset: 1
id: toy
rev: 2
family: causal_lm
match: {gguf_architecture: [toy]}
hparams:
  n_layer: {key: "{a}.block_count", type: uint, max: 64}
  n_embd: {key: "{a}.embedding_length", type: uint}
  n_vocab: {shape_of: token_embd.weight, dim: 0}
derive: {two_e: "2*n_embd"}
kinds: {count: n_layer, of: {uniform: block}}
graph:
  - {op: embed, id: tok_embd, in: tokens, out: x, w: {table: token_embd.weight}}
  - layers:
      - {op: linear, id: ffn_up, in: x, out: u, w: {w: "blk.{i}.ffn_up.weight"}, attrs: {out: two_e}}
      - {op: linear, id: ffn_down, in: u, out: x, w: {w: "blk.{i}.ffn_down.weight"}, attrs: {out: n_embd}}
  - {op: linear, id: output, in: x, out: logits, w: {w: {name: output.weight, optional: true, fallback: token_embd.weight}}, attrs: {out: n_vocab}}
"#;

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("konyok-mdf-cli-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn toy_gguf(
    extra_kv: &[(&str, GgufValue)],
    extra_tensor: Option<&str>,
    drop: Option<&str>,
) -> Vec<u8> {
    let mut w = GgufWriter::new();
    w.kv("general.architecture", GgufValue::Str("toy".into()));
    w.kv("toy.block_count", GgufValue::U32(2));
    w.kv("toy.embedding_length", GgufValue::U32(8));
    for (k, v) in extra_kv {
        w.kv(k, v.clone());
    }
    let mut ts: Vec<(String, Vec<usize>)> = vec![("token_embd.weight".into(), vec![16, 8])];
    for i in 0..2 {
        ts.push((format!("blk.{i}.ffn_up.weight"), vec![16, 8]));
        ts.push((format!("blk.{i}.ffn_down.weight"), vec![8, 16]));
    }
    if let Some(x) = extra_tensor {
        ts.push((x.into(), vec![4]));
    }
    for (n, sh) in ts {
        if Some(n.as_str()) == drop {
            continue;
        }
        let el: usize = sh.iter().product();
        w.tensor(&n, &sh, GgmlType::F32, vec![0u8; 4 * el]);
    }
    w.to_bytes().unwrap()
}

fn embedded_kv(yaml: &str, rev: u32) -> Vec<(&'static str, GgufValue)> {
    vec![
        ("konyok.mdf", GgufValue::Str(yaml.into())),
        ("konyok.mdf.version", GgufValue::U32(1)),
        ("konyok.mdf.opset", GgufValue::U32(1)),
        ("konyok.mdf.rev", GgufValue::U32(rev)),
        (
            "konyok.mdf.sha256",
            GgufValue::Str(sha256_hex(yaml.as_bytes())),
        ),
    ]
}

fn write(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, bytes).unwrap();
    p
}

fn run(args: &[&str], env: &[(&str, &str)]) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_konyok"));
    c.arg("mdf").args(args).env_remove("KONYOK_MDF_SET");
    for (k, v) in env {
        c.env(k, v);
    }
    c.output().unwrap()
}

fn ok(o: &Output) -> serde_json::Value {
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    serde_json::from_slice(&o.stdout)
        .unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&o.stdout)))
}

fn err(o: &Output, needle: &str) {
    let e = String::from_utf8_lossy(&o.stderr);
    assert!(
        !o.status.success(),
        "expected failure: {}",
        String::from_utf8_lossy(&o.stdout)
    );
    assert!(!e.contains("not implemented yet"), "stub: {e}");
    assert!(e.contains(needle), "{e:?} lacks {needle:?}");
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn check_a_valid_file() {
    let d = tmp("check1");
    let f = write(&d, "toy.mdf.yaml", TOY.as_bytes());
    let v = ok(&run(&["check", s(&f)], &[]));
    assert_eq!(
        (v["ok"].as_bool(), v["id"].as_str(), v["rev"].as_u64()),
        (Some(true), Some("toy"), Some(2))
    );
}

#[test]
fn check_hostile_and_malformed_files() {
    let d = tmp("check2");
    let a = write(&d, "a.yaml", b"a: &x 1\nb: *x\n");
    err(&run(&["check", s(&a)], &[]), "mdf yaml");
    let b = write(
        &d,
        "b.yaml",
        TOY.replace("family: causal_lm", "family: causal_lm\ncolour: red")
            .as_bytes(),
    );
    err(&run(&["check", s(&b)], &[]), "colour");
    err(
        &run(&["check", s(&d.join("missing.yaml"))], &[]),
        "missing.yaml",
    );
    err(&run(&["check"], &[]), "file");
}

#[test]
fn check_against_a_model() {
    let d = tmp("check3");
    let f = write(&d, "toy.mdf.yaml", TOY.as_bytes());
    let m = write(&d, "toy.gguf", &toy_gguf(&[], None, None));
    let v = ok(&run(&["check", s(&f), "--model", s(&m)], &[]));
    assert_eq!(
        (
            v["layers"].as_u64(),
            v["weights"].as_u64(),
            v["nodes"].as_u64()
        ),
        (Some(2), Some(6), Some(6))
    );
    assert_eq!(v["sha256"].as_str().unwrap().len(), 64);
    assert_eq!(v["applied"], serde_json::json!([]));
}

#[test]
fn check_lists_missing_tensors() {
    let d = tmp("check4");
    let f = write(&d, "toy.mdf.yaml", TOY.as_bytes());
    let m = write(
        &d,
        "toy.gguf",
        &toy_gguf(&[], None, Some("blk.1.ffn_up.weight")),
    );
    err(
        &run(&["check", s(&f), "--model", s(&m)], &[]),
        "blk.1.ffn_up.weight",
    );
}

#[test]
fn check_overrides_from_env_and_cli() {
    let d = tmp("check5");
    let f = write(&d, "toy.mdf.yaml", TOY.as_bytes());
    let m = write(&d, "toy.gguf", &toy_gguf(&[], None, None));
    let a = ok(&run(&["check", s(&f), "--model", s(&m)], &[]));
    let b = ok(&run(
        &[
            "check",
            s(&f),
            "--model",
            s(&m),
            "--mdf-set",
            "derive.two_e=3*n_embd",
        ],
        &[],
    ));
    assert_ne!(a["sha256"], b["sha256"]);
    err(
        &run(
            &["check", s(&f), "--model", s(&m)],
            &[("KONYOK_MDF_SET", "require=['n_embd > 100']")],
        ),
        "n_embd > 100",
    );
    err(
        &run(
            &["check", s(&f), "--model", s(&m), "--mdf-set", "nonsense"],
            &[],
        ),
        "cli",
    );
}

#[test]
fn check_strict_finds_unbound_tensors() {
    let d = tmp("check6");
    let f = write(&d, "toy.mdf.yaml", TOY.as_bytes());
    let m = write(&d, "toy.gguf", &toy_gguf(&[], Some("unused.weight"), None));
    ok(&run(&["check", s(&f), "--model", s(&m)], &[]));
    err(
        &run(&["check", s(&f), "--model", s(&m), "--strict"], &[]),
        "unused.weight",
    );
}

#[test]
fn check_types_needs_a_model() {
    let d = tmp("check7");
    let f = write(&d, "toy.mdf.yaml", TOY.as_bytes());
    err(&run(&["check", s(&f), "--types"], &[]), "--model");
}

#[test]
fn check_quirks_are_reported() {
    let d = tmp("check8");
    let q = format!(
        "{TOY}quirks:\n  - {{id: wide, when: {{meta_eq: {{\"{{a}}.embedding_length\": 8}}}}, do: [{{set: derive.two_e, to: \"4*n_embd\"}}]}}\n"
    );
    let f = write(&d, "toy.mdf.yaml", q.as_bytes());
    let m = write(&d, "toy.gguf", &toy_gguf(&[], None, None));
    let v = ok(&run(&["check", s(&f), "--model", s(&m)], &[]));
    assert_eq!(v["applied"], serde_json::json!(["wide"]));
}

#[test]
fn explain_an_mdf_file_with_overrides() {
    let d = tmp("explain1");
    let f = write(&d, "x.mdf.yaml", TOY.as_bytes());
    let m = write(&d, "toy.gguf", &toy_gguf(&[], None, None));
    let v = ok(&run(
        &[
            "explain",
            "--model",
            s(&m),
            "--mdf",
            s(&f),
            "--mdf-set",
            "derive.two_e=3*n_embd",
        ],
        &[("KONYOK_MDF_SET", "spec.n_max=2")],
    ));
    assert_eq!(
        (
            v["id"].as_str(),
            v["rev"].as_u64(),
            v["origin"].as_str(),
            v["trusted"].as_bool()
        ),
        (Some("toy"), Some(2), Some("sidecar"), Some(true))
    );
    assert_eq!(v["sha256"].as_str().unwrap().len(), 64);
    let ov = v["overrides"].as_array().unwrap();
    assert_eq!(ov.len(), 2);
    assert_eq!(
        (
            ov[0]["path"].as_str(),
            ov[0]["layer"].as_str(),
            ov[0]["value"].as_u64()
        ),
        (Some("spec.n_max"), Some("env"), Some(2))
    );
    assert_eq!(
        (
            ov[1]["path"].as_str(),
            ov[1]["layer"].as_str(),
            ov[1]["value"].as_str()
        ),
        (Some("derive.two_e"), Some("cli"), Some("3*n_embd"))
    );
}

#[test]
fn explain_finds_the_sidecar() {
    let d = tmp("explain2");
    let m = write(&d, "toy.gguf", &toy_gguf(&[], None, None));
    write(&d, "toy.gguf.mdf.yaml", TOY.as_bytes());
    let v = ok(&run(&["explain", "--model", s(&m)], &[]));
    assert_eq!(v["origin"].as_str(), Some("sidecar"));
}

#[test]
fn explain_an_embedded_mdf_is_untrusted() {
    let d = tmp("explain3");
    let m = write(&d, "toy.gguf", &toy_gguf(&embedded_kv(TOY, 2), None, None));
    let v = ok(&run(&["explain", "--model", s(&m)], &[]));
    assert_eq!(
        (v["origin"].as_str(), v["trusted"].as_bool()),
        (Some("embedded"), Some(false))
    );
}

#[test]
fn explain_without_any_mdf() {
    let d = tmp("explain4");
    let m = write(&d, "toy.gguf", &toy_gguf(&[], None, None));
    err(&run(&["explain", "--model", s(&m)], &[]), "");
    err(&run(&["explain"], &[]), "model");
}

const TRACE_A: &str = r#"{"call":"decode","t":1}
{"name":"k_a","grid":[4,1,1],"threads":64,"params":[8],"buffers":["b0","b1"]}
{"name":"k_b","grid":[2,1,1],"threads":32,"params":[],"buffers":["b1","b2"]}
"#;

fn trace_pair(name: &str, a: &str, b: &str) -> (PathBuf, PathBuf) {
    let d = tmp(name);
    (
        write(&d, "a.jsonl", a.as_bytes()),
        write(&d, "b.jsonl", b.as_bytes()),
    )
}

#[test]
fn trace_same_ignores_buffer_renaming() {
    let b = TRACE_A.replace("b0", "b9").replace("\"b1\"", "\"b7\"");
    let (a, b) = trace_pair("trace1", TRACE_A, &b);
    let v = ok(&run(&["trace-same", s(&a), s(&b)], &[]));
    assert_eq!(
        (v["same"].as_bool(), v["launches"].as_u64()),
        (Some(true), Some(2))
    );
}

#[test]
fn trace_same_names_the_first_difference() {
    let grid = TRACE_A.replace("[2,1,1]", "[3,1,1]");
    let (a, b) = trace_pair("trace2", TRACE_A, &grid);
    err(&run(&["trace-same", s(&a), s(&b)], &[]), "launch 1: grid");
    let alias = TRACE_A.replace("[\"b1\",\"b2\"]", "[\"b3\",\"b2\"]");
    let (a, b) = trace_pair("trace3", TRACE_A, &alias);
    err(&run(&["trace-same", s(&a), s(&b)], &[]), "launch 1: buf");
    let short: String = TRACE_A.lines().take(2).map(|l| format!("{l}\n")).collect();
    let (a, b) = trace_pair("trace4", TRACE_A, &short);
    err(&run(&["trace-same", s(&a), s(&b)], &[]), "len");
    let (a, b) = trace_pair("trace5", TRACE_A, "{\"name\":1}\n");
    err(&run(&["trace-same", s(&a), s(&b)], &[]), "line 1");
}

/// [`TOY`] with the attrs typing needs (`embed` names its table's shape).
fn plan_toy() -> String {
    TOY.replace(
        "w: {table: token_embd.weight}}",
        "w: {table: token_embd.weight}, attrs: {vocab: n_vocab, dim: n_embd}}",
    )
}

fn plan_of(d: &Path, extra: &[&str]) -> (PathBuf, Output) {
    let m = write(
        d,
        "toy.gguf",
        &toy_gguf(&embedded_kv(&plan_toy(), 2), None, None),
    );
    let mut args = vec!["explain", "--model", s(&m)];
    args.extend_from_slice(extra);
    let o = run(&args, &[]);
    (m, o)
}

#[test]
fn trace_explain_plan_tiles_each_class() {
    let d = tmp("trace6");
    let (_, o) = plan_of(&d, &["--plan"]);
    let v = ok(&o);
    let plan = v["plan"].as_array().unwrap();
    let classes: Vec<_> = plan.iter().map(|c| c["class"].as_str().unwrap()).collect();
    assert_eq!(classes, ["decode", "verify", "prefill"]);
    for c in plan {
        let steps = c["steps"].as_array().unwrap();
        assert!(!steps.is_empty(), "{c}");
        let nodes: usize = steps
            .iter()
            .map(|l| {
                l.as_str()
                    .unwrap()
                    .split_once(' ')
                    .unwrap()
                    .1
                    .split(',')
                    .count()
            })
            .sum();
        assert!(nodes >= 6, "{c}");
        assert_eq!(c["lock"].as_str().unwrap().lines().count(), steps.len());
    }
    let (_, again) = plan_of(&d, &["--plan"]);
    assert_eq!(ok(&again)["plan"], v["plan"]);
}

#[test]
fn trace_explain_lock_checks_the_plan() {
    let d = tmp("trace7");
    let (_, o) = plan_of(&d, &["--plan"]);
    let v = ok(&o);
    let decode = v["plan"][0]["lock"].as_str().unwrap();
    let head = |sha: &str| format!("engine test\nmdf toy {sha}\ndevice cpu\nconfig 0\n");
    let sha = v["sha256"].as_str().unwrap();
    let good = write(
        &d,
        "good.lock",
        format!("{}class decode\n{decode}", head(sha)).as_bytes(),
    );
    let w = ok(&plan_of(&d, &["--lock", s(&good)]).1);
    assert_eq!(w["plan"], v["plan"]);

    let first = decode.split_once(' ').unwrap().0;
    let moved = decode.replacen(first, "k_nope", 1);
    let bad = write(
        &d,
        "bad.lock",
        format!("{}class decode\n{moved}", head(sha)).as_bytes(),
    );
    err(&plan_of(&d, &["--lock", s(&bad)]).1, "class decode");
    let other = write(
        &d,
        "other.lock",
        format!("{}class decode\n{decode}", head("00")).as_bytes(),
    );
    err(
        &plan_of(&d, &["--lock", s(&other)]).1,
        "plan.lock is for mdf toy 00",
    );
    let unknown = write(
        &d,
        "unknown.lock",
        format!("{}class warp\n{decode}", head(sha)).as_bytes(),
    );
    err(
        &plan_of(&d, &["--lock", s(&unknown)]).1,
        "unknown class `warp`",
    );
}

#[test]
fn extract_to_stdout_and_file() {
    let d = tmp("extract1");
    let m = write(&d, "toy.gguf", &toy_gguf(&embedded_kv(TOY, 2), None, None));
    let o = run(&["extract", "--model", s(&m)], &[]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(String::from_utf8_lossy(&o.stdout), TOY);
    let out = d.join("x.yaml");
    let o = run(&["extract", "--model", s(&m), "--out", s(&out)], &[]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(std::fs::read_to_string(out).unwrap(), TOY);
}

#[test]
fn extract_errors() {
    let d = tmp("extract2");
    let none = write(&d, "none.gguf", &toy_gguf(&[], None, None));
    err(
        &run(&["extract", "--model", s(&none)], &[]),
        "no embedded MDF",
    );
    let mut kv = embedded_kv(TOY, 2);
    kv[4].1 = GgufValue::Str("0".repeat(64));
    let bad = write(&d, "bad.gguf", &toy_gguf(&kv, None, None));
    err(&run(&["extract", "--model", s(&bad)], &[]), "sha256");
    err(&run(&["extract"], &[]), "model");
}

#[test]
fn header_metadata_and_tensors() {
    let d = tmp("header1");
    let m = write(&d, "toy.gguf", &toy_gguf(&[], None, None));
    let v = ok(&run(&["header", "--model", s(&m)], &[]));
    assert_eq!(v["metadata"]["general.architecture"].as_str(), Some("toy"));
    assert_eq!(v["metadata"]["toy.block_count"].as_u64(), Some(2));
    let t = &v["tensors"]["token_embd.weight"];
    assert_eq!(
        (t["shape"].clone(), t["type"].as_u64(), t["bytes"].as_u64()),
        (serde_json::json!([16, 8]), Some(0), Some(512))
    );
    assert_eq!(v["tensors"].as_object().unwrap().len(), 5);
}

#[test]
fn header_hashes_long_arrays_and_writes_files() {
    let d = tmp("header2");
    let toks: Vec<String> = (0..2000).map(|k| format!("t{k}")).collect();
    let m = write(
        &d,
        "toy.gguf",
        &toy_gguf(
            &[("tokenizer.ggml.tokens", GgufValue::strs(&toks))],
            None,
            None,
        ),
    );
    let out = d.join("h.json");
    let o = run(&["header", "--model", s(&m), "--out", s(&out)], &[]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(out).unwrap()).unwrap();
    let t = &v["metadata"]["tokenizer.ggml.tokens"];
    assert_eq!(t["len"].as_u64(), Some(2000));
    let want = sha256_hex(serde_json::to_string(&toks).unwrap().as_bytes());
    assert_eq!(t["sha256"].as_str(), Some(want.as_str()));
}

#[test]
fn header_needs_a_model() {
    err(&run(&["header"], &[]), "model");
}

#[test]
fn embed_roundtrip() {
    let d = tmp("embed1");
    let f = write(&d, "toy.mdf.yaml", TOY.as_bytes());
    let src = toy_gguf(&[], None, None);
    let m = write(&d, "toy.gguf", &src);
    let out = d.join("out.gguf");
    let o = run(
        &[
            "embed",
            "--model",
            s(&m),
            "--mdf",
            s(&f),
            "--out",
            s(&out),
            "--rev",
            "3",
        ],
        &[],
    );
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(std::fs::read(&m).unwrap(), src, "the source is untouched");
    let o = run(&["extract", "--model", s(&out)], &[]);
    assert_eq!(String::from_utf8_lossy(&o.stdout), TOY);
    let a = GgufFile::from_bytes(Path::new("a"), SharedBytes::from_vec(src)).unwrap();
    let b = GgufFile::from_bytes(
        Path::new("b"),
        SharedBytes::from_vec(std::fs::read(&out).unwrap()),
    )
    .unwrap();
    assert_eq!(a.tensor_names(), b.tensor_names());
    for n in a.tensor_names() {
        assert_eq!(
            a.tensor(&n).unwrap().bytes.as_slice(),
            b.tensor(&n).unwrap().bytes.as_slice(),
            "{n}"
        );
    }
    assert_eq!(
        b.metadata().get("konyok.mdf.rev").and_then(|v| v.as_u64()),
        Some(3)
    );
    err(
        &run(
            &["embed", "--model", s(&m), "--mdf", s(&f), "--out", s(&m)],
            &[],
        ),
        "",
    );
    err(
        &run(
            &["embed", "--model", s(&m), "--mdf", s(&f), "--out", s(&out)],
            &[],
        ),
        "",
    );
    let bad = write(&d, "bad.yaml", b"a: &x 1\n");
    err(
        &run(
            &[
                "embed",
                "--model",
                s(&m),
                "--mdf",
                s(&bad),
                "--out",
                s(&d.join("o2.gguf")),
            ],
            &[],
        ),
        "mdf yaml",
    );
}

/// 6P06 ( §3.3): `explain --plan` names the lock its plan is checked against
/// (`"locked"`: the lock file's stem, `null` when unlocked); `--lock-out <file>` writes the plan as
/// a `plan.lock` v1 (implies `--plan`). `kernels.lock` of the engine config (`off`, `auto`, a
/// file) picks the lock when `--lock` is absent.
mod lock {
    use super::*;

    /// `explain` on the toy model with `extra` args and `env`.
    fn explain(d: &Path, extra: &[&str], env: &[(&str, &str)]) -> Output {
        let m = write(
            d,
            "toy.gguf",
            &toy_gguf(&embedded_kv(&plan_toy(), 2), None, None),
        );
        let mut args = vec!["explain", "--model", s(&m)];
        args.extend_from_slice(extra);
        run(&args, env)
    }

    #[test]
    fn plan_without_a_lock_is_unlocked() {
        let d = tmp("lock1");
        let v = ok(&explain(
            &d,
            &["--plan"],
            &[("KONYOK__KERNELS__LOCK", "off")],
        ));
        assert!(v["plan"].is_array(), "{v}");
        assert!(v.get("locked").is_some_and(|l| l.is_null()), "{v}");
        let a = ok(&explain(
            &d,
            &["--plan"],
            &[("KONYOK__KERNELS__LOCK", "auto")],
        ));
        assert!(a["locked"].is_null(), "{a}");
        assert_eq!(a["plan"], v["plan"]);
    }

    #[test]
    fn lock_out_writes_a_lock_that_checks() {
        let d = tmp("lock2");
        let f = d.join("toy.cpu.lock");
        let v = ok(&explain(&d, &["--lock-out", s(&f)], &[]));
        let plan = v["plan"].as_array().expect("--lock-out implies --plan");
        let l = konyok_plan::lock::parse(&std::fs::read_to_string(&f).unwrap()).unwrap();
        let sha = v["sha256"].as_str().unwrap();
        assert_eq!(l.header.mdf, ("toy".to_string(), sha.to_string()));
        assert_eq!(l.header.device, "cpu");
        assert_eq!(l.header.engine, env!("CARGO_PKG_VERSION"));
        assert_eq!(l.header.config.len(), 64, "{:?}", l.header);
        let labels: Vec<_> = l.classes.iter().map(|c| c.class.as_str()).collect();
        assert_eq!(labels, ["decode", "verify", "prefill"]);
        for (c, p) in l.classes.iter().zip(plan) {
            assert_eq!(c.steps, p["lock"].as_str().unwrap(), "{}", c.class);
        }
        let w = ok(&explain(&d, &["--plan", "--lock", s(&f)], &[]));
        assert_eq!(w["locked"], "toy.cpu");
        assert_eq!(w["plan"], v["plan"]);
    }

    #[test]
    fn config_lock_file_locks_the_plan() {
        let d = tmp("lock3");
        let f = d.join("toy.cpu.lock");
        let v = ok(&explain(&d, &["--plan", "--lock-out", s(&f)], &[]));
        let w = ok(&explain(
            &d,
            &["--plan"],
            &[("KONYOK__KERNELS__LOCK", s(&f))],
        ));
        assert_eq!(w["locked"], "toy.cpu");
        assert_eq!(w["plan"], v["plan"]);
        let text = std::fs::read_to_string(&f).unwrap();
        let sha = v["sha256"].as_str().unwrap();
        let other = write(&d, "other.lock", text.replace(sha, "00").as_bytes());
        err(
            &explain(&d, &["--plan"], &[("KONYOK__KERNELS__LOCK", s(&other))]),
            "plan.lock is for mdf toy 00",
        );
        let w = ok(&explain(
            &d,
            &["--lock", s(&f)],
            &[("KONYOK__KERNELS__LOCK", s(&other))],
        ));
        assert_eq!(w["locked"], "toy.cpu");
    }
}
