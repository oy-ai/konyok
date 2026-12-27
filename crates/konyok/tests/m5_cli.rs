// SPDX-License-Identifier: Apache-2.0

//! M5 on the command line (konyok-m5m6 §2.3, written by 5T1):
//! * `open::` = 5E08: a `*.mdf.yaml` is a weight source (reader `mdf`, tensors `<id>/<name>`);
//! * `check::` = 5E09: `mdf check` of a compose file prints `seams` (from, to, have, want),
//!   `tokenizer`, `copy_bytes`; `--weights` lists each bound weight (site, file, final type, view
//!   or copy). The `--weights` cases stay red until 5C1-w lands the flag (after M3 W2-21);
//! * `explain::` = 5Y02: `mdf explain` prints `attach`, the applied `quirks.d` files and `seams`.
//!

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_core::GgmlType;
use konyok_loader::MetaValue as M;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("konyok-m5-cli-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write(dir: &Path, name: &str, text: &str) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, text).unwrap();
    p
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn toyllama_yaml() -> String {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/toyllama.mdf.yaml");
    std::fs::read_to_string(p).unwrap()
}

/// A tiny toyllama checkpoint of width `e` (the built-in MDF, konyok-testkit's vocabulary), with
/// `q8` every matmul weight Q8_0.
fn toyllama(dir: &Path, name: &str, e: u64, q8: bool) -> PathBuf {
    let mut dims: Vec<(String, M)> = konyok_mdf::tiny::tiny_dims("toyllama")
        .unwrap()
        .into_iter()
        .map(|(k, v)| {
            if k == "toyllama.embedding_length" {
                (k, M::UInt(e))
            } else {
                (k, v)
            }
        })
        .collect();
    let (toks, types) = konyok_testkit::tiny::qwen35::vocab();
    dims.extend([
        ("tokenizer.ggml.model".to_string(), M::Str("gpt2".into())),
        (
            "tokenizer.ggml.tokens".to_string(),
            M::Array(toks.into_iter().map(M::Str).collect()),
        ),
        (
            "tokenizer.ggml.token_type".to_string(),
            M::Array(types.into_iter().map(|t| M::Int(i64::from(t))).collect()),
        ),
    ]);
    let dims: Vec<(&str, M)> = dims.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let fmt = |b: &konyok_mdf::resolved::BoundWeight| {
        if q8 && b.slot == "w" {
            GgmlType::Q8_0
        } else {
            GgmlType::F32
        }
    };
    let bytes = konyok_mdf::tiny::tiny_gguf(&toyllama_yaml(), &dims, &fmt, 3).unwrap();
    let p = dir.join(name);
    std::fs::write(&p, bytes).unwrap();
    p
}

/// Seeded glue: `a2c.weight` [c, a] and `c2a.weight` [a, c], f32 safetensors.
fn glue(dir: &Path, a: usize, c: usize) -> PathBuf {
    use konyok_loader::safetensors::{StTensor, write_image};
    let t = |rows: usize, cols: usize, seed: u64| StTensor {
        dtype: "F32".into(),
        shape: vec![rows, cols],
        data: konyok_testkit::tiny::Rng::new(seed)
            .vec(rows * cols, 0.2)
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect(),
    };
    let ts = BTreeMap::from([
        ("a2c.weight".to_string(), t(c, a, 1)),
        ("c2a.weight".to_string(), t(a, c, 2)),
    ]);
    let p = dir.join("g.safetensors");
    std::fs::write(&p, write_image(&ts, &BTreeMap::new()).unwrap()).unwrap();
    p
}

/// `a` (width 64), `b` (width 96), glue `g`; example (c) in small as `franken.mdf.yaml`.
fn franken(tag: &str) -> (PathBuf, PathBuf) {
    let d = tmp(tag);
    toyllama(&d, "a.gguf", 64, false);
    toyllama(&d, "b.gguf", 96, false);
    glue(&d, 64, 96);
    let f = compose(
        &d,
        "franken.mdf.yaml",
        &[
            "{take: a.pre}",
            "{take: a.layers, range: [0, 1]}",
            "{adapt: linear, w: {name: a2c.weight, src: g}, to: b.n_embd, norm: rms}",
            "{take: b.layers, range: [0, 1]}",
            "{adapt: linear, w: {name: c2a.weight, src: g}, to: a.n_embd}",
            "{take: a.layers, range: [1, 2]}",
            "{take: a.post}",
        ],
    );
    (d, f)
}

fn compose(dir: &Path, name: &str, parts: &[&str]) -> PathBuf {
    let mut t = format!(
        "mdf: 1\nopset: 1\nid: {}\nfamily: causal_lm\ntokenizer: a\nsources:\n  a: {{path: a.gguf}}\n  b: {{path: b.gguf}}\n  g: {{path: g.safetensors}}\ncompose:\n",
        name.trim_end_matches(".mdf.yaml")
    );
    for p in parts {
        t.push_str(&format!("  - {p}\n"));
    }
    write(dir, name, &t)
}

fn engine(args: &[&str], home: &Path) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_konyok"));
    c.args(args)
        .env_remove("KONYOK_MDF_SET")
        .env_remove("KONYOK_MDF_DIR")
        .env("HOME", home)
        .env("KONYOK_MODELS_DIR", home.join("models"))
        .env("KONYOK_NO_FOREIGN_CACHE", "1")
        .env("KONYOK_OFFLINE", "1");
    c.output().unwrap()
}

fn ok(o: &Output) -> serde_json::Value {
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let out = String::from_utf8_lossy(&o.stdout);
    serde_json::from_str(&out).unwrap_or_else(|e| panic!("{e}: {out}"))
}

fn err(o: &Output, needles: &[&str]) {
    let e = String::from_utf8_lossy(&o.stderr);
    assert!(
        !o.status.success(),
        "expected failure: {}",
        String::from_utf8_lossy(&o.stdout)
    );
    assert!(!e.contains("not implemented yet"), "stub: {e}");
    assert!(!e.contains("panicked"), "panic: {e}");
    for n in needles {
        assert!(e.contains(n), "{e:?} lacks {n:?}");
    }
}

mod open {
    use super::*;

    #[test]
    fn the_mdf_reader_is_registered() {
        let d = tmp("plugins");
        let v = ok(&engine(&["plugins"], &d));
        let ids: Vec<&str> = v["weight_readers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["id"].as_str().unwrap())
            .collect();
        assert!(ids.contains(&"mdf"), "{ids:?}");
    }

    #[test]
    fn the_header_of_a_compose_file() {
        let (d, f) = franken("header");
        let v = ok(&engine(&["mdf", "header", "--model", s(&f)], &d));
        assert_eq!(v["format"], "mdf");
        let ts = v["tensors"].as_object().unwrap();
        for n in [
            "a/token_embd.weight",
            "b/blk.1.ffn_down.weight",
            "g/a2c.weight",
        ] {
            assert!(ts.contains_key(n), "{n}");
        }
        assert_eq!(
            v["tensors"]["g/c2a.weight"]["shape"],
            serde_json::json!([64, 96])
        );
        assert_eq!(v["metadata"]["general.architecture"], "franken");
        assert!(v["metadata"]["konyok.mdf"].is_string());
    }

    #[test]
    fn a_missing_source_fails_cleanly() {
        let d = tmp("missing");
        toyllama(&d, "a.gguf", 64, false);
        let f = write(
            &d,
            "gone.mdf.yaml",
            "mdf: 1\nopset: 1\nid: gone\nfamily: causal_lm\ntokenizer: a\nsources:\n  a: {path: a.gguf}\n  b: {path: nope.gguf}\ncompose:\n  - {take: a.pre}\n  - {take: b.layers, range: [0, 1]}\n  - {take: a.post}\n",
        );
        err(
            &engine(&["mdf", "header", "--model", s(&f)], &d),
            &["nope.gguf"],
        );
    }

    #[test]
    fn a_ref_source_is_resolved_without_network() {
        let d = tmp("ref");
        toyllama(&d, "a.gguf", 64, false);
        let f = write(
            &d,
            "refd.mdf.yaml",
            "mdf: 1\nopset: 1\nid: refd\nfamily: causal_lm\ntokenizer: a\nsources:\n  a: {path: a.gguf}\n  r: {ref: \"nobody/none-GGUF:Q4_K_M\"}\ncompose:\n  - {take: a.pre}\n  - {take: a.layers, range: [0, 2]}\n  - {take: a.post}\n",
        );
        err(
            &engine(&["mdf", "header", "--model", s(&f)], &d),
            &["nobody/none"],
        );
    }

    #[test]
    fn a_wrong_sha256_is_refused() {
        let d = tmp("sha");
        toyllama(&d, "a.gguf", 64, false);
        let bad = "0".repeat(64);
        let f = write(
            &d,
            "sha.mdf.yaml",
            &format!(
                "mdf: 1\nopset: 1\nid: sha\nfamily: causal_lm\ntokenizer: a\nsources:\n  a: {{path: a.gguf, sha256: \"{bad}\"}}\ncompose:\n  - {{take: a.pre}}\n  - {{take: a.layers, range: [0, 2]}}\n  - {{take: a.post}}\n"
            ),
        );
        err(
            &engine(&["mdf", "header", "--model", s(&f)], &d),
            &["sha256"],
        );
    }
}

mod check {
    use super::*;

    #[test]
    fn a_compose_file_prints_seams_tokenizer_and_copy_bytes() {
        let (d, f) = franken("check");
        let v = ok(&engine(&["mdf", "check", s(&f)], &d));
        assert_eq!(v["ok"], true);
        assert_eq!(v["id"], "franken");
        assert_eq!(v["tokenizer"], "a");
        assert_eq!(v["copy_bytes"], 0);
        let seams = v["seams"].as_array().unwrap();
        assert_eq!(seams.len(), 4);
        let w = |j: usize, k: &str| seams[j][k].as_str().unwrap().to_string();
        let tys: Vec<(String, String)> = (0..4).map(|j| (w(j, "have"), w(j, "want"))).collect();
        let t = |x: &str| (x.to_string(), x.to_string());
        assert_eq!(
            tys,
            [
                t("act[T,64]"),
                t("act[T,96]"),
                t("act[T,64]"),
                t("act[T,64]")
            ]
        );
        assert!(
            w(1, "from").starts_with("a.") && w(1, "to").starts_with("b."),
            "{seams:?}"
        );
        assert!(w(3, "to").starts_with("a.post"), "{seams:?}");
    }

    #[test]
    fn a_missing_adapter_fails_with_both_types() {
        let (d, _) = franken("check-c1");
        let f = compose(
            &d,
            "bad.mdf.yaml",
            &[
                "{take: a.pre}",
                "{take: a.layers, range: [0, 1]}",
                "{take: b.layers, range: [1, 2]}",
                "{take: a.post}",
            ],
        );
        err(
            &engine(&["mdf", "check", s(&f)], &d),
            &["act[T,64]", "act[T,96]"],
        );
    }

    #[test]
    fn a_compose_file_types() {
        let (d, f) = franken("check-types");
        let v = ok(&engine(&["mdf", "check", s(&f), "--types"], &d));
        assert!(v["typed"].as_u64().unwrap() > 0, "{v}");
    }

    /// `--weights` (5C1-w + 5E09): one entry per bound weight; a `dequant` that changes the type
    /// is a copy, the plain file tensors are views.
    #[test]
    fn weights_lists_views_and_copies() {
        let d = tmp("weights");
        let q = toyllama(&d, "q.gguf", 64, true);
        let side = write(&d, "toyllama.mdf.yaml", &toyllama_yaml());
        let o = engine(
            &[
                "mdf",
                "check",
                s(&side),
                "--model",
                s(&q),
                "--weights",
                "--mdf-set",
                "blocks.block.body[ffn_up].w.w={name: \"blk.{i}.ffn_up.weight\", via: [{dequant: f32}]}",
            ],
            &d,
        );
        let v = ok(&o);
        let ws = v["bound"]
            .as_array()
            .unwrap_or_else(|| panic!("no `bound` list: {v}"));
        let find = |file: &str| {
            ws.iter()
                .find(|w| w["file"] == file)
                .unwrap_or_else(|| panic!("{file}: {ws:?}"))
        };
        let up = find("blk.0.ffn_up.weight");
        assert_eq!(up["copy"], true);
        assert!(up["ty"].as_str().unwrap().contains("f32"), "{up}");
        assert!(up["site"].as_str().unwrap().contains("ffn_up"), "{up}");
        let down = find("blk.0.ffn_down.weight");
        assert_eq!(down["copy"], false);
        assert!(down["ty"].as_str().unwrap().contains("q8_0"), "{down}");
        assert_eq!(v["copy_bytes"], 2 * 128 * 64 * 4);
    }

    #[test]
    fn weights_of_a_compose_file_name_their_sources() {
        let (d, f) = franken("weights-c");
        let v = ok(&engine(&["mdf", "check", s(&f), "--weights"], &d));
        let ws = v["bound"].as_array().unwrap();
        assert!(
            ws.iter()
                .any(|w| w["src"] == "g" && w["file"] == "a2c.weight"),
            "{ws:?}"
        );
        assert!(ws.iter().all(|w| w["copy"] == false));
    }
}

mod explain {
    use super::*;

    #[test]
    fn the_seams_of_a_compose_file() {
        let (d, f) = franken("explain");
        let v = ok(&engine(&["mdf", "explain", "--model", s(&f)], &d));
        assert_eq!(v["id"], "franken");
        assert_eq!(v["seams"].as_array().unwrap().len(), 4);
    }

    #[test]
    fn applied_quirks_d_files() {
        let d = tmp("explain-q");
        let m = toyllama(&d, "m.gguf", 64, false);
        std::fs::create_dir_all(d.join("quirks.d")).unwrap();
        write(
            &d.join("quirks.d"),
            "10-a.yaml",
            "mdf: 1\nfor: toyllama\nquirks:\n  - {id: qa, when: {has_tensor: token_embd.weight}, do: [{set: derive.qa_mark, to: \"1\"}]}\n",
        );
        let v = ok(&engine(&["mdf", "explain", "--model", s(&m)], &d));
        assert_eq!(v["quirks_d"], serde_json::json!(["10-a.yaml"]));
        assert!(
            v["quirks"].as_array().unwrap().iter().any(|q| q == "qa"),
            "{v}"
        );
    }

    #[test]
    fn attach_entries() {
        let d = tmp("explain-a");
        let m = toyllama(&d, "m.gguf", 64, false);
        toyllama(&d, "x.gguf", 64, false);
        let side = format!(
            "{}\nattach:\n  lora: {{kind: lora, src: {{path: x.gguf}}, opts: {{scale: 1}}}}\n",
            toyllama_yaml()
        );
        let f = write(&d, "side.mdf.yaml", &side);
        let v = ok(&engine(
            &["mdf", "explain", "--model", s(&m), "--mdf", s(&f)],
            &d,
        ));
        let a = v["attach"].as_array().unwrap();
        assert_eq!(a.len(), 1);
        assert_eq!(
            (a[0]["id"].as_str(), a[0]["kind"].as_str()),
            (Some("lora"), Some("lora"))
        );
        assert_eq!(a[0]["src"], "attach.lora");
    }
}
