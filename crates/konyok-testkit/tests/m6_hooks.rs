// SPDX-License-Identifier: Apache-2.0

//! M6 hooks, caller side (): konyok-runtime asks the
//! architecture (`konyok_graph::PreparedModel::{member_files, attachments}`, answered by konyok-exec)
//! instead of reading `[model.options.extra]` strings. Here because konyok-testkit links konyok-exec.
//! * `warm::` = 6S02b: `konyok_runtime::warm::{members, model_files}`.
//! * `vision::` = 6S03b: `konyok_runtime::registry::entry_has_vision` (the native-plugin branch,
//!   `mmproj` key, is not linked here: konyok-testkit registers only `mdf_embedded`).
//!
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_core::GgmlType;
use konyok_loader::{MetaValue, Metadata};
use konyok_runtime::registry::{ModelEntry, RegistryConfig};
use konyok_testkit::tiny::qwen35;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

fn link() {
    std::hint::black_box(konyok_exec::__konyok_plugin_anchor());
}

const QWEN3: &str = include_str!("../../../models/qwen3.mdf.yaml");

/// A fresh dir with `m.gguf`: the tiny qwen3 under the unknown architecture id `zz_m6`, its MDF
/// (the built-in qwen3 with `attach` (YAML text) appended) embedded, so `detect_arch` picks
/// konyok-exec's `EmbeddedArch` (the only arch konyok-testkit links). Plus `files` copied beside it.
fn embedded(tag: &str, attach: &str, files: &[(&str, &Path)]) -> PathBuf {
    let d = konyok_testkit::tiny::scratch_dir(&format!("m6-hooks-{tag}"));
    let (toks, types) = qwen35::vocab();
    let strs = |v: Vec<String>| MetaValue::Array(v.into_iter().map(MetaValue::Str).collect());
    let mut meta = Metadata(Default::default());
    for (k, v) in konyok_mdf::tiny::tiny_dims("qwen3").unwrap() {
        let k = k
            .strip_prefix("qwen3.")
            .map_or(k.clone(), |r| format!("zz_m6.{r}"));
        meta.0.insert(k, v);
    }
    meta.0.insert(
        "general.architecture".into(),
        MetaValue::Str("zz_m6".into()),
    );
    meta.0.extend([
        (
            "tokenizer.ggml.model".to_string(),
            MetaValue::Str("gpt2".into()),
        ),
        (
            "tokenizer.ggml.pre".to_string(),
            MetaValue::Str("qwen35".into()),
        ),
        ("tokenizer.ggml.tokens".to_string(), strs(toks)),
        (
            "tokenizer.ggml.token_type".to_string(),
            MetaValue::Array(
                types
                    .iter()
                    .map(|&t| MetaValue::Int(i64::from(t)))
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.merges".to_string(),
            strs(
                qwen35::MERGES
                    .iter()
                    .map(|(a, b)| format!("{a} {b}"))
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.eos_token_id".to_string(),
            MetaValue::UInt(0),
        ),
    ]);
    let doc = format!(
        "{}{attach}",
        QWEN3.replace("gguf_architecture: [qwen3]", "gguf_architecture: [zz_m6]")
    );
    konyok_mdf::embed::put(&mut meta, &doc, 2).unwrap();
    let dims: Vec<(&str, MetaValue)> = meta
        .0
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let bytes = konyok_mdf::tiny::tiny_gguf(&doc, &dims, &|_| GgmlType::F32, 7).unwrap();
    let p = d.join("m.gguf");
    std::fs::write(&p, bytes).unwrap();
    for (name, src) in files {
        std::fs::copy(src, d.join(name)).unwrap();
    }
    p
}

/// The registry entry `id` on `path`, with `more` TOML lines in its table.
fn entry(id: &str, path: &Path, more: &str) -> ModelEntry {
    let toml = format!(
        "[[model]]\nid = {id:?}\npath = {:?}\n{more}",
        path.display().to_string()
    );
    RegistryConfig::from_toml(&toml).unwrap().models.remove(0)
}

fn names(v: &[PathBuf]) -> BTreeSet<String> {
    v.iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect()
}

const LORA: &str =
    "attach:\n  lora: {kind: lora, src: {sibling: \"lora-*.gguf\"}, opts: {scale: 1.0}}\n";
const VISION: &str =
    "attach:\n  vision: {kind: vision, src: {sibling: \"*mmproj*.gguf\"}, mdf: qwen35v}\n";

fn encoder() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/vision/tiny/qwen35v.gguf")
}

mod warm {
    use super::*;

    #[test]
    fn a_plain_checkpoint_is_its_file() {
        link();
        let m = embedded("warm-plain", "", &[]);
        let e = entry("w1", &m, "");
        assert_eq!(konyok_runtime::warm::members(&e).unwrap(), vec![m.clone()]);
        assert_eq!(konyok_runtime::warm::model_files(&e, &[]), vec![m]);
    }

    #[test]
    fn attachment_files_are_members() {
        link();
        let m = embedded("warm-lora", LORA, &[("lora-a.gguf", &encoder())]);
        let e = entry("w2", &m, "");
        let got = konyok_runtime::warm::members(&e).unwrap();
        assert_eq!(
            names(&got),
            BTreeSet::from(["m.gguf".into(), "lora-a.gguf".into()])
        );
        assert_eq!(konyok_runtime::warm::model_files(&e, &[]), got);
    }

    #[test]
    fn extra_strings_are_not_files_of_the_model() {
        link();
        let m = embedded("warm-extra", "", &[("x.gguf", &encoder())]);
        let stray = m.with_file_name("x.gguf");
        let e = entry(
            "w3",
            &m,
            &format!(
                "[model.options.extra]\nnote = {:?}\n",
                stray.display().to_string()
            ),
        );
        let files = konyok_runtime::warm::model_files(&e, &[]);
        assert_eq!(names(&files), BTreeSet::from(["m.gguf".into()]));
        let files = konyok_runtime::warm::model_files(&e, std::slice::from_ref(&stray));
        assert!(names(&files).contains("x.gguf"), "{files:?}");
    }
}

mod vision {
    use super::*;

    #[test]
    fn a_vision_attachment_answers_true() {
        link();
        let m = embedded("vision-on", VISION, &[("m-mmproj.gguf", &encoder())]);
        assert!(konyok_runtime::registry::entry_has_vision(&entry("v1", &m, "")).unwrap());
    }

    #[test]
    fn other_attachments_or_none_answer_false() {
        link();
        let m = embedded("vision-absent", VISION, &[]);
        assert!(!konyok_runtime::registry::entry_has_vision(&entry("v2", &m, "")).unwrap());
        let m = embedded("vision-lora", LORA, &[("lora-a.gguf", &encoder())]);
        assert!(!konyok_runtime::registry::entry_has_vision(&entry("v3", &m, "")).unwrap());
    }
}
