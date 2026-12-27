// SPDX-License-Identifier: Apache-2.0

//! Y05, Y06 (konyok-m2b DB3): `models/gemma4.mdf.yaml` and `models/dory.mdf.yaml` type-check
//! (`konyok mdf check --types`) on their tiny checkpoint (D4b) and on the real header fixtures,
//! and refuse what they do not implement (by `--mdf-set` or an edited tiny header).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_core::GgmlType;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("konyok-mdf-types-b-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn engine(args: &[&str], model: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_konyok"))
        .args(args)
        .arg("--model")
        .arg(model)
        .env_remove("KONYOK_MDF_SET")
        .output()
        .unwrap()
}

fn check_args(id: &str, set: &[&str]) -> Vec<String> {
    let file = root().join(format!("models/{id}.mdf.yaml"));
    let mut a = vec![
        "mdf".into(),
        "check".into(),
        file.display().to_string(),
        "--types".into(),
    ];
    for s in set {
        a.extend(["--mdf-set".into(), s.to_string()]);
    }
    a
}

fn check(id: &str, model: &Path) {
    let a = check_args(id, &[]);
    let o = engine(&a.iter().map(String::as_str).collect::<Vec<_>>(), model);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(
        o.status.success(),
        "{id} on {}: {}: {err}",
        model.display(),
        o.status
    );
    let v: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v["typed"], v["nodes"], "{id}: {v}");
}

fn rejects(id: &str, model: &Path, set: &[&str], needle: &str) {
    let a = check_args(id, set);
    let o = engine(&a.iter().map(String::as_str).collect::<Vec<_>>(), model);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(!o.status.success(), "{id} {set:?}: accepted");
    assert!(!err.contains("not implemented yet"), "stub: {err}");
    assert!(
        err.contains(needle),
        "{id} {set:?}: {}: {err} lacks {needle:?}",
        o.status
    );
}

/// The D4b tiny checkpoint of `id`.
fn tiny(id: &str) -> PathBuf {
    tiny_with(id, "", &[])
}

/// [`tiny`] with metadata `set`, written as `<id><tag>.gguf` into a directory of its own: the tests
/// run at the same time, and a file that is written again while a child process has it mapped makes
/// that process fail or die from SIGBUS.
fn tiny_with(id: &str, tag: &str, set: &[(&str, konyok_loader::MetaValue)]) -> PathBuf {
    let mut dims = konyok_mdf::tiny::tiny_dims(id).unwrap();
    for (k, v) in set {
        dims.iter_mut().find(|(n, _)| n == k).unwrap().1 = v.clone();
    }
    let dims: Vec<(&str, konyok_loader::MetaValue)> =
        dims.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let yaml = std::fs::read_to_string(root().join(format!("models/{id}.mdf.yaml"))).unwrap();
    let bytes = konyok_mdf::tiny::tiny_gguf(&yaml, &dims, &|_| GgmlType::F32, 3).unwrap();
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let p = tmp(&format!("{id}-tiny{n}")).join(format!("{id}{tag}.gguf"));
    std::fs::write(&p, bytes).unwrap();
    p
}

/// The header of the tiny checkpoint of `id` with metadata `edits`.
fn edited(id: &str, tag: &str, edits: &[(&str, Value)]) -> PathBuf {
    let d = tmp(&format!("{id}-{tag}"));
    let h = d.join("header.json");
    let o = engine(&["header"], &tiny(id));
    assert!(
        o.status.success(),
        "{}: {}",
        o.status,
        String::from_utf8_lossy(&o.stderr)
    );
    let mut v: Value = serde_json::from_slice(&o.stdout).unwrap();
    let m = v["metadata"].as_object_mut().unwrap();
    for (k, x) in edits {
        m.insert(k.to_string(), x.clone());
    }
    std::fs::write(&h, serde_json::to_vec(&v).unwrap()).unwrap();
    h
}

fn header(name: &str) -> PathBuf {
    root().join(format!("fixtures/headers/{name}.json"))
}

#[test]
fn gemma4_types() {
    check("gemma4", &tiny("gemma4"));
    check("gemma4", &header("gemma4-metal"));
}

#[test]
fn gemma4_rejects() {
    let m = tiny("gemma4");
    rejects(
        "gemma4",
        &m,
        &["hparams.n_embd_per_layer={value: 256}"],
        "n_embd_per_layer",
    );
    rejects(
        "gemma4",
        &m,
        &["hparams.shared_kv_layers={value: 1}"],
        "shared_kv_layers",
    );
    let h = edited(
        "gemma4",
        "ple",
        &[("gemma4.embedding_length_per_layer_input", json!(256))],
    );
    rejects("gemma4", &h, &[], "n_embd_per_layer");
    let h = edited(
        "gemma4",
        "kvshared",
        &[("gemma4.attention.shared_kv_layers", json!(1))],
    );
    rejects("gemma4", &h, &[], "shared_kv_layers");
    let one = [(
        "gemma4.attention.head_count_kv",
        konyok_loader::MetaValue::UInt(1),
    )];
    check("gemma4", &tiny_with("gemma4", "-scalar", &one));
    let h = edited(
        "gemma4",
        "kv0",
        &[("gemma4.attention.head_count_kv", json!([2, 0]))],
    );
    rejects("gemma4", &h, &[], "n_head_kv");
}

#[test]
fn dory_types() {
    check("dory", &tiny("dory"));
    check("dory", &header("dory-metal"));
}

#[test]
fn dory_rejects() {
    let m = tiny("dory");
    rejects("dory", &m, &["hparams.n_loops={value: 0}"], "n_loops");
    rejects("dory", &m, &["hparams.n_loops={value: 17}"], "n_loops");
    rejects(
        "dory",
        &m,
        &["hparams.kv_mode={value: last_loop}"],
        "kv_mode",
    );
    let h = edited(
        "dory",
        "lastloop",
        &[("dory.recurrent_kv_cache_mode", json!("last_loop"))],
    );
    rejects("dory", &h, &[], "kv_mode");
    let h = edited("dory", "loops0", &[("dory.num_loops", json!(0))]);
    rejects("dory", &h, &[], "n_loops");
    let h = edited("dory", "count", &[("dory.output_layer_count", json!(3))]);
    rejects("dory", &h, &[], "n_layer");
}
