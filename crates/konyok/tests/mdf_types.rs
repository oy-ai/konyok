// SPDX-License-Identifier: Apache-2.0

//! Y01–Y04: the four M2a model files type-check (`konyok mdf check --types`: every node's
//! `Brick::infer`, every weight slot bound with its shape, every state linked) on their tiny
//! checkpoint (`konyok_mdf::tiny`) and on the real header fixtures of `fixtures/headers/`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_core::GgmlType;
use std::path::PathBuf;
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn check(id: &str, model: &PathBuf) {
    check_with(id, model, &[]);
}

/// [`check`] with more arguments (`--host <fixture>`, `--strict`).
fn check_with(id: &str, model: &PathBuf, more: &[&str]) {
    let file = root().join(format!("models/{id}.mdf.yaml"));
    let o = Command::new(env!("CARGO_BIN_EXE_konyok"))
        .args(["mdf", "check"])
        .arg(&file)
        .arg("--model")
        .arg(model)
        .arg("--types")
        .args(more)
        .env_remove("KONYOK_MDF_SET")
        .output()
        .unwrap();
    assert!(
        o.status.success(),
        "{id} on {}: {}",
        model.display(),
        String::from_utf8_lossy(&o.stderr)
    );
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v["typed"], v["nodes"], "{id}: {v}");
}

fn tiny(id: &str) -> PathBuf {
    let dims = konyok_mdf::tiny::tiny_dims(id).unwrap();
    let dims: Vec<(&str, konyok_loader::MetaValue)> =
        dims.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let yaml = std::fs::read_to_string(root().join(format!("models/{id}.mdf.yaml"))).unwrap();
    let bytes = konyok_mdf::tiny::tiny_gguf(&yaml, &dims, &|_| GgmlType::F32, 3).unwrap();
    let dir = std::env::temp_dir().join(format!("konyok-mdf-types-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join(format!("{id}.gguf"));
    std::fs::write(&p, bytes).unwrap();
    p
}

fn header(name: &str) -> PathBuf {
    root().join(format!("fixtures/headers/{name}.json"))
}

#[test]
fn toyllama_types() {
    check("toyllama", &tiny("toyllama"));
}

#[test]
fn qwen3_types() {
    check("qwen3", &tiny("qwen3"));
    check("qwen3", &header("embed-metal"));
}

#[test]
fn qwen35_types() {
    check("qwen35", &tiny("qwen35"));
    check("qwen35", &header("bonsai-metal"));
    check("qwen35", &header("tiny-qwen35-flex"));
}

#[test]
fn qwen35moe_types() {
    check("qwen35moe", &tiny("qwen35moe"));
    check("qwen35moe", &header("qwen36-metal"));
}

#[test]
fn deepseek41_types() {
    check("deepseek41", &tiny("deepseek41"));
    check("deepseek41", &header("deepseek-metal"));
}

#[test]
fn qwen4exp_types() {
    check("qwen4exp", &tiny("qwen4exp"));
    check("qwen4exp", &header("qwen38fn-metal"));
}

#[test]
fn hy_v4_types() {
    check("hy_v4", &tiny("hy_v4"));
    check("hy_v4", &header("hy4-metal"));
}

/// W6-02: dflash (the DSpark drafter) on the real DSpark header (Q8_0) with the host's header as
/// `--host`: target tensors bound through `src: host`, the Markov head through `markov_head` (B27),
/// the confidence head through conf_proj, so `--strict` holds.
#[test]
fn dflash_types() {
    let host = header("deepseek-metal");
    let host = host.to_str().unwrap();
    check_with(
        "dflash",
        &header("dspark-metal"),
        &["--host", host, "--strict"],
    );
}

/// CFIX2: deepseek41v on the real mmproj header (F16) with the host's header as `--host`; the
/// mmproj's marker rows are bound by the host's `inject`, so `--strict` holds.
#[test]
fn deepseek41v_types() {
    let host = header("deepseek-metal");
    let host = host.to_str().unwrap();
    check_with(
        "deepseek41v",
        &header("mmproj-deepseek-metal"),
        &["--host", host, "--strict"],
    );
}

/// CFIX2 (9): the qwen4exp MTP part on a synthetic Flash-Next sibling (`qwen4exp-mtp`: layer 47's
/// tensors as blk.48 plus the nextn tensors of `check_mtp`); its hyper-parameters are the host's.
#[test]
fn qwen4exp_mtp_types() {
    let host = header("qwen38fn-metal");
    let host = host.to_str().unwrap();
    check_with(
        "qwen4exp_mtp",
        &header("qwen38fn-mtp-synth"),
        &["--host", host, "--strict"],
    );
}

/// NV3: a checked-in tiny mmproj (`tools/vision/tiny_mmproj.py`), not one made by `konyok_mdf::tiny`.
fn vision_tiny(name: &str) -> PathBuf {
    root().join(format!("fixtures/vision/tiny/{name}.gguf"))
}

/// V12-16 (`models/qwen35v.mdf.yaml`): the tiny mmproj and the headers of the bonsai and Qwen3.8 mmprojs.
#[test]
fn qwen35v_types() {
    check("qwen35v", &vision_tiny("qwen35v"));
    check("qwen35v", &header("mmproj-bonsai"));
    check("qwen35v", &header("mmproj-qwen38"));
    check("qwen35v", &header("mmproj-qwen4"));
}

/// V14-03 (`models/gemma4v.mdf.yaml`): the tiny mmproj and the header of the gemma4 mmproj.
#[test]
fn gemma4v_types() {
    check("gemma4v", &vision_tiny("gemma4v"));
    check("gemma4v", &header("mmproj-gemma4"));
}

/// The vision fixtures are what the cases above need: headers and tiny files exist and say what the plan says.
#[test]
fn vision_fixtures_present() {
    let j = |p: PathBuf| -> serde_json::Value {
        serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
    };
    for (name, proj, key) in [
        ("mmproj-bonsai", "qwen3vl_merger", "clip.projector_type"),
        ("mmproj-qwen38", "qwen3vl_merger", "clip.projector_type"),
        ("mmproj-qwen4", "qwen3vl_merger", "clip.projector_type"),
        ("mmproj-gemma4", "gemma4v", "clip.vision.projector_type"),
    ] {
        let h = j(header(name));
        assert_eq!(h["metadata"]["general.architecture"], "clip", "{name}");
        assert_eq!(h["metadata"][key], proj, "{name}");
    }
    let q4 = j(header("mmproj-qwen4"));
    assert_eq!(q4["metadata"]["clip.vision.projection_dim"], 2048);
    assert!(
        q4["metadata"]["clip.vision.is_deepstack_layers"]
            .as_array()
            .unwrap()
            .iter()
            .all(|b| b == false)
    );
    for name in ["qwen35v", "gemma4v"] {
        assert!(vision_tiny(name).is_file(), "{name}");
    }
}

/// E8 / E7 through the CLI: `attach.<name> = false` removes the attachment (the quirk that patches it
/// is skipped), so both resolve and type every node.
#[test]
fn attach_false_resolves_through_the_cli() {
    check_with(
        "deepseek41",
        &header("deepseek-metal"),
        &["--mdf-set", "attach.draft=false"],
    );
    check_with(
        "qwen4exp",
        &header("qwen38fn-metal"),
        &["--mdf-set", "attach.mtp=false"],
    );
}
