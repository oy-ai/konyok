// SPDX-License-Identifier: Apache-2.0

//! `konyok inspect` and `konyok plugins` through the binary, on the tiny checkpoints and, when they are mounted, on real ones.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_testkit::{models, tiny};
use serde_json::{Value, json};
use std::ffi::OsStr;
use std::path::Path;
use std::process::Command;

fn konyok(args: &[&OsStr]) -> Value {
    let out = Command::new(env!("CARGO_BIN_EXE_konyok"))
        .args(args)
        .env("KONYOK_MEM_GUARD", "off")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

fn inspect(path: &Path, sha256: bool) -> Value {
    let mut args = vec!["inspect".as_ref(), path.as_os_str()];
    if sha256 {
        args.push("--sha256".as_ref());
    }
    konyok(&args)
}

fn kinds(v: &Value, k: &str) -> Vec<u64> {
    v["layer_kinds"][k]
        .as_array()
        .map(|a| a.iter().map(|x| x.as_u64().unwrap()).collect())
        .unwrap_or_default()
}

#[test]
fn inspects_the_tiny_models() {
    let dir = tiny::scratch_dir("inspect");
    let g = inspect(&tiny::qwen35::write(&dir, 3).unwrap(), true);
    assert_eq!(g["arch"], "qwen35");
    assert_eq!(g["n_layers"], 4);
    assert_eq!(kinds(&g, "attention"), [3]);
    assert_eq!(g["spec_tensors"]["missing"].as_array().unwrap().len(), 0);
    assert_eq!(g["transforms"]["sign_widths"], json!([64, 128, 256]));
    assert_eq!(g["tokenizer"]["factory"], "gguf_bpe");
    assert_eq!(g["weights_sha256"].as_str().unwrap().len(), 64);
    let root = tiny::laya::write(&dir, 3).unwrap();
    for (p, n) in [(root.clone(), 3), (root.join("multilingual"), 2)] {
        let l = inspect(&p, false);
        assert_eq!(l["arch"], "laya");
        assert_eq!(l["n_layers"], n);
        assert_eq!(l["spec_tensors"]["absent_optional"], 1, "layer 0 attn_norm");
        assert_eq!(l["tokenizer"]["factory"], "hf_json");
        assert!(l.get("weights_sha256").is_none());
    }
    tiny::cleanup(&dir);
}

#[test]
fn models_inspect_bonsai_and_laya() {
    if let Some(p) = models::bonsai_gguf() {
        let v = inspect(&p, false);
        assert_eq!(v["arch"], "qwen35");
        assert_eq!(v["n_layers"], 64);
        let attn: Vec<u64> = (3..64).step_by(4).collect();
        assert_eq!(kinds(&v, "attention"), attn);
        assert_eq!(v["hparams"]["n_embd"], 5120);
        assert_eq!(v["hparams"]["n_ff"], 17408);
        assert_eq!(v["tensors"]["count"], 851);
        assert_eq!(v["tensors"]["by_dtype"]["pq2_0"], 402);
        assert_eq!(v["spec_tensors"]["missing"].as_array().unwrap().len(), 0);
        assert_eq!(v["transforms"]["input_transforms"], 401);
        assert_eq!(
            v["transforms"]["inverse_after_lookup"],
            json!(["token_embd.weight"])
        );
        assert_eq!(v["transforms"]["sign_widths"], json!([5120, 6144, 17408]));
        assert_eq!(v["tokenizer"]["vocab_size"], 248_320);
    } else {
        models::skip("models_inspect_bonsai_and_laya", "bonsai");
    }
    if let Some(root) = models::laya_snapshot() {
        for (p, n) in [(root.clone(), 28), (root.join("multilingual"), 22)] {
            let v = inspect(&p, false);
            assert_eq!(v["arch"], "laya");
            assert_eq!(v["n_layers"], n);
            assert_eq!(v["spec_tensors"]["missing"].as_array().unwrap().len(), 0);
        }
    } else {
        models::skip("models_inspect_bonsai_and_laya", "laya");
    }
}

/// `contains`, not equality: the conformance build also links the test-only plugins.
#[test]
fn plugin_listing_contains_both_models_and_prism() {
    let p = konyok(&["plugins".as_ref()]);
    let ids = |k: &str| -> Vec<String> {
        p[k].as_array()
            .unwrap()
            .iter()
            .map(|a| a["id"].as_str().unwrap().to_string())
            .collect()
    };
    for a in ["laya", "qwen35"] {
        assert!(ids("architectures").contains(&a.to_string()), "{a}");
    }
    assert!(ids("quant_formats").contains(&"pq2_0".to_string()));
    assert!(ids("weight_transforms").contains(&"prism_hadamard".to_string()));
    let crates = p["linked_plugin_crates"].as_array().unwrap();
    for c in [
        "konyok-model-laya",
        "konyok-format-prism",
        "konyok-backend-cuda",
    ] {
        assert!(crates.iter().any(|x| x == c), "{c} not linked");
    }
}
