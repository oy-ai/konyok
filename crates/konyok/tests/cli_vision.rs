// SPDX-License-Identifier: Apache-2.0

//! V12-25: `konyok vision` on the tiny qwen35 (MDF tiny checkpoint, the tiny byte-level vocabulary)
//! with the tiny qwen35v mmproj: the dump files in `tools/ds-vision/vision_ref.cpp`'s layouts and its
//! JSON line; the rows equal the encoder's (`GraphEncoder` through the model's vision attachment).
//! The vision opts are set to the tiny vocabulary's special tokens with `KONYOK_MDF_SET`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The tiny qwen35 checkpoint of its MDF with konyok-testkit's tiny vocabulary.
fn tiny_qwen35(path: &Path) {
    use konyok_loader::MetaValue as M;
    std::hint::black_box(konyok_exec::__konyok_plugin_anchor());
    let yaml = konyok_mdf::MdfRegistry::require("qwen35")
        .unwrap()
        .def()
        .yaml;
    let mut dims = konyok_mdf::tiny::tiny_dims("qwen35").unwrap();
    let (toks, types) = konyok_testkit::tiny::qwen35::vocab();
    let strs = |v: Vec<String>| M::Array(v.into_iter().map(M::Str).collect());
    let merges = konyok_testkit::tiny::qwen35::MERGES
        .iter()
        .map(|(a, b)| format!("{a} {b}"));
    dims.extend([
        ("tokenizer.ggml.model".to_string(), M::Str("gpt2".into())),
        ("tokenizer.ggml.pre".to_string(), M::Str("qwen35".into())),
        ("tokenizer.ggml.tokens".to_string(), strs(toks)),
        (
            "tokenizer.ggml.token_type".to_string(),
            M::Array(types.into_iter().map(|t| M::Int(i64::from(t))).collect()),
        ),
        ("tokenizer.ggml.merges".to_string(), strs(merges.collect())),
        ("tokenizer.ggml.eos_token_id".to_string(), M::UInt(0)),
    ]);
    let dims: Vec<(&str, M)> = dims.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let bytes =
        konyok_mdf::tiny::tiny_gguf(yaml, &dims, &|_| konyok_core::GgmlType::F32, 7).unwrap();
    std::fs::write(path, bytes).unwrap();
}

fn i32s(b: &[u8], n: usize) -> Vec<i32> {
    b[..4 * n]
        .chunks(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn vision_dumps_and_reports() {
    let dir = std::env::temp_dir().join(format!("konyok-cli-vision-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("tiny-qwen35.gguf");
    tiny_qwen35(&model);
    let mmproj = root().join("fixtures/vision/tiny/qwen35v.gguf");
    let image = root().join("fixtures/vision/icon.png");
    let pad = konyok_testkit::tiny::qwen35::token_id("<tool_call>").unwrap();
    let set = format!(
        "hparams.img.value={pad};attach.vision.opts.begin=\"<|im_start|>\";\
         attach.vision.opts.end=\"<|im_end|>\";attach.vision.opts.pad=\"<tool_call>\""
    );
    let prefix = dir.join("out");
    let o = Command::new(env!("CARGO_BIN_EXE_konyok"))
        .args(["vision", "--model"])
        .arg(&model)
        .arg("--mmproj")
        .arg(&mmproj)
        .arg("--image")
        .arg(&image)
        .arg("--dump")
        .arg(&prefix)
        .args(["--reps", "2", "--device", "flex"])
        .env("KONYOK_MDF_SET", set)
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    let (n_tok, n_embd) = (
        v["n_tok"].as_u64().unwrap() as usize,
        v["n_embd"].as_u64().unwrap() as usize,
    );
    assert!(n_tok > 0 && n_embd > 0, "{v}");
    assert_eq!(v["backend"], "flex");
    assert!(v["encode_s"].as_f64().unwrap() >= 0.0 && v["preprocess_s"].is_number());
    let u8b = std::fs::read(prefix.with_extension("u8")).unwrap();
    let [nx, ny] = i32s(&u8b, 2)[..] else {
        panic!()
    };
    assert_eq!(v["src"], serde_json::json!([nx, ny]));
    assert_eq!(u8b.len(), 8 + (nx * ny * 3) as usize);
    let pre = std::fs::read(prefix.with_extension("pre")).unwrap();
    let [px, py] = i32s(&pre, 2)[..] else {
        panic!()
    };
    assert_eq!(v["pre"], serde_json::json!([px, py]));
    assert_eq!(pre.len(), 8 + (px * py * 3 * 4) as usize);
    let emb = std::fs::read(prefix.with_extension("emb")).unwrap();
    assert_eq!(i32s(&emb, 2), [n_tok as i32, n_embd as i32]);
    assert_eq!(emb.len(), 8 + n_tok * n_embd * 4);
    let rows: Vec<f32> = emb[8..]
        .chunks(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert!(rows.iter().all(|x| x.is_finite()) && rows.iter().any(|x| *x != 0.0));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_model_without_a_vision_attachment_is_refused() {
    let dir = std::env::temp_dir().join(format!("konyok-cli-vision-none-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("tiny-qwen35.gguf");
    tiny_qwen35(&model);
    let o = Command::new(env!("CARGO_BIN_EXE_konyok"))
        .args(["vision", "--model"])
        .arg(&model)
        .arg("--image")
        .arg(root().join("fixtures/vision/icon.png"))
        .env("KONYOK_MDF_SET", "attach.vision=false")
        .output()
        .unwrap();
    assert!(!o.status.success());
    let e = String::from_utf8_lossy(&o.stderr);
    assert!(e.contains("vision"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}
