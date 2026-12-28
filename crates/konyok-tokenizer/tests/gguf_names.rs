// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! The accepted `tokenizer.ggml.model` / `tokenizer.ggml.pre` names come from `data/gguf_names.txt`;
//! this file checks every listed name keeps its splitter and unlisted names stay refused.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_loader::source::{MetaValue, Metadata};
use konyok_tokenizer::gguf_bpe::GgufBpe;
use std::collections::BTreeMap;

fn metadata(model: &str, ggml_name: Option<&str>) -> Metadata {
    let mut entries = BTreeMap::from([
        (
            "tokenizer.ggml.model".to_string(),
            MetaValue::Str(model.to_string()),
        ),
        (
            "tokenizer.ggml.tokens".to_string(),
            MetaValue::Array(vec![MetaValue::Str("a".into()), MetaValue::Str("b".into())]),
        ),
        (
            "tokenizer.ggml.merges".to_string(),
            MetaValue::Array(vec![]),
        ),
    ]);
    if let Some(ggml_value) = ggml_name {
        entries.insert(
            "tokenizer.ggml.pre".to_string(),
            MetaValue::Str(ggml_value.to_string()),
        );
    }
    Metadata(entries)
}

fn debug_of(model: &str, ggml_name: Option<&str>) -> String {
    format!(
        "{:?}",
        GgufBpe::from_metadata(&metadata(model, ggml_name)).unwrap()
    )
}

#[test]
fn every_known_name_gets_its_splitter() {
    let known = [
        ("qwen35", "Qwen35"),
        ("qwen4", "Qwen4"),
        ("qwen2", "Qwen2"),
        ("deepseek-r1-qwen", "Qwen2"),
        ("megrez", "Qwen2"),
        ("llama3", "Llama3"),
        ("llama-v3", "Llama3"),
        ("llama-bpe", "Llama3"),
        ("falcon3", "Llama3"),
        ("falcon-h1", "Llama3"),
        ("pixtral", "Llama3"),
        ("midm-2.0", "Llama3"),
        ("lfm2", "Llama3"),
        ("jina-v5-nano", "Llama3"),
        ("gemma4", "Gemma4"),
        ("deepseek-v3", "Deepseek3"),
        ("joyai-llm", "Deepseek3"),
        ("hunyuan-dense", "Deepseek3"),
        ("hy_v4", "Deepseek3"),
    ];
    for (name, expected) in known {
        let debug_text = debug_of("gpt2", Some(name));
        assert!(
            debug_text.contains(&format!("pre: {expected}")),
            "name {name} gave {debug_text}"
        );
    }
}

#[test]
fn gemma_model_forces_its_splitter() {
    assert!(debug_of("gemma4", Some("qwen2")).contains("pre: Gemma4"));
    assert!(debug_of("gemma4", None).contains("pre: Gemma4"));
}

#[test]
fn unknown_names_are_refused() {
    let error = GgufBpe::from_metadata(&metadata("gpt2", Some("nope"))).unwrap_err();
    assert!(matches!(error, konyok_core::Error::Unsupported(_)));
    assert!(error.to_string().contains("nope"));

    let error = GgufBpe::from_metadata(&metadata("gpt2", None)).unwrap_err();
    assert!(matches!(error, konyok_core::Error::Unsupported(_)));

    let error = GgufBpe::from_metadata(&metadata("llama", None)).unwrap_err();
    assert!(matches!(error, konyok_core::Error::Unsupported(_)));
    assert!(error.to_string().contains("llama"));
}

#[test]
fn source_names_no_model() {
    let source = include_str!("../src/gguf_bpe/mod.rs");
    for name in ["gemma4", "qwen35", "hy_v4"] {
        assert!(
            !source.contains(&format!("\"{name}\"")),
            "mod.rs still names {name} in a string literal"
        );
    }
}
