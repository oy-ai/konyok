// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! `encode_plain` reads special-token text as ordinary characters; `encode` still matches it.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_loader::source::{MetaValue, Metadata};
use konyok_tokenizer::Tokenizer;
use konyok_tokenizer::gguf_bpe::GgufBpe;
use konyok_tokenizer::hf_json::HfTokenizer;
use std::collections::BTreeMap;

fn strings(items: &[&str]) -> MetaValue {
    MetaValue::Array(
        items
            .iter()
            .map(|item| MetaValue::Str((*item).into()))
            .collect(),
    )
}

#[test]
fn gguf_plain_splits_control_text_and_keeps_user_defined_tokens() {
    let tokens = ["<", "|", "a", ">", "<|a|>", "<a>"];
    let types = [1, 1, 1, 1, 3, 4];
    let meta = Metadata(BTreeMap::from([
        (
            "tokenizer.ggml.model".to_string(),
            MetaValue::Str("gpt2".into()),
        ),
        (
            "tokenizer.ggml.pre".to_string(),
            MetaValue::Str("qwen35".into()),
        ),
        ("tokenizer.ggml.tokens".to_string(), strings(&tokens)),
        (
            "tokenizer.ggml.token_type".to_string(),
            MetaValue::Array(types.iter().map(|&kind| MetaValue::Int(kind)).collect()),
        ),
        ("tokenizer.ggml.merges".to_string(), strings(&[])),
    ]));
    let tokenizer = GgufBpe::from_metadata(&meta).unwrap();
    assert_eq!(tokenizer.encode("<|a|><a>", false).unwrap(), vec![4, 5]);
    assert_eq!(
        tokenizer.encode_plain("<|a|><a>", false).unwrap(),
        vec![0, 1, 2, 1, 3, 5]
    );
}

#[test]
fn hf_plain_splits_special_text() {
    let dir = std::env::temp_dir().join(format!("konyok-plain-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tokenizer.json");
    let json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [{
            "id": 5, "content": "<s>", "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": true
        }],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": {"a": 0, "<": 1, "s": 2, ">": 3, "[UNK]": 4},
            "unk_token": "[UNK]"
        }
    });
    std::fs::write(&path, json.to_string()).unwrap();
    let tokenizer = HfTokenizer::from_file(&path).unwrap();
    assert_eq!(tokenizer.encode("a <s>", false).unwrap(), vec![0, 5]);
    assert_eq!(
        tokenizer.encode_plain("a <s>", false).unwrap(),
        vec![0, 1, 2, 3]
    );
    assert_eq!(tokenizer.encode("a <s>", false).unwrap(), vec![0, 5]);
    let _ = std::fs::remove_dir_all(&dir);
}
