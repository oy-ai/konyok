// SPDX-License-Identifier: Apache-2.0

//! Arbitrary bytes as an HF `tokenizer.json`: write them to a temp path, load the vocabulary with
//! `HfTokenizer::from_file`, then encode and decode a fixed sentence over the loaded tokenizer.
#![no_main]

use konyok_tokenizer::Tokenizer;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let path = std::env::temp_dir().join("konyok_fuzz_tokenizer.json");
    if std::fs::write(&path, data).is_err() {
        return;
    }
    let Ok(tokenizer) = konyok_tokenizer::hf_json::HfTokenizer::from_file(&path) else {
        return;
    };
    let Ok(tokens) = tokenizer.encode("hello world", true) else {
        return;
    };
    let _ = tokenizer.decode(&tokens, false);
    let _ = std::fs::remove_file(&path);
});