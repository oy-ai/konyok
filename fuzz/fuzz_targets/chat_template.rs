// SPDX-License-Identifier: Apache-2.0

//! Arbitrary bytes as a chat template (`tokenizer.chat_template` text shipped inside a model
//! file): compile it with `ChatTemplate::new`, then render one user message, the way a server
//! request does.
#![no_main]

use konyok_tokenizer::chat::{ChatMessage, ChatOptions, ChatTemplate};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let text = String::from_utf8_lossy(data);
    let Ok(template) = ChatTemplate::new(&text) else {
        return;
    };
    let _ = template.render(&[ChatMessage::new("user", "hi")], &ChatOptions::default());
});