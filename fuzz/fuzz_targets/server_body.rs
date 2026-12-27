// SPDX-License-Identifier: Apache-2.0

//! Arbitrary bytes as an HTTP request body: the JSON parse, the object check and the first field
//! reads the server's request handlers do before anything else touches the body.
#![no_main]

use libfuzzer_sys::fuzz_target;
use serde_json::Value;

fuzz_target!(|data: &[u8]| {
    let Ok(body) = serde_json::from_slice::<Value>(data) else {
        return;
    };
    if body.is_object() {
        let _ = body.get("model");
        let _ = body.get("messages");
        let _ = serde_json::to_string(&body);
    }
});