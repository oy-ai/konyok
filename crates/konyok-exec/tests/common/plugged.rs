// SPDX-License-Identifier: Apache-2.0

//! A fixture header the crate can load without the format plugins.
#![allow(clippy::unwrap_used)]

use konyok_loader::source::WeightSource;
use std::sync::Arc;

/// The Qwen4 fixture's header with every quantized tensor as Q8_0: the other formats are plugins
/// that this crate does not link.
pub fn header() -> Arc<dyn WeightSource> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/m3/q4-t8/header.json"
    );
    let text = std::fs::read_to_string(path).unwrap();
    let mut header: serde_json::Value = serde_json::from_str(&text).unwrap();
    for tensor in header["tensors"].as_object_mut().unwrap().values_mut() {
        if tensor["dtype"]["quant"].is_string() {
            tensor["ggml_type"] = 8.into();
            tensor["dtype"] = serde_json::json!({"quant": "q8_0"});
        }
    }
    Arc::new(konyok_loader::header::from_json(&header.to_string()).unwrap())
}
