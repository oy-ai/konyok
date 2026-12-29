// SPDX-License-Identifier: Apache-2.0

//! `[model.options]` accepts only its known keys; `extra` stays free-form.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_runtime::RegistryConfig;

fn first_entry(text: &str) -> konyok_runtime::registry::ModelEntry {
    RegistryConfig::from_toml(text).unwrap().models.remove(0)
}

#[test]
fn unknown_key_is_refused_by_name() {
    let err = RegistryConfig::from_toml(
        r#"
[[model]]
id = "m"
path = "/m/m.gguf"
[model.options]
slots = 1
"#,
    )
    .expect_err("an unknown key must stop the parse");
    assert!(
        err.to_string().contains("slots"),
        "the error must name the key: {err}"
    );
}

#[test]
fn known_keys_still_load() {
    let entry = first_entry(
        r#"
[[model]]
id = "m"
path = "/m/m.gguf"
[model.options]
n_ctx = 512
kv_dtype = "f32"
numerics = "torch_f32"
"#,
    );
    let options = entry.load_options().unwrap();
    assert_eq!(options.n_ctx, 512);
    assert_eq!(options.kv_dtype, konyok_core::DType::F32);
}

#[test]
fn extra_stays_free() {
    let entry = first_entry(
        r#"
[[model]]
id = "m"
path = "/m/m.gguf"
[model.options]
n_ctx = 64
[model.options.extra]
any_key = "any value"
"#,
    );
    let options = entry.load_options().unwrap();
    assert_eq!(options.extra["any_key"], serde_json::json!("any value"));
}
