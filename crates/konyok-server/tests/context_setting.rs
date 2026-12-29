// SPDX-License-Identifier: Apache-2.0

//! The context length reaches the model's load options: a model that is not an `upstream` entry
//! and sets no `[model.options].n_ctx` of its own takes the scheduler's (`[server.scheduler]` or
//! `[server.scheduler_per_model.<id>]`); a model that sets `n_ctx` itself, 0 included, keeps its
//! own. Every case goes through [`ServeConfig::from_toml`] and reads
//! `registry.models[0].options.n_ctx`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_server::config::ServeConfig;
use serde_json::json;

/// `[server.scheduler] n_ctx` reaches a model that sets none of its own.
#[test]
fn the_server_setting_reaches_the_model() {
    let settings = ServeConfig::from_toml(
        r#"
[[model]]
id = "m"
path = "/models/m.gguf"
[server.scheduler]
n_ctx = 32768
"#,
    )
    .unwrap();
    assert_eq!(settings.registry.models[0].options.n_ctx, 32768);
}

/// The per-model scheduler setting wins over the server-wide one.
#[test]
fn the_setting_for_one_model_wins_over_the_server() {
    let settings = ServeConfig::from_toml(
        r#"
[[model]]
id = "m"
path = "/models/m.gguf"
[server.scheduler]
n_ctx = 32768
[server.scheduler_per_model.m]
n_ctx = 8192
"#,
    )
    .unwrap();
    assert_eq!(settings.registry.models[0].options.n_ctx, 8192);
}

/// A model that sets `n_ctx` in `[model.options]` keeps its own value, 0 included.
#[test]
fn the_models_own_setting_stays() {
    let settings = ServeConfig::from_toml(
        r#"
[[model]]
id = "m"
path = "/models/m.gguf"
[model.options]
n_ctx = 1000
[server.scheduler]
n_ctx = 32768
[server.scheduler_per_model.m]
n_ctx = 8192
"#,
    )
    .unwrap();
    assert_eq!(settings.registry.models[0].options.n_ctx, 1000);

    let settings = ServeConfig::from_toml(
        r#"
[[model]]
id = "m"
path = "/models/m.gguf"
[model.options]
n_ctx = 0
[server.scheduler]
n_ctx = 32768
"#,
    )
    .unwrap();
    assert_eq!(settings.registry.models[0].options.n_ctx, 0);
}

/// With no setting anywhere the load default (4096) stays; a model whose `[model.options]` holds
/// only `extra` keeps that key.
#[test]
fn without_a_setting_the_default_stays() {
    let settings = ServeConfig::from_toml(
        r#"
[[model]]
id = "m"
path = "/models/m.gguf"
"#,
    )
    .unwrap();
    assert_eq!(settings.registry.models[0].options.n_ctx, 4096);

    let settings = ServeConfig::from_toml(
        r#"
[[model]]
id = "m"
path = "/models/m.gguf"
[model.options.extra]
slots = 2
"#,
    )
    .unwrap();
    let options = &settings.registry.models[0].options;
    assert_eq!(options.n_ctx, 4096);
    assert_eq!(options.extra.get("slots"), Some(&json!(2)));
}
