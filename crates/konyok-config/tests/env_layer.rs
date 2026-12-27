// SPDX-License-Identifier: Apache-2.0

//! 6K-O1 / 6K-O2: the env layer takes `KONYOK_*`, `KONYOK*` and every REGISTERED legacy or kept name
//! (no renames); an unregistered name without the prefix is ignored. Foreign names are read as they
//! are and never enter the config (`raw`, its hash, `config show`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_config::{EngineConfig, Knobs, Section};

#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "m6k_env_test")]
pub struct EnvTest {
    /// A legacy name without the `KONYOK_` prefix.
    #[knob(default = 1, legacy = "M6K_PLAIN_LEGACY", rule = "parse")]
    pub plain: u32,
}

fn set(k: &str, v: &str) {
    // SAFETY: every test of this binary sets distinct names before reading them; nothing else in
    unsafe { std::env::set_var(k, v) }
}

#[test]
fn a_registered_legacy_name_without_the_prefix_is_taken() {
    set("M6K_PLAIN_LEGACY", "7");
    let env = konyok_config::env_layer();
    assert!(env.iter().any(|(k, v)| k == "M6K_PLAIN_LEGACY" && v == "7"));
    let c = EngineConfig::from_env().unwrap();
    let t = c.raw["m6k_env_test"].as_table().unwrap();
    assert_eq!(EnvTest::from_table(t).unwrap().plain, 7);
}

#[test]
fn an_unregistered_name_without_the_prefix_is_ignored() {
    set("M6K_NOT_A_KNOB", "1");
    assert!(
        !konyok_config::env_layer()
            .iter()
            .any(|(k, _)| k == "M6K_NOT_A_KNOB")
    );
}

#[test]
fn foreign_names_read_as_they_are_and_stay_out_of_the_config() {
    for k in [
        "OLLAMA_MODELS",
        "HUGGING_FACE_HUB_TOKEN",
        "CARGO_TARGET_DIR",
    ] {
        assert!(konyok_config::FOREIGN.contains(&k), "{k}");
    }
    set("HUGGING_FACE_HUB_TOKEN", "hf_m6kSECRETtoken");
    set("OLLAMA_MODELS", "/m6k/ollama");
    assert_eq!(
        konyok_config::foreign("HUGGING_FACE_HUB_TOKEN").as_deref(),
        Some("hf_m6kSECRETtoken")
    );
    assert_eq!(
        konyok_config::foreign("OLLAMA_MODELS").as_deref(),
        Some("/m6k/ollama")
    );
    assert!(
        !konyok_config::env_layer()
            .iter()
            .any(|(k, _)| k == "HUGGING_FACE_HUB_TOKEN")
    );
    let c = EngineConfig::from_env().unwrap();
    assert!(
        !konyok_config::toml::to_string(&c.raw)
            .unwrap()
            .contains("m6kSECRET")
    );
}
