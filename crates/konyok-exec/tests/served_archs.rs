// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! The models `konyok-exec` serves are data (`arch/served.list`), turned into the tables and the
//! registrations by `build.rs`: every served id is registered under its executor's description and
//! keeps its layers, the replay list is the list's fourth column, and no production file names a
//! model. A failure is a failed test.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_graph::ArchRegistry;
use std::path::Path;

/// The nine ids `arch/served.list` serves, in the list's order.
const SERVED_IDS: [&str; 9] = [
    "qwen35",
    "qwen3",
    "toyllama",
    "dory",
    "qwen35moe",
    "gemma4",
    "qwen4exp",
    "deepseek41",
    "hy_v4",
];

/// The six ids the graph executor serves.
const GRAPH_IDS: [&str; 6] = ["qwen35", "qwen3", "toyllama", "dory", "qwen35moe", "gemma4"];

/// The production files that must not name a model.
const CODE_FILES: [&str; 4] = [
    "src/arch_default.rs",
    "src/arch_plan.rs",
    "src/replay/mod.rs",
    "build.rs",
];

#[test]
fn served_ids_are_registered() {
    konyok_core::link_plugins!(konyok_exec);
    std::hint::black_box(konyok_models::__konyok_plugin_anchor());
    assert!(ArchRegistry::validate().is_ok());
    let infos = ArchRegistry::infos();
    for id in SERVED_IDS {
        let info = infos
            .iter()
            .find(|entry| entry.id == id)
            .unwrap_or_else(|| panic!("the registry does not serve {id}"));
        assert_eq!(info.provider, "konyok-exec", "provider serving {id}");
        let expected = if GRAPH_IDS.contains(&id) {
            "run by the graph executor"
        } else {
            "Metal plan executor"
        };
        assert!(
            info.description.contains(expected),
            "{id}: description is {:?}",
            info.description
        );
    }
}

#[test]
fn served_specs_keep_their_layers() {
    konyok_core::link_plugins!(konyok_exec);
    std::hint::black_box(konyok_models::__konyok_plugin_anchor());
    for id in SERVED_IDS {
        let arch =
            ArchRegistry::require(id).unwrap_or_else(|error| panic!("require({id}): {error}"));
        let spec = konyok_graph::ModelArch::spec(arch)
            .unwrap_or_else(|error| panic!("spec of {id}: {error}"));
        assert_eq!(spec.id, id, "spec id of {id}");
        let with_toml = matches!(
            id,
            "qwen35" | "qwen3" | "toyllama" | "dory" | "qwen35moe" | "gemma4"
        );
        assert_eq!(
            spec.hparams.is_empty(),
            !with_toml,
            "hparams of {id} (toml file: {with_toml})"
        );
    }
}

#[test]
fn served_replay_list_is_unchanged() {
    let expected: &[&str] = &["qwen35", "qwen3", "toyllama", "dory", "qwen35moe", "gemma4"];
    assert_eq!(konyok_exec::replay::VERIFIED, expected);
}

#[test]
fn served_names_are_only_in_the_list() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    for file in CODE_FILES {
        let text = std::fs::read_to_string(root.join(file))
            .unwrap_or_else(|error| panic!("read {file}: {error}"));
        for id in SERVED_IDS {
            let quoted = format!("\"{id}\"");
            assert!(
                !text.contains(&quoted),
                "{file} still names {id} in double quotes"
            );
        }
    }
}
