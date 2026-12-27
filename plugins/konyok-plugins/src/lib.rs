// SPDX-License-Identifier: Apache-2.0

//! The plugin set (DoD L5): the one place that names the plugin crates linked into the engine
//! binary (`konyok`) and the conformance suite (`konyok-testkit/tests/conformance`).
//!
//! Plugins register themselves into the layer registries at link time (`konyok_core::register!`,
//! ARCHITECTURE.md §3); a crate that nobody references is dropped by the linker, so the composition
//! root must name each one. Keeping that list here — under `plugins/`, not `crates/` — makes
//! "adding a model = one plugin crate, no core edits" literally true:
//!
//! 1. add the crate to the workspace (`Cargo.toml` members + `[workspace.dependencies]`);
//! 2. add it to this crate's `[dependencies]` (or to the `test-plugins` feature for a test-only
//!    plugin) and to [`linked`] / `test_plugins` below.
//!
//! `cargo test -p konyok-plugins` fails when a workspace plugin crate is missing from this list.

/// Force-link every plugin crate and return their package names (production set, plus the
/// test-only plugins when the `test-plugins` feature is on).
pub fn linked() -> Vec<&'static str> {
    let mut v = konyok_core::link_plugins!(
        konyok_model_laya,
        konyok_format_prism,
        konyok_format_kquant,
        konyok_exec,
        konyok_backend_cuda
    )
    .to_vec();
    v.extend(test_plugins());
    v
}

/// The test-only plugins (feature `test-plugins`): linked by the conformance suite, never by the
/// engine binary. None since toyllama's plugin went (MDF-only: the graph serves `toyllama`).
fn test_plugins() -> Vec<&'static str> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every `plugins/*` workspace member (except this crate) is linked: a plugin crate that is in
    /// the workspace but missing here would silently register nothing. Test-only plugins are linked
    /// only with the `test-plugins` feature.
    #[test]
    fn every_workspace_plugin_crate_is_linked() {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../Cargo.toml");
        let ws: toml::Table = std::fs::read_to_string(root).unwrap().parse().unwrap();
        let members = ws["workspace"]["members"].as_array().unwrap();
        let own: toml::Table =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
                .unwrap()
                .parse()
                .unwrap();
        let test_only: Vec<String> = own["features"]["test-plugins"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|d| d.as_str()?.strip_prefix("dep:").map(str::to_string))
            .collect();
        let linked = linked();
        for m in members.iter().filter_map(|m| m.as_str()) {
            let Some(dir) = m.strip_prefix("plugins/") else {
                continue;
            };
            if dir == "konyok-plugins"
                || (!cfg!(feature = "test-plugins") && test_only.iter().any(|t| t == dir))
            {
                continue;
            }
            assert!(
                linked.contains(&dir),
                "workspace plugin crate {dir} is not in konyok_plugins::linked() ({linked:?})"
            );
        }
    }
}
