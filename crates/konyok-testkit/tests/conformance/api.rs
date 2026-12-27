// SPDX-License-Identifier: Apache-2.0

//! API-plugin conformance (owner: task laya): every registered `ApiPlugin` mounts its routes next to
//! konyok-server's built-in ones without a conflict (axum panics on an overlapping path, so a plugin that
//! mounted e.g. `/health` would take the whole server down at startup), with no model configured.

use std::sync::Arc;

#[test]
fn every_api_plugin_merges_with_the_built_in_routes() {
    let _ = super::linked();
    let plugins = konyok_server::api::ApiRegistry::ids();
    assert!(plugins.contains(&"systemone"), "{plugins:?}");
    let cfg = konyok_runtime::RegistryConfig::default();
    let registry = Arc::new(
        konyok_runtime::ModelRegistry::new(cfg, konyok_runtime::MemoryManager::new()).unwrap(),
    );
    let state = konyok_server::AppState::new(registry).unwrap();
    let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        konyok_server::router(state.clone())
    }));
    assert!(
        built.is_ok(),
        "a route of {plugins:?} conflicts with another"
    );
}
