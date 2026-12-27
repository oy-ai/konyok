// SPDX-License-Identifier: Apache-2.0

//! The compiled-in model definitions ( §6.2 C4). `build.rs` registers
//! every `models/*.mdf.yaml` of the workspace in [`konyok_mdf::MdfRegistry`]; adding a model is adding
//! a file. Link the crate (`konyok_core::link_plugins!(konyok_models)`) to make them visible.

include!(concat!(env!("OUT_DIR"), "/models.rs"));

konyok_core::plugin_anchor!();

/// The number of model files compiled in.
pub fn count() -> usize {
    konyok_mdf::MdfRegistry::all().len()
}

/// The number of `plan.lock` files compiled in (M6 6P02, `models/locks/`).
pub fn lock_count() -> usize {
    konyok_mdf::LockRegistry::all().len()
}
