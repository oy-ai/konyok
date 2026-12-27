// SPDX-License-Identifier: Apache-2.0

//! API plugins: routes contributed by plugin crates (model-specific wire contracts such as Laya's
//! `/v1/systemone`). A plugin runs its model through [`AppState::call_service`]
//! (lease + blocking pool + `guard::catch`) or, for generation, the same engine as the OpenAI
//! routes, and owns its error bodies.

use crate::AppState;
use axum::Router;
use konyok_core::{Plugin, declare_registry};

/// Contributes routes. The returned router must be fully stateful (`Router<()>`): capture what it
/// needs from `state`.
pub trait ApiPlugin: Plugin {
    fn routes(&self, state: AppState) -> Router;
}

declare_registry!(
    /// Every compiled-in API plugin.
    pub ApiRegistry => dyn ApiPlugin
);
