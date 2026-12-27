// SPDX-License-Identifier: Apache-2.0

//! Conformance suites: every registered plugin of every registry, checked against its trait's
//! contract. ONE test binary (link time / disk), one module per plugin family so each owning task
//! edits only its own file:
//!
//! | module | task |
//! |---|---|
//! | `registry` | integration |
//! | `backend` | runtime |
//! | `kernels` (cross-family kernel rules) | ops |
//! | `quant` | quant |
//! | `attn` | ops (konyok-attn) |
//! | `gdn` | gdn |
//! | `storage` (readers, transforms, arch specs, tokenizers) | storage |
//! | `graph` (schedules, Linear, cache layouts) | graph |
//! | `cache` | cache |
//! | `decode` (samplers, constraints, tool-call grammars) | server |
//! | `train` | train |
//! | `causal_lm` (every `CausalLm` architecture on its tiny checkpoint) | bonsai |
//! | `api` (API plugins) | laya |
//! | `mdf` (`ModelArch::resolve` through MDF = the TOML spec) | M1-42 |
//!
//! A new plugin crate is covered once it is in the plugin set (`plugins/konyok-plugins`, linked here
//! with its `test-plugins` feature) — nothing under `crates/` changes (DoD L5).

mod api;
mod attn;
mod backend;
mod cache;
mod causal_lm;
mod decode;
mod gdn;
mod graph;
mod kernels;
mod mdf;
mod quant;
mod registry;
mod storage;
mod train;

pub fn linked() -> Vec<&'static str> {
    konyok_plugins::linked()
}
