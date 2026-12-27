// SPDX-License-Identifier: Apache-2.0

//! M2a X01 (per model): [`DefaultArch`], the registered `ModelArch` of a model id whose
//! compiled-in MDF is now the default. It is registered with `replaces = "<id>"`, so it serves the
//! id over the plugin's own registration whatever the link order (`konyok_core::registry`); the plugin
//! crate stays (it serves the id where konyok-exec is not linked, and is the tests' oracle) until the
//! deletion step. Detection matches the MDF's `match` (the same `ArchMatch` the plugin's
//! TOML spec carried); resolution, estimate and load are [`GraphArch`]'s, so the model runs as a
//! [`crate::GraphModel`] (attachments, `extra["mdf"]` patches, vision included).
//!
//! Ids switched so far: `qwen35`, `qwen3`, `toyllama`, `dory`, `qwen35moe`, `gemma4`.

use crate::arch::GraphArch;
use konyok_core::{Bytes, Error, Plugin, Result, register};
use konyok_graph::{ArchRegistry, EstimateRequest, LoadRequest, Model, ModelArch};
use konyok_loader::ArchSpec;
use konyok_loader::arch::ResolvedArch;
use konyok_loader::source::WeightSource;
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock, PoisonError};

/// Detection only: the MDF's `match` is set on this skeleton (no hparam or layer tables, so
/// `ArchSpec::resolve` is never called on it: the MDF resolves).
const SKELETON: &str = r#"
id = "x"
family = "causal_lm"

[match]
gguf_architecture = ["x"]

[layers]
count = 0
kinds = { uniform = { kind = "none" } }
"#;

/// The default architecture of compiled-in MDF `id`.
#[derive(Debug, Clone, Copy)]
pub struct DefaultArch {
    pub id: &'static str,
}

impl Plugin for DefaultArch {
    fn id(&self) -> &'static str {
        self.id
    }
    fn description(&self) -> &'static str {
        "a compiled-in MDF run by the graph executor (M2a X01)"
    }
}

/// The TOML specs of the switched ids, kept until X02 deletes `arch/*.toml` (the old interfaces —
/// inspect, the conformance spec checks — still resolve through them).
const TOML: &[(&str, &str)] = &[
    ("qwen35", include_str!("../arch/qwen35.toml")),
    ("qwen3", include_str!("../arch/qwen3.toml")),
    ("toyllama", include_str!("../arch/toyllama.toml")),
    ("dory", include_str!("../arch/dory.toml")),
    ("qwen35moe", include_str!("../arch/qwen35moe.toml")),
    ("gemma4", include_str!("../arch/gemma4.toml")),
];

/// The ids whose plugin resolved by its TOML spec (`ModelArch::resolve`'s default), not the MDF.
const TOML_RESOLVE: &[&str] = &["dory", "gemma4"];

/// The detection spec of `id`: its TOML spec while one exists, else the skeleton with the MDF's
/// `match`.
fn spec_of(id: &str) -> Result<ArchSpec> {
    if let Some((_, t)) = TOML.iter().find(|(k, _)| *k == id) {
        return ArchSpec::from_toml(t);
    }
    let def = konyok_mdf::MdfRegistry::require(id)?.def();
    let doc = konyok_mdf::yaml::parse(def.yaml, &konyok_mdf::Limits::DEFAULT)?;
    let m = konyok_mdf::schema::from_node(&doc)?;
    let mut s = ArchSpec::from_toml(SKELETON)?;
    s.id = id.to_string();
    s.matcher = m
        .matcher
        .ok_or_else(|| Error::Format(format!("MDF {id}: no `match`")))?;
    Ok(s)
}

impl ModelArch for DefaultArch {
    fn spec(&self) -> Result<&ArchSpec> {
        static SPECS: OnceLock<Mutex<BTreeMap<&'static str, &'static ArchSpec>>> = OnceLock::new();
        let mut specs = SPECS
            .get_or_init(Mutex::default)
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(s) = specs.get(self.id) {
            return Ok(s);
        }
        let s: &'static ArchSpec = Box::leak(Box::new(spec_of(self.id)?));
        specs.insert(self.id, s);
        Ok(s)
    }

    /// As the plugin's (`konyok_graph::resolve_builtin_mdf`, or the TOML spec for the plugins that
    /// kept `ModelArch`'s default: dory, gemma4): the old interfaces (inspect, conformance) see
    /// the same layers; `load` resolves through [`GraphArch`] itself.
    fn resolve(&self, src: &dyn WeightSource) -> Result<ResolvedArch> {
        if TOML_RESOLVE.contains(&self.id) {
            return self.spec()?.resolve(src.metadata());
        }
        konyok_graph::resolve_builtin_mdf(self.id, src)
    }

    fn takes_mdf(&self) -> bool {
        true
    }

    fn estimate_bytes(&self, req: &EstimateRequest<'_>) -> Result<Bytes> {
        GraphArch { id: self.id }.estimate_bytes(req)
    }

    fn load(&self, req: LoadRequest<'_>) -> Result<Box<dyn Model>> {
        GraphArch { id: self.id }.load(req)
    }
}

register!(ArchRegistry, DefaultArch { id: "qwen35" });
register!(ArchRegistry, DefaultArch { id: "qwen3" });
register!(ArchRegistry, DefaultArch { id: "toyllama" });
register!(ArchRegistry, DefaultArch { id: "dory" });
register!(ArchRegistry, DefaultArch { id: "qwen35moe" });
register!(ArchRegistry, DefaultArch { id: "gemma4" });
