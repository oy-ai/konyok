// SPDX-License-Identifier: Apache-2.0

//! Task EB5 (S), konyok-m2b §5 (requirement 1): [`EmbeddedArch`], the `ModelArch` of a checkpoint
//! whose architecture id no registered arch knows but whose metadata carries an MDF
//! (`konyok.mdf`). It resolves the embedded document (`konyok_mdf::embed::read`, untrusted tier V9:
//! [`konyok_mdf::trust::check`] refuses a document that names a source other than `shards`, `self` or
//! `sibling`, or composes) and loads a [`crate::GraphModel`]. EB5 registers it in `ArchRegistry`
//! (id `mdf_embedded`); its spec matches on the `konyok.mdf` key alone — the document decides the
//! architecture — and [`konyok_graph::detect_arch`] drops `mdf_embedded` when another arch matches too,
//! so it serves exactly the checkpoints no other registered arch matches. Nothing links konyok-exec
//! into the engine before M2a X01 (`embedded_mdf` force-links it). Accept: `cargo test -p
//! konyok-testkit --test embedded_mdf`.
//!
//! 5E07 (konyok-m5m6, scope extended 2026-12-09): resolution and load go through
//! [`crate::open::resolve`], so `konyok_graph::load_model` on a `*.mdf.yaml` (format `mdf`, which
//! carries `konyok.mdf`) serves the user file as a trusted sidecar: compose documents and path
//! sources resolve; an embedded document stays untrusted.

use konyok_core::{Bytes, Error, Plugin, Result, register};
use konyok_graph::{ArchRegistry, EstimateRequest, LoadRequest, Model, ModelArch};
use konyok_loader::{ArchSpec, arch::ResolvedArch, source::WeightSource};
use std::sync::OnceLock;

/// Detection only: the embedded MDF's presence is the whole condition (the document resolves the
/// architecture); no hparam or layer tables, so `ArchSpec::resolve` is never called on it.
const SPEC_TOML: &str = r#"
id = "mdf_embedded"
description = "An architecture id no registered arch knows, served by the MDF embedded in the GGUF"
family = "causal_lm"

[match]
requires_keys = ["konyok.mdf"]

[layers]
count = 0
kinds = { uniform = { kind = "none" } }
"#;

/// The architecture of a checkpoint carrying an embedded MDF that no other registered arch
/// matches.
#[derive(Debug, Clone, Copy)]
pub struct EmbeddedArch;

static SPEC: OnceLock<std::result::Result<ArchSpec, String>> = OnceLock::new();

impl Plugin for EmbeddedArch {
    fn id(&self) -> &'static str {
        "mdf_embedded"
    }
}

impl ModelArch for EmbeddedArch {
    /// E07's shape: the spec only detects (the `konyok.mdf` key); the embedded document resolves.
    fn spec(&self) -> Result<&ArchSpec> {
        SPEC.get_or_init(|| ArchSpec::from_toml(SPEC_TOML).map_err(|e| e.to_string()))
            .as_ref()
            .map_err(|e| Error::Internal(format!("embedded mdf_embedded spec: {e}")))
    }

    /// EB5 + 5E07: the document [`crate::open::resolve`] chooses (the embedded MDF, untrusted:
    /// `konyok_mdf::trust::check` refuses what V9 refuses; a `*.mdf.yaml` source, a trusted sidecar
    /// that may compose), described like [`crate::arch::GraphArch::resolve`].
    fn resolve(&self, src: &dyn WeightSource) -> Result<ResolvedArch> {
        crate::arch::resolved_arch(&crate::arch::opened(crate::arch::reopen(src)?, &[])?.0.r)
    }

    /// 5E07: as [`crate::arch::GraphArch::estimate_bytes`].
    fn estimate_bytes(&self, req: &EstimateRequest<'_>) -> Result<Bytes> {
        crate::arch::estimate(req.source, &[])
    }

    /// EB5 + 5E07: [`crate::GraphModel::load`] on the document [`crate::open::resolve`] chooses
    /// (looped kinds unrolled, composed seams typed, transforms per member).
    fn load(&self, req: LoadRequest<'_>) -> Result<Box<dyn Model>> {
        Ok(Box::new(crate::arch::load_opened(req, &[])?))
    }

    /// 6S02a: as [`crate::arch::GraphArch`]'s, without patches.
    fn member_files(&self, req: &EstimateRequest<'_>) -> Result<Vec<std::path::PathBuf>> {
        crate::arch::member_files(req.source, &[])
    }

    /// 6S03a: as [`crate::arch::GraphArch`]'s, without patches.
    fn attachments(&self, req: &EstimateRequest<'_>) -> Result<Vec<konyok_graph::Attachment>> {
        crate::arch::attachments(req.source, &[])
    }
}

register!(ArchRegistry, EmbeddedArch);

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use konyok_loader::{MetaValue, Metadata};

    /// The detection spec matches on the `konyok.mdf` key alone; without it the checkpoint has
    /// no MDF to serve (and no other arch matches either, so nothing is served).
    #[test]
    fn detects_only_an_embedded_mdf() {
        let spec = EmbeddedArch.spec().unwrap();
        let mut m = Metadata::default();
        assert!(!spec.matches(&m));
        m.0.insert(
            konyok_mdf::embed::KEY.to_string(),
            MetaValue::Str("mdf: 1\nopset: 1\n".into()),
        );
        assert!(spec.matches(&m));
    }
}
