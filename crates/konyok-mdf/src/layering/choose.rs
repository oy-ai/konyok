// SPDX-License-Identifier: Apache-2.0

//! 5Q04 (H). Which MDF text for a source (2.3 layers 0–2).

use crate::limits::Limits;
use crate::resolved::{BuiltinMdf, Chosen, EmbeddedPolicy, MdfRegistry};
use konyok_core::{Error, Result};
use konyok_loader::arch::ArchMatch;
use konyok_loader::{MetaValue, Metadata};

/// 5Q04. The built-ins that accept `meta` (`by_id` forces one), then [`crate::embed::read`] and
/// [`crate::layering::select`].
pub fn choose(
    meta: &Metadata,
    sidecar: Option<&str>,
    by_id: Option<&str>,
    pol: EmbeddedPolicy,
    lim: &Limits,
) -> Result<Chosen> {
    let embedded = crate::embed::read(meta, lim)?;
    let builtin = builtins(meta, by_id, lim);
    if let (Some(id), None) = (by_id, builtin.as_ref()) {
        return Err(Error::NotFound(format!("no built-in MDF with id {id}")));
    }
    crate::layering::select(builtin.as_ref(), embedded.as_ref(), sidecar, pol)
}

/// The first built-in (id order) whose `match` accepts the model, or the one named `by_id`.
fn builtins(meta: &Metadata, by_id: Option<&str>, lim: &Limits) -> Option<BuiltinMdf> {
    let mut all: Vec<BuiltinMdf> = MdfRegistry::all().iter().map(|d| *d.def()).collect();
    all.sort_by_key(|b| b.id);
    all.into_iter().find(|b| {
        if let Some(id) = by_id {
            return b.id == id;
        }
        let Ok(doc) = crate::yaml::parse(b.yaml, lim) else {
            return false;
        };
        let Ok(mdf) = crate::schema::from_node(&doc) else {
            return false;
        };
        mdf.matcher.is_some_and(|m| accepts(&m, meta))
    })
}

/// [`konyok_loader::ArchSpec::matches`] on a bare `match` block.
fn accepts(m: &ArchMatch, meta: &Metadata) -> bool {
    let s = |k: &str| meta.get(k).and_then(MetaValue::as_str);
    let lists_empty = m.gguf_architecture.is_empty() && m.hf_model_type.is_empty();
    let listed = s("general.architecture")
        .is_some_and(|a| m.gguf_architecture.iter().any(|x| x == a))
        || s("hf.config.model_type").is_some_and(|t| m.hf_model_type.iter().any(|x| x == t));
    (!lists_empty || !m.metadata_equals.is_empty() || !m.requires_keys.is_empty())
        && (lists_empty || listed)
        && m.metadata_equals
            .iter()
            .all(|(k, v)| meta.get(k).is_some_and(|x| x.loose_eq(v)))
        && m.requires_keys.iter().all(|k| meta.get(k).is_some())
}
