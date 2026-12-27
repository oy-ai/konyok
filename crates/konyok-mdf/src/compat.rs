// SPDX-License-Identifier: Apache-2.0

//! M1-26 (H). `Resolved` → the old `konyok_loader::arch::ResolvedArch` (plugins keep working
//! while M1–M2 move them onto MDF).

use crate::resolved::{Resolved, Val};
use crate::schema::{Adapter, Family};
use konyok_core::{Error, Result};
use konyok_loader::MetaValue;
use konyok_loader::arch::{ModelFamily, ResolvedArch, ResolvedLayer, ResolvedTensor};
use std::collections::{BTreeMap, btree_map::Entry};

/// M1-26.
/// * `id`; `family`: `causal_lm` → `CausalLm`, `encoder` → `Encoder`, others → `Unsupported`.
/// * `hparams`: every hparam and derive: `Int(v ≥ 0)` → `UInt`, `Int(v < 0)` → `Int`, `Float`,
///   `Bool`, `Str`, `List` → `Array` (recursively).
/// * Weights by site (logical name = site): a weight with `layer: None` → `tensors[site]`; with
///   `layer: Some(_)` (a layer instance) → `layers[n].tensors[site without "layers.<n>."]`, where
///   `n` is the file layer of the site prefix. `ResolvedTensor` =
///   `{ name: declared, optional, fallback }`. `layers` has one entry per kind (index, kind),
///   even without weights.
/// * Two weights with one logical name → `Error::Format`, unless their `declared` names are equal
///   (then one entry). A weight with a `via` other than `transform` adapters → `Unsupported`
///   (the old loader cannot apply it).
pub fn to_resolved_arch(r: &Resolved) -> Result<ResolvedArch> {
    let family = match r.family {
        Family::CausalLm => ModelFamily::CausalLm,
        Family::Encoder => ModelFamily::Encoder,
        Family::Drafter => {
            return Err(Error::Unsupported(
                "family drafter is not supported by the old loader".into(),
            ));
        }
        Family::Vision => {
            return Err(Error::Unsupported(
                "family vision is not supported by the old loader".into(),
            ));
        }
    };
    let mut arch = ResolvedArch {
        id: r.id.clone(),
        family,
        hparams: r
            .hparams
            .0
            .iter()
            .map(|(k, v)| (k.clone(), meta(v)))
            .collect(),
        tensors: BTreeMap::new(),
        layers: r
            .kinds
            .iter()
            .enumerate()
            .map(|(index, kind)| ResolvedLayer {
                index,
                kind: kind.clone(),
                tensors: BTreeMap::new(),
            })
            .collect(),
    };
    for w in &r.weights {
        if let Some(a) = w.via.iter().find(|a| !matches!(a, Adapter::Transform(_))) {
            return Err(Error::Unsupported(format!(
                "weight {:?} ({}) has adapter {a:?}, which the old loader cannot apply",
                w.site, w.declared
            )));
        }
        let t = ResolvedTensor {
            name: w.declared.clone(),
            optional: w.optional,
            fallback: w.fallback.clone(),
        };
        let (map, key) = match w.layer {
            None => (&mut arch.tensors, w.site.clone()),
            Some(_) => {
                let n = w
                    .site
                    .strip_prefix("layers.")
                    .and_then(|s| s.split('.').next())
                    .and_then(|n| n.parse::<usize>().ok())
                    .ok_or_else(|| {
                        Error::Format(format!("weight {:?} is not under \"layers.<n>.\"", w.site))
                    })?;
                let prefix = format!("layers.{n}.");
                let key = w.site.strip_prefix(&prefix).ok_or_else(|| {
                    Error::Format(format!("weight {:?} is not under {prefix:?}", w.site))
                })?;
                let layer = arch.layers.get_mut(n).ok_or_else(|| {
                    Error::Format(format!("weight {:?}: layer {n} is out of range", w.site))
                })?;
                (&mut layer.tensors, key.to_string())
            }
        };
        match map.entry(key) {
            Entry::Occupied(e) => {
                if e.get().name != t.name {
                    return Err(Error::Format(format!(
                        "logical name {:?} is bound to both {:?} and {:?}",
                        w.site,
                        e.get().name,
                        t.name
                    )));
                }
            }
            Entry::Vacant(e) => {
                e.insert(t);
            }
        }
    }
    Ok(arch)
}

/// An hparam or derive as the old loader's metadata value.
fn meta(v: &Val) -> MetaValue {
    match v {
        Val::Int(i) => match u64::try_from(*i) {
            Ok(u) => MetaValue::UInt(u),
            Err(_) => MetaValue::Int(*i),
        },
        Val::Float(f) => MetaValue::Float(*f),
        Val::Bool(b) => MetaValue::Bool(*b),
        Val::Str(s) => MetaValue::Str(s.clone()),
        Val::List(l) => MetaValue::Array(l.iter().map(meta).collect()),
    }
}
