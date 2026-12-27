// SPDX-License-Identifier: Apache-2.0

//! M1-24 (H). Tensor binding (2.3 rules (1), (2), (5)).

use crate::resolved::{Aliases, BoundWeight, FlatNode, Sources};
use crate::schema::Adapter;
use konyok_core::{Error, Result};
use std::collections::BTreeMap;

/// Rule (5) / D1: equal `via`, or the same split geometry (any take) followed by equal tails.
fn compatible(a: &[Adapter], b: &[Adapter]) -> bool {
    match (a.split_first(), b.split_first()) {
        (
            Some((
                Adapter::Split {
                    axis: x, sizes: s, ..
                },
                ta,
            )),
            Some((
                Adapter::Split {
                    axis: y, sizes: t, ..
                },
                tb,
            )),
        ) => x == y && s == t && ta == tb,
        _ => a == b,
    }
}

/// M1-24. One [`BoundWeight`] per weight slot, in node order then slot order.
/// * The slot's `src` must be in `srcs` (unknown → error naming it), except `attach.<id>` (an
///   attachment's file, [`crate::attach::src_id`]): absent, it holds no tensor (CFIX2: the host's
///   graph names the attachment's tensors, e.g. `inject`'s marker rows in the mmproj).
/// * Resolution (2.3 (2)): `aliases[name]` if it exists in the source, else `name`, else
///   `fallback`, else `optional` → `file: None`, else missing. Every missing required name is
///   collected; if any, ONE `Error::Format` listing all of them, sorted and deduplicated.
/// * `ty` = the file tensor's type; `declared`, `site`, `optional`, `fallback`, `via`,
///   `layer` copied; `node` = index in `nodes`.
/// * Rule (5): one file tensor (same source and name) may feed several slots only with equal
///   `via`, or (D1) via chains whose first adapters are splits of equal axis and sizes (takes may
///   differ) with equal tails; otherwise error naming the tensor and both sites.
pub fn bind(nodes: &[FlatNode], srcs: &Sources, aliases: &Aliases) -> Result<Vec<BoundWeight>> {
    let mut out = Vec::new();
    let mut missing: Vec<String> = Vec::new();
    let mut owner: BTreeMap<(String, String), (Vec<Adapter>, String)> = BTreeMap::new();
    for (ni, n) in nodes.iter().enumerate() {
        for w in &n.weights {
            let six = match srcs.0.get(&w.src) {
                Some(s) => Some(s),
                None if w.src.starts_with("attach.") => None,
                None => {
                    return Err(Error::Format(format!(
                        "unknown source {:?} for tensor {:?} at {:?}",
                        w.src, w.name, w.site
                    )));
                }
            };
            let has = |name: &str| six.is_some_and(|s| s.ti.contains(name));
            let alias = aliases.get(&w.name).filter(|a| has(a.as_str())).cloned();
            let file = alias
                .or_else(|| has(&w.name).then(|| w.name.clone()))
                .or_else(|| w.fallback.clone().filter(|f| has(f.as_str())));
            let file = match file {
                Some(f) => Some(f),
                None if w.optional => None,
                None => {
                    missing.push(w.name.clone());
                    continue;
                }
            };
            let ty = file
                .as_ref()
                .and_then(|f| six?.ti.get(f))
                .map(|i| i.ty.clone());
            if let Some(f) = &file {
                let key = (w.src.clone(), f.clone());
                match owner.get(&key) {
                    Some((via, site)) if !compatible(via, &w.via) => {
                        return Err(Error::Format(format!(
                            "tensor {f:?} of source {:?} feeds {site:?} and {:?} with different adapters",
                            w.src, w.site
                        )));
                    }
                    Some(_) => {}
                    None => {
                        owner.insert(key, (w.via.clone(), w.site.clone()));
                    }
                }
            }
            out.push(BoundWeight {
                node: ni,
                slot: w.slot.clone(),
                site: w.site.clone(),
                layer: n.layer,
                src: w.src.clone(),
                declared: w.name.clone(),
                file,
                ty,
                optional: w.optional,
                fallback: w.fallback.clone(),
                via: w.via.clone(),
            });
        }
    }
    if !missing.is_empty() {
        missing.sort();
        missing.dedup();
        return Err(Error::Format(format!(
            "missing tensors: {}",
            missing.join(", ")
        )));
    }
    Ok(out)
}
