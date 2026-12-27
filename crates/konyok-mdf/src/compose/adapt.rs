// SPDX-License-Identifier: Apache-2.0

//! 5M03 (H). Lower an `adapt` part (D3).

use crate::compose::{At, STREAM};
use crate::resolved::{AttrVal, FlatNode, Val, WeightRef};
use crate::schema::{AdaptKind, NormKind, TensorSpec};
use konyok_core::{Error, Result};

/// 5M03. `identity` → brick `id`; `linear` → brick `linear` (`out` = `to`, slot `w`, which needs
/// a `src`); `pad`, `slice`, `lanes` → brick `adapt`; `norm: rms` → a following `rms_norm` (no
/// gain, `eps` 1e-6); `vocab` → `Unsupported`. Node ids `adapt<k>`, `adapt<k>_norm`.
pub fn lower(
    kind: AdaptKind,
    w: Option<&TensorSpec>,
    to: Option<i64>,
    norm: Option<NormKind>,
    k: usize,
    at: &At,
) -> Result<Vec<FlatNode>> {
    let id = format!("adapt{k}");
    let to = to.filter(|t| *t > 0);
    let node =
        |op: &str, id: String, attrs: Vec<(String, AttrVal)>, weights: Vec<WeightRef>| FlatNode {
            id,
            op: op.to_string(),
            segment: at.segment,
            layer: None,
            kind: None,
            scope: String::new(),
            ins: vec![STREAM.to_string()],
            outs: vec![STREAM.to_string()],
            in_vals: Vec::new(),
            out_vals: Vec::new(),
            attrs,
            weights,
            state: None,
        };
    let int = |v: i64| AttrVal::Val(Val::Int(v));
    let mut ns = Vec::new();
    match kind {
        AdaptKind::Identity => ns.push(node("id", id.clone(), Vec::new(), Vec::new())),
        AdaptKind::Linear => {
            let bad = || Error::InvalidInput("adapt linear needs `w` with a `src` and `to`".into());
            let f = w.ok_or_else(bad)?.full();
            let (src, to) = (f.src.ok_or_else(bad)?, to.ok_or_else(bad)?);
            let wt = WeightRef {
                slot: "w".into(),
                name: f.name,
                src,
                optional: f.optional,
                fallback: f.fallback,
                via: f.via,
                site: id.clone(),
            };
            ns.push(node(
                "linear",
                id.clone(),
                vec![("out".into(), int(to))],
                vec![wt],
            ));
        }
        AdaptKind::Pad | AdaptKind::Slice | AdaptKind::Lanes => {
            let Some(to) = to else {
                return Err(Error::InvalidInput(format!("adapt {kind:?} needs `to`")));
            };
            let name = match kind {
                AdaptKind::Pad => "pad",
                AdaptKind::Slice => "slice",
                _ => "lanes",
            };
            let attrs = vec![
                ("to".into(), int(to)),
                ("kind".into(), AttrVal::Lit(name.into())),
            ];
            ns.push(node("adapt", id.clone(), attrs, Vec::new()));
        }
        AdaptKind::Vocab => return Err(Error::Unsupported("adapt vocab".into())),
    }
    if let Some(NormKind::Rms) = norm {
        let eps = vec![("eps".into(), AttrVal::Val(Val::Float(1e-6)))];
        ns.push(node("rms_norm", format!("{id}_norm"), eps, Vec::new()));
    }
    Ok(ns)
}
