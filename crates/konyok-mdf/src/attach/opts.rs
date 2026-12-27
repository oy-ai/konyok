// SPDX-License-Identifier: Apache-2.0

//! 5A01 (H). Typed attachment opts (D9).

use super::{OptDecl, decls};
use crate::limits::Limits;
use crate::node::Node;
use crate::resolved::{Resolved, Val};
use crate::schema::{AttachKind, OrdMap, ScalarTy};
use konyok_core::{Error, Result};
use std::collections::BTreeMap;

/// 5A01. Check `raw` against [`crate::attach::decls`]: an unknown key, a wrong type or a value out
/// of range is an error. Defaults: `block` = the part's hparam `block`, `vocab` = `full`,
/// `max_tokens` = the part's `preprocess.max_tokens`, `scale` = 1.0 (); vision
/// `begin`, `end`, `pad` = "" (none).
pub fn opts(
    kind: AttachKind,
    raw: &OrdMap<Node>,
    part: Option<&Resolved>,
    _lim: &Limits,
) -> Result<BTreeMap<String, Val>> {
    let decls = decls(kind);
    if let Some((k, _)) = raw
        .0
        .iter()
        .find(|(k, _)| !decls.iter().any(|d| d.name == k))
    {
        return Err(Error::InvalidInput(format!(
            "attach opt {k:?} is not an opt of this kind"
        )));
    }
    decls
        .iter()
        .map(|d| {
            let v = match raw.get(d.name) {
                Some(n) => typed(d, n)?,
                None => default(d.name, part)?,
            };
            in_range(d, &v)?;
            Ok((d.name.to_string(), v))
        })
        .collect()
}

/// The value of a node for one opt: its scalar type must match (a float opt takes an int too).
fn typed(d: &OptDecl, n: &Node) -> Result<Val> {
    Ok(match (d.ty, n) {
        (ScalarTy::Uint | ScalarTy::Int, Node::Int(v)) => Val::Int(*v),
        (ScalarTy::Float, Node::Float(v)) => Val::Float(*v),
        (ScalarTy::Float, Node::Int(v)) => Val::Float(*v as f64),
        (ScalarTy::Bool, Node::Bool(v)) => Val::Bool(*v),
        (ScalarTy::Str, Node::Str(v)) => Val::Str(v.clone()),
        _ => {
            return Err(Error::InvalidInput(format!(
                "attach opt {:?} has the wrong type",
                d.name
            )));
        }
    })
}

/// The default of an opt left out (`lora` `scale` = 1.0: the adapter as trained).
fn default(name: &str, part: Option<&Resolved>) -> Result<Val> {
    let need = || Error::InvalidInput(format!("attach opt {name:?} has no default here"));
    match name {
        "vocab" => Ok(Val::Str("full".to_string())),
        "scale" => Ok(Val::Float(1.0)),
        "block" => part
            .and_then(|p| p.hparams.get("block"))
            .cloned()
            .ok_or_else(need),
        "begin" | "end" | "pad" => Ok(Val::Str(String::new())),
        "max_tokens" => part
            .and_then(|p| p.preprocess)
            .map(|g| Val::Int(g.max_tokens as i64))
            .ok_or_else(need),
        _ => Err(need()),
    }
}

/// Bounds and word list of one opt (`[min, max]`, finite floats only). A string without a word
/// list is free text of at most `max` bytes (`max` 0: unbounded).
fn in_range(d: &OptDecl, v: &Val) -> Result<()> {
    let ok = match (d.ty, v) {
        (ScalarTy::Float, Val::Float(x)) => {
            x.is_finite() && (d.min as f64..=d.max as f64).contains(x)
        }
        (ScalarTy::Uint | ScalarTy::Int, Val::Int(x)) => (d.min..=d.max).contains(x),
        (ScalarTy::Str, Val::Str(s)) if d.words.is_empty() => d.max == 0 || s.len() as i64 <= d.max,
        (ScalarTy::Str, Val::Str(s)) => d.words.contains(&s.as_str()),
        (ScalarTy::Bool, Val::Bool(_)) => true,
        _ => false,
    };
    if ok {
        Ok(())
    } else {
        Err(Error::InvalidInput(format!(
            "attach opt {:?} = {v:?} is out of range",
            d.name
        )))
    }
}
