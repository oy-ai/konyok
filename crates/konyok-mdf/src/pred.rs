// SPDX-License-Identifier: Apache-2.0

//! M1-16 (H). Quirk predicates (2.1 `Pred`).

use crate::node::Node;
use crate::resolved::TensorIndex;
use crate::schema::Pred;
use konyok_core::{Error, Result};
use konyok_loader::{MetaValue, Metadata};
use konyok_quant::format_for_ggml;

/// M1-16. Evaluate `p` on a header.
/// * Keys and tensor templates may hold `{a}` (= `general.architecture`; absent → error); any
///   other `{` → error.
/// * `meta_eq`: every key present and equal: numbers numerically (`Int(2)` = `UInt(2)` =
///   `Float(2.0)`), strings, bools, a sequence equal to an array element-wise; a missing key is
///   `false`. `meta_in`: every key present and equal to one of its list.
/// * `has_tensor` / `no_tensor`: presence in `ti`.
/// * `fmt`: every tensor present and its type name (`konyok_quant::format_for_ggml(ty)?.id()`, e.g.
///   `"q8_0"`, `"f32"`) in its list; an absent tensor or a type without a format is `false`.
/// * `all` (empty = true), `any` (empty = false), `not`.
pub fn eval(p: &Pred, meta: &Metadata, ti: &TensorIndex) -> Result<bool> {
    match p {
        Pred::MetaEq(m) => {
            for (k, v) in &m.0 {
                let key = subst(k, meta)?;
                let ok = match (meta.get(&key), node_meta(v)) {
                    (Some(have), Some(want)) => have.loose_eq(&want),
                    _ => false,
                };
                if !ok {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        Pred::MetaIn(m) => {
            for (k, list) in &m.0 {
                let key = subst(k, meta)?;
                let ok = meta.get(&key).is_some_and(|have| {
                    list.iter()
                        .filter_map(node_meta)
                        .any(|want| have.loose_eq(&want))
                });
                if !ok {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        Pred::HasTensor(name) => Ok(ti.contains(&subst(name, meta)?)),
        Pred::NoTensor(name) => Ok(!ti.contains(&subst(name, meta)?)),
        Pred::Fmt(m) => {
            for (name, tys) in &m.0 {
                let name = subst(name, meta)?;
                let ok = ti.get(&name).is_some_and(|info| {
                    format_for_ggml(info.ty.ggml)
                        .ok()
                        .is_some_and(|f| tys.iter().any(|t| t.as_str() == f.id()))
                });
                if !ok {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        Pred::All(v) => {
            for q in v {
                if !eval(q, meta, ti)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        Pred::Any(v) => {
            for q in v {
                if eval(q, meta, ti)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Pred::Not(q) => Ok(!eval(q, meta, ti)?),
    }
}

/// Replace `{a}` by the architecture; any other brace is an error.
fn subst(t: &str, meta: &Metadata) -> Result<String> {
    let mut out = String::with_capacity(t.len());
    let mut rest = t;
    while let Some(i) = rest.find(['{', '}']) {
        out.push_str(&rest[..i]);
        match rest[i..].strip_prefix("{a}") {
            Some(tail) => {
                out.push_str(arch(meta)?);
                rest = tail;
            }
            None => {
                return Err(Error::Format(format!(
                    "predicate template {t:?}: only {{a}} may hold a brace"
                )));
            }
        }
    }
    out.push_str(rest);
    Ok(out)
}

fn arch(meta: &Metadata) -> Result<&str> {
    meta.get("general.architecture")
        .and_then(MetaValue::as_str)
        .ok_or_else(|| {
            Error::Format("predicate uses {a} but general.architecture is absent".into())
        })
}

/// A spec node as a metadata value (`null` and maps have no counterpart).
fn node_meta(n: &Node) -> Option<MetaValue> {
    Some(match n {
        Node::Bool(b) => MetaValue::Bool(*b),
        Node::Int(i) => MetaValue::Int(*i),
        Node::Float(f) => MetaValue::Float(*f),
        Node::Str(s) => MetaValue::Str(s.clone()),
        Node::Seq(v) => MetaValue::Array(v.iter().map(node_meta).collect::<Option<_>>()?),
        Node::Null | Node::Map(_) => return None,
    })
}
