// SPDX-License-Identifier: Apache-2.0

//! Knob values as text and as TOML (task 6K02).

use crate::{Error, R, Ty};

/// Parse value text (env, CLI, a default) as `ty`.
pub fn parse(ty: &Ty, text: &str) -> R<toml::Value> {
    let v = match ty {
        Ty::Bool => toml::Value::Boolean(match text {
            "1" | "true" => true,
            "0" | "false" => false,
            _ => return Err(Error::InvalidInput(format!("{text}: not a bool"))),
        }),
        Ty::Int { .. } => toml::Value::Integer(
            text.parse()
                .map_err(|e| Error::InvalidInput(format!("{text}: {e}")))?,
        ),
        Ty::Float => toml::Value::Float(
            text.parse()
                .map_err(|e| Error::InvalidInput(format!("{text}: {e}")))?,
        ),
        Ty::Word(_) | Ty::Text | Ty::Path => toml::Value::String(text.into()),
        Ty::List if text.is_empty() => toml::Value::Array(vec![]),
        Ty::List => toml::Value::Array(
            text.split(',')
                .map(|s| toml::Value::String(s.into()))
                .collect(),
        ),
    };
    check(ty, &v, text)?;
    Ok(v)
}

/// Check a TOML value (from `serve.toml`) against `ty`; `path` names it in the error.
pub fn check(ty: &Ty, v: &toml::Value, path: &str) -> R<()> {
    let ok = match (ty, v) {
        (Ty::Bool, toml::Value::Boolean(_)) => true,
        (Ty::Int { lo, hi }, toml::Value::Integer(n)) => (*lo..=*hi).contains(n),
        (Ty::Float, toml::Value::Float(_) | toml::Value::Integer(_)) => true,
        (Ty::Word(words), toml::Value::String(s)) => words.contains(&s.as_str()),
        (Ty::Text | Ty::Path, toml::Value::String(_)) => true,
        (Ty::List, toml::Value::Array(a)) => a.iter().all(toml::Value::is_str),
        _ => false,
    };
    if ok {
        Ok(())
    } else {
        Err(Error::InvalidInput(format!(
            "{path}: expected {ty:?}, got {v}"
        )))
    }
}
