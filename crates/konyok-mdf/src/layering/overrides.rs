// SPDX-License-Identifier: Apache-2.0

//! M1-30 (H). Override patches from serve config, env and CLI.

use crate::limits::Limits;
use crate::node::Node;
use crate::patch::parse_set;
use crate::path;
use crate::schema::Patch;
use konyok_core::{Error, Result};

/// M1-30. Patches in layer order (2.3 layers 4–6): serve config, then env, then CLI.
/// * `cfg`: the `[model.mdf]` table; only key `set` (a table of `"<path>" = <value>`) is allowed;
///   each entry, in the table's iteration order, → `Patch::Set` (path checked with
///   [`crate::path::parse`]; TOML integer → `Int`, float (finite) → `Float`, bool, string, array
///   → `Seq`, table → `Map`; a datetime → error).
/// * `env`: `KONYOK_MDF_SET`, items separated by `;` (empty items skipped), each
///   [`crate::patch::parse_set`].
/// * `cli`: each `--mdf-set` value through [`crate::patch::parse_set`].
///
/// Errors are `Error::InvalidInput` naming the layer (`config`, `env`, `cli`).
pub fn overrides(
    cfg: Option<&toml::Value>,
    env: Option<&str>,
    cli: &[String],
    lim: &Limits,
) -> Result<Vec<Patch>> {
    let mut out = Vec::new();
    if let Some(cfg) = cfg {
        from_config(cfg, &mut out)?;
    }
    if let Some(env) = env {
        for item in env.split(';').map(str::trim).filter(|s| !s.is_empty()) {
            out.push(parse_set(item, lim).map_err(|e| layer("env", e))?);
        }
    }
    for item in cli {
        out.push(parse_set(item, lim).map_err(|e| layer("cli", e))?);
    }
    Ok(out)
}

/// Re-labels an error from a layer as `Error::InvalidInput` naming that layer.
fn layer(name: &str, e: Error) -> Error {
    Error::InvalidInput(format!("{name}: {e}"))
}

fn config_err(msg: String) -> Error {
    Error::InvalidInput(format!("config: {msg}"))
}

/// Appends the `[model.mdf]` table's `set` entries as `Patch::Set`.
fn from_config(cfg: &toml::Value, out: &mut Vec<Patch>) -> Result<()> {
    let table = cfg
        .as_table()
        .ok_or_else(|| config_err("expected a table".to_owned()))?;
    if let Some(key) = table.keys().find(|k| k.as_str() != "set") {
        return Err(config_err(format!("unknown key {key:?} (only \"set\")")));
    }
    let Some(set) = table.get("set") else {
        return Ok(());
    };
    let set = set
        .as_table()
        .ok_or_else(|| config_err("\"set\" must be a table".to_owned()))?;
    for (p, v) in set {
        path::parse(p).map_err(|e| layer("config", e))?;
        out.push(Patch::Set {
            path: p.clone(),
            to: toml_node(v, p)?,
        });
    }
    Ok(())
}

/// A TOML value as a [`Node`]. Non-finite floats and datetimes are errors.
fn toml_node(v: &toml::Value, p: &str) -> Result<Node> {
    Ok(match v {
        toml::Value::String(s) => Node::Str(s.clone()),
        toml::Value::Integer(i) => Node::Int(*i),
        toml::Value::Float(f) if f.is_finite() => Node::Float(*f),
        toml::Value::Float(_) => {
            return Err(config_err(format!("{p}: float must be finite")));
        }
        toml::Value::Boolean(b) => Node::Bool(*b),
        toml::Value::Datetime(_) => {
            return Err(config_err(format!("{p}: datetime is not a value")));
        }
        toml::Value::Array(xs) => Node::Seq(
            xs.iter()
                .map(|x| toml_node(x, p))
                .collect::<Result<Vec<_>>>()?,
        ),
        toml::Value::Table(t) => Node::Map(
            t.iter()
                .map(|(k, x)| Ok((k.clone(), toml_node(x, p)?)))
                .collect::<Result<Vec<_>>>()?,
        ),
    })
}
