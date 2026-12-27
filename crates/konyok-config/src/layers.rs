// SPDX-License-Identifier: Apache-2.0

//! The layer merge (task 6K04, E2).

use crate::value::{check, parse};
use crate::{Error, Field, Layers, PREFIX, R, legacy};
use std::collections::BTreeMap;

/// The table [`resolve`] merges, without the sources.
pub fn merge(l: &Layers, fields: &[&Field]) -> R<toml::Table> {
    resolve(l, fields).map(|(table, _)| table)
}

/// Defaults < the command's own < file < legacy names < `KONYOK__...` and kept names < CLI, over
/// `fields`: the nested table of every field, and for each path a layer above the defaults sets
/// the highest one that does (`command`, `file`, the legacy name, `env`, `cli`). An unknown path
/// names the closest known one; an `env_only` field in the file layer is an error.
pub fn resolve(l: &Layers, fields: &[&Field]) -> R<(toml::Table, BTreeMap<String, &'static str>)> {
    let mut t = toml::Table::new();
    let mut sources = BTreeMap::new();
    for f in fields {
        let d = (!f.default.is_empty())
            .then(|| parse(&f.ty, f.default))
            .transpose()?;
        set(&mut t, f.path, d);
    }
    for (table, source) in [(&l.command, "command"), (&l.file, "file")] {
        let mut out = Vec::new();
        if let Some(table) = table {
            leaves(table, "", &mut out);
        }
        for (path, v) in out {
            let f = field(fields, &path)?;
            if f.env_only {
                return Err(Error::InvalidInput(format!(
                    "{path} is env only: not accepted in serve.toml"
                )));
            }
            check(&f.ty, &v, &path)?;
            set(&mut t, &path, Some(v));
            sources.insert(path, source);
        }
    }
    let env = |name: &str| {
        l.env
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    };
    for f in fields {
        if let Some((name, rule)) = &f.legacy
            && let Some(v) = legacy::apply(rule, env(name), f)
        {
            set(&mut t, f.path, Some(v));
            sources.insert(f.path.to_string(), *name);
        }
    }
    for (k, v) in &l.env {
        let path = match env_path(k) {
            Some(p) => p,
            None => match fields.iter().find(|f| f.env == Some(k.as_str())) {
                Some(f) => f.path.to_string(),
                None => continue,
            },
        };
        let f = field(fields, &path)?;
        set(&mut t, &path, Some(parse(&f.ty, v)?));
        sources.insert(path, "env");
    }
    for s in &l.cli {
        let (path, text) = s
            .split_once('=')
            .ok_or_else(|| Error::InvalidInput(format!("--engine {s}: want path=value")))?;
        let f = field(fields, path)?;
        set(&mut t, path, Some(parse(&f.ty, text)?));
        sources.insert(path.to_string(), "cli");
    }
    Ok((t, sources))
}

/// The value at a dotted path.
pub fn at<'a>(table: &'a toml::Table, path: &str) -> Option<&'a toml::Value> {
    match path.split_once('.') {
        None => table.get(path),
        Some((head, rest)) => at(table.get(head)?.as_table()?, rest),
    }
}

/// The field path of a `KONYOK__SECTION__KEY` name (`quant.gemv.depth`); `None` for other names.
pub fn env_path(name: &str) -> Option<String> {
    let rest = name.strip_prefix(PREFIX)?.strip_prefix("__")?;
    (!rest.is_empty()).then(|| {
        rest.split("__")
            .collect::<Vec<_>>()
            .join(".")
            .to_lowercase()
    })
}

/// The field at `path`; an unknown path is an error naming the closest known one.
fn field<'a>(fields: &[&'a Field], path: &str) -> R<&'a Field> {
    fields
        .iter()
        .find(|f| f.path == path)
        .copied()
        .ok_or_else(|| {
            let near = fields.iter().min_by_key(|f| dist(f.path, path));
            Error::InvalidInput(format!(
                "unknown config key {path} (closest: {})",
                near.map_or("none", |f| f.path)
            ))
        })
}

/// Set the value at a dotted path, creating the tables on the way (`None`: only the tables).
fn set(t: &mut toml::Table, path: &str, v: Option<toml::Value>) {
    match path.split_once('.') {
        None => {
            if let Some(v) = v {
                t.insert(path.to_string(), v);
            }
        }
        Some((head, rest)) => {
            let e = t
                .entry(head)
                .or_insert_with(|| toml::Value::Table(toml::Table::new()));
            if let toml::Value::Table(sub) = e {
                set(sub, rest, v);
            }
        }
    }
}

/// Every non-table value of `t` with its dotted path.
fn leaves(t: &toml::Table, pre: &str, out: &mut Vec<(String, toml::Value)>) {
    for (k, v) in t {
        let p = if pre.is_empty() {
            k.clone()
        } else {
            format!("{pre}.{k}")
        };
        match v {
            toml::Value::Table(s) => leaves(s, &p, out),
            v => out.push((p, v.clone())),
        }
    }
}

/// Levenshtein distance (the closest-name hint).
fn dist(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut cur = vec![i + 1];
        for (j, cb) in b.iter().enumerate() {
            let sub = prev[j] + usize::from(ca != *cb);
            cur.push(sub.min(prev[j + 1] + 1).min(cur[j] + 1));
        }
        prev = cur;
    }
    prev[b.len()]
}
