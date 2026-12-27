// SPDX-License-Identifier: Apache-2.0

//! 5Q01 (H). `quirks.d/*.yaml` (D6).

use crate::limits::Limits;
use crate::node::Node;
use crate::schema::{MDF_VERSION, Quirk, decode};
use crate::yaml;
use konyok_core::{Error, Result};
use std::collections::HashSet;
use std::io::Read;
use std::path::Path;

/// Most quirk files one directory may hold.
const MAX_FILES: usize = 64;

/// 5Q01. (file name, text) of at most 64 regular `*.yaml` files of `dir`, each ≤ `max_bytes`,
/// sorted by name; no directory = empty.
pub fn read_dir(dir: &Path, lim: &Limits) -> Result<Vec<(String, String)>> {
    let entries = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(source) => return Err(io(format!("read {}", dir.display()), source)),
    };
    let mut names = Vec::new();
    for ent in entries {
        let ent = ent.map_err(|s| io(format!("read {}", dir.display()), s))?;
        let file_type = ent
            .file_type()
            .map_err(|s| io(format!("stat {}", ent.path().display()), s))?;
        let Ok(name) = ent.file_name().into_string() else {
            continue;
        };
        if file_type.is_file() && name.ends_with(".yaml") {
            names.push(name);
        }
    }
    if names.len() > MAX_FILES {
        return Err(Error::Format(format!(
            "{}: {} quirk files exceed the limit of {MAX_FILES}",
            dir.display(),
            names.len()
        )));
    }
    names.sort();
    names
        .into_iter()
        .map(|name| {
            let path = dir.join(&name);
            let mut text = String::new();
            std::fs::File::open(&path)
                .and_then(|f| f.take(lim.max_bytes as u64 + 1).read_to_string(&mut text))
                .map_err(|s| io(format!("read {}", path.display()), s))?;
            if text.len() > lim.max_bytes {
                return Err(Error::Format(format!(
                    "{name}: exceeds the limit of {} bytes",
                    lim.max_bytes
                )));
            }
            Ok((name, text))
        })
        .collect()
}

/// 5Q01. Append the quirks of `files` (`{mdf: 1, for?: Id or [Id], quirks: [Quirk]}`) whose
/// `for` is absent or names `mdf_id` to `doc.quirks`, in order; a duplicate id is an error
/// naming the file. Returns the number appended.
pub fn append(
    doc: &mut Node,
    files: &[(String, String)],
    mdf_id: &str,
    lim: &Limits,
) -> Result<usize> {
    let mut seen: HashSet<String> = doc
        .get("quirks")
        .and_then(Node::as_seq)
        .unwrap_or(&[])
        .iter()
        .filter_map(|q| q.get("id").and_then(Node::as_str).map(str::to_owned))
        .collect();
    let mut add: Vec<Node> = Vec::new();
    for (name, text) in files {
        let fail = |e: Error| Error::Format(format!("{name}: {e}"));
        let f = yaml::parse(text, lim).map_err(fail)?;
        header(&f).map_err(fail)?;
        let applies = selects(&f, mdf_id).map_err(fail)?;
        let qs: &[Node] = match f.get("quirks") {
            None => &[],
            Some(q) => q
                .as_seq()
                .ok_or_else(|| fail(Error::Format("quirks: want a list".into())))?,
        };
        for q in qs {
            let typed: Quirk = decode(q).map_err(fail)?;
            if applies && !seen.insert(typed.id.clone()) {
                return Err(fail(Error::Format(format!(
                    "duplicate quirk id {:?}",
                    typed.id
                ))));
            }
            if applies {
                add.push(q.clone());
            }
        }
    }
    if add.is_empty() {
        return Ok(0);
    }
    if doc.get("quirks").is_none()
        && let Node::Map(kv) = doc
    {
        kv.push(("quirks".into(), Node::Seq(Vec::new())));
    }
    let Some(Node::Seq(list)) = doc.get_mut("quirks") else {
        return Err(Error::Format("quirks: want a list".into()));
    };
    let n = add.len();
    list.extend(add);
    Ok(n)
}

/// Each quirk file is a map whose keys are `mdf`, `for` and `quirks`, with `mdf: 1`.
fn header(f: &Node) -> Result<()> {
    let Node::Map(kv) = f else {
        return Err(Error::Format("a quirk file must be a map".into()));
    };
    if f.get("mdf").and_then(Node::as_i64) != Some(i64::from(MDF_VERSION)) {
        return Err(Error::Format(format!("mdf: want {MDF_VERSION}")));
    }
    for (key, _) in kv {
        if !matches!(key.as_str(), "mdf" | "for" | "quirks") {
            return Err(Error::Format(format!("unknown key {key:?}")));
        }
    }
    Ok(())
}

/// `for` absent selects every MDF; a string or a list of ids selects the ones it names.
fn selects(f: &Node, mdf_id: &str) -> Result<bool> {
    Ok(match f.get("for") {
        None => true,
        Some(Node::Str(s)) => s == mdf_id,
        Some(n) => decode::<Vec<String>>(n)?.iter().any(|s| s == mdf_id),
    })
}

/// An I/O failure with its context.
fn io(context: String, source: std::io::Error) -> Error {
    Error::Io { context, source }
}
