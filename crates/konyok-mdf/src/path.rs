// SPDX-License-Identifier: Apache-2.0

//! M1-13 (H). Document paths (2.1 `Path`).

use crate::node::Node;
use crate::schema::{Path, Seg, is_id};
use konyok_core::{Error, Result};

/// Most segments in a path.
const MAX_SEGS: usize = 32;

/// M1-13. `seg ('.' seg)*`, `seg = Id | Id '[' Id ']'` (`Id` as [`crate::schema::is_id`]).
/// Empty text, an empty segment, a bad id, `[` without `]` or text after `]` → error.
/// At most 32 segments.
pub fn parse(s: &str) -> Result<Path> {
    let parts: Vec<&str> = s.split('.').collect();
    if parts.len() > MAX_SEGS {
        return Err(Error::Format(format!(
            "path {s:?} has {} segments (max {MAX_SEGS})",
            parts.len()
        )));
    }
    parts
        .into_iter()
        .map(parse_seg)
        .collect::<Result<Vec<Seg>>>()
        .map(Path)
}

fn bad_seg(part: &str) -> Error {
    Error::Format(format!("bad path segment {part:?}"))
}

fn parse_seg(part: &str) -> Result<Seg> {
    let Some(i) = part.find('[') else {
        return if is_id(part) {
            Ok(Seg::Key(part.to_owned()))
        } else {
            Err(bad_seg(part))
        };
    };
    let key = &part[..i];
    let id = part[i + 1..]
        .strip_suffix(']')
        .ok_or_else(|| bad_seg(part))?;
    if is_id(key) && is_id(id) {
        Ok(Seg::Elem {
            key: key.to_owned(),
            id: id.to_owned(),
        })
    } else {
        Err(bad_seg(part))
    }
}

/// M1-13. The node at `p`. `Seg::Key(k)`: the current node must be a map holding `k`.
/// `Seg::Elem { key, id }`: the map value at `key` must be a sequence; the first element that is
/// a map whose `id` is `Str(id)`, or, for an element without an `id` key, whose `op` is
/// `Str(id)`. A miss → error naming the path up to and including the failing segment.
/// All errors are `Error::Format`.
pub fn get_mut<'a>(doc: &'a mut Node, p: &Path) -> Result<&'a mut Node> {
    let mut cur = doc;
    let mut prefix = String::new();
    for seg in &p.0 {
        if !prefix.is_empty() {
            prefix.push('.');
        }
        match seg {
            Seg::Key(k) => prefix.push_str(k),
            Seg::Elem { key, id } => prefix.push_str(&format!("{key}[{id}]")),
        }
        cur = step(cur, seg).ok_or_else(|| Error::Format(format!("path {prefix} not found")))?;
    }
    Ok(cur)
}

/// One segment down from `cur`; `None` on a miss or a type mismatch.
fn step<'a>(cur: &'a mut Node, seg: &Seg) -> Option<&'a mut Node> {
    match seg {
        Seg::Key(k) => cur.get_mut(k),
        Seg::Elem { key, id } => match cur.get_mut(key)? {
            Node::Seq(items) => items.iter_mut().find(|e| elem_matches(e, id)),
            _ => None,
        },
    }
}

/// An element with an `id` key matches by `id` only; one without matches by `op`.
pub(crate) fn elem_matches(e: &Node, id: &str) -> bool {
    match e.get("id") {
        Some(v) => v.as_str() == Some(id),
        None => e.get("op").and_then(Node::as_str) == Some(id),
    }
}
