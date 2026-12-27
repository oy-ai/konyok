// SPDX-License-Identifier: Apache-2.0

//! M1-17 (H). Quirks in the document (2.5).

use std::collections::HashSet;

use crate::node::Node;
use crate::patch;
use crate::path;
use crate::pred::eval;
use crate::resolved::TensorIndex;
use crate::schema::{Patch, Quirk, Seg, decode};
use konyok_core::{Error, Result};
use konyok_loader::Metadata;

/// Top-level keys a quirk may not edit (2.5: no quirks, no host paths).
const FORBIDDEN_ROOTS: [&str; 2] = ["quirks", "sources"];

/// M1-17. Apply the document's own `quirks` (decoded with
/// [`crate::schema::decode`]`::<Vec<Quirk>>`; no `quirks` key → `Ok(vec![])`), in order: each
/// whose `when` holds ([`crate::pred::eval`]) applies its patches ([`crate::patch::apply`]) in
/// order. Returns the applied ids in order.
/// * Two quirks with one id → error.
/// * A patch whose path starts with `quirks` or `sources` → error (a quirk cannot edit quirks or
///   name host paths, 2.5 / V9); under `attach.<id>` only `opts`, `taps`, and a `set` of the
///   whole `src` to `{self: true}` or `{sibling: <glob>}` (D6, N08 re-spec: an in-file MTP head
///   or a sibling file); checked for every quirk before any is applied.
///
/// All errors are `Error::Format` naming the quirk id.
pub fn apply_all(doc: &mut Node, meta: &Metadata, ti: &TensorIndex) -> Result<Vec<String>> {
    let Some(raw) = doc.get("quirks") else {
        return Ok(Vec::new());
    };
    let quirks: Vec<Quirk> = decode(raw)?;

    let mut seen = HashSet::new();
    for q in &quirks {
        if !seen.insert(q.id.as_str()) {
            return Err(named(&q.id, Error::Format("duplicate quirk id".into())));
        }
        for op in &q.patches {
            check_target(op).map_err(|e| named(&q.id, e))?;
        }
    }

    let mut applied = Vec::new();
    for q in &quirks {
        let holds = eval(&q.when, meta, ti).map_err(|e| named(&q.id, e))?;
        if !holds {
            continue;
        }
        let mut any = q.patches.is_empty();
        for op in &q.patches {
            if attach_gone(doc, op) {
                continue;
            }
            patch::apply(doc, op).map_err(|e| named(&q.id, e))?;
            any = true;
        }
        if any {
            applied.push(q.id.clone());
        }
    }
    Ok(applied)
}

/// `op` patches under `attach.<name>` and the document has no such attachment, or it is `false`.
fn attach_gone(doc: &Node, op: &Patch) -> bool {
    let text = match op {
        Patch::Set { path, .. } | Patch::Remove { path } | Patch::InsertAfter { path, .. } => path,
        Patch::RenameTensor { .. } => return false,
    };
    let Ok(p) = path::parse(text) else {
        return false;
    };
    match p.0.as_slice() {
        [Seg::Key(a), Seg::Key(name), _, ..] if a == "attach" => {
            match doc.get("attach").and_then(|m| m.get(name)) {
                None | Some(Node::Bool(false)) => true,
                Some(_) => false,
            }
        }
        _ => false,
    }
}

/// Rejects a patch whose path starts with a forbidden root. Under `attach` only `opts`, `taps` and
/// `src` may change, `src` only to a source an untrusted document may name for itself
/// ([`safe_src`]); never a path, kind, mdf or whole entry.
fn check_target(op: &Patch) -> Result<()> {
    let text = match op {
        Patch::Set { path, .. } | Patch::Remove { path } | Patch::InsertAfter { path, .. } => path,
        Patch::RenameTensor { .. } => return Ok(()),
    };
    let p = path::parse(text)?;
    let root = match p.0.first() {
        Some(Seg::Key(k)) | Some(Seg::Elem { key: k, .. }) => k.as_str(),
        None => return Err(Error::Format(format!("patch {text:?}: empty path"))),
    };
    if FORBIDDEN_ROOTS.contains(&root) {
        return Err(Error::Format(format!(
            "patch {text:?} may not edit {root:?} (quirks cannot touch quirks or sources)"
        )));
    }
    if root == "attach" {
        let field = match p.0.get(2) {
            Some(Seg::Key(k)) | Some(Seg::Elem { key: k, .. }) => k.as_str(),
            None => "",
        };
        let src = match op {
            Patch::Set { to, .. } if field == "src" && p.0.len() == 3 => safe_src(to),
            _ => false,
        };
        if !matches!(p.0.get(1), Some(Seg::Key(_))) || !(src || matches!(field, "opts" | "taps")) {
            return Err(Error::Format(format!(
                "patch {text:?} may edit only attach.<id>.opts or attach.<id>.taps, or set \
                 attach.<id>.src to {{self: true}} or {{sibling: <glob>}}"
            )));
        }
    }
    Ok(())
}

/// `{self: true}`, or `{sibling: <glob>}` with no `/`, `\` or `..` (D7).
fn safe_src(to: &Node) -> bool {
    match to {
        Node::Map(kv) => match kv.as_slice() {
            [(k, Node::Bool(true))] => k == "self",
            [(k, Node::Str(g))] => {
                k == "sibling" && !g.is_empty() && !g.contains(['/', '\\']) && !g.contains("..")
            }
            _ => false,
        },
        _ => false,
    }
}

/// Prefixes a quirk id onto an error message.
fn named(id: &str, e: Error) -> Error {
    Error::Format(format!("quirk {id:?}: {e}"))
}
