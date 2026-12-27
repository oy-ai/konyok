// SPDX-License-Identifier: Apache-2.0

//! M1-14 (H). Apply one patch to the document tree.

use crate::node::Node;
use crate::path::{self, elem_matches};
use crate::schema::{Patch, Path, Seg};
use konyok_core::{Error, Result};

/// M1-14. Edit `doc` in place (paths with [`crate::path::parse`] / [`crate::path::get_mut`]):
/// * `Set { path, to }`: the parent (all segments but the last) must exist. A last `Key(k)`:
///   the parent must be a map; `k` is replaced in place, or appended when absent. A last
///   `Elem`: that element is replaced.
/// * `Remove { path }`: the key or element must exist and is removed.
/// * `InsertAfter { path, value }`: the last segment must be an `Elem`; `value` is inserted
///   right after it.
/// * `RenameTensor { from, to }`: in every map value `w` anywhere in the document, each slot
///   whose value is `Str(from)` becomes `Str(to)`, and each slot map whose `name` or
///   `fallback` is `Str(from)` gets `Str(to)` there. No match at all → error.
///
/// On error `doc` may be partly edited (callers discard it). All errors are `Error::Format`.
pub fn apply(doc: &mut Node, op: &Patch) -> Result<()> {
    match op {
        Patch::Set { path: p, to } => set(doc, p, to.clone()),
        Patch::Remove { path: p } => remove(doc, p),
        Patch::InsertAfter { path: p, value } => insert_after(doc, p, value.clone()),
        Patch::RenameTensor { rename_tensor: r } => rename_tensor(doc, &r.from, &r.to),
    }
}

fn bad(text: &str, why: &str) -> Error {
    Error::Format(format!("patch {text:?}: {why}"))
}

/// The segments before the last one, and the last one.
fn split<'p>(p: &'p Path, text: &str) -> Result<(&'p [Seg], &'p Seg)> {
    p.0.split_last()
        .map(|(last, init)| (init, last))
        .ok_or_else(|| bad(text, "empty path"))
}

/// The node the path `init` names (the document itself when `init` is empty).
fn container<'a>(doc: &'a mut Node, init: &[Seg]) -> Result<&'a mut Node> {
    if init.is_empty() {
        Ok(doc)
    } else {
        path::get_mut(doc, &Path(init.to_vec()))
    }
}

/// The entries of the map `init` names.
fn map_of<'a>(doc: &'a mut Node, init: &[Seg], text: &str) -> Result<&'a mut Vec<(String, Node)>> {
    match container(doc, init)? {
        Node::Map(kv) => Ok(kv),
        _ => Err(bad(text, "parent is not a map")),
    }
}

/// The sequence at map key `key` of the node `init` names.
fn seq_of<'a>(doc: &'a mut Node, init: &[Seg], key: &str, text: &str) -> Result<&'a mut Vec<Node>> {
    let kv = map_of(doc, init, text)?;
    match kv.iter_mut().find(|(k, _)| k == key) {
        Some((_, Node::Seq(items))) => Ok(items),
        Some(_) => Err(bad(text, &format!("{key:?} is not a sequence"))),
        None => Err(bad(text, &format!("no key {key:?}"))),
    }
}

/// The index of the element `id` of `items`.
fn elem_at(items: &[Node], id: &str, text: &str) -> Result<usize> {
    items
        .iter()
        .position(|e| elem_matches(e, id))
        .ok_or_else(|| bad(text, "no such element"))
}

fn set(doc: &mut Node, text: &str, to: Node) -> Result<()> {
    let p = path::parse(text)?;
    let (init, last) = split(&p, text)?;
    match last {
        Seg::Elem { .. } => {
            *path::get_mut(doc, &p)? = to;
            Ok(())
        }
        Seg::Key(k) => {
            let kv = map_of(doc, init, text)?;
            match kv.iter().position(|(key, _)| key == k) {
                Some(i) => kv[i].1 = to,
                None => kv.push((k.clone(), to)),
            }
            Ok(())
        }
    }
}

fn remove(doc: &mut Node, text: &str) -> Result<()> {
    let p = path::parse(text)?;
    let (init, last) = split(&p, text)?;
    match last {
        Seg::Key(k) => {
            let kv = map_of(doc, init, text)?;
            let i = kv
                .iter()
                .position(|(key, _)| key == k)
                .ok_or_else(|| bad(text, "no such key"))?;
            kv.remove(i);
        }
        Seg::Elem { key, id } => {
            let items = seq_of(doc, init, key, text)?;
            let i = elem_at(items, id, text)?;
            items.remove(i);
        }
    }
    Ok(())
}

fn insert_after(doc: &mut Node, text: &str, value: Node) -> Result<()> {
    let p = path::parse(text)?;
    let (init, last) = split(&p, text)?;
    let Seg::Elem { key, id } = last else {
        return Err(bad(text, "insert_after needs an element path"));
    };
    let items = seq_of(doc, init, key, text)?;
    let i = elem_at(items, id, text)?;
    items.insert(i + 1, value);
    Ok(())
}

fn rename_tensor(doc: &mut Node, from: &str, to: &str) -> Result<()> {
    if rename(doc, from, to) == 0 {
        return Err(Error::Format(format!(
            "rename_tensor {from:?}: no tensor reference matches"
        )));
    }
    Ok(())
}

/// Rewrites every `w` map's slots (and their `name`/`fallback`) that equal `from`; the count.
fn rename(n: &mut Node, from: &str, to: &str) -> usize {
    match n {
        Node::Map(kv) => {
            let mut c = 0;
            for (k, v) in kv.iter_mut() {
                if k.as_str() == "w"
                    && let Node::Map(slots) = &mut *v
                {
                    for (_, slot) in slots.iter_mut() {
                        c += rename_slot(slot, from, to);
                    }
                }
                c += rename(v, from, to);
            }
            c
        }
        Node::Seq(items) => items.iter_mut().map(|x| rename(x, from, to)).sum(),
        _ => 0,
    }
}

fn rename_slot(slot: &mut Node, from: &str, to: &str) -> usize {
    match slot {
        Node::Str(s) if s.as_str() == from => {
            *s = to.to_owned();
            1
        }
        Node::Map(kv) => {
            let mut c = 0;
            for (k, v) in kv.iter_mut() {
                if matches!(k.as_str(), "name" | "fallback") && v.as_str() == Some(from) {
                    *v = Node::str(to);
                    c += 1;
                }
            }
            c
        }
        _ => 0,
    }
}
