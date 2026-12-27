// SPDX-License-Identifier: Apache-2.0

//! Task I04 (H): the text form of a graph (`konyok mdf explain --graph`).

use crate::ty::{Dim, Graph, VKind, VTy};
use std::fmt::Write;

/// A value type as [`text`] prints it: `act|ids|sel|idx|pos|pix` + `[` dims `,`-joined (`T` or
/// the number) + `]` (5C1: the notation of seam errors and `mdf check` seams).
pub fn show_ty(t: &VTy) -> String {
    let kind = match t.kind {
        VKind::Act => "act",
        VKind::Ids => "ids",
        VKind::Sel => "sel",
        VKind::Idx => "idx",
        VKind::Pos => "pos",
        VKind::Pix => "pix",
    };
    let dims: Vec<String> = t
        .dims
        .iter()
        .map(|d| match d {
            Dim::T => "T".to_string(),
            Dim::C(c) => c.to_string(),
        })
        .collect();
    format!("{kind}[{}]", dims.join(","))
}

fn show_vals(g: &Graph, ids: &[u32]) -> String {
    if ids.is_empty() {
        return "-".into();
    }
    ids.iter()
        .map(|&v| format!("%{v}:{}", show_ty(&g.vals[v as usize].ty)))
        .collect::<Vec<_>>()
        .join(", ")
}

/// I04. One line per graph input (`src == None`): `in %<v>:<ty>`; then one line per node:
/// `n<k> <op> <name>[ @<layer>]: <ins> -> <outs>[ state <state_id>]`, where `<ins>` / `<outs>`
/// are `, `-joined `%<v>:<ty>` (`-` when empty) and `<ty>` is `act|ids|sel|idx` + `[` dims
/// `,`-joined (`T` or the number) + `]`. Every line ends with `\n`.
///
/// ```text
/// in %0:ids[T]
/// n0 t_embed tok: %0:ids[T] -> %1:act[T,8]
/// n1 t_kv attn.kv @0: %1:act[T,8] -> %2:act[T,8] state 0.attn.kv
/// ```
pub fn text(g: &Graph) -> String {
    let mut s = String::new();
    for (i, v) in g.vals.iter().enumerate() {
        if v.src.is_none() {
            let _ = writeln!(s, "in %{i}:{}", show_ty(&v.ty));
        }
    }
    for (k, n) in g.nodes.iter().enumerate() {
        let _ = write!(s, "n{k} {} {}", n.op, n.name);
        if let Some(l) = n.layer {
            let _ = write!(s, " @{l}");
        }
        let _ = write!(s, ": {} -> {}", show_vals(g, &n.ins), show_vals(g, &n.outs));
        if let Some(id) = &n.state_id {
            let _ = write!(s, " state {id}");
        }
        s.push('\n');
    }
    s
}
