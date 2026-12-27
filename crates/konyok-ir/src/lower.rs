// SPDX-License-Identifier: Apache-2.0

//! Task M4-E07 (H): input transforms as graph nodes (konyok-m4 §3.2), so a Cube rule matches an
//! explicit `hadamard` instead of a hidden `via: transform` (`konyok-loader/src/transform.rs`, the
//! `InputTransform` order). Accept `cargo test -p konyok-ir --test lower`.
//!

use crate::ty::{Attrs, Graph, Node, ValId, Value};
use konyok_core::{Error, Result};
use konyok_loader::transform::InputTransform;
use konyok_mdf::Resolved;
use konyok_mdf::resolved::{AttrVal, Val};
use konyok_mdf::schema::Adapter;
use std::collections::BTreeMap;

/// One `via: transform` weight: `(node, bound weight index, transform)`.
type Hoist = (usize, u32, InputTransform);

/// M4-E07. A copy of `g` (bound: `build::weights`) where each `linear` / `linear_id` whose bound
/// weight (`r.weights[w]`) carries a `via: transform` adapter and whose file name has an
/// `InputTransform::Hadamard` in `t` reads a new `hadamard` node instead of its input: attrs
/// `block`, and `perm: [hd, nk, rep]` when `grouped_perm` has `rep > 1`; its `signs` slot is bound
/// to that linear's weight index (the executor takes the signs of that weight's transform; `None`
/// without signs). Linears with an equal (input value, transform) share one node. An `embed` whose
/// table has `InverseHadamardAfterLookup` gets a `hadamard` with `inverse: true` after it, and the
/// embed's readers read the new value. New nodes go right before their first reader (after the
/// embed); nodes keep their relative order and are renumbered; new values take fresh ids after
/// the old ones (old value ids stay); `sig` of a new node = `BrickRegistry::require("hadamard")
/// .infer(..)`. A graph without transforms comes back equal. A transform of a weight that is not a
/// `linear` / `linear_id` / `embed` slot is `Error::Unsupported`.
pub fn hoist_transforms(
    g: &Graph,
    r: &Resolved,
    t: &BTreeMap<String, InputTransform>,
) -> Result<Graph> {
    let mut linear: Vec<Hoist> = Vec::new();
    let mut embed: Vec<Hoist> = Vec::new();
    for (bi, b) in r.weights.iter().enumerate() {
        if !b.via.iter().any(|a| matches!(a, Adapter::Transform(_))) {
            continue;
        }
        let ni = b.node;
        let node = g
            .nodes
            .get(ni)
            .ok_or_else(|| Error::Internal(format!("weight {}: node {ni} out of range", b.site)))?;
        let tr = b.file.as_deref().and_then(|f| t.get(f)).cloned();
        match node.op {
            "linear" | "linear_id" => {
                if let Some(t @ InputTransform::Hadamard { .. }) = tr {
                    linear.push((ni, bi as u32, t));
                }
            }
            "embed" => {
                if let Some(t @ InputTransform::InverseHadamardAfterLookup { .. }) = tr {
                    embed.push((ni, bi as u32, t));
                }
            }
            _ => {
                return Err(Error::Unsupported(format!(
                    "weight {}: a transform on a `{}` node is not supported",
                    b.site, node.op
                )));
            }
        }
    }
    if linear.is_empty() && embed.is_empty() {
        return Ok(g.clone());
    }

    let mut groups: Vec<LinGroup> = Vec::new();
    for (ni, wi, tr) in &linear {
        let input = *g.nodes[*ni]
            .ins
            .first()
            .ok_or_else(|| Error::Internal(format!("linear node {ni} has no input")))?;
        match groups
            .iter()
            .position(|grp| grp.input == input && grp.transform == *tr)
        {
            Some(p) => groups[p].members.push((*ni, *wi)),
            None => groups.push(LinGroup {
                input,
                transform: tr.clone(),
                members: vec![(*ni, *wi)],
            }),
        }
    }
    for grp in &mut groups {
        grp.members.sort_by_key(|m| m.0);
    }

    let mut hads: Vec<Had> = Vec::new();
    for grp in &groups {
        let (first_node, first_w) = grp.members[0];
        let signs_w = match &grp.transform {
            InputTransform::Hadamard { signs, .. } if signs.is_some() => Some(first_w),
            _ => None,
        };
        hads.push(Had {
            input: grp.input,
            transform: grp.transform.clone(),
            first_reader: first_node,
            signs_w,
            inverse: false,
            name: String::new(),
            rewrite: grp.members.iter().map(|m| m.0).collect(),
        });
    }
    for (ei, wi, tr) in &embed {
        let vo = *g.nodes[*ei]
            .outs
            .first()
            .ok_or_else(|| Error::Internal(format!("embed node {ei} has no output")))?;
        let readers: Vec<usize> = (0..g.nodes.len())
            .filter(|&m| m != *ei && g.nodes[m].ins.contains(&vo))
            .collect();
        let Some(&first_reader) = readers.first() else {
            continue;
        };
        let signs_w = match tr {
            InputTransform::InverseHadamardAfterLookup { signs, .. } if signs.is_some() => {
                Some(*wi)
            }
            _ => None,
        };
        hads.push(Had {
            input: vo,
            transform: tr.clone(),
            first_reader,
            signs_w,
            inverse: true,
            name: String::new(),
            rewrite: readers,
        });
    }
    if hads.is_empty() {
        return Ok(g.clone());
    }
    for (idx, h) in hads.iter_mut().enumerate() {
        h.name = format!("hadamard{idx}");
    }

    let brick = crate::BrickRegistry::require("hadamard")?;
    let old_n = g.vals.len();
    let mut insert_before: Vec<Vec<usize>> = vec![Vec::new(); g.nodes.len()];
    for (hi, h) in hads.iter().enumerate() {
        insert_before[h.first_reader].push(hi);
    }
    let mut new_nodes: Vec<Node> = Vec::with_capacity(g.nodes.len() + hads.len());
    let mut orig_to_new: Vec<u32> = vec![u32::MAX; g.nodes.len()];
    let mut had_node_idx: Vec<u32> = vec![u32::MAX; hads.len()];
    let mut had_out_val: Vec<ValId> = vec![0; hads.len()];
    for (i, node) in g.nodes.iter().enumerate() {
        for &hi in &insert_before[i] {
            let h = &hads[hi];
            let hv = (old_n + hi) as ValId;
            had_out_val[hi] = hv;
            let attrs = had_attrs(h);
            let in_ty = g.vals[h.input as usize].ty.clone();
            let sig = brick.infer(&attrs, &[in_ty])?;
            had_node_idx[hi] = new_nodes.len() as u32;
            new_nodes.push(Node {
                op: brick.id(),
                name: h.name.clone(),
                layer: g.nodes[h.first_reader].layer,
                ins: vec![h.input],
                outs: vec![hv],
                attrs,
                w: vec![h.signs_w],
                sig,
                state_id: None,
                state: None,
            });
        }
        orig_to_new[i] = new_nodes.len() as u32;
        new_nodes.push(node.clone());
    }

    let mut out_vals: Vec<Value> = g.vals.clone();
    for v in out_vals.iter_mut() {
        if let Some(src) = v.src {
            v.src = Some(orig_to_new[src as usize]);
        }
    }
    for &node_idx in &had_node_idx {
        let ty = new_nodes[node_idx as usize]
            .sig
            .outs
            .first()
            .cloned()
            .ok_or_else(|| Error::Internal(format!("hadamard node {node_idx}: no output")))?;
        out_vals.push(Value {
            ty,
            src: Some(node_idx),
        });
    }

    for (hi, h) in hads.iter().enumerate() {
        let hv = had_out_val[hi];
        for &ni in &h.rewrite {
            let pos = orig_to_new[ni] as usize;
            for v in new_nodes[pos].ins.iter_mut() {
                if *v == h.input {
                    *v = hv;
                }
            }
        }
    }

    Ok(Graph {
        nodes: new_nodes,
        vals: out_vals,
        states: g.states.clone(),
        state_slots: g.state_slots.clone(),
        logits: g.logits,
        taps: g.taps.clone(),
    })
}

/// One `linear`/`linear_id` hoist group: the linears that read `input` with the same transform.
#[derive(Debug)]
struct LinGroup {
    input: ValId,
    transform: InputTransform,
    /// `(node, weight)` pairs, sorted by node index.
    members: Vec<(usize, u32)>,
}

/// One new `hadamard` node to splice in.
#[derive(Debug)]
struct Had {
    /// The value the `hadamard` reads.
    input: ValId,
    transform: InputTransform,
    /// Original node index the `hadamard` is inserted before.
    first_reader: usize,
    /// `signs` slot binding: the weight whose transform carries the signs (`None` without).
    signs_w: Option<u32>,
    /// `inverse: true` for an embed's `InverseHadamardAfterLookup`.
    inverse: bool,
    name: String,
    /// Original node indices whose input `input` is replaced by the `hadamard` output.
    rewrite: Vec<usize>,
}

/// The attrs of a `hadamard` spec: `block`, `perm` (only when `rep > 1`), `inverse`.
fn had_attrs(h: &Had) -> Attrs {
    let (block, perm) = match &h.transform {
        InputTransform::Hadamard {
            block,
            grouped_perm,
            ..
        } => {
            let p = match grouped_perm {
                Some(gp) if gp.2 > 1 => Some(*gp),
                _ => None,
            };
            (*block, p)
        }
        InputTransform::InverseHadamardAfterLookup { block, .. } => (*block, None),
    };
    let mut v = vec![("block".to_string(), AttrVal::Val(Val::Int(block as i64)))];
    if let Some((hd, nk, rep)) = perm {
        v.push((
            "perm".to_string(),
            AttrVal::Val(Val::List(vec![
                Val::Int(hd as i64),
                Val::Int(nk as i64),
                Val::Int(rep as i64),
            ])),
        ));
    }
    if h.inverse {
        v.push(("inverse".to_string(), AttrVal::Val(Val::Bool(true))));
    }
    Attrs(v)
}
