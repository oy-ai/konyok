// SPDX-License-Identifier: Apache-2.0

//! Task 5E01 (H, konyok-m5m6 §2.3): the stream type at every seam of a composed graph (C1: no
//! implicit adaptation). Accept: `cargo test -p konyok-ir --test m5_seam check::`.

use crate::BrickRegistry;
use crate::print::show_ty;
use crate::ty::{Attrs, Graph, VTy};
use konyok_core::{Error, Result};
use konyok_mdf::attach::AttachPlan;
use konyok_mdf::compose::{Composed, PartRef};
use konyok_mdf::resolved::{Resolved, Segment};
use std::collections::BTreeMap;

/// The stream types on both sides of one seam (`have` after the seam's adapt nodes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeamTy {
    pub have: VTy,
    pub want: VTy,
}

/// 5E01. One [`SeamTy`] per `c.seams` entry, in order. `graphs` holds the typed graph of each
/// part (`c.parts[src]` through [`crate::build::types`]), by source id. `have` = the stream type
/// leaving `from` in its own graph (the source's stream name, [`konyok_mdf::compose::stream`]), taken
/// through `Brick::infer` of the seam's adapt nodes (`c.r.nodes[seam.adapt]`); `want` = the stream
/// type entering `to` in its own graph. Unequal = `Error::Format` naming both parts and both
/// types in the notation of [`crate::print::text`] ([`crate::print::show_ty`]). A source missing
/// from `graphs` or an adapt range outside `c.r.nodes` is `Error::Format` too.
pub fn check(c: &Composed, graphs: &BTreeMap<String, Graph>) -> Result<Vec<SeamTy>> {
    c.seams
        .iter()
        .map(|s| {
            let mut have = at(c, graphs, &s.from, true)?;
            let adapt = c.r.nodes.get(s.adapt.clone()).ok_or_else(|| {
                Error::Format(format!(
                    "seam {} -> {}: adapt nodes {:?} outside the {} nodes",
                    part(&s.from),
                    part(&s.to),
                    s.adapt,
                    c.r.nodes.len()
                ))
            })?;
            for n in adapt {
                let b = BrickRegistry::require(&n.op)
                    .map_err(|e| Error::Format(format!("seam adapt node {}: {e}", n.id)))?;
                let sig = b.infer(&Attrs(n.attrs.clone()), std::slice::from_ref(&have))?;
                have =
                    sig.outs.into_iter().next().ok_or_else(|| {
                        Error::Format(format!("seam adapt node {}: no output", n.id))
                    })?;
            }
            let want = at(c, graphs, &s.to, false)?;
            if have != want {
                return Err(Error::Format(format!(
                    "seam {} -> {}: the stream is {} but {} reads {}",
                    part(&s.from),
                    part(&s.to),
                    show_ty(&have),
                    part(&s.to),
                    show_ty(&want)
                )));
            }
            Ok(SeamTy { have, want })
        })
        .collect()
}

/// The stream types on both sides of every linked port of an attachment: one [`SeamTy`] per
/// entry of `plan.ports`, in order. `have` = the type of the host value `p.value` as the last
/// node of `host` that writes it leaves it, read through `host_graph`; `want` = the type of the
/// output of the `port` node `p.port` of `plan.part`, read through `part_graph`. Unequal types
/// are `Error::Format` naming the attachment, the port and both types
/// ([`crate::print::show_ty`]).
pub fn ports(
    host: &Resolved,
    host_graph: &Graph,
    plan: &AttachPlan,
    part_graph: &Graph,
) -> Result<Vec<SeamTy>> {
    let mut types = Vec::with_capacity(plan.ports.len());
    for entry in &plan.ports {
        let have = written(host, host_graph, &entry.value)?;
        let want = read(part_graph, plan.part.as_ref(), &entry.port)?;
        if have != want {
            return Err(Error::Format(format!(
                "attach {:?}: port {:?}: the host's {:?} is {} but the port reads {}",
                plan.id,
                entry.port,
                entry.value,
                show_ty(&have),
                show_ty(&want)
            )));
        }
        types.push(SeamTy { have, want });
    }
    Ok(types)
}

/// The type of `value` in `host_graph`, as the last node of `host` that writes it leaves it:
/// node `k` of `host` is node `k` of `host_graph`, so the written value is
/// `host_graph.nodes[k].outs[slot]` of that node.
fn written(host: &Resolved, host_graph: &Graph, value: &str) -> Result<VTy> {
    let missing = || Error::Format(format!("host value {value:?}: no node writes it"));
    let Some((k, node)) = host
        .nodes
        .iter()
        .enumerate()
        .rfind(|(_, node)| node.outs.iter().any(|written| written == value))
    else {
        return Err(missing());
    };
    let Some(slot) = node.outs.iter().position(|written| written == value) else {
        return Err(missing());
    };
    let Some(id) = host_graph
        .nodes
        .get(k)
        .and_then(|graph_node| graph_node.outs.get(slot))
    else {
        return Err(missing());
    };
    host_graph
        .vals
        .get(*id as usize)
        .map(|value| value.ty.clone())
        .ok_or_else(missing)
}

/// The type of the only output of the `port` node named `port` in `part`, read through
/// `part_graph`: node `k` of `part` is node `k` of `part_graph`.
fn read(part_graph: &Graph, part: Option<&Resolved>, port: &str) -> Result<VTy> {
    let missing = || Error::Format(format!("port {port:?}: no port node of the part"));
    let Some(k) = part
        .iter()
        .flat_map(|part| part.nodes.iter().enumerate())
        .find(|(_, node)| node.op == "port" && node.id == port)
        .map(|(k, _)| k)
    else {
        return Err(missing());
    };
    let Some(id) = part_graph.nodes.get(k).and_then(|node| node.outs.first()) else {
        return Err(missing());
    };
    part_graph
        .vals
        .get(*id as usize)
        .map(|value| value.ty.clone())
        .ok_or_else(|| Error::Format(format!("port {port:?}: no output")))
}

/// `a.pre`, `a.layers [lo, hi)`, `a.post`.
fn part(p: &PartRef) -> String {
    match (p.segment, p.layers) {
        (Segment::Pre, _) => format!("{}.pre", p.src),
        (Segment::Post, _) => format!("{}.post", p.src),
        (Segment::Layers, Some((lo, hi))) => format!("{}.layers [{lo}, {hi})", p.src),
        (Segment::Layers, None) => format!("{}.layers", p.src),
    }
}

/// The position of a node in segment order: (segment rank, file layer).
fn key(seg: Segment, layer: Option<u32>) -> (u8, u32) {
    match seg {
        Segment::Pre => (0, 0),
        Segment::Layers => (1, layer.unwrap_or(0)),
        Segment::Post => (2, 0),
    }
}

/// 5M01c follow-up. The index in `r` (a part's own graph) of the first node at or after the
/// start (`end = false`) or the end of part `p`: layers are ordered by FILE layer
/// ([`konyok_mdf::compose::layer_files`], as `take` cuts them; loop glue with the loop it opens), so
/// on a looped MDF a seam sits where the range says, not at a layer instance of that number.
pub fn boundary(r: &Resolved, p: &PartRef, end: bool) -> Result<usize> {
    let files = konyok_mdf::compose::layer_files(r)?;
    let (lo, hi) = p.layers.unwrap_or((0, 0));
    let bound = match (p.segment, end) {
        (Segment::Pre, false) => (0, 0),
        (Segment::Pre, true) => (1, 0),
        (Segment::Layers, false) => (1, lo),
        (Segment::Layers, true) => (1, hi),
        (Segment::Post, false) => (2, 0),
        (Segment::Post, true) => (3, 0),
    };
    Ok(r.nodes
        .iter()
        .zip(&files)
        .position(|(n, f)| key(n.segment, *f) >= bound)
        .unwrap_or(r.nodes.len()))
}

/// The type of `p.src`'s stream in its own graph: after the part (`end`) or before it.
fn at(c: &Composed, graphs: &BTreeMap<String, Graph>, p: &PartRef, end: bool) -> Result<VTy> {
    let missing = |what: &str| Error::Format(format!("seam part {}: no {what}", part(p)));
    let r = c
        .parts
        .get(&p.src)
        .ok_or_else(|| missing("resolved part"))?;
    let g = graphs.get(&p.src).ok_or_else(|| missing("typed graph"))?;
    let stream = konyok_mdf::compose::stream(r)?;
    let b = boundary(r, p, end)?;
    for k in (0..b).rev() {
        if let Some(o) = r.nodes[k].outs.iter().position(|x| *x == stream) {
            let v = g
                .nodes
                .get(k)
                .and_then(|n| n.outs.get(o))
                .ok_or_else(|| missing("graph node for the stream"))?;
            return g
                .vals
                .get(*v as usize)
                .map(|x| x.ty.clone())
                .ok_or_else(|| missing("stream value"));
        }
    }
    Err(missing(&format!("write of the stream `{stream}`")))
}
