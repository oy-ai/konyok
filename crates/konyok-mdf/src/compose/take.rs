// SPDX-License-Identifier: Apache-2.0

//! 5M02 (H). One `take` part (D4, D5; C3, C4). 5M01c (O): looped MDFs (dory).

use crate::compose::{At, PartRef, STREAM};
use crate::resolved::{FlatNode, Resolved, Segment, StateDecl};
use konyok_core::{Error, Result};
use std::collections::BTreeMap;

/// 5M02. The nodes of `p` from `r`: select by segment and range `0 ≤ lo ≤ hi ≤ L`; names per D4
/// (`stream` → [`crate::compose::STREAM`], others `r<run>:<name>`); tensor names and kinds keep
/// the source's layer index, `FlatNode::layer`, sites and state ids use the composed index;
/// `weights[].src = p.src`; states and kinds are pushed to `at`.
///
/// 5M01c: `[lo, hi)` and `L` count FILE layers (`kinds`). In a looped MDF (more layer instances
/// than file layers) an instance's file layer is the `<n>` of its weight sites (`layers.<n>.`) and
/// loop glue (a Layers node without a layer) goes with the next instance; a range boundary that
/// falls inside a loop (the file layers before it are not all before the ones after it in node
/// order) is `Error::InvalidInput` naming the loop's file layers. `FlatNode::layer` and state ids
/// take the composed instance index (`at.layer`, advanced by the instances taken), sites of a
/// looped source the composed file layer (`at.kinds.len()` + offset).
pub fn take(r: &Resolved, p: &PartRef, stream: &str, at: &mut At) -> Result<Vec<FlatNode>> {
    let total = r.kinds.len() as u32;
    let (lo, hi) = match (p.segment, p.layers) {
        (Segment::Layers, Some((lo, hi))) if lo <= hi && hi <= total => (lo, hi),
        (Segment::Layers, _) => {
            return Err(Error::Format(format!(
                "take of {:?}: layers need a range 0 <= lo <= hi <= {total}, got {:?}",
                p.src, p.layers
            )));
        }
        _ => (0, 0),
    };
    let layers = p.segment == Segment::Layers;
    let run = at.run;
    let name = |n: &String| match n.as_str() {
        "tokens" | "media" | "media_pos" | "logits" => n.clone(),
        x if x == stream => STREAM.to_string(),
        x => format!("r{run}:{x}"),
    };
    let (file_of_node, file_of_inst) = if layers {
        let fi = files(r)?;
        let fnode = node_files(r, &fi);
        for b in [lo, hi] {
            check_cut(r, &fnode, &fi, b, total)?;
        }
        (fnode, fi)
    } else {
        (Vec::new(), BTreeMap::new())
    };
    let taken = |k: usize| {
        file_of_node
            .get(k)
            .copied()
            .flatten()
            .is_some_and(|f| (lo..hi).contains(&f))
    };
    let mut inst_j: BTreeMap<u32, u32> = BTreeMap::new();
    for (k, n) in r.nodes.iter().enumerate() {
        if let (true, Some(i)) = (layers && taken(k), n.layer) {
            let next = at.layer + inst_j.len() as u32;
            inst_j.entry(i).or_insert(next);
        }
    }
    let looped = file_of_inst.iter().any(|(i, f)| i != f);
    let file_base = if looped {
        at.kinds.len() as u32
    } else {
        at.layer
    };
    let file_j = |f: u32| file_base + (f - lo);

    let mut out = Vec::new();
    for (k, n) in r.nodes.iter().enumerate() {
        if n.segment != p.segment || (layers && !taken(k)) {
            continue;
        }
        let mut m = n.clone();
        for w in &mut m.weights {
            w.src = p.src.clone();
        }
        if let (true, Some(i)) = (layers, n.layer) {
            let (j, f) = (inst_j[&i], file_of_inst[&i]);
            m.layer = Some(j);
            m.state = n.state.as_ref().map(|s| renum(s, "", i, j));
            for w in &mut m.weights {
                w.site = renum(&w.site, "layers.", f, file_j(f));
            }
        }
        m.ins = n.ins.iter().map(name).collect();
        m.outs = n.outs.iter().map(name).collect();
        out.push(m);
    }
    for s in &r.states {
        let Some(j) = s.layer.and_then(|i| inst_j.get(&i).map(|&j| (i, j))) else {
            continue;
        };
        at.states.push(StateDecl {
            id: renum(&s.id, "", j.0, j.1),
            layer: Some(j.1),
            ty: s.ty.clone(),
        });
    }
    if layers {
        at.kinds
            .extend(r.kinds[lo as usize..hi as usize].iter().cloned());
        at.layer += inst_j.len() as u32;
    }
    Ok(out)
}

/// 5M01c. The file layer of every node of `r` (`None` outside `layers`), as [`take`] cuts: a layer
/// instance's file layer (itself without loops, else the `<n>` of its weight sites
/// `layers.<n>.`), loop glue the next instance's. Used by `konyok_ir::seam` to place seams.
pub fn layer_files(r: &Resolved) -> Result<Vec<Option<u32>>> {
    Ok(node_files(r, &files(r)?))
}

/// The file layer of every layer instance: the instance itself when there are as many instances
/// as file layers (no loop), else the `<n>` of its weight sites `layers.<n>.`.
fn files(r: &Resolved) -> Result<BTreeMap<u32, u32>> {
    let insts: std::collections::BTreeSet<u32> = r.nodes.iter().filter_map(|n| n.layer).collect();
    let l = r.kinds.len() as u32;
    if insts.len() as u32 == l && insts.iter().all(|&i| i < l) {
        return Ok(insts.into_iter().map(|i| (i, i)).collect());
    }
    let mut out = BTreeMap::new();
    for n in &r.nodes {
        let Some(i) = n.layer else { continue };
        for w in &n.weights {
            let Some(f) = w
                .site
                .strip_prefix("layers.")
                .and_then(|s| s.split('.').next())
                .and_then(|s| s.parse::<u32>().ok())
            else {
                continue;
            };
            if f >= l || out.insert(i, f).is_some_and(|g| g != f) {
                return Err(Error::Format(format!(
                    "layer instance {i}: weight site {} names another file layer",
                    w.site
                )));
            }
        }
    }
    if let Some(i) = insts.iter().find(|i| !out.contains_key(i)) {
        return Err(Error::Format(format!(
            "layer instance {i} binds no weight: its file layer in the loop is unknown"
        )));
    }
    Ok(out)
}

/// The file layer of every node (`None` outside `layers`); loop glue takes the next instance's
/// (the last instance's when none follows).
fn node_files(r: &Resolved, fi: &BTreeMap<u32, u32>) -> Vec<Option<u32>> {
    let mut out: Vec<Option<u32>> = r
        .nodes
        .iter()
        .map(|n| n.layer.and_then(|i| fi.get(&i).copied()))
        .collect();
    let mut next = None;
    for (k, n) in r.nodes.iter().enumerate().rev() {
        if n.segment != Segment::Layers {
            continue;
        }
        match out[k] {
            Some(f) => next = Some(f),
            None => out[k] = next,
        }
    }
    let mut prev = None;
    for (k, n) in r.nodes.iter().enumerate() {
        if n.segment != Segment::Layers {
            continue;
        }
        match out[k] {
            Some(f) => prev = Some(f),
            None => out[k] = prev,
        }
    }
    out
}

/// A range boundary `b` (0 < b < L) must split the layers in node order: every node of a file
/// layer below `b` comes before every node of one at or above it.
fn check_cut(
    r: &Resolved,
    fnode: &[Option<u32>],
    fi: &BTreeMap<u32, u32>,
    b: u32,
    total: u32,
) -> Result<()> {
    if b == 0 || b >= total {
        return Ok(());
    }
    let last_below = fnode.iter().rposition(|f| f.is_some_and(|f| f < b));
    let first_above = fnode.iter().position(|f| f.is_some_and(|f| f >= b));
    if let (Some(x), Some(y)) = (last_below, first_above)
        && x > y
    {
        let mut count: BTreeMap<u32, u32> = BTreeMap::new();
        for f in fi.values() {
            *count.entry(*f).or_default() += 1;
        }
        let looped: Vec<u32> = count
            .iter()
            .filter(|(_, c)| **c > 1)
            .map(|(f, _)| *f)
            .collect();
        let (a, z) = (
            looped.iter().copied().filter(|&f| f < b).min().unwrap_or(b),
            looped
                .iter()
                .copied()
                .filter(|&f| f >= b)
                .max()
                .map_or(b, |f| f + 1),
        );
        let n = count.get(&a).copied().unwrap_or(1);
        return Err(Error::InvalidInput(format!(
            "{}: range boundary {b} falls inside the loop over file layers [{a}, {z}) ({n} \
             iterations); split at its ends",
            r.id
        )));
    }
    Ok(())
}

/// `prefix` `i` `.` at the start of `s` becomes `prefix` `j` `.` (D5); other text is kept.
fn renum(s: &str, prefix: &str, i: u32, j: u32) -> String {
    match s.strip_prefix(&format!("{prefix}{i}.")) {
        Some(rest) => format!("{prefix}{j}.{rest}"),
        None => s.to_string(),
    }
}
