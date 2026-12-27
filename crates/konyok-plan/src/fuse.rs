// SPDX-License-Identifier: Apache-2.0

//! Task P01 (S): tiling.

use crate::Step;
use konyok_core::{Error, Result};
use konyok_ir::graph::readers;
use konyok_ir::pat::find;
use konyok_ir::{Graph, Kernel, Match, SelectCx};
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap};

/// P01. Reverse-topological maximal munch. Visit nodes from last to first; at each node `n` not
/// yet covered, the candidates are the kernels of `ks` whose id is not in `off`, whose pattern
/// matches at `n` (`konyok_ir::pat::find` with the covered set as `used`), whose inner values (outs
/// of matched nodes other than the root that are not `export`) have no reader outside the match
/// (`konyok_ir::graph::readers`), and whose `guard(m, cx)` holds. Take the highest `decl().rank`,
/// ties to the smaller `id()`; mark its nodes covered. No candidate → `Error::Unsupported`
/// naming the node (name, op). Result: the steps in a stable topological order (a step before
/// any step reading a value it writes; otherwise ascending by the largest node id of the step,
/// so state effects keep node order: the step holding a `kv_append` runs before the step holding
/// the `attend` that reads its state, though no value links them).
pub fn tile(
    g: &Graph,
    ks: &[&'static dyn Kernel],
    cx: &SelectCx<'_>,
    off: &BTreeSet<&str>,
) -> Result<Vec<Step>> {
    let n = g.nodes.len();
    let rd = readers(g);
    let mut used = vec![false; n];
    let mut tiles: Vec<Step> = Vec::new();
    for root in (0..n).rev() {
        if used[root] {
            continue;
        }
        let mut best: Option<(Reverse<i32>, &str, Step)> = None;
        for &k in ks.iter().filter(|k| !off.contains(k.id())) {
            let Some(m) = find(g, k.decl().pat, root as u32, &used) else {
                continue;
            };
            if !closed(g, &rd, &m) || !k.guard(&m, cx) {
                continue;
            }
            let key = (Reverse(k.decl().rank), k.id());
            if best.as_ref().is_none_or(|b| key < (b.0, b.1)) {
                best = Some((key.0, key.1, Step { kernel: k, m }));
            }
        }
        let Some((_, _, step)) = best else {
            let node = &g.nodes[root];
            return Err(Error::Unsupported(format!(
                "no kernel covers node {} ({})",
                node.name, node.op
            )));
        };
        for mn in &step.m.nodes {
            used[mn.id as usize] = true;
        }
        tiles.push(step);
    }
    let mut owner = vec![0; n];
    for (i, s) in tiles.iter().enumerate() {
        for mn in &s.m.nodes {
            owner[mn.id as usize] = i;
        }
    }
    let mut wait = vec![0; tiles.len()];
    let mut after = vec![Vec::new(); tiles.len()];
    for (i, s) in tiles.iter().enumerate() {
        for mn in &s.m.nodes {
            for v in &g.nodes[mn.id as usize].ins {
                if let Some(src) = g.vals[*v as usize].src {
                    let o = owner[src as usize];
                    if o != i {
                        wait[i] += 1;
                        after[o].push(i);
                    }
                }
            }
        }
    }
    let first = |i: usize| tiles[i].m.nodes.iter().map(|m| m.id).max();
    let mut ready: BinaryHeap<_> = (0..tiles.len())
        .filter(|&i| wait[i] == 0)
        .map(|i| Reverse((first(i), i)))
        .collect();
    let mut order = Vec::with_capacity(tiles.len());
    while let Some(Reverse((_, i))) = ready.pop() {
        order.push(i);
        for &j in &after[i] {
            wait[j] -= 1;
            if wait[j] == 0 {
                ready.push(Reverse((first(j), j)));
            }
        }
    }
    if order.len() != tiles.len() {
        return Err(Error::Unsupported("tiling is cyclic".into()));
    }
    Ok(order.into_iter().map(|i| tiles[i].clone()).collect())
}

/// No inner (non-root, non-exported) value of the match is read outside it.
pub(crate) fn closed(g: &Graph, rd: &[impl AsRef<[u32]>], m: &Match) -> bool {
    let inside = |r: &u32| m.nodes.iter().any(|x| x.id == *r);
    m.nodes
        .iter()
        .filter(|x| x.id != m.root && !x.export)
        .flat_map(|x| &g.nodes[x.id as usize].outs)
        .all(|v| rd[*v as usize].as_ref().iter().all(inside))
}
