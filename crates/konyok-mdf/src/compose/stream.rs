// SPDX-License-Identifier: Apache-2.0

//! 5M01 (H). The residual stream of a source (D4).

use crate::resolved::{FlatNode, Resolved};
use konyok_core::{Error, Result};
use std::collections::{BTreeSet, HashMap};

/// 5M01. The one name carried across every boundary of `r` (pre / layer 0, layer i / i+1, last
/// layer / post); none or several = error listing the sets.
pub fn stream(r: &Resolved) -> Result<String> {
    let ns = &r.nodes;
    let cut: Vec<BTreeSet<String>> = (1..ns.len())
        .filter(|&k| ns[k].segment != ns[k - 1].segment || ns[k].layer != ns[k - 1].layer)
        .map(|k| carried(&ns[k..]))
        .collect();
    let common = cut
        .split_first()
        .map_or_else(BTreeSet::new, |(first, rest)| {
            rest.iter()
                .fold(first.clone(), |a, s| a.intersection(s).cloned().collect())
        });
    let mut it = common.iter();
    match (it.next(), it.next()) {
        (Some(s), None) => Ok(s.clone()),
        _ => Err(Error::Format(format!(
            "stream: carried across every boundary {common:?} (per boundary {cut:?}); want exactly one name"
        ))),
    }
}

/// The names `nodes` read before any of them writes the name, without the reserved inputs.
pub fn carried(nodes: &[FlatNode]) -> BTreeSet<String> {
    let mut written = BTreeSet::new();
    let mut out = BTreeSet::new();
    for n in nodes {
        for i in &n.ins {
            if !crate::schema::INPUTS.contains(&i.as_str()) && !written.contains(i) {
                out.insert(i.clone());
            }
        }
        written.extend(n.outs.iter().cloned());
    }
    out
}

/// The (node, output) each read of `ns` reads: the last write of its name before the node.
type Reads = Vec<Vec<Option<(usize, usize)>>>;

fn reads(ns: &[FlatNode]) -> Reads {
    let mut last: HashMap<&str, (usize, usize)> = HashMap::new();
    let mut out = Vec::with_capacity(ns.len());
    for (i, n) in ns.iter().enumerate() {
        out.push(
            n.ins
                .iter()
                .map(|x| last.get(x.as_str()).copied())
                .collect(),
        );
        for (j, o) in n.outs.iter().enumerate() {
            last.insert(o, (i, j));
        }
    }
    out
}

/// 5M01b. `r` with its residual stream under one name, for a source whose stream is renamed
/// across a boundary (a block `in: [x] out: [y]`; dory's loops: `x` / `layer/x2`). At every
/// boundary the stream is the carried name written last before it (one carried name: that one;
/// two written by the same node, or none ever written: ambiguous, [`stream`]'s error).
/// Those values (the write and every read of it) are renamed to the first boundary's name; the
/// result must read every value it read before, else `Error::Format` naming the node. A graph
/// that [`stream`] accepts is returned unchanged.
pub fn unify(r: Resolved) -> Result<Resolved> {
    let ambiguous = match stream(&r) {
        Ok(_) => return Ok(r),
        Err(e) => e,
    };
    let ns = &r.nodes;
    let mut vals: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut canon: Option<String> = None;
    for k in (1..ns.len())
        .filter(|&k| ns[k].segment != ns[k - 1].segment || ns[k].layer != ns[k - 1].layer)
    {
        let last = |name: &str| {
            ns[..k]
                .iter()
                .enumerate()
                .rev()
                .find_map(|(i, n)| n.outs.iter().rposition(|o| o == name).map(|j| (i, j)))
        };
        let mut cands: Vec<(usize, usize, String)> = carried(&ns[k..])
            .into_iter()
            .filter_map(|c| last(&c).map(|(i, j)| (i, j, c)))
            .collect();
        cands.sort();
        let Some((i, j, name)) = cands.pop() else {
            return Err(ambiguous);
        };
        if cands.last().is_some_and(|c| c.0 == i) {
            return Err(ambiguous);
        }
        vals.insert((i, j));
        canon.get_or_insert(name);
    }
    let Some(canon) = canon else {
        return Err(ambiguous);
    };
    let before = reads(ns);
    let mut out = r.clone();
    for (i, n) in out.nodes.iter_mut().enumerate() {
        for (j, o) in n.outs.iter_mut().enumerate() {
            if vals.contains(&(i, j)) {
                o.clone_from(&canon);
            }
        }
        for (j, x) in n.ins.iter_mut().enumerate() {
            if before[i][j].is_some_and(|d| vals.contains(&d)) {
                x.clone_from(&canon);
            }
        }
    }
    let after = reads(&out.nodes);
    if let Some(i) = (0..ns.len()).find(|&i| after[i] != before[i]) {
        return Err(Error::Format(format!(
            "stream: naming the carried values `{canon}` changes what node {} reads",
            ns[i].id
        )));
    }
    Ok(out)
}
