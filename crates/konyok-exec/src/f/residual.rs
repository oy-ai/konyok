// SPDX-License-Identifier: Apache-2.0

//! Task F15 (H, line numbers at `4c1df10`): `layers.rs:1267–1324` (`Layer::forward`): the order in
//! which the executor taps the values of non-lifted steps, today's order: per layer `attn_norm`,
//! the mixer's taps, `attn_residual`, `attn_post_norm`, `ffn_up` before `ffn_gate`, `ffn_swiglu`,
//! `ffn_out`, `l_out`; the head last.
//!
//! Replace the stub body with the moved lines (unchanged but for the seam types). Accept: `cargo
//! test -p konyok-exec --test tiny_diff`.

use crate::taps::TAPS;
use konyok_core::{Error, Result};
use konyok_ir::ty::{Graph, NodeId, ValId};
use konyok_plan::Step;
use std::collections::{BTreeSet, VecDeque};

/// The position of the node's tap name in `crate::taps::TAPS`, [`usize::MAX`] without one. `TAPS`
/// lists the names in the order `Layer::forward` and the mixer and FFN forwards tap them, so of
/// the nodes the data flow leaves unordered (`ffn_up` and `ffn_gate`, a GDN's `wqkv_gate`, `beta`
/// and `alpha`) the lower rank is the one tapped first today.
fn tap_rank(g: &Graph, id: NodeId) -> usize {
    let name = g.nodes[id as usize].name.as_str();
    TAPS.iter()
        .position(|(n, _)| *n == name)
        .unwrap_or(usize::MAX)
}

/// The nodes of `steps` with a tap name (`crate::taps`), in today's tap order.
pub fn tap_order(g: &Graph, steps: &[Step]) -> Result<Vec<NodeId>> {
    let mut tapped: BTreeSet<NodeId> = BTreeSet::new();
    for s in steps {
        tapped.extend(
            s.m.nodes
                .iter()
                .map(|n| n.id)
                .filter(|&id| tap_rank(g, id) != usize::MAX),
        );
    }
    if tapped.is_empty() {
        return Ok(Vec::new());
    }
    let mut readers: Vec<Vec<NodeId>> = vec![Vec::new(); g.vals.len()];
    for (i, n) in g.nodes.iter().enumerate() {
        for &v in &n.ins {
            if let Some(r) = readers.get_mut(v as usize) {
                r.push(i as NodeId);
            }
        }
    }
    let mut succ: Vec<Vec<NodeId>> = vec![Vec::new(); g.nodes.len()];
    let mut indeg = vec![0u32; g.nodes.len()];
    let mut seen = vec![0u32; g.vals.len()];
    for (k, &u) in tapped.iter().enumerate() {
        let stamp = k as u32 + 1;
        let mut q: VecDeque<ValId> = g.nodes[u as usize].outs.iter().copied().collect();
        while let Some(v) = q.pop_front() {
            if seen.get(v as usize).is_some_and(|&s| s == stamp) {
                continue;
            }
            if let Some(s) = seen.get_mut(v as usize) {
                *s = stamp;
            }
            let empty: &[NodeId] = &[];
            for &w in readers.get(v as usize).map_or(empty, |r| r.as_slice()) {
                if tapped.contains(&w) {
                    succ[u as usize].push(w);
                    indeg[w as usize] += 1;
                } else if let Some(n) = g.nodes.get(w as usize) {
                    q.extend(n.outs.iter().copied());
                }
            }
        }
    }
    let mut ready: BTreeSet<(usize, NodeId)> = tapped
        .iter()
        .filter(|&&id| indeg[id as usize] == 0)
        .map(|&id| (tap_rank(g, id), id))
        .collect();
    let mut out: Vec<NodeId> = Vec::with_capacity(tapped.len());
    while let Some((_, id)) = ready.pop_first() {
        out.push(id);
        for &w in &succ[id as usize] {
            indeg[w as usize] -= 1;
            if indeg[w as usize] == 0 {
                ready.insert((tap_rank(g, w), w));
            }
        }
    }
    if out.len() != tapped.len() {
        return Err(Error::Internal(format!(
            "tap_order: {} of {} tapped nodes in a cycle",
            tapped.len() - out.len(),
            tapped.len()
        )));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use konyok_ir::ty::{Attrs, Sig, VKind, VTy, Value};
    use konyok_ir::{MNode, Match};

    /// The graph below, one node per line: name, layer (`-`: none), the values it reads. Node `i`
    /// writes value `i + 1`; value 0 is the token ids.
    const NODES: &str = "
        tok_embd       - 0
        attn_norm      0 1
        wq             0 2
        attn_pregate   0 3
        attn_gated     0 4
        wo             0 5
        add_attn       0 1 6
        post_attn_norm 0 7
        ffn_gate       0 8
        ffn_up         0 8
        ffn_swiglu     0 9 10
        ffn_down       0 11
        add_ffn        0 7 12
        attn_norm      1 13
        wqkv           1 14
        wqkv_gate      1 14
        beta           1 14
        alpha          1 14
        conv1d         1 15
        gdn            1 19 18 17
        ssm_norm       1 20
        final_output   1 21 16
        ssm_out        1 22
        add_attn       1 13 23
        post_attn_norm 1 24
        ffn_gate       1 25
        ffn_up         1 25
        ffn_swiglu     1 26 27
        ffn_down       1 28
        add_ffn        1 24 29
        output_norm    - 30
        output         - 31
    ";

    fn node(name: &str, layer: Option<u32>, ins: &[u32], out: u32) -> konyok_ir::Node {
        konyok_ir::Node {
            op: "test",
            name: name.into(),
            layer,
            ins: ins.to_vec(),
            outs: vec![out],
            attrs: Attrs::default(),
            sig: Sig {
                outs: vec![VTy::new(VKind::Act, &[])],
                weights: vec![],
                state: None,
            },
            w: vec![],
            state_id: None,
            state: None,
        }
    }

    /// Two layers (attention, then GDN), the FFNs matching with `ffn_gate` before `ffn_up` by id,
    /// the head last: the tap order of `Layer::forward`, `ffn_up` tapped first.
    #[test]
    fn forward_order() {
        let lines = NODES.lines().filter(|line| !line.trim().is_empty());
        let nodes: Vec<konyok_ir::Node> = (1u32..)
            .zip(lines)
            .map(|(out, line)| {
                let mut words = line.split_whitespace();
                let name = words.next().unwrap();
                let layer = words.next().unwrap().parse().ok();
                let read: Vec<u32> = words.map(|value| value.parse().unwrap()).collect();
                node(name, layer, &read, out)
            })
            .collect();
        assert_eq!(nodes.len(), 32);
        let mut vals = vec![Value {
            ty: VTy::new(VKind::Ids, &[]),
            src: None,
        }];
        vals.extend((0..32u32).map(|i| Value {
            ty: VTy::new(VKind::Act, &[]),
            src: Some(i),
        }));
        let g = Graph {
            nodes,
            vals,
            ..Default::default()
        };
        let step = Step {
            kernel: &crate::k::ew::K_ADD,
            m: Match {
                root: 0,
                nodes: (0..32u32)
                    .map(|id| MNode {
                        bind: "",
                        id,
                        export: true,
                    })
                    .collect(),
                vals: vec![],
            },
        };
        let got = tap_order(&g, std::slice::from_ref(&step)).unwrap();
        assert_eq!(
            got,
            vec![
                0, 1, 3, 4, 5, 6, 7, 9, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 21, 22, 23, 24, 26,
                25, 27, 28, 29, 30, 31,
            ]
        );
    }
}
