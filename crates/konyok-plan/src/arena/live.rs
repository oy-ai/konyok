// SPDX-License-Identifier: Apache-2.0

//! Task W2-01 (H): value lifetimes over a tiling.

use crate::Step;
use konyok_ir::Graph;

/// W2-01. Per value: (first step, last step). First = the step whose match writes it (0 for a
/// graph input); last = the last step whose match reads it (= first when nothing reads it), or
/// the last step for the graph output (`g.logits`).
pub fn live(g: &Graph, steps: &[Step]) -> Vec<(u32, u32)> {
    let mut live = vec![(0u32, 0u32); g.vals.len()];
    for (s, st) in steps.iter().enumerate() {
        let s = s as u32;
        for n in &st.m.nodes {
            let Some(node) = g.nodes.get(n.id as usize) else {
                continue;
            };
            for &v in &node.outs {
                if let Some(l) = live.get_mut(v as usize) {
                    l.0 = s;
                    l.1 = l.1.max(s);
                }
            }
            for &v in &node.ins {
                if let Some(l) = live.get_mut(v as usize) {
                    l.1 = l.1.max(s);
                }
            }
        }
    }
    let last = steps.len().saturating_sub(1) as u32;
    if let Some(l) = g.logits.and_then(|v| live.get_mut(v as usize)) {
        l.1 = last;
    }
    live
}
